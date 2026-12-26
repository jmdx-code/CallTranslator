"""Export freococo/myanmar_asr Conformer CTC model and mel filterbank to ONNX.

Generates pure-ORT artifacts in ``bench/models/myanmar_asr_onnx/`` without modifying
``bench/models/freococo_myanmar_asr/``:
  - myanmar_asr_ctc.onnx (inputs: xs [B, T, 80], ilens [B]; outputs: ctc_logits [B, T', V], enc_lens [B])
  - mel_fb.npy           (201, 80) exact torchaudio HTK mel filterbank
  - hann_win.npy         (400,) exact periodic Hann window
  - vocab.json
  - cmvn.json
  - config.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from call_translator.core.config import get_app_root
from call_translator.engines.myanmar_asr import BLANK_ID, UNK_ID, ConformerASR, MyanmarASREngine, _D_MODEL, _N_MELS
from call_translator.engines.myanmar_asr_onnx import MyanmarASROnnxEngine
from call_translator.text.burmese_numbers import merge_burmese_syllables


class _ExportRoPE(nn.Module):
    def __init__(self, orig_rope: nn.Module):
        super().__init__()
        self.register_buffer("inv_freq", orig_rope.inv_freq.detach().clone())

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_t = q.shape[2]
        t = torch.arange(seq_t, device=q.device, dtype=torch.float32).unsqueeze(1)
        freqs = t * self.inv_freq.float().unsqueeze(0)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(0).unsqueeze(0).to(q.dtype)
        sin = emb.sin().unsqueeze(0).unsqueeze(0).to(q.dtype)
        q_out = q * cos + self._rotate_half(q) * sin
        k_out = k * cos + self._rotate_half(k) * sin
        return q_out, k_out


class _ExportAttentionWithRoPE(nn.Module):
    def __init__(self, orig_attn: nn.Module):
        super().__init__()
        self.n_heads = int(orig_attn.n_heads)
        self.head_dim = int(orig_attn.head_dim)
        self.qkv = orig_attn.qkv
        self.out = orig_attn.out
        self.rope = _ExportRoPE(orig_attn.rope)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor, key_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0, :, :].transpose(1, 2)
        k = qkv[:, :, 1, :, :].transpose(1, 2)
        v = qkv[:, :, 2, :, :].transpose(1, 2)
        q, k = self.rope(q, k)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if key_pad_mask is not None:
            # key_pad_mask: True at padded key positions -> -1e9 additive mask
            mask_bias = key_pad_mask.unsqueeze(1).unsqueeze(1).to(scores.dtype) * (-1e9)
            scores = scores + mask_bias
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(b, t, d)
        return self.out(out)


class _ExportConformerConvModule(nn.Module):
    def __init__(self, orig_conv: nn.Module):
        super().__init__()
        self.pw1 = orig_conv.pw1
        self.dw = orig_conv.dw
        self.norm = orig_conv.norm
        self.pw2 = orig_conv.pw2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.pw1(x)
        half = x.shape[1] // 2
        x = x[:, :half, :] * torch.sigmoid(x[:, half:, :])
        x = self.dw(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = x.transpose(1, 2)
        x = F.silu(x)
        x = self.pw2(x)
        return x.transpose(1, 2)


class _ExportConformerBlock(nn.Module):
    def __init__(self, orig_blk: nn.Module):
        super().__init__()
        self.ff1 = orig_blk.ff1
        self.ff2 = orig_blk.ff2
        self.norm_ff1 = orig_blk.norm_ff1
        self.norm_ff2 = orig_blk.norm_ff2
        self.norm_attn = orig_blk.norm_attn
        self.norm_conv = orig_blk.norm_conv
        self.norm_out = orig_blk.norm_out
        self.attn = _ExportAttentionWithRoPE(orig_blk.attn)
        self.conv = _ExportConformerConvModule(orig_blk.conv)

    def forward(self, x: torch.Tensor, key_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.norm_ff1(x))
        x = x + self.attn(self.norm_attn(x), key_pad_mask=key_pad_mask)
        x = x + self.conv(self.norm_conv(x))
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        return self.norm_out(x)


class _ExportConformerCTC(nn.Module):
    """ONNX-export-safe wrapper for ConformerASR encoder + CTC head."""

    def __init__(self, model: ConformerASR):
        super().__init__()
        self.frontend = model.frontend
        self.blocks = nn.ModuleList([_ExportConformerBlock(blk) for blk in model.blocks])
        self.enc_norm = model.enc_norm
        self.ctc_fc = model.ctc_fc

    def forward(self, xs: torch.Tensor, ilens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.frontend(xs)
        sub_t = x.shape[1]
        l1 = torch.div(ilens + 1, 2, rounding_mode="floor")
        l2 = torch.div(l1 + 1, 2, rounding_mode="floor")
        enc_lens = torch.clamp(l2, min=1)
        pos = torch.arange(sub_t, device=x.device, dtype=torch.long).unsqueeze(0)
        pad_mask = pos >= enc_lens.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x, key_pad_mask=pad_mask)
        enc_out = self.enc_norm(x)
        ctc_logits = self.ctc_fc(enc_out)
        return ctc_logits, enc_lens


def export_myanmar_asr_onnx(
    src_dir: Path | None = None,
    dst_dir: Path | None = None,
    opset: int = 18,
) -> dict[str, float | str]:
    app_root = get_app_root()
    src = Path(src_dir) if src_dir is not None else (app_root / "bench" / "models" / "freococo_myanmar_asr")
    dst = Path(dst_dir) if dst_dir is not None else (app_root / "bench" / "models" / "myanmar_asr_onnx")
    dst.mkdir(parents=True, exist_ok=True)

    with (src / "vocab.json").open("r", encoding="utf-8") as f:
        token2id = json.load(f)
    vocab_size = len(token2id)

    from safetensors.torch import load_file

    state_dict = load_file(str(src / "model.safetensors"))
    ckpt_vocab = int(state_dict["ctc_fc.weight"].shape[0])

    pt_model = ConformerASR(vocab_size=ckpt_vocab)
    pt_model.load_state_dict(state_dict, strict=True)
    if vocab_size > ckpt_vocab:
        pt_model.resize_vocab(vocab_size)
    pt_model.eval().cpu()

    export_model = _ExportConformerCTC(pt_model).eval().cpu()

    # Export exact mel filterbank + periodic Hann window matching torchaudio.transforms.MelSpectrogram
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=400,
        win_length=400,
        hop_length=160,
        n_mels=_N_MELS,
    )
    mel_fb = mel_transform.mel_scale.fb.detach().cpu().numpy().astype(np.float32)
    hann_win = mel_transform.spectrogram.window.detach().cpu().numpy().astype(np.float32)
    np.save(dst / "mel_fb.npy", mel_fb)
    np.save(dst / "hann_win.npy", hann_win)

    for fname in ("vocab.json", "cmvn.json", "config.json"):
        shutil.copy2(src / fname, dst / fname)

    onnx_path = dst / "myanmar_asr_ctc.onnx"
    dummy_xs = torch.randn(2, 160, _N_MELS, dtype=torch.float32)
    dummy_ilens = torch.tensor([160, 110], dtype=torch.long)

    with torch.no_grad():
        torch.onnx.export(
            export_model,
            (dummy_xs, dummy_ilens),
            str(onnx_path),
            input_names=["xs", "ilens"],
            output_names=["ctc_logits", "enc_lens"],
            dynamic_axes={
                "xs": {0: "batch", 1: "time"},
                "ilens": {0: "batch"},
                "ctc_logits": {0: "batch", 1: "enc_time"},
                "enc_lens": {0: "batch"},
            },
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Parity check across multiple shapes (including dynamic batch=1 and batch=2 with padding)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1234)
    max_diff = 0.0
    for b, t, lens in [(1, 81, [81]), (1, 323, [323]), (2, 240, [240, 175])]:
        xs_np = rng.standard_normal((b, t, _N_MELS), dtype=np.float32)
        ilens_np = np.array(lens, dtype=np.int64)
        with torch.no_grad():
            pt_logits, pt_lens = pt_model(torch.from_numpy(xs_np), torch.from_numpy(ilens_np))
        ort_logits, ort_lens = sess.run(None, {"xs": xs_np, "ilens": ilens_np})
        assert np.array_equal(pt_lens.numpy(), ort_lens), f"enc_lens mismatch: {pt_lens} vs {ort_lens}"
        for idx, l_val in enumerate(ort_lens):
            diff = float(np.max(np.abs(pt_logits[idx, :l_val].numpy() - ort_logits[idx, :l_val])))
            if diff > max_diff:
                max_diff = diff

    return {
        "onnx_path": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "max_abs_diff": max_diff,
        "d_model": _D_MODEL,
        "n_mels": _N_MELS,
    }


def _decode_ctc_text(logits: np.ndarray, enc_len: int, id2token: dict[int, str]) -> str:
    ids = np.argmax(logits[0, :enc_len], axis=-1).tolist()
    out_ids: list[int] = []
    prev = -1
    for tok_id in ids:
        if tok_id != prev and tok_id != BLANK_ID:
            out_ids.append(tok_id)
        prev = tok_id
    tokens = [id2token[i] for i in out_ids if i in id2token and id2token[i] and i != UNK_ID]
    return merge_burmese_syllables(" ".join(tokens).strip())


def _stream_vad_segments(audio_path: Path):
    from call_translator.audio.vad import TwoStageSileroVAD

    vad = TwoStageSileroVAD()
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    segs = []
    chunk_bytes = 16000 * 2 * 10
    while True:
        raw = proc.stdout.read(chunk_bytes)
        if not raw:
            break
        if len(raw) % 2:
            raw = raw[:-1]
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        segs.extend(vad.feed_audio(pcm))
    ret = proc.wait(timeout=60)
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed on {audio_path} with exit code {ret}")
    last = vad.flush()
    if last is not None:
        segs.append(last)
    return segs


def verify_full_parity(
    onnx_dir: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, object]:
    """Run PyTorch FP32 vs ONNX parity across 测试.mp3, 测试2.mp3, and burmese_eval_30.json."""
    import jiwer
    import soundfile as sf
    import soxr

    app_root = get_app_root()
    dst_json = (
        Path(out_path)
        if out_path is not None
        else (app_root / "bench" / "results" / "myanmar_asr_onnx_parity.json")
    )
    dst_json.parent.mkdir(parents=True, exist_ok=True)

    pt_fp32 = MyanmarASREngine(device="cuda", use_onnx=False)
    ox = MyanmarASROnnxEngine(model_dir=onnx_dir, device="cpu")
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report: dict[str, object] = {
        "pt_device": pt_fp32.device,
        "pt_dtype": "float32_ieee",
        "ox_device": ox.device,
        "ox_model_dir": str(ox.model_dir),
        "datasets": {},
    }

    try:
        datasets: dict[str, object] = {}

        # 1. 测试.mp3 & 测试2.mp3 (VAD-chunked using TwoStageSileroVAD)
        for fname in ("测试.mp3", "测试2.mp3"):
            mp3_path = app_root / fname
            if not mp3_path.is_file():
                continue
            t0 = time.perf_counter()
            segs = _stream_vad_segments(mp3_path)
            max_diff = 0.0
            mismatches = 0
            refs: list[str] = []
            hyps: list[str] = []
            sample_texts: list[str] = []

            for idx, seg in enumerate(segs):
                l_pt, n_pt = pt_fp32.infer_logits(seg.pcm_16k, use_amp=False)
                l_ox, n_ox = ox.infer_logits(seg.pcm_16k)
                assert n_pt == n_ox
                diff = float(np.max(np.abs(l_pt[0, :n_pt] - l_ox[0, :n_ox])))
                if diff > max_diff:
                    max_diff = diff
                t_pt = _decode_ctc_text(l_pt, n_pt, pt_fp32.id2token)
                t_ox = _decode_ctc_text(l_ox, n_ox, ox.id2token)
                if t_pt != t_ox:
                    mismatches += 1
                refs.append(t_pt)
                hyps.append(t_ox)
                if idx < 3 and t_ox:
                    sample_texts.append(t_ox)

            cer_delta_pct = float(jiwer.cer(refs, hyps) * 100.0) if any(r for r in refs) else 0.0
            entry: dict[str, object] = {
                "vad_segments": len(segs),
                "total_speech_s": round(sum(s.duration_ms for s in segs) / 1000.0, 2),
                "max_logit_abs_diff_fp32": max_diff,
                "text_mismatches": mismatches,
                "cer_delta_pct": cer_delta_pct,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "sample_texts": sample_texts,
            }

            if fname == "测试.mp3" and segs:
                full_pcm = np.concatenate([s.pcm_16k for s in segs])
                l_pt_d, n_pt_d = pt_fp32.infer_logits(full_pcm, use_amp=False)
                l_ox_d, n_ox_d = ox.infer_logits(full_pcm)
                entry["direct_max_logit_abs_diff_fp32"] = float(
                    np.max(np.abs(l_pt_d[0, :n_pt_d] - l_ox_d[0, :n_ox_d]))
                )
                entry["direct_text_exact"] = _decode_ctc_text(
                    l_pt_d, n_pt_d, pt_fp32.id2token
                ) == _decode_ctc_text(l_ox_d, n_ox_d, ox.id2token)

            datasets[fname] = entry
            print(f"[parity] {fname}: {json.dumps(entry, ensure_ascii=False)}", flush=True)

        # 2. burmese_eval_30.json (30 clean + 30 VoIP clips)
        eval_manifest = app_root / "bench" / "data" / "burmese_eval_30.json"
        if eval_manifest.is_file():
            items = json.loads(eval_manifest.read_text(encoding="utf-8"))
            max_eval_diff = 0.0
            eval_mismatches = 0
            refs_eval: list[str] = []
            hyps_eval: list[str] = []
            for it in items:
                for key in ("clean_path", "voip_path"):
                    wav, sr = sf.read(it[key], dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                    if int(sr) != 16000:
                        wav = soxr.resample(wav, int(sr), 16000).astype(np.float32)
                    l_pt, n_pt = pt_fp32.infer_logits(wav, use_amp=False)
                    l_ox, n_ox = ox.infer_logits(wav)
                    assert n_pt == n_ox
                    diff = float(np.max(np.abs(l_pt[0, :n_pt] - l_ox[0, :n_ox])))
                    if diff > max_eval_diff:
                        max_eval_diff = diff
                    t_pt = _decode_ctc_text(l_pt, n_pt, pt_fp32.id2token)
                    t_ox = _decode_ctc_text(l_ox, n_ox, ox.id2token)
                    if t_pt != t_ox:
                        eval_mismatches += 1
                    refs_eval.append(t_pt)
                    hyps_eval.append(t_ox)
            eval_cer_delta = (
                float(jiwer.cer(refs_eval, hyps_eval) * 100.0) if any(r for r in refs_eval) else 0.0
            )
            datasets["burmese_eval_30"] = {
                "clips": len(refs_eval),
                "max_logit_abs_diff_fp32": max_eval_diff,
                "text_mismatches": eval_mismatches,
                "cer_delta_pct": eval_cer_delta,
            }
            print(
                f"[parity] burmese_eval_30: {json.dumps(datasets['burmese_eval_30'], ensure_ascii=False)}",
                flush=True,
            )

        report["datasets"] = datasets
        dst_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        pt_fp32.close()
        ox.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export freococo/myanmar_asr to pure ONNX.")
    parser.add_argument("--src-dir", type=Path, default=None)
    parser.add_argument("--dst-dir", type=Path, default=None)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--verify-parity", action="store_true")
    parser.add_argument("--parity-out", type=Path, default=None)
    args = parser.parse_args()
    if args.verify_parity:
        report = verify_full_parity(onnx_dir=args.dst_dir, out_path=args.parity_out)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    info = export_myanmar_asr_onnx(src_dir=args.src_dir, dst_dir=args.dst_dir, opset=args.opset)
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
