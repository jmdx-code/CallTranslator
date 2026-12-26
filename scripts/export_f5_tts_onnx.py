"""Export freococo/F5-Myanmar-TTS v2 + Vocos 24kHz to pure ONNX Runtime (zero PyTorch at runtime).

Produces under bench/models/f5_myanmar_onnx/:
  - f5_text_embed.onnx   (~14 MB, runs ONCE per utterance to compute text_cond & text_uncond)
  - f5_dit_step.onnx     (FP16 ~665 MB with external data or single file, runs 16 Euler/EPSS steps)
  - vocos_decode.onnx    (~52 MB, outputs real/imag STFT for exact NumPy overlap-add ISTFT)
  - ref_mel.npy          (~120 KB, pre-computed reference speaker mel conditioning)
  - vocab.txt            (character vocabulary map)
  - config.json          (exact ref_text, sample_rate, hop_length, n_fft, padding, steps)
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from call_translator.core.compliance import configure_offline_env, install_f5_stubs

install_f5_stubs()
configure_offline_env(True)

from call_translator.engines.tts import DEFAULT_F5_REF_TEXT, F5MyanmarTtsEngine


class _F5TextEmbedWrapper(nn.Module):
    """Computes both conditional and unconditional text embeddings once per utterance."""

    def __init__(self, text_embed: nn.Module):
        super().__init__()
        self.text_embed = text_embed

    def forward(self, text_padded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # text_padded: (1, seq_len) int64 where 0 = filler/pad, token_id + 1 >= 1 for chars
        seq_len = text_padded.shape[1]
        text_mask = text_padded == 0

        # Conditional branch
        t_cond = self.text_embed.text_embed(text_padded)
        if self.text_embed.extra_modeling:
            freqs = self.text_embed.freqs_cis[:seq_len, :].to(t_cond.dtype)
            t_cond = t_cond + freqs
            if self.text_embed.mask_padding:
                t_cond = t_cond.masked_fill(text_mask.unsqueeze(-1), 0.0)
                for block in self.text_embed.text_blocks:
                    t_cond = block(t_cond)
                    t_cond = t_cond.masked_fill(text_mask.unsqueeze(-1), 0.0)
            else:
                t_cond = self.text_embed.text_blocks(t_cond)

        # Unconditional branch (all zeros text token)
        zeros = torch.zeros_like(text_padded)
        t_uncond = self.text_embed.text_embed(zeros)
        if self.text_embed.extra_modeling:
            freqs = self.text_embed.freqs_cis[:seq_len, :].to(t_uncond.dtype)
            t_uncond = t_uncond + freqs
            if self.text_embed.mask_padding:
                t_uncond = t_uncond.masked_fill(text_mask.unsqueeze(-1), 0.0)
                for block in self.text_embed.text_blocks:
                    t_uncond = block(t_uncond)
                    t_uncond = t_uncond.masked_fill(text_mask.unsqueeze(-1), 0.0)
            else:
                t_uncond = self.text_embed.text_blocks(t_uncond)

        return t_cond.float(), t_uncond.float()


class _F5DiTStepWrapper(nn.Module):
    """Single batched CFG DiT velocity prediction step: returns cond + (cond - uncond) * cfg."""

    def __init__(self, dit: nn.Module):
        super().__init__()
        self.dit = dit

    def forward(
        self,
        x: torch.Tensor,            # (1, T, 100)
        step_cond: torch.Tensor,    # (1, T, 100)
        text_cond: torch.Tensor,    # (1, T, 512)
        text_uncond: torch.Tensor,  # (1, T, 512)
        time_step: torch.Tensor,    # (1,)
        cfg_strength: torch.Tensor, # (1,)
    ) -> torch.Tensor:
        seq_len = x.shape[1]
        t_emb = self.dit.time_embed(time_step)

        x_c = self.dit.input_embed(x, step_cond, text_cond, drop_audio_cond=False, audio_mask=None)
        x_u = self.dit.input_embed(x, step_cond, text_uncond, drop_audio_cond=True, audio_mask=None)

        x_both = torch.cat((x_c, x_u), dim=0)
        t_both = torch.cat((t_emb, t_emb), dim=0)

        rope = self.dit.rotary_embed.forward_from_seq_len(seq_len)

        if self.dit.long_skip_connection is not None:
            residual = x_both

        h = x_both
        for block in self.dit.transformer_blocks:
            h = block(h, t_both, mask=None, rope=rope)

        if self.dit.long_skip_connection is not None:
            h = self.dit.long_skip_connection(torch.cat((h, residual), dim=-1))

        h = self.dit.norm_out(h, t_both)
        out = self.dit.proj_out(h)

        pred_c, pred_u = torch.chunk(out, 2, dim=0)
        return pred_c + (pred_c - pred_u) * cfg_strength.view(1, 1, 1)


class _VocosStftWrapper(nn.Module):
    """Exports Vocos backbone + linear head -> real/imag STFT (exact NumPy ISTFT at runtime)."""

    def __init__(self, vocoder: nn.Module):
        super().__init__()
        self.backbone = vocoder.backbone
        self.head_out = vocoder.head.out

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # mel: (1, 100, T)
        x = self.backbone(mel)
        x = self.head_out(x).transpose(1, 2)
        mag, p = torch.chunk(x, 2, dim=1)
        mag = torch.clamp(torch.exp(mag), max=1e2)
        real = mag * torch.cos(p)
        imag = mag * torch.sin(p)
        return real, imag


def numpy_vocos_istft(
    real: np.ndarray,
    imag: np.ndarray,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
    padding: str = "same",
) -> np.ndarray:
    """Exact NumPy overlap-add ISTFT matching vocos.spectral_ops.ISTFT."""
    spec = real[0].astype(np.float64) + 1j * imag[0].astype(np.float64)  # (n_fft//2+1, T)
    n_frames = spec.shape[1]
    win = np.hanning(n_fft + 1)[:-1].astype(np.float64)  # periodic Hann window matching torch.hann_window
    frames = np.fft.irfft(spec, n=n_fft, axis=0)  # (n_fft, T)
    frames = frames * win[:, None]

    if padding == "same":
        pad = (n_fft - hop_length) // 2
        out_len = n_frames * hop_length + 2 * pad
        output = np.zeros(out_len, dtype=np.float64)
        win_env = np.zeros(out_len, dtype=np.float64)
        win_sq = win * win
        for i in range(n_frames):
            s = i * hop_length
            output[s : s + n_fft] += frames[:, i]
            win_env[s : s + n_fft] += win_sq
        valid_out = output[pad : out_len - pad]
        valid_env = win_env[pad : out_len - pad]
        return (valid_out / np.maximum(valid_env, 1e-11)).astype(np.float32)
    else:
        pad = n_fft // 2
        out_len = (n_frames - 1) * hop_length + n_fft
        output = np.zeros(out_len, dtype=np.float64)
        win_env = np.zeros(out_len, dtype=np.float64)
        win_sq = win * win
        for i in range(n_frames):
            s = i * hop_length
            output[s : s + n_fft] += frames[:, i]
            win_env[s : s + n_fft] += win_sq
        valid_out = output[pad : out_len - pad]
        valid_env = win_env[pad : out_len - pad]
        return (valid_out / np.maximum(valid_env, 1e-11)).astype(np.float32)


def main() -> int:
    out_dir = PROJECT_ROOT / "bench" / "models" / "f5_myanmar_onnx"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading F5-Myanmar-TTS v2 & Vocos on CPU for clean ONNX export...", flush=True)
    eng = F5MyanmarTtsEngine(device="cpu", steps=16, cfg_strength=2.0)
    assert eng.model is not None and eng.vocoder is not None and eng.ref_cond is not None

    dit = eng.model.transformer.float().eval()
    vocoder = eng.vocoder.float().eval()
    ref_mel = eng.ref_cond.detach().cpu().float().numpy()  # (1, ref_len, 100)

    # Save ref_mel.npy, vocab.txt, config.json
    np.save(str(out_dir / "ref_mel.npy"), ref_mel)
    shutil.copy2(eng.model_dir / "vocab.txt", out_dir / "vocab.txt")
    istft_obj = vocoder.head.istft
    vocos_padding = str(getattr(istft_obj, "padding", "same"))
    vocos_n_fft = int(getattr(istft_obj, "n_fft", 1024))
    vocos_hop = int(getattr(istft_obj, "hop_length", 256))
    cfg = {
        "sample_rate": 24000,
        "hop_length": vocos_hop,
        "n_fft": vocos_n_fft,
        "vocos_padding": vocos_padding,
        "n_mels": int(ref_mel.shape[-1]),
        "ref_len": int(ref_mel.shape[1]),
        "ref_text": DEFAULT_F5_REF_TEXT,
        "default_steps": 16,
        "default_cfg_strength": 2.0,
        "sway_sampling_coef": -1.0,
        "dtype": "float16",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> Saved ref_mel.npy {ref_mel.shape}, vocos_padding={vocos_padding}", flush=True)

    # 2. Export f5_text_embed.onnx
    print("[2/5] Exporting f5_text_embed.onnx...", flush=True)
    text_wrap = _F5TextEmbedWrapper(dit.text_embed).eval()
    dummy_text = torch.zeros((1, 128), dtype=torch.int64)
    dummy_text[0, :20] = torch.arange(1, 21, dtype=torch.int64)
    text_onnx = out_dir / "f5_text_embed.onnx"
    torch.onnx.export(
        text_wrap,
        (dummy_text,),
        str(text_onnx),
        input_names=["text_padded"],
        output_names=["text_cond", "text_uncond"],
        dynamic_axes={
            "text_padded": {0: "batch", 1: "seq_len"},
            "text_cond": {0: "batch", 1: "seq_len"},
            "text_uncond": {0: "batch", 1: "seq_len"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"  -> f5_text_embed.onnx: {text_onnx.stat().st_size / 1e6:.2f} MB", flush=True)

    # 3. Export vocos_decode.onnx
    print("[3/5] Exporting vocos_decode.onnx...", flush=True)
    vocos_wrap = _VocosStftWrapper(vocoder).eval()
    dummy_mel = torch.randn((1, 100, 120), dtype=torch.float32)
    vocos_onnx = out_dir / "vocos_decode.onnx"
    torch.onnx.export(
        vocos_wrap,
        (dummy_mel,),
        str(vocos_onnx),
        input_names=["mel"],
        output_names=["stft_real", "stft_imag"],
        dynamic_axes={
            "mel": {0: "batch", 2: "frames"},
            "stft_real": {0: "batch", 2: "frames"},
            "stft_imag": {0: "batch", 2: "frames"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    # Verify Vocos ONNX + NumPy ISTFT parity against PyTorch Vocos.decode!
    with torch.no_grad():
        pt_pcm = vocoder.decode(dummy_mel)[0].numpy().astype(np.float32)
    v_sess = ort.InferenceSession(str(vocos_onnx), providers=["CPUExecutionProvider"])
    real_o, imag_o = v_sess.run(None, {"mel": dummy_mel.numpy()})
    np_pcm = numpy_vocos_istft(real_o, imag_o, n_fft=vocos_n_fft, hop_length=vocos_hop, padding=vocos_padding)
    min_n = min(len(pt_pcm), len(np_pcm))
    vocos_max_err = float(np.max(np.abs(pt_pcm[:min_n] - np_pcm[:min_n])))
    print(
        f"  -> vocos_decode.onnx: {vocos_onnx.stat().st_size / 1e6:.2f} MB | "
        f"len pt={len(pt_pcm)} np={len(np_pcm)} | max_err={vocos_max_err:.6f}",
        flush=True,
    )

    # 4. Export f5_dit_step.onnx (export FP32 cleanly, then convert weights to FP16 for 2x smaller size!)
    print("[4/5] Exporting f5_dit_step.onnx (FP32 -> FP16)...", flush=True)
    dit_wrap = _F5DiTStepWrapper(dit).eval()
    T_demo = 160
    dummy_x = torch.randn((1, T_demo, 100), dtype=torch.float32)
    dummy_cond = torch.randn((1, T_demo, 100), dtype=torch.float32)
    dummy_tc = torch.randn((1, T_demo, 512), dtype=torch.float32)
    dummy_tu = torch.randn((1, T_demo, 512), dtype=torch.float32)
    dummy_t = torch.tensor([0.5], dtype=torch.float32)
    dummy_cfg = torch.tensor([2.0], dtype=torch.float32)

    dit_fp32_tmp = out_dir / "_tmp_dit_fp32.onnx"
    dit_onnx = out_dir / "f5_dit_step.onnx"
    torch.onnx.export(
        dit_wrap,
        (dummy_x, dummy_cond, dummy_tc, dummy_tu, dummy_t, dummy_cfg),
        str(dit_fp32_tmp),
        input_names=["x", "step_cond", "text_cond", "text_uncond", "time_step", "cfg_strength"],
        output_names=["velocity"],
        dynamic_axes={
            "x": {0: "batch", 1: "seq_len"},
            "step_cond": {0: "batch", 1: "seq_len"},
            "text_cond": {0: "batch", 1: "seq_len"},
            "text_uncond": {0: "batch", 1: "seq_len"},
            "velocity": {0: "batch", 1: "seq_len"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Convert to FP16 safely (keeping I/O float32 and LayerNorm/Cast safe)
    try:
        from onnxconverter_common import float16 as onnx_fp16

        m_fp32 = onnx.load(str(dit_fp32_tmp))
        m_fp16 = onnx_fp16.convert_float_to_float16(
            m_fp32,
            keep_io_types=True,
            op_block_list=["LayerNormalization", "Softmax", "ReduceMean", "Pow", "Sqrt"],
        )
        onnx.save_model(m_fp16, str(dit_onnx))
        dit_fp32_tmp.unlink(missing_ok=True)
        print(f"  -> Converted f5_dit_step.onnx to FP16: {dit_onnx.stat().st_size / 1e6:.2f} MB", flush=True)
    except Exception as exc:
        print(f"  -> onnxconverter_common unavailable ({exc}); exporting native torch FP16 instead...", flush=True)
        dit_fp32_tmp.unlink(missing_ok=True)
        # Export directly in native FP16 with float32 I/O cast wrapper!
        class _F5DiTFp16IoWrapper(nn.Module):
            def __init__(self, inner: _F5DiTStepWrapper):
                super().__init__()
                self.inner = inner.half()

            def forward(self, x, step_cond, text_cond, text_uncond, time_step, cfg_strength):
                out = self.inner(
                    x.half(),
                    step_cond.half(),
                    text_cond.half(),
                    text_uncond.half(),
                    time_step.half(),
                    cfg_strength.half(),
                )
                return out.float()

        dit_fp16_wrap = _F5DiTFp16IoWrapper(dit_wrap).eval()
        torch.onnx.export(
            dit_fp16_wrap,
            (dummy_x, dummy_cond, dummy_tc, dummy_tu, dummy_t, dummy_cfg),
            str(dit_onnx),
            input_names=["x", "step_cond", "text_cond", "text_uncond", "time_step", "cfg_strength"],
            output_names=["velocity"],
            dynamic_axes={
                "x": {0: "batch", 1: "seq_len"},
                "step_cond": {0: "batch", 1: "seq_len"},
                "text_cond": {0: "batch", 1: "seq_len"},
                "text_uncond": {0: "batch", 1: "seq_len"},
                "velocity": {0: "batch", 1: "seq_len"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        print(f"  -> Exported native FP16 f5_dit_step.onnx: {dit_onnx.stat().st_size / 1e6:.2f} MB", flush=True)

    # 5. Verify single-step numerical parity against PyTorch DiT
    print("[5/5] Verifying single-step parity vs PyTorch DiT...", flush=True)
    dit_fp32_ref = _F5DiTStepWrapper(eng.model.transformer.float().eval()).eval()
    with torch.no_grad():
        pt_v = dit_fp32_ref(dummy_x, dummy_cond, dummy_tc, dummy_tu, dummy_t, dummy_cfg).numpy()

    d_sess = ort.InferenceSession(str(dit_onnx), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    ort_v = d_sess.run(
        None,
        {
            "x": dummy_x.numpy(),
            "step_cond": dummy_cond.numpy(),
            "text_cond": dummy_tc.numpy(),
            "text_uncond": dummy_tu.numpy(),
            "time_step": dummy_t.numpy(),
            "cfg_strength": dummy_cfg.numpy(),
        },
    )[0]
    step_ms = (time.perf_counter() - t0) * 1000.0
    max_err = float(np.max(np.abs(pt_v - ort_v)))
    mean_err = float(np.mean(np.abs(pt_v - ort_v)))
    print(
        f"  -> DiT parity: max_err={max_err:.5f}, mean_err={mean_err:.5f}, CPU 1-step={step_ms:.1f}ms",
        flush=True,
    )

    eng.close()
    print("F5_ONNX_EXPORT_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
