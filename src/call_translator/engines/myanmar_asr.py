"""Myanmar (Burmese) Conformer CTC ASR engine (freococo/myanmar_asr)."""

from __future__ import annotations

import gc
import json
import math
import threading
import time
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchaudio

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - zero-PyTorch light shell
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    torchaudio = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

from ..audio.devices import clear_torch_cache_if_loaded
from ..core.model_paths import resolve_model_path
from ..text.burmese_numbers import merge_burmese_syllables
from .myanmar_asr_onnx import (
    MyanmarASROnnxEngine,
    MyanmarASRResult,
    resolve_myanmar_asr_onnx_dir,
)

# Architecture constants matching freococo/myanmar_asr training config
_D_MODEL = 256
_N_HEADS = 4
_N_LAYERS = 12
_FF_EXPANSION = 4
_CONV_KERNEL = 31
_DROPOUT = 0.1
_DEC_LAYERS = 2
_N_MELS = 80

BLANK_ID = 0
UNK_ID = 1


if _TORCH_AVAILABLE:
    def _calc_subsampled_lens(lens: torch.Tensor) -> torch.Tensor:
        """Two Conv2d(k=3, s=2, p=1) layers: floor((floor((L+1)/2)+1)/2)."""
        if not isinstance(lens, torch.Tensor):
            lens = torch.tensor(lens, dtype=torch.long)
        l1 = torch.div(lens + 1, 2, rounding_mode="floor")
        l2 = torch.div(l1 + 1, 2, rounding_mode="floor")
        return torch.clamp(l2, min=1)


    class _RoPE(nn.Module):
        def __init__(self, dim: int, base: float = 10000.0):
            super().__init__()
            inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
            self.register_buffer("inv_freq", inv)

        @staticmethod
        def _rotate_half(x: torch.Tensor) -> torch.Tensor:
            x1, x2 = x.chunk(2, dim=-1)
            return torch.cat([-x2, x1], dim=-1)

        def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            seq_t = q.shape[2]
            t = torch.arange(seq_t, device=q.device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.float())
            emb = torch.cat([freqs, freqs], dim=-1)
            cos = emb.cos()[None, None, :, :].to(q.dtype)
            sin = emb.sin()[None, None, :, :].to(q.dtype)
            return (
                q * cos + self._rotate_half(q) * sin,
                k * cos + self._rotate_half(k) * sin,
            )


    class _AttentionWithRoPE(nn.Module):
        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.out = nn.Linear(d_model, d_model)
            self.dropout_p = dropout
            self.rope = _RoPE(self.head_dim)

        def forward(self, x: torch.Tensor, key_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
            b, t, d = x.shape
            qkv = self.qkv(x).reshape(b, t, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            q, k = self.rope(q, k)
            attn_mask = None
            if key_pad_mask is not None:
                attn_mask = (~key_pad_mask)[:, None, None, :].expand(b, 1, t, t)
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
            out = out.transpose(1, 2).reshape(b, t, d)
            return self.out(out)


    class _FeedForward(nn.Module):
        def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.1):
            super().__init__()
            self.fc1 = nn.Linear(d_model, d_model * expansion)
            self.fc2 = nn.Linear(d_model * expansion, d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dropout(self.fc2(F.silu(self.fc1(x))))


    class _ConformerConvModule(nn.Module):
        def __init__(self, d_model: int, kernel: int = 31, dropout: float = 0.1):
            super().__init__()
            self.pw1 = nn.Conv1d(d_model, 2 * d_model, 1)
            self.dw = nn.Conv1d(
                d_model,
                d_model,
                kernel,
                padding=kernel // 2,
                groups=d_model,
            )
            self.norm = nn.LayerNorm(d_model)
            self.pw2 = nn.Conv1d(d_model, d_model, 1)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.transpose(1, 2)
            x = self.pw1(x)
            x = F.glu(x, dim=1)
            x = self.dw(x)
            x = x.transpose(1, 2)
            x = self.norm(x)
            x = x.transpose(1, 2)
            x = F.silu(x)
            x = self.pw2(x)
            x = self.dropout(x)
            return x.transpose(1, 2)


    class _ConformerBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, ff_exp: int = 4, conv_k: int = 31, dropout: float = 0.1):
            super().__init__()
            self.ff1 = _FeedForward(d_model, ff_exp, dropout)
            self.ff2 = _FeedForward(d_model, ff_exp, dropout)
            self.norm_ff1 = nn.LayerNorm(d_model)
            self.norm_ff2 = nn.LayerNorm(d_model)
            self.norm_attn = nn.LayerNorm(d_model)
            self.norm_conv = nn.LayerNorm(d_model)
            self.norm_out = nn.LayerNorm(d_model)
            self.attn = _AttentionWithRoPE(d_model, n_heads, dropout)
            self.conv = _ConformerConvModule(d_model, conv_k, dropout)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor, key_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
            x = x + 0.5 * self.ff1(self.norm_ff1(x))
            x = x + self.attn(self.norm_attn(x), key_pad_mask=key_pad_mask)
            x = x + self.conv(self.norm_conv(x))
            x = x + 0.5 * self.ff2(self.norm_ff2(x))
            return self.norm_out(x)


    class _ConvSubsampling(nn.Module):
        def __init__(self, n_mels: int, d_model: int):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(1, 32, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.ReLU(),
            )
            self.proj = nn.Linear(64 * (n_mels // 4), d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.unsqueeze(1)
            x = self.conv(x)
            b, c, t, f = x.shape
            x = x.transpose(1, 2).reshape(b, t, c * f)
            return self.proj(x)


    class _AttnDecoder(nn.Module):
        def __init__(self, d_model: int, n_heads: int, n_layers: int, vocab_size: int, dropout: float = 0.1):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.pos = nn.Embedding(4096, d_model)
            layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.body = nn.TransformerDecoder(layer, num_layers=n_layers)
            self.fc = nn.Linear(d_model, vocab_size)
            self.d_model = d_model

        def forward(
            self,
            tgt_ids: torch.Tensor,
            memory: torch.Tensor,
            memory_key_pad_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            b, t = tgt_ids.shape
            pos = torch.arange(t, device=tgt_ids.device).unsqueeze(0).expand(b, t)
            x = self.embed(tgt_ids) * math.sqrt(self.d_model) + self.pos(pos)
            causal = torch.triu(torch.ones(t, t, device=tgt_ids.device, dtype=torch.bool), 1)
            out = self.body(x, memory, tgt_mask=causal, memory_key_padding_mask=memory_key_pad_mask)
            return self.fc(out)


    class ConformerASR(nn.Module):
        """Conformer CTC/Attention ASR matching freococo/myanmar_asr checkpoint weights."""

        def __init__(self, vocab_size: int = 2566):
            super().__init__()
            self.frontend = _ConvSubsampling(_N_MELS, _D_MODEL)
            self.blocks = nn.ModuleList(
                [
                    _ConformerBlock(_D_MODEL, _N_HEADS, _FF_EXPANSION, _CONV_KERNEL, _DROPOUT)
                    for _ in range(_N_LAYERS)
                ]
            )
            self.enc_norm = nn.LayerNorm(_D_MODEL)
            self.ctc_fc = nn.Linear(_D_MODEL, vocab_size)
            self.decoder = _AttnDecoder(_D_MODEL, _N_HEADS, _DEC_LAYERS, vocab_size, _DROPOUT)

        def resize_vocab(self, new_size: int, init_std: float = 0.02) -> "ConformerASR":
            old_size = self.ctc_fc.out_features
            if new_size <= old_size:
                return self
            dev = self.ctc_fc.weight.device
            dt = self.ctc_fc.weight.dtype

            def _grow_linear(lin: nn.Linear, new_out: int) -> nn.Linear:
                w_old = lin.weight.data
                b_old = lin.bias.data
                w_new = torch.empty(new_out, lin.in_features, device=dev, dtype=dt)
                b_new = torch.zeros(new_out, device=dev, dtype=dt)
                nn.init.normal_(w_new, std=init_std)
                with torch.no_grad():
                    w_new[:old_size] = w_old
                    b_new[:old_size] = b_old
                new_lin = nn.Linear(lin.in_features, new_out, bias=True, device=dev, dtype=dt)
                new_lin.weight.data = w_new
                new_lin.bias.data = b_new
                return new_lin

            self.ctc_fc = _grow_linear(self.ctc_fc, new_size)
            self.decoder.fc = _grow_linear(self.decoder.fc, new_size)

            e_old = self.decoder.embed.weight.data
            e_new = torch.empty(new_size, e_old.shape[1], device=dev, dtype=dt)
            nn.init.normal_(e_new, std=init_std)
            with torch.no_grad():
                e_new[:old_size] = e_old
            new_embed = nn.Embedding(new_size, e_old.shape[1], device=dev, dtype=dt)
            new_embed.weight.data = e_new
            self.decoder.embed = new_embed
            return self

        def encode(
            self,
            xs: torch.Tensor,
            ilens: torch.Tensor | list[int] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            b, t, _ = xs.shape
            if ilens is None:
                ilens_t = torch.full((b,), t, dtype=torch.long, device="cpu")
            elif isinstance(ilens, torch.Tensor):
                ilens_t = ilens.to("cpu")
            else:
                ilens_t = torch.tensor(ilens, dtype=torch.long, device="cpu")

            x = self.frontend(xs)
            sub_t = x.shape[1]
            enc_lens = _calc_subsampled_lens(ilens_t)
            pad_mask = torch.arange(sub_t, device=x.device).unsqueeze(0) >= enc_lens.unsqueeze(1).to(x.device)

            for blk in self.blocks:
                x = blk(x, key_pad_mask=pad_mask)
            return self.enc_norm(x), pad_mask, enc_lens

        def forward(
            self,
            xs: torch.Tensor,
            ilens: torch.Tensor | list[int] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            enc_out, _, enc_lens = self.encode(xs, ilens)
            ctc_logits = self.ctc_fc(enc_out)
            return ctc_logits, enc_lens
else:
    ConformerASR = None  # type: ignore[assignment,misc]


def _prepare_pcm_16k(pcm_16k: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm_16k, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1) if arr.shape[1] <= 8 else arr.mean(axis=0)
    arr = np.reshape(arr, (-1,))
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


class MyanmarASREngine:
    """In-memory Myanmar Conformer CTC ASR engine (no temp WAV file I/O)."""

    SAMPLE_RATE = 16000
    MIN_PAD_SAMPLES = 8000
    MIN_VALID_SAMPLES = 1600
    SILENCE_RMS_FLOOR = 1e-5

    def __init__(
        self,
        model_dir: Path | str | None = None,
        device: str = "cuda",
        use_onnx: bool | None = None,
    ):
        self._lock = threading.Lock()
        self._closed = False
        self._onnx_engine: MyanmarASROnnxEngine | None = None
        self.model: ConformerASR | None = None
        self.mel: torchaudio.transforms.MelSpectrogram | None = None
        self.cmvn_mean: torch.Tensor | None = None
        self.cmvn_std: torch.Tensor | None = None

        onnx_dir: Path | None = None
        if use_onnx is True:
            onnx_dir = resolve_myanmar_asr_onnx_dir(model_dir)
        elif use_onnx is None:
            if model_dir is not None:
                cand = Path(model_dir)
                if (cand / "myanmar_asr_ctc.onnx").is_file():
                    onnx_dir = cand
            else:
                try:
                    onnx_dir = resolve_myanmar_asr_onnx_dir(None)
                except FileNotFoundError:
                    onnx_dir = None

        if onnx_dir is not None:
            self._onnx_engine = MyanmarASROnnxEngine(model_dir=onnx_dir, device=device)
            self.model_dir = self._onnx_engine.model_dir
            self.device = self._onnx_engine.device
            self.token2id = self._onnx_engine.token2id
            self.id2token = self._onnx_engine.id2token
            self.vocab_size = self._onnx_engine.vocab_size
            return

        if not _TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is not installed in the zero-PyTorch light shell. "
                "Please download the pure-ONNX 'myanmar_asr_onnx' model pack."
            )

        self.model_dir = Path(model_dir) if model_dir is not None else resolve_model_path("freococo_myanmar_asr")
        requested_device = str(device).lower()
        self.device = "cuda" if (requested_device == "cuda" and torch.cuda.is_available()) else "cpu"

        vocab_path = self.model_dir / "vocab.json"
        cmvn_path = self.model_dir / "cmvn.json"
        weights_path = self.model_dir / "model.safetensors"

        with vocab_path.open("r", encoding="utf-8") as f:
            self.token2id: dict[str, int] = json.load(f)
        self.id2token: dict[int, str] = {int(v): str(k) for k, v in self.token2id.items()}
        self.vocab_size = len(self.token2id)

        with cmvn_path.open("r", encoding="utf-8") as f:
            cmvn = json.load(f)
        self.cmvn_mean = torch.tensor(cmvn["mean"], dtype=torch.float32, device=self.device)
        self.cmvn_std = torch.tensor(cmvn["std"], dtype=torch.float32, device=self.device)

        from safetensors.torch import load_file

        state_dict = load_file(str(weights_path))
        ckpt_vocab = int(state_dict["ctc_fc.weight"].shape[0])
        model = ConformerASR(vocab_size=ckpt_vocab)
        model.load_state_dict(state_dict, strict=True)
        if self.vocab_size > ckpt_vocab:
            model.resize_vocab(self.vocab_size)
        self.model = model.to(self.device).eval()

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.SAMPLE_RATE,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=_N_MELS,
        ).to(self.device)

    def infer_logits(self, pcm_16k: np.ndarray, use_amp: bool = True) -> tuple[np.ndarray, int]:
        """Run raw CTC forward pass returning (logits [1, T', V], enc_len)."""
        if self._onnx_engine is not None:
            return self._onnx_engine.infer_logits(pcm_16k)

        wav = _prepare_pcm_16k(pcm_16k)
        if len(wav) < self.MIN_PAD_SAMPLES:
            wav = np.pad(wav, (0, self.MIN_PAD_SAMPLES - len(wav)), mode="constant")

        with self._lock, torch.inference_mode():
            if (
                self._closed
                or self.model is None
                or self.mel is None
                or self.cmvn_mean is None
                or self.cmvn_std is None
            ):
                raise RuntimeError("MyanmarASREngine is closed.")
            wav_t = torch.from_numpy(wav).unsqueeze(0).to(self.device)
            mel = self.mel(wav_t)
            mel = torch.log(mel.clamp(min=1e-5))
            mel = (mel - self.cmvn_mean.unsqueeze(-1)) / (self.cmvn_std.unsqueeze(-1) + 1e-9)
            mel = mel.transpose(1, 2)
            with torch.amp.autocast(device_type=self.device, enabled=(use_amp and self.device == "cuda")):
                logits, enc_lens = self.model(mel)
            return logits.float().cpu().numpy(), int(enc_lens[0])

    def transcribe(self, pcm_16k: np.ndarray) -> MyanmarASRResult:
        """Transcribe a 16 kHz mono float32 numpy waveform in memory."""
        if self._onnx_engine is not None:
            return self._onnx_engine.transcribe(pcm_16k)

        t0 = time.perf_counter()

        wav = _prepare_pcm_16k(pcm_16k)
        audio_dur_s = len(wav) / float(self.SAMPLE_RATE)

        if len(wav) < self.MIN_VALID_SAMPLES:
            with self._lock:
                if self._closed or self.model is None or self.mel is None:
                    raise RuntimeError("MyanmarASREngine is closed.")
            return MyanmarASRResult(
                raw_syllables="",
                merged_text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                audio_duration_s=audio_dur_s,
            )

        rms = float(np.sqrt(np.mean(wav * wav)))
        if rms < self.SILENCE_RMS_FLOOR:
            with self._lock:
                if self._closed or self.model is None or self.mel is None:
                    raise RuntimeError("MyanmarASREngine is closed.")
            return MyanmarASRResult(
                raw_syllables="",
                merged_text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                audio_duration_s=audio_dur_s,
            )

        if len(wav) < self.MIN_PAD_SAMPLES:
            wav = np.pad(wav, (0, self.MIN_PAD_SAMPLES - len(wav)), mode="constant")

        with self._lock, torch.inference_mode():
            if (
                self._closed
                or self.model is None
                or self.mel is None
                or self.cmvn_mean is None
                or self.cmvn_std is None
            ):
                raise RuntimeError("MyanmarASREngine is closed.")
            wav_t = torch.from_numpy(wav).unsqueeze(0).to(self.device)
            mel = self.mel(wav_t)
            mel = torch.log(mel.clamp(min=1e-5))
            mel = (mel - self.cmvn_mean.unsqueeze(-1)) / (self.cmvn_std.unsqueeze(-1) + 1e-9)
            mel = mel.transpose(1, 2)

            with torch.amp.autocast(device_type=self.device, enabled=(self.device == "cuda")):
                logits, enc_lens = self.model(mel)
                best = torch.argmax(logits, dim=-1)

            ids = best[0, : int(enc_lens[0])].cpu().tolist()

        out_ids: list[int] = []
        prev = -1
        for tok_id in ids:
            if tok_id != prev and tok_id != BLANK_ID:
                out_ids.append(tok_id)
            prev = tok_id

        tokens = [
            self.id2token[i]
            for i in out_ids
            if i in self.id2token and self.id2token[i] and i != UNK_ID
        ]
        raw_syllables = " ".join(tokens).strip()
        merged_text = merge_burmese_syllables(raw_syllables)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return MyanmarASRResult(
            raw_syllables=raw_syllables,
            merged_text=merged_text,
            latency_ms=latency_ms,
            audio_duration_s=audio_dur_s,
        )

    def close(self) -> None:
        onnx_eng: MyanmarASROnnxEngine | None = None
        with self._lock:
            if self._closed:
                return
            self._closed = True
            onnx_eng = self._onnx_engine
            self._onnx_engine = None
            self.model = None
            self.mel = None
            self.cmvn_mean = None
            self.cmvn_std = None
        if onnx_eng is not None:
            onnx_eng.close()
            return
        gc.collect()
        clear_torch_cache_if_loaded()

    def __enter__(self) -> "MyanmarASREngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
