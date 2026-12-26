"""Export facebook/mms-tts-{tha,kor,mya} VITS models to pure ONNX Runtime (zero PyTorch/transformers)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from call_translator.core.model_paths import resolve_model_path


class _MmsVitsExportWrapper(torch.nn.Module):
    """Deterministic ONNX-friendly wrapper around HuggingFace VitsModel."""

    def __init__(self, vits: VitsModel):
        super().__init__()
        self.vits = vits

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.vits(input_ids=input_ids)
        return out.waveform


def export_one(model_key: str, out_dir: Path, sample_text: str) -> dict:
    src_dir = resolve_model_path(model_key)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)
    model = VitsModel.from_pretrained(str(src_dir), local_files_only=True).to("cpu").eval()
    # Make duration/sampling stable & clean during ONNX export
    if hasattr(model.config, "noise_scale_duration"):
        model.config.noise_scale_duration = 0.0
    if hasattr(model.config, "noise_scale"):
        model.config.noise_scale = 0.333

    wrapper = _MmsVitsExportWrapper(model).eval()

    inputs = tokenizer(sample_text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(torch.int64)

    onnx_path = out_dir / "model.onnx"
    with torch.no_grad():
        torch.manual_seed(42)
        pt_wav = wrapper(input_ids)[0].cpu().numpy().astype(np.float32)

    torch.manual_seed(42)
    torch.onnx.export(
        wrapper,
        (input_ids,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["waveform"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "waveform": {0: "batch", 1: "samples"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Save minimal pure-Python tokenizer & config assets (zero transformers needed at runtime!)
    vocab = tokenizer.get_vocab()
    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "model_key": model_key,
        "sampling_rate": int(getattr(model.config, "sampling_rate", 16000)),
        "add_blank": bool(getattr(tokenizer, "add_blank", True)),
        "is_uroman": bool(getattr(tokenizer, "is_uroman", False)),
        "normalize": bool(getattr(tokenizer, "normalize", True)),
        "phonemize": bool(getattr(tokenizer, "phonemize", False)),
    }
    (out_dir / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Verify with pure ONNX Runtime on CPU
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    ort_wav = sess.run(None, {"input_ids": input_ids.numpy()})[0][0].astype(np.float32)
    ort_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    sf.write(str(out_dir / "verify_ort.wav"), ort_wav, meta["sampling_rate"])
    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    rms = float(np.sqrt(np.mean(ort_wav * ort_wav))) if ort_wav.size else 0.0
    pt_rms = float(np.sqrt(np.mean(pt_wav * pt_wav))) if pt_wav.size else 0.0
    res = {
        "model_key": model_key,
        "onnx_mb": size_mb,
        "ort_latency_ms": ort_ms,
        "pt_samples": int(len(pt_wav)),
        "ort_samples": int(len(ort_wav)),
        "pt_rms": round(pt_rms, 4),
        "ort_rms": round(rms, 4),
        "sampling_rate": meta["sampling_rate"],
        "add_blank": meta["add_blank"],
    }
    print(f"[EXPORTED] {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


def main() -> int:
    targets = [
        ("mms_tts_tha", PROJECT_ROOT / "bench" / "models" / "mms_tts_tha_onnx", "สวัสดีครับ ยินดีต้อนรับ"),
        ("mms_tts_kor", PROJECT_ROOT / "bench" / "models" / "mms_tts_kor_onnx", "annyeonghaseyo bangapseumnida"),
        ("mms_tts_mya", PROJECT_ROOT / "bench" / "models" / "mms_tts_mya_onnx", "မင်္ဂလာပါ ခင်ဗျာ"),
    ]
    summary = []
    for key, out_dir, sample in targets:
        summary.append(export_one(key, out_dir, sample))
    print("MMS_ONNX_ALL_OK", len(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
