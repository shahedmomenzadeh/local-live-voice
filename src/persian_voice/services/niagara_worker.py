#!/usr/bin/env python3
"""Persistent JSON-lines stdio worker running abr-ai/niagara-84m-batch.en on CPU/CUDA."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

# Reserve real stdout exclusively for JSON-lines IPC; route stray library prints to stderr.
_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer  # noqa: E402

NIAGARA_SAMPLE_RATE = 16000


def _emit(payload: dict) -> None:
    _REAL_STDOUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


def _resolve_device(requested: str) -> str:
    req = (requested or "auto").strip().lower()
    if req == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resample_linear_1d(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples
    dst_len = max(1, int(round(samples.shape[0] * (dst_rate / float(src_rate)))))
    x_old = np.linspace(0.0, 1.0, num=samples.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def main() -> int:
    if len(sys.argv) < 2:
        _emit({"ready": False, "error": "Usage: niagara_worker.py <model_dir> [device]"})
        return 2

    model_dir = Path(sys.argv[1]).resolve()
    req_device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
    device = _resolve_device(req_device)

    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True
        )
        model = AutoModel.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True
        )
        model.to(device)
        feature_extractor.to(device)

        with torch.inference_mode():
            warm_inputs = feature_extractor(
                np.zeros(4000, dtype=np.float32), sampling_rate=NIAGARA_SAMPLE_RATE
            )
            _ = model(**warm_inputs)
    except Exception as exc:
        _emit({"ready": False, "error": str(exc)})
        return 1

    _emit({"ready": True, "device": device, "torch_version": torch.__version__})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            pcm_b64 = req.get("pcm_b64") or ""
            sr = int(req.get("sample_rate") or NIAGARA_SAMPLE_RATE)
            arr = np.frombuffer(base64.b64decode(pcm_b64), dtype="<f4").copy()
            if arr.size == 0:
                _emit({"text": ""})
                continue
            if sr != NIAGARA_SAMPLE_RATE:
                arr = _resample_linear_1d(arr, sr, NIAGARA_SAMPLE_RATE)

            with torch.inference_mode():
                inputs = feature_extractor(arr, sampling_rate=NIAGARA_SAMPLE_RATE)
                outputs = model(**inputs)
                decoded = tokenizer.decode_from_logits(
                    outputs.logits, outputs.attention_mask
                )
                text = str(decoded[0] if decoded else "").strip()
            _emit({"text": text})
        except Exception as exc:
            _emit({"error": str(exc)})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
