#!/usr/bin/env python
"""Merge LoRA weights and export a dynamically INT8-quantized ONNX model.

Pipeline (real mode):
  1. Load base SenseVoiceSmall + LoRA adapter from --output-dir, merge_and_unload
  2. Export model.onnx (Opset 14) with inputs x / x_length / language / text_norm
  3. quantize_dynamic (MatMul/Gemm -> INT8) -> model_quant.onnx (~240MB)
  4. Verify file non-empty and loadable by onnxruntime.InferenceSession
  5. Print `[EXPORT] path=... size=... md5=...` and `[EXPORT_SUCCESS] path=...`

`--dry-run` skips heavy dependencies and writes a placeholder ONNX file while
emitting the same protocol lines (used by offline demo & integration tests).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def emit(line: str) -> None:
    print(line, flush=True)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dry_run(args: argparse.Namespace) -> int:
    out: Path = args.export_path
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        b"DRY_RUN_SENSEVOICE_QUANTIZED_ONNX\n"
        + json.dumps(
            {
                "base_model": args.base_model,
                "adapter_dir": str(args.output_dir),
                "opset": 14,
                "quantization": "dynamic_int8",
                "note": "placeholder produced by --dry-run; run without --dry-run with full deps for real model",
            }
        ).encode("utf-8")
    )
    out.write_bytes(payload)
    if args.tokens:
        tok = Path(args.tokens)
        if tok.exists():
            dst = out.parent / "tokens.txt"
            if tok.resolve() != dst.resolve():
                shutil.copyfile(tok, dst)
    if args.mvn:
        mvn = Path(args.mvn)
        if mvn.exists():
            dst = out.parent / "am.mvn"
            if mvn.resolve() != dst.resolve():
                shutil.copyfile(mvn, dst)
    size = out.stat().st_size
    emit(f"[EXPORT] path={out.resolve()} size={size} md5={md5_of(out)} dry_run=true")
    emit(f"[EXPORT_SUCCESS] path={out.resolve()}")
    return 0


def real_export(args: argparse.Namespace) -> int:
    try:
        import onnx
        import onnxruntime as ort
        import torch
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except Exception as exc:  # pragma: no cover - depends on heavy runtime
        emit(f"[ERROR] missing export dependencies: {exc}")
        return 3

    adapter_dir: Path = args.output_dir
    adapter_file = adapter_dir / "adapter_model.safetensors"
    if not adapter_file.exists():
        candidates = list(adapter_dir.glob("checkpoint-*/adapter_model.safetensors"))
        if candidates:
            adapter_file = max(candidates, key=lambda p: p.stat().st_mtime)
        elif not args.base_only:
            emit(f"[ERROR] adapter_model.safetensors not found under {adapter_dir}")
            return 2

    try:
        from funasr import AutoModel  # type: ignore
    except Exception as exc:  # pragma: no cover
        emit(f"[ERROR] funasr is required for ONNX export: {exc}")
        return 3

    model = AutoModel(
        model=args.base_model,
        disable_update=True,
        device="cpu",
        disable_pbar=True,
    )
    inner = getattr(model, "model", model)
    if adapter_file.exists() and not args.base_only:
        try:
            from peft import PeftModel  # type: ignore

            inner = PeftModel.from_pretrained(inner, str(adapter_dir))
            inner = inner.merge_and_unload()
        except Exception as exc:  # pragma: no cover
            emit(f"[ERROR] failed to merge LoRA adapter: {exc}")
            return 4
    inner.eval()

    out: Path = args.export_path
    raw_onnx = out.parent / "model.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)

    dummy_x = torch.zeros(1, 100, 560, dtype=torch.float32)
    dummy_len = torch.tensor([100], dtype=torch.int32)
    dummy_lang = torch.tensor([args.language], dtype=torch.int32)
    dummy_norm = torch.tensor([args.text_norm], dtype=torch.int32)
    torch.onnx.export(
        inner,
        (dummy_x, dummy_len, dummy_lang, dummy_norm),
        str(raw_onnx),
        opset_version=14,
        input_names=["x", "x_length", "language", "text_norm"],
        output_names=["logits", "logits_length"],
        dynamic_axes={
            "x": {0: "batch", 1: "time"},
            "x_length": {0: "batch"},
            "logits": {0: "batch", 1: "time"},
        },
    )
    quantize_dynamic(
        model_input=str(raw_onnx),
        model_output=str(out),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    if not out.exists() or out.stat().st_size == 0:
        emit("[ERROR] quantized model missing or empty")
        return 5
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    _ = sess.get_inputs()
    size = out.stat().st_size
    emit(f"[EXPORT] path={out.resolve()} size={size} md5={md5_of(out)}")
    emit(f"[EXPORT_SUCCESS] path={out.resolve()}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge LoRA and export INT8 ONNX")
    parser.add_argument("--output-dir", type=Path, default=Path("train_output"))
    parser.add_argument("--export-path", type=Path, default=Path("exports/model_quant.onnx"))
    parser.add_argument("--base-model", default="iic/SenseVoiceSmall")
    parser.add_argument("--tokens", default="")
    parser.add_argument("--mvn", default="")
    parser.add_argument("--language", type=int, default=0)
    parser.add_argument("--text-norm", type=int, default=0)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        if args.dry_run:
            return dry_run(args)
        return real_export(args)
    except Exception as exc:  # pragma: no cover
        emit(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
