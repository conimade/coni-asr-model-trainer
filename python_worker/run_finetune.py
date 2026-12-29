#!/usr/bin/env python
"""Low-memory LoRA fine-tuning worker for SenseVoiceSmall.

Designed for a 16GB RAM, CPU-only laptop (i5-10310U):
  * LoRA rank=8 / alpha=16 / dropout=0.05, targets q_proj,v_proj
  * per_device_train_batch_size=1, gradient_accumulation_steps=8
  * dataloader_num_workers=0 (no Windows worker process memory duplication)
  * learning_rate=2e-4, cosine schedule, default 3 epochs, save_steps=50
  * checkpoint resume supported (pass --resume)

Stdout protocol consumed by the Rust supervisor (one line per event):
  [TRAIN] epoch=1 total_epochs=3 step=10 total_steps=120 loss=0.1234
  [CHECKPOINT] dir=<path>
  [DONE] output_dir=<path>
  [ERROR] <message>

`--dry-run` runs the complete dataset/JSONL/checkpoint/progress pipeline
without requiring torch/funasr/ms-swift (used for integration tests and the
offline demo flow).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

TRAIN_PROTOCOL_RE = re.compile(r"^\[TRAIN\]")
LOSS_RE = re.compile(r"['\"]?loss['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")
EPOCH_RE = re.compile(r"['\"]?epoch['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+)")
STEP_RE = re.compile(r"['\"]?(?:global_)?step['\"]?\s*[:=]\s*([0-9]+)")


def log_error(msg: str) -> None:
    print(f"[ERROR] {msg}", flush=True)


def emit(line: str) -> None:
    print(line, flush=True)


def read_manifest(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    rows: list[tuple[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"bad manifest line in {path.name}: {raw!r}")
        rows.append((parts[0], parts[1]))
    return rows


def wav_num_samples(path: Path) -> int:
    with wave.open(str(path), "rb") as w:
        return w.getnframes()


def build_jsonl(wav_scp: Path, text_path: Path, out_jsonl: Path) -> int:
    wavs = dict(read_manifest(wav_scp))
    texts = dict(read_manifest(text_path))
    if set(wavs) != set(texts):
        missing_t = sorted(set(wavs) - set(texts))
        missing_w = sorted(set(texts) - set(wavs))
        raise ValueError(
            f"manifest mismatch: missing texts={missing_t[:3]} missing wavs={missing_w[:3]}"
        )
    lines = []
    for key in sorted(wavs):
        wav = Path(wavs[key])
        if not wav.is_absolute():
            raise ValueError(f"wav path must be absolute: {wav}")
        if not wav.exists():
            raise FileNotFoundError(f"wav missing: {wav}")
        samples = wav_num_samples(wav)
        target = texts[key].strip()
        if not target:
            raise ValueError(f"empty text for {key}")
        # Fields compatible with FunASR jsonl ("source" can be a wav path or
        # wav.scp reference; we include explicit wav/text keys for Swift too).
        lines.append(
            json.dumps(
                {
                    "key": key,
                    "source": str(wav),
                    "wav": str(wav),
                    "target": target,
                    "text": target,
                    "source_len": samples,
                },
                ensure_ascii=False,
            )
        )
    out_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def try_sensevoice2jsonl(wav_scp: Path, text_path: Path, out_jsonl: Path) -> bool:
    """Use FunASR's official sensevoice2jsonl tool when available."""
    exe = os.environ.get("SENSEVOICE2JSONL") or shutil.which("sensevoice2jsonl")
    if not exe:
        return False
    try:
        proc = subprocess.run(
            [
                exe,
                "--wav_scp",
                str(wav_scp),
                "--text",
                str(text_path),
                "--output",
                str(out_jsonl),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and out_jsonl.exists() and out_jsonl.stat().st_size > 0:
            emit(f"[INFO] sensevoice2jsonl generated {out_jsonl}")
            return True
        emit(f"[WARN] sensevoice2jsonl failed ({proc.returncode}); using built-in converter")
        if proc.stderr:
            emit(f"[WARN] {proc.stderr.strip().splitlines()[-1][:300]}")
    except OSError as exc:
        emit(f"[WARN] sensevoice2jsonl not runnable: {exc}")
    return False


def write_config(output_dir: Path, args: argparse.Namespace, train_jsonl: Path, val_jsonl: Path) -> Path:
    cfg = {
        "base_model": args.base_model,
        "train_jsonl": str(train_jsonl.resolve()),
        "val_jsonl": str(val_jsonl.resolve()),
        "lora_rank": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"],
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "dataloader_num_workers": 0,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "num_train_epochs": args.epochs,
        "save_steps": 50,
        "output_dir": str(output_dir.resolve()),
        "threads": 4,
    }
    path = output_dir / "train_config.json"
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def latest_checkpoint(output_dir: Path) -> Path | None:
    ckpts = [p for p in output_dir.glob("checkpoint-*") if p.is_dir()]
    if not ckpts:
        return None

    def step(p: Path) -> int:
        try:
            return int(p.name.split("-")[-1])
        except ValueError:
            return -1

    return max(ckpts, key=step)


def dry_run(args: argparse.Namespace, train_count: int, val_count: int, output_dir: Path) -> int:
    import random

    steps_per_epoch = max(1, math.ceil(train_count / 8))
    total_steps = steps_per_epoch * args.epochs
    start_epoch = 0
    start_step = 0
    if args.resume:
        done_file = output_dir / "train_done.json"
        if done_file.exists():
            emit("[INFO] resume: training already completed in dry-run output; nothing to do")
            emit(f"[DONE] output_dir={output_dir}")
            return 0
        ckpt = latest_checkpoint(output_dir)
        if ckpt:
            try:
                done_step = int(ckpt.name.split("-")[-1])
                start_step = done_step
                start_epoch = done_step // steps_per_epoch
            except ValueError:
                pass
    emit(f"[INFO] dry-run: train={train_count} val={val_count} steps_per_epoch={steps_per_epoch}")
    rng = random.Random(args.seed)
    loss = 1.25
    for epoch in range(start_epoch + 1, args.epochs + 1):
        emit(f"[TRAIN] epoch={epoch} total_epochs={args.epochs} step={max(start_step, 0)} total_steps={total_steps} loss={loss:.4f}")
        for s in range(1, steps_per_epoch + 1):
            step = (epoch - 1) * steps_per_epoch + s
            if step <= start_step:
                continue
            loss = max(0.05, loss - 0.03 + rng.uniform(-0.02, 0.02))
            emit(f"[TRAIN] epoch={epoch} total_epochs={args.epochs} step={step} total_steps={total_steps} loss={loss:.4f}")
            if args.demo_delay_ms > 0:
                time.sleep(args.demo_delay_ms / 1000.0)
            if step % 50 == 0:
                ck = output_dir / f"checkpoint-{step}"
                ck.mkdir(parents=True, exist_ok=True)
                (ck / "adapter_model.safetensors").write_bytes(b"dry-run-lora")
                emit(f"[CHECKPOINT] dir={ck}")
    done = {
        "dry_run": True,
        "epochs": args.epochs,
        "total_steps": total_steps,
        "final_loss": loss,
        "train_samples": train_count,
        "val_samples": val_count,
    }
    (output_dir / "train_done.json").write_text(json.dumps(done, indent=2), encoding="utf-8")
    emit(f"[DONE] output_dir={output_dir}")
    return 0


def real_train(args: argparse.Namespace, train_jsonl: Path, val_jsonl: Path, output_dir: Path, steps_per_epoch: int) -> int:
    try:
        import torch  # noqa: F401
        import swift  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on optional heavy deps
        log_error(
            "missing training dependencies (torch/ms-swift). Install python_worker/requirements.txt "
            f"into the embedded runtime. Detail: {exc}"
        )
        return 3

    cmd = [
        sys.executable,
        "-m",
        "swift",
        "sft",
        "--model",
        args.base_model,
        "--task",
        "asr",
        "--train_type",
        "lora",
        "--lora_rank",
        "8",
        "--lora_alpha",
        "16",
        "--lora_dropout",
        "0.05",
        "--target_modules",
        "q_proj",
        "v_proj",
        "--dataset",
        str(train_jsonl),
        "--val_dataset",
        str(val_jsonl),
        "--per_device_train_batch_size",
        "1",
        "--gradient_accumulation_steps",
        "8",
        "--dataloader_num_workers",
        "0",
        "--learning_rate",
        "2e-4",
        "--lr_scheduler_type",
        "cosine",
        "--num_train_epochs",
        str(args.epochs),
        "--save_steps",
        "50",
        "--save_total_limit",
        "2",
        "--output_dir",
        str(output_dir),
        "--use_cpu",
        "true",
    ]
    if args.resume:
        ckpt = latest_checkpoint(output_dir)
        if ckpt:
            cmd += ["--resume_from_checkpoint", str(ckpt)]
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONUNBUFFERED": "1",
        }
    )
    emit(f"[INFO] launching trainer: {' '.join(cmd)}")
    total_steps = steps_per_epoch * args.epochs
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    last_epoch = 1
    last_step = 0
    last_loss = 0.0
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        if not line.startswith("{"):
            continue
        em = EPOCH_RE.search(line)
        sm = STEP_RE.search(line)
        lm = LOSS_RE.search(line)
        if em:
            last_epoch = max(1, int(float(em.group(1)) + 0.999))
        if sm:
            last_step = int(sm.group(1))
        if lm:
            last_loss = float(lm.group(1))
            epoch = min(args.epochs, last_epoch)
            emit(
                f"[TRAIN] epoch={epoch} total_epochs={args.epochs} "
                f"step={last_step} total_steps={total_steps} loss={last_loss:.4f}"
            )
    rc = proc.wait()
    if rc != 0:
        log_error(f"trainer exited with code {rc}")
        return rc
    (output_dir / "train_done.json").write_text(
        json.dumps(
            {
                "dry_run": False,
                "epochs": args.epochs,
                "total_steps": total_steps,
                "final_loss": last_loss,
                "last_step": last_step,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    emit(f"[DONE] output_dir={output_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SenseVoice low-memory LoRA fine-tuning")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--base-model", default="iic/SenseVoiceSmall")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--demo-delay-ms", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        dataset_dir: Path = args.dataset_dir
        output_dir: Path = args.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        train_wav = dataset_dir / "train_wav.scp"
        train_txt = dataset_dir / "train_text.txt"
        val_wav = dataset_dir / "val_wav.scp"
        val_txt = dataset_dir / "val_text.txt"

        train_jsonl = dataset_dir / "train.jsonl"
        val_jsonl = dataset_dir / "val.jsonl"
        if not try_sensevoice2jsonl(train_wav, train_txt, train_jsonl):
            train_count = build_jsonl(train_wav, train_txt, train_jsonl)
        else:
            train_count = len(read_manifest(train_wav))
        if not try_sensevoice2jsonl(val_wav, val_txt, val_jsonl):
            try:
                val_count = build_jsonl(val_wav, val_txt, val_jsonl)
            except Exception:
                # validation set may be empty for tiny datasets
                val_jsonl.write_text("", encoding="utf-8")
                val_count = 0
        else:
            val_count = len(read_manifest(val_wav))

        if train_count == 0:
            log_error("training set is empty")
            return 2
        cfg_path = write_config(output_dir, args, train_jsonl, val_jsonl)
        emit(f"[INFO] config={cfg_path.resolve()} train={train_count} val={val_count}")

        if args.resume:
            done_file = output_dir / "train_done.json"
            if done_file.exists():
                emit("[INFO] previous run already finished; skipping training")
                emit(f"[DONE] output_dir={output_dir}")
                return 0
            ckpt = latest_checkpoint(output_dir)
            emit(f"[INFO] resume from {ckpt if ckpt else 'scratch'}")

        steps_per_epoch = max(1, math.ceil(train_count / 8))
        if args.dry_run:
            rc = dry_run(args, train_count, val_count, output_dir)
        else:
            rc = real_train(args, train_jsonl, val_jsonl, output_dir, steps_per_epoch)
        return rc
    except Exception as exc:
        log_error(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
