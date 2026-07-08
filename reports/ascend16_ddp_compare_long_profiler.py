#!/usr/bin/env python3
"""Longer 16-rank Ascend/HCCL DDP benchmark with full torch.profiler options."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

MODE = os.environ.get("ASCEND16_MODE", "baseline")
OUT_DIR = Path(os.environ["ASCEND16_OUT_DIR"]).resolve()
STEPS = int(os.environ.get("ASCEND16_STEPS", "100"))
WARMUP = int(os.environ.get("ASCEND16_WARMUP", "10"))
POST_SLEEP = float(os.environ.get("ASCEND16_POST_SLEEP", "0"))

if MODE == "probing":
    import probing  # noqa: F401

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except Exception as exc:
    raise RuntimeError("torch_npu is required for this benchmark") from exc


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(512, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.fc3 = nn.Linear(1024, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.fc1(x))
        x = F.gelu(self.fc2(x))
        return self.fc3(x)


def npu_sync() -> None:
    torch.npu.synchronize()


def profiler_context(rank: int):
    if MODE not in {"torch_profiler", "torch_profiler_full"}:
        return None
    from torch.profiler import ProfilerActivity, profile, tensorboard_trace_handler

    activities = [ProfilerActivity.CPU]
    for name in ("NPU", "PrivateUse1"):
        activity = getattr(ProfilerActivity, name, None)
        if activity is not None:
            activities.append(activity)

    trace_dir = OUT_DIR / "torch_profiler" / f"rank{rank}"
    trace_dir.mkdir(parents=True, exist_ok=True)
    if MODE == "torch_profiler_full":
        kwargs = {
            "activities": activities,
            "record_shapes": True,
            "profile_memory": True,
            "with_stack": True,
            "with_flops": True,
            "with_modules": True,
            "acc_events": True,
            "on_trace_ready": tensorboard_trace_handler(str(trace_dir)),
        }
    else:
        kwargs = {
            "activities": activities,
            "record_shapes": False,
            "profile_memory": False,
            "with_stack": False,
            "on_trace_ready": tensorboard_trace_handler(str(trace_dir)),
        }
    (OUT_DIR / f"profiler_kwargs_rank{rank}.json").write_text(
        json.dumps({k: str(v) for k, v in kwargs.items() if k != "on_trace_ready"}, indent=2),
        encoding="utf-8",
    )
    return profile(**kwargs)


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl")

    torch.manual_seed(20260708 + rank)
    model = TinyNet().to(device)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    if MODE == "probing":
        import probing

        probing.attach_training_phases(model.module, opt)

    x = torch.randn(64, 512, device=device)
    y = torch.randint(0, 128, (64,), device=device)

    metrics_path = OUT_DIR / f"rank_{rank:02d}.jsonl"
    prof = profiler_context(rank)
    if prof is not None:
        prof.__enter__()

    try:
        for step in range(STEPS):
            dist.barrier()
            npu_sync()
            start = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

            npu_sync()
            dist.barrier()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if prof is not None:
                prof.step()

            loss_value = float(loss.detach().cpu())
            record = {
                "mode": MODE,
                "rank": rank,
                "local_rank": local_rank,
                "world_size": world,
                "step": step,
                "is_warmup": step < WARMUP,
                "loss": loss_value,
                "step_time_ms": elapsed_ms,
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if rank == 0:
                print(
                    f"mode={MODE} step={step} loss={loss_value:.6f} time_ms={elapsed_ms:.3f}",
                    flush=True,
                )
    finally:
        if prof is not None:
            prof.__exit__(None, None, None)

    if rank == 0:
        summary = {
            "mode": MODE,
            "world_size": world,
            "steps": STEPS,
            "warmup": WARMUP,
            "post_sleep": POST_SLEEP,
        }
        (OUT_DIR / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"ASCEND16_DONE mode={MODE} out_dir={OUT_DIR}", flush=True)

    dist.barrier()
    dist.destroy_process_group()
    if POST_SLEEP > 0:
        time.sleep(POST_SLEEP)


if __name__ == "__main__":
    main()
