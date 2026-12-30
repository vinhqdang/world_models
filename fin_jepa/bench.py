"""Throughput benchmark (PLAN.md section 6, step 1): arm B, 20 warm-up then 100 timed steps.

Reports views/s, peak GPU memory and the time split between data (gather, warp,
normalise) and model (forward, loss, backward, optimiser). Then prints the action from
the plan's table. Run it on the GPU first; it must finish within 5 minutes.

Usage:
  python -I -B bench.py --data DATA --out RESULTS [--steps 100 --warmup 20] [--data-on-device]
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import SEQ_LEN, TRAIN_SPLIT  # noqa: E402
from data import SplitStore, batch_plan, make_batch  # noqa: E402
from model import Model, SIGReg, arm_loss, next_window_mse  # noqa: E402


def action_for(v):
    if v >= 2100:
        return "as planned: 3000 steps, width 192"
    if v >= 1050:
        return "1500 steps, width 192"
    return "width 128, 1500 steps; re-benchmark before use"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arm", default="B")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--batch-seq", type=int, default=32)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--device", default="auto")
    p.add_argument("--data-on-device", action="store_true")
    p.add_argument("--total-steps", type=int, default=3000, help="steps per run, for the time estimate")
    a = p.parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    use_amp = device.type == "cuda"
    torch.manual_seed(0)
    model = Model(a.arm, a.width, a.layers).to(device)
    sigreg = SIGReg().to(device)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    store = SplitStore(a.data, TRAIN_SPLIT, device=device, on_device=a.data_on_device)
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_data = t_model = 0.0
    timed_views = 0
    for step in range(a.warmup + a.steps):
        starts, noise = batch_plan(0, step, store.valid_starts, a.batch_seq, 2)
        gen = torch.Generator().manual_seed(step)
        sync()
        t0 = time.perf_counter()
        views, info, _ = make_batch(store, starts, noise, device)
        sync()
        t1 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _, pr = model.embed(views, info)
        z = pr.float().reshape(a.batch_seq * SEQ_LEN, 2, -1)
        loss, _ = arm_loss(a.arm, z, sigreg, 0.01, gen)
        if a.arm in ("B", "C"):
            za = z.reshape(a.batch_seq, SEQ_LEN, 2, -1)[:, :, 0]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model.pred(za)
            loss = loss + next_window_mse(pred.float(), za)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sync()
        t2 = time.perf_counter()
        if step >= a.warmup:
            t_data += t1 - t0
            t_model += t2 - t1
            timed_views += views.shape[0]
    total = t_data + t_model
    v = timed_views / total
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    res = {"device": str(device), "arm": a.arm, "width": a.width, "layers": a.layers,
           "views_per_s": round(v, 1), "sec_per_step": round(total / a.steps, 4),
           "data_fraction": round(t_data / total, 3), "model_fraction": round(t_model / total, 3),
           "peak_gpu_gib": None if peak is None else round(peak, 2),
           "est_minutes_per_run": round(total / a.steps * a.total_steps / 60, 1),
           "action": action_for(v)}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "bench.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
