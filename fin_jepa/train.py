"""Train one arm (A, B or C) with one seed. Resumable; finished runs are skipped.

Writes into <out>/<ARM>_s<seed>/:
  log.jsonl          losses every 50 steps
  ckpt.pt            model, optimiser, scaler, step and config, every --ckpt-every steps (atomic).
                     This file alone is enough to resume (the data is rebuilt from the preprocessing).
  milestone_<step>.pt encoder + projector at 25% and 50% of training (seed runs only if asked)
  final.pt           encoder, projector, predictor (B, C) at the last step
<out>/init_s<seed>.pt holds the encoder and projector at step 0 (the random-init arm R).

Example (PLAN.md section 6, step 2):
  python -I -B train.py --arm B --seed 0 --data DATA --out RUNS --steps 3000
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import SEQ_LEN, TRAIN_SPLIT  # noqa: E402
from data import SplitStore, batch_plan, make_batch  # noqa: E402
from model import Model, SIGReg, arm_loss, next_window_mse  # noqa: E402


def lr_at(step, total, base, warm_frac):
    warm = max(1, int(round(warm_frac * total)))
    if step < warm:
        return base * (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


RESUME_KEYS = ("arm", "seed", "steps", "batch_seq", "lamb", "width", "layers", "lr", "wd",
               "warmup_frac", "clip", "sigreg_batch", "mse_weight")


def config_of(args):
    return {k: getattr(args, k) for k in RESUME_KEYS}


def check_resume_config(saved, current):
    """A checkpoint can only continue the run it came from (the learning-rate schedule depends on these)."""
    bad = {k: (saved.get(k), current[k]) for k in RESUME_KEYS if k in saved and saved[k] != current[k]}
    if bad:
        raise SystemExit(f"checkpoint was written with different settings {bad} (saved, requested); "
                         "rerun with the original settings")


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, choices=["A", "B", "C"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-seq", type=int, default=32, help="13-window sequences per step")
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--lamb", type=float, default=0.01, help="SIGReg weight (plan: 0.01; gate rerun: 0.05)")
    p.add_argument("--sigreg-batch", type=int, default=256)
    p.add_argument("--mse-weight", type=float, default=1.0)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--milestones", action="store_true", help="also save encoders at 25%% and 50%%")
    p.add_argument("--stop-at", type=int, default=None,
                   help="stop at this absolute step (for tests of resume); saves a checkpoint there")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-on-device", action="store_true", help="keep 2-second rows on the GPU")
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    use_amp = device.type == "cuda"
    run = os.path.join(args.out, f"{args.arm}_s{args.seed}")
    os.makedirs(run, exist_ok=True)
    final_path = os.path.join(run, "final.pt")
    if os.path.exists(final_path):
        print(f"{run}: finished, skipping", flush=True)
        return

    torch.manual_seed(args.seed)
    model = Model(args.arm, args.width, args.layers).to(device)
    init_path = os.path.join(args.out, f"init_s{args.seed}.pt")
    if not os.path.exists(init_path):
        save_atomic({"enc": model.enc.state_dict(), "proj": model.proj.state_dict(), "seed": args.seed,
                     "width": args.width, "layers": args.layers}, init_path)
    sigreg = SIGReg(batch_factor=args.sigreg_batch).to(device)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Clipping is done separately: encoder + projector (identical for arms A and B), predictor.
    enc_params = list(model.enc.parameters()) + list(model.proj.parameters())
    pred_params = list(model.pred.parameters()) if model.pred is not None else []
    step0 = 0
    ck_path = os.path.join(run, "ckpt.pt")
    if os.path.exists(ck_path):
        st = torch.load(ck_path, map_location=device, weights_only=False)
        check_resume_config(st.get("config", {}), config_of(args))
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step0 = int(st["step"])
        print(f"{run}: resumed at step {step0}", flush=True)

    store = SplitStore(args.data, TRAIN_SPLIT, device=device, on_device=args.data_on_device)
    if len(store.valid_starts) == 0:
        raise SystemExit("no valid 13-window sequences in the training split")
    stop = args.steps if args.stop_at is None else min(args.steps, args.stop_at)
    milestones = {int(round(args.steps * f)) for f in (0.25, 0.5)} if args.milestones else set()
    log = open(os.path.join(run, "log.jsonl"), "a")
    D = None
    t0 = time.time()
    model.train()
    for step in range(step0, stop):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr, args.warmup_frac)
        starts, noise = batch_plan(args.seed, step, store.valid_starts, args.batch_seq, 2)
        views, info, _ = make_batch(store, starts, noise, device)
        gen = torch.Generator().manual_seed(args.seed * 1000003 + step)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _, p = model.embed(views, info)
        z = p.float().reshape(args.batch_seq * SEQ_LEN, 2, -1)
        loss, parts = arm_loss(args.arm, z, sigreg, args.lamb, gen)
        if args.arm in ("B", "C"):
            D = z.shape[-1]
            za = z.reshape(args.batch_seq, SEQ_LEN, 2, D)[:, :, 0]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model.pred(za)
            mse = next_window_mse(pred.float(), za)
            loss = loss + args.mse_weight * mse
            parts["mse"] = mse.detach()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"{run}: non-finite loss at step {step} (value {float(loss.detach())}); "
                               "stopped before the update. Last good checkpoint: "
                               f"{ck_path if os.path.exists(ck_path) else 'none'}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(enc_params, args.clip)
        gnorm_pred = torch.nn.utils.clip_grad_norm_(pred_params, args.clip) if pred_params else None
        scaler.step(opt)
        scaler.update()

        done = step + 1
        if done % 50 == 0 or done == stop:
            rec = {"step": done, "loss": float(loss.detach()), "gnorm": float(gnorm),
                   "gnorm_pred": None if gnorm_pred is None else float(gnorm_pred),
                   "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1),
                   **{k: float(v) for k, v in parts.items()}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if done in milestones:
            save_atomic({"enc": model.enc.state_dict(), "proj": model.proj.state_dict(), "step": done},
                        os.path.join(run, f"milestone_{done}.pt"))
        if done % args.ckpt_every == 0 or done == stop:
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(),
                         "scaler": scaler.state_dict(), "step": done, "config": config_of(args)}, ck_path)
    if stop == args.steps:
        save_atomic({"arm": args.arm, "seed": args.seed, "steps": args.steps, "lamb": args.lamb,
                     "width": args.width, "layers": args.layers,
                     "enc": model.enc.state_dict(), "proj": model.proj.state_dict(),
                     "pred": model.pred.state_dict() if model.pred is not None else None},
                    final_path)
        print(f"{run}: final weights written", flush=True)
    log.close()


if __name__ == "__main__":
    main()
