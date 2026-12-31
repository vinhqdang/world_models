"""CLI for the push-v3 kill test.

  python run.py --mode dev   --arm B --seed 100           # train if needed, plan, execute, save
  python run.py --mode dev   --arm E --seed 100 --sweep   # lambda sweep for E or F -> results/lambda.json
  python run.py --mode final --arm B --seed 1             # final: prints only 'done' and time
  python run.py --gates                                   # S1-S4 from dev results

Arms: A B C D E F X Y R (see model.ARMS). Results: results/{mode}_{arm}_{seed}.npz.
Final mode never prints success rates.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import data as D
import model as M
import plan as P

LAMS = [0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
PLAN_CHUNK = 100


def lam_for(arm, seed, given):
    if given is not None:
        return float(given)
    if arm in ("E", "F"):
        path = os.path.join(D.RESULTS_DIR, "lambda.json")
        if not os.path.exists(path):
            raise SystemExit(f"arm {arm} needs lambda: run --sweep first (no {path})")
        return float(json.load(open(path))[arm]["chosen"])
    return 0.0


def make_planner(arm, seed):
    cfg = M.ARMS[arm]
    dyn = M.load_model(cfg["model"], seed)
    fn = lambda s, dp, a: dyn.predict(s, dp, a)
    pen = (lambda s, a: dyn.pen_excess(s, a)) if cfg.get("cond") else None
    return dyn, fn, pen


def first_diff(pairs):
    """pairs["prev"] stores the previous-block STATE; the model wants the difference (0 when t0 == 0)."""
    return pairs["start"] - pairs["prev"]


def plan_all(fn, pen, lam, arm, S0, DP0, GH, GP, gen):
    lam_dis = lam if M.ARMS[arm].get("pess") else 0.0
    lam_pen = lam if M.ARMS[arm].get("cond") else 0.0
    out = []
    for i in range(0, len(S0), PLAN_CHUNK):
        sl = slice(i, i + PLAN_CHUNK)
        mu = P.cem_plan(fn, torch.as_tensor(S0[sl], dtype=torch.float32),
                        torch.as_tensor(DP0[sl], dtype=torch.float32),
                        torch.as_tensor(GH[sl], dtype=torch.float32),
                        torch.as_tensor(GP[sl], dtype=torch.float32),
                        lam_dis=lam_dis, lam_pen=lam_pen, pen=pen, gen=gen)
        out.append(mu.numpy().reshape(-1, 25, 4))
    return np.concatenate(out, 0)


def evaluate(arm, mode, seed, lam, pairs, pool, with_s4=False):
    """Two planning rounds of 25 env steps each (50-step budget), executed in the real env."""
    t_start = time.time()
    rv, t0 = pairs["rv"], pairs["t0"]
    goal = pairs["goal"]
    GH, GP = goal[:, 0:3], goal[:, 4:7]
    n = len(t0)
    if arm == "R":
        rng = np.random.default_rng(seed + 12345)
        A1 = rng.uniform(-1, 1, (n, 25, 4))
        A2 = rng.uniform(-1, 1, (n, 25, 4))
    else:
        dyn, fn, pen = make_planner(arm, seed)
        gen = P.make_gen(seed)
        A1 = plan_all(fn, pen, lam, arm, pairs["start"], first_diff(pairs), GH, GP, gen)
        traj1 = D.run_exec(pool, rv, t0, A1)
        S_now = np.stack([tr[-1] for tr in traj1])
        DP_now = np.stack([tr[-1] - tr[-6] for tr in traj1])
        A2 = plan_all(fn, pen, lam, arm, S_now, DP_now, GH, GP, gen)
    acts = np.concatenate([A1, A2], 1)
    traj = D.run_exec(pool, rv, t0, acts)
    succ = np.zeros(n, bool)
    fh = np.zeros(n)
    fp = np.zeros(n)
    for i, tr in enumerate(traj):
        tt = int(t0[i])
        seg = tr[tt + 1: tt + 1 + D.BUDGET]
        succ[i] = D.success_mask(seg, goal[i]).any()
        fh[i] = np.linalg.norm(tr[tt + D.BUDGET, 0:3] - goal[i, 0:3])
        fp[i] = np.linalg.norm(tr[tt + D.BUDGET, 4:7] - goal[i, 4:7])
    out = dict(succ=succ, kind=pairs["kind"], final_hand=fh, final_puck=fp)
    if with_s4:
        ref_tr = D.run_exec(pool, rv, t0, pairs["ref"])
        s4 = np.zeros(n, bool)
        mism = np.zeros(n)
        for i, tr in enumerate(ref_tr):
            tt = int(t0[i])
            s4[i] = D.success_mask(tr[tt + 1: tt + 26], goal[i]).any()
            mism[i] = np.abs(tr[tt] - pairs["start"][i]).max()
        out["s4"] = s4
        out["s4_start_mismatch"] = mism
    out["lam_dis"] = lam if M.ARMS.get(arm, {}).get("pess") else 0.0
    out["lam_pen"] = lam if M.ARMS.get(arm, {}).get("cond") else 0.0
    out["time_s"] = time.time() - t_start
    return out


def rates(succ, kind):
    r = {k: float(succ[kind == i].mean()) for i, k in enumerate(D.KINDS)}
    r["SHIFTED"] = 0.5 * (r["EFFECTOR"] + r["REVERSE"])
    r["MEAN3"] = (r["BASE"] + r["EFFECTOR"] + r["REVERSE"]) / 3
    return r


def ensure_model(arm, seed):
    cfg = M.ARMS.get(arm)
    if cfg is None:
        return 0.0
    key = cfg["model"]
    if os.path.exists(M.ckpt_path(key, seed)):
        return 0.0
    t = time.time()
    M.train_model(key, seed)
    return time.time() - t


def save(path, out):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "final"], default="dev")
    ap.add_argument("--arm", choices=list(M.ARMS) + ["R"])
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--gates", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TT","4")))

    if args.gates:
        return gates()

    if args.arm is None:
        raise SystemExit("--arm required")
    t_all = time.time()
    pairs = D.load_pairs(args.mode)
    pool = D._pool()
    try:
        if args.sweep:
            assert args.arm in ("E", "F") and args.mode == "dev"
            train_s = ensure_model(args.arm, args.seed)
            res = {}
            for lam in LAMS:
                out = evaluate(args.arm, "dev", args.seed, lam, pairs, pool)
                path = os.path.join(D.RESULTS_DIR, "sweep", f"dev_{args.arm}_{args.seed}_lam{lam}.npz")
                save(path, out)
                r = rates(out["succ"], pairs["kind"])
                res[lam] = r
                print(f"sweep {args.arm} lam={lam}: BASE {r['BASE']:.3f} EFF {r['EFFECTOR']:.3f} "
                      f"REV {r['REVERSE']:.3f} MEAN3 {r['MEAN3']:.3f}", flush=True)
            chosen = max(LAMS, key=lambda l: (round(res[l]["MEAN3"], 12), -l))
            path = os.path.join(D.RESULTS_DIR, "lambda.json")
            cur = json.load(open(path)) if os.path.exists(path) else {}
            cur[args.arm] = dict(grid=LAMS, mean_of_three_splits=[res[l]["MEAN3"] for l in LAMS],
                                 chosen=chosen, rule="argmax mean of BASE/EFFECTOR/REVERSE, ties -> smaller lambda",
                                 seed=args.seed, split="dev")
            os.makedirs(D.RESULTS_DIR, exist_ok=True)
            json.dump(cur, open(path, "w"), indent=2)
            out = evaluate(args.arm, "dev", args.seed, chosen, pairs, pool, with_s4=True)
            save(os.path.join(D.RESULTS_DIR, f"dev_{args.arm}_{args.seed}.npz"), out)
            print(f"chosen lambda for {args.arm}: {chosen}", flush=True)
            r = rates(out["succ"], pairs["kind"])
            print(f"dev {args.arm} seed {args.seed}: " + " ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
            print(f"train {train_s:.0f}s, total {time.time() - t_all:.0f}s", flush=True)
            return

        train_s = ensure_model(args.arm, args.seed)
        lam = lam_for(args.arm, args.seed, args.lam)
        with_s4 = args.mode == "dev"
        out = evaluate(args.arm, args.mode, args.seed, lam, pairs, pool, with_s4=with_s4)
        save(os.path.join(D.RESULTS_DIR, f"{args.mode}_{args.arm}_{args.seed}.npz"), out)
        if args.mode == "final":
            print(f"done {args.arm} seed {args.seed} time {time.time() - t_all:.0f}s", flush=True)
            return
        r = rates(out["succ"], pairs["kind"])
        print(f"dev {args.arm} seed {args.seed} lam {lam}: " +
              " ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
        if with_s4:
            print(f"S4 replay success {out['s4'].mean():.3f} (start mismatch max {out['s4_start_mismatch'].max():.2e})",
                  flush=True)
        print(f"time: train {train_s:.0f}s, eval {out['time_s']:.0f}s, total {time.time() - t_all:.0f}s", flush=True)
    finally:
        pool.close()
        pool.join()


def gates():
    """S1-S4 on dev results (ceiling = max(X, Y) on SHIFTED)."""
    def load(arm):
        p = os.path.join(D.RESULTS_DIR, f"dev_{arm}_100.npz")
        z = np.load(p)
        return rates(z["succ"], z["kind"]), z
    rA, _ = load("A")
    rX, _ = load("X")
    rY, zY = load("Y")
    ceil_shift = max(rX["SHIFTED"], rY["SHIFTED"])
    ceil_base = max(rX["BASE"], rY["BASE"])
    s4 = float(np.load(os.path.join(D.RESULTS_DIR, "dev_A_100.npz"))["s4"].mean())
    checks = {
        "S1 ceiling SHIFTED >= 0.70": ceil_shift >= 0.70,
        "S2 ceiling - A SHIFTED >= 0.20": ceil_shift - rA["SHIFTED"] >= 0.20,
        "S3 ceiling BASE >= 0.70": ceil_base >= 0.70,
        "S4 reference replay >= 0.99": s4 >= 0.99,
    }
    print(f"ceiling SHIFTED {ceil_shift:.3f} (X {rX['SHIFTED']:.3f}, Y {rY['SHIFTED']:.3f}); "
          f"A SHIFTED {rA['SHIFTED']:.3f}; ceiling BASE {ceil_base:.3f}; S4 {s4:.3f}")
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print("ALL GATES PASS" if all(checks.values()) else "INVALID: at least one gate failed")
    return checks


if __name__ == "__main__":
    main()
