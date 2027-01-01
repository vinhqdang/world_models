"""Run one seed of the chain experiment and write one JSON file (atomically).

Usage: python3 run.py --seed 901 --out DIR [--final]
Seeds 1 to 5 are the final seeds and need --final; development seeds are 901 and up.
If DIR/seed_<S>.json already exists the run is skipped.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

import models as M  # noqa: E402
import world as W  # noqa: E402

PAIRS = {
    "wind_stick": ("wind", "stick"),
    "gain_stick": ("gain", "stick"),
    "dead_stick": ("dead", "stick"),
    "gain_wind": ("gain", "wind"),   # sanity pair: adding is right here
}
INTERACTING = ("wind_stick", "gain_stick", "dead_stick")
NO_JOINT_ARMS = ("f0", "fU", "fD", "add_pred", "add_weights", "chain", "chain_rev")

CONFIG = {
    "n_train_traj": 800,     # x 50 steps = 40,000 transitions per world
    "T_train": 50,
    "n_val_traj": 80,        # x 50 steps = 4,000 held-out transitions per world
    "n_score_traj": 40,      # x 50 steps = 2,000 joint transitions for one-step scoring
    "n_j200": 5,             # 5 recorded trajectories x 40 steps = 200 joint transitions
    "T_j200": 40,
    "n_test": 200,           # open-loop test: 200 trajectories x 30 steps
    "T_test": 30,
    "epochs_f0": 80,
    "epochs_g0": 50,
    "epochs_single": 60,
    "epochs_joint": 40,
}


class DataBox:
    """Every arm can only read the data names it is allowed. Anything else raises."""

    ALLOW = {
        "f0": {"normal_train", "normal_val"},
        "g0": {"normal_train"},
    }

    def __init__(self, data):
        self._d = data

    def get(self, arm, name):
        if arm == "harness":          # scoring and diagnostics only, never training
            return self._d[name]
        allowed = self.ALLOW.get(arm)
        if allowed is None:
            if arm.startswith("single_"):
                allowed = {arm[len("single_"):] + "_train", arm[len("single_"):] + "_val"}
            elif arm.startswith("joint_"):
                allowed = {arm[len("joint_"):] + "_train", arm[len("joint_"):] + "_val"}
            elif arm.startswith("j200_"):
                allowed = {arm[len("j200_"):] + "_j200"}
            else:
                raise KeyError(arm)
        if name not in allowed:
            raise PermissionError(f"arm {arm!r} may not read data {name!r}")
        return self._d[name]


def rng_for(seed, name):
    return np.random.default_rng([int(seed), zlib.crc32(name.encode())])


def make_data(seed, cfg):
    """All data of one seed. Joint data are generated per pair; singles per change."""
    wind = W.Wind(seed)
    data = {}
    s, a, sn = W.transitions((), None, rng_for(seed, "normal_train"), cfg["n_train_traj"], cfg["T_train"])
    data["normal_train"] = (s, a, sn)
    s, a, sn = W.transitions((), None, rng_for(seed, "normal_val"), cfg["n_val_traj"], cfg["T_train"])
    data["normal_val"] = (s, a, sn)
    for c in W.CHANGES:
        wc = wind if c == "wind" else None
        s, a, sn = W.transitions((c,), wc, rng_for(seed, f"single_{c}_train"), cfg["n_train_traj"], cfg["T_train"])
        data[f"{c}_train"] = (s, a, sn)
        s, a, sn = W.transitions((c,), wc, rng_for(seed, f"single_{c}_val"), cfg["n_val_traj"], cfg["T_train"])
        data[f"{c}_val"] = (s, a, sn)
    for p, (U, D) in PAIRS.items():
        chg = (U, D)
        s, a, sn = W.transitions(chg, wind, rng_for(seed, f"joint_{p}_train"), cfg["n_train_traj"], cfg["T_train"])
        data[f"{p}_train"] = (s, a, sn)
        s, a, sn = W.transitions(chg, wind, rng_for(seed, f"joint_{p}_val"), cfg["n_val_traj"], cfg["T_train"])
        data[f"{p}_val"] = (s, a, sn)
        Sj, Aj = W.trajectories(chg, wind, rng_for(seed, f"j200_{p}"), cfg["n_j200"], cfg["T_j200"])
        data[f"{p}_j200"] = (Sj, Aj)
        s, a, sn = W.transitions(chg, wind, rng_for(seed, f"score_{p}"), cfg["n_score_traj"], cfg["T_train"])
        data[f"{p}_score"] = (s, a, sn)
        St, Ct = W.trajectories(chg, wind, rng_for(seed, f"test_{p}"), cfg["n_test"], cfg["T_test"])
        data[f"{p}_test"] = (St, Ct)
    return wind, data


def pos_err(a, b):
    return float(np.mean(np.linalg.norm(a[:, :2] - b[:, :2], axis=1)))


def run_seed(seed, cfg=CONFIG, log=print):
    timings = {}
    t_all = time.time()
    torch.manual_seed(int(seed))
    wind, raw = make_data(seed, cfg)
    box = DataBox(raw)
    t = time.time()

    # ---- normal world: f0, g0 ----
    s, a, sn = box.get("f0", "normal_train")
    stats = M.Stats(s, a, sn - s)
    vs, va, vsn = box.get("f0", "normal_val")
    f0 = M.Dyn(stats)
    curves = {}
    curves["f0"] = M.fit(f0, s, a, sn - s, cfg["epochs_f0"], 2e-3, 2e-5,
                         seed=seed, val=(vs, va, vsn - vs))
    log(f"f0 done {time.time() - t:.1f}s last val {curves['f0'][-1]}")
    timings["f0"] = time.time() - t
    t = time.time()
    g0 = M.Inv(stats)
    curves["g0"] = M.fit_inv(g0, s, sn, a, cfg["epochs_g0"], 1e-3, 1e-5, seed=seed,
                             val=(vs, vsn, va))
    timings["g0"] = time.time() - t
    log(f"g0 done last val {curves['g0'][-1]}")

    # ---- single-change models: fU, fD (all four changes) ----
    singles = {}
    for c in W.CHANGES:
        t = time.time()
        s, a, sn = box.get(f"single_{c}", f"{c}_train")
        vs, va, vsn = box.get(f"single_{c}", f"{c}_val")
        m = M.Dyn(stats, M.copy_net(f0.net))
        curves[f"single_{c}"] = M.fit(m, s, a, sn - s, cfg["epochs_single"], 5e-4, 1e-5,
                                      seed=seed + 1, val=(vs, va, vsn - vs))
        singles[c] = m
        timings[f"single_{c}"] = time.time() - t
        log(f"single {c} done last val {curves[f'single_{c}'][-1]}")

    # ---- per pair ----
    pairs_out = {}
    for p, (U, D) in PAIRS.items():
        tp = time.time()
        fU, fD = singles[U], singles[D]
        res = {"U": U, "D": D, "interacting": p in INTERACTING}

        # joint model: fine-tuned from f0 on 40,000 joint transitions (ceiling)
        t = time.time()
        s, a, sn = box.get(f"joint_{p}", f"{p}_train")
        vs, va, vsn = box.get(f"joint_{p}", f"{p}_val")
        fJ = M.Dyn(stats, M.copy_net(f0.net))
        curves[f"joint_{p}"] = M.fit(fJ, s, a, sn - s, cfg["epochs_joint"], 5e-4, 1e-5,
                                     seed=seed + 2, val=(vs, va, vsn - vs))
        timings[f"joint_{p}"] = time.time() - t

        # weight-space addition
        fW = M.Dyn(stats, M.weight_add(f0.net, fU.net, fD.net))

        # the 200 joint transitions: trajectory 5 is the held-out fifth
        Sj, Aj = box.get(f"j200_{p}", f"{p}_j200")
        tr_S, tr_A = Sj[:-1, :-1].reshape(-1, 4), Aj[:-1].reshape(-1, 2)
        tr_Sn = Sj[:-1, 1:].reshape(-1, 4)
        ho_S, ho_A = Sj[-1, :-1], Aj[-1]
        ho_Sn = Sj[-1, 1:]
        all_S, all_A = Sj[:, :-1].reshape(-1, 4), Aj.reshape(-1, 2)
        all_Sn = Sj[:, 1:].reshape(-1, 4)

        # ft: fine-tune each of four starting points, early stopping on the held-out fifth
        t = time.time()
        ft_choice = {}
        best_ft = None
        for name, start in [("f0", f0), ("fU", fU), ("fD", fD), ("add_weights", fW)]:
            m = M.Dyn(stats, M.copy_net(start.net))
            vloss, steps = M.fine_tune_early(m, tr_S, tr_A, tr_Sn - tr_S,
                                             (ho_S, ho_A, ho_Sn - ho_S))
            ft_choice[name] = {"heldout_loss": vloss, "steps": steps}
            if best_ft is None or vloss < best_ft[1]:
                best_ft = (name, vloss, m)
        fT = best_ft[2]
        res["ft_start"] = best_ft[0]
        res["ft_choice"] = ft_choice
        timings[f"ft_{p}"] = time.time() - t

        # dials: two scalars on weight differences, fitted on all 200
        t = time.time()
        al, be, dnet, dinfo = M.fit_dials(f0.net, fU.net, fD.net, f0, all_S, all_A, all_Sn - all_S)
        fDi = M.Dyn(stats, dnet)
        res["dials"] = {"alpha": al, "beta": be, **dinfo}
        timings[f"dials_{p}"] = time.time() - t

        # chain_sel: choose among chain, chain_rev, add_pred by one-step error on the 200
        def g_fn(s_, sn_):
            return g0(s_, sn_)  # g0 is trained on normal data only; not clipped

        cand = {
            "chain": lambda s_, a_: M.step_chain(fU, fD, g_fn, s_, a_),
            "chain_rev": lambda s_, a_: M.step_chain_rev(fU, fD, g_fn, s_, a_),
            "add_pred": lambda s_, a_: M.step_add_pred(f0, fU, fD, s_, a_),
        }
        one = {k: float(np.mean((fn(all_S, all_A) - all_Sn) ** 2)) for k, fn in cand.items()}
        choice = min(one, key=one.get)
        res["chain_sel"] = {"one_step_mse_on_200": one, "choice": choice}

        # diagnostic only, never used by chain_sel or any rule: chain with the exact
        # inverse of the normal world in place of g0 (isolates the error of the learned g0)
        def g_oracle(s_, sn_):
            return W.inverse_normal(s_, sn_)

        # ---- step functions of every arm ----
        steps_fn = {
            "f0": lambda s_, a_: f0.nxt(s_, a_),
            "fU": lambda s_, a_: fU.nxt(s_, a_),
            "fD": lambda s_, a_: fD.nxt(s_, a_),
            "add_pred": cand["add_pred"],
            "add_weights": lambda s_, a_: fW.nxt(s_, a_),
            "chain": cand["chain"],
            "chain_rev": cand["chain_rev"],
            "joint": lambda s_, a_: fJ.nxt(s_, a_),
            "ft": lambda s_, a_: fT.nxt(s_, a_),
            "dials": lambda s_, a_: fDi.nxt(s_, a_),
            "chain_sel": cand[choice],
            "diag_chain_oracle_g0": lambda s_, a_: M.step_chain(fU, fD, g_oracle, s_, a_),
        }

        # ---- scoring: one-step and open-loop 30-step position error ----
        Ss, As, Sns = box.get("harness", f"{p}_score")
        St, Ct = box.get("harness", f"{p}_test")
        truth = St
        arms = {}
        for name, fn in steps_fn.items():
            one_err = pos_err(fn(Ss, As), Sns)
            P = M.rollout_arm(fn, St[:, 0], Ct)
            err = float(np.mean(np.linalg.norm(P[:, 1:, :2] - truth[:, 1:, :2], axis=2)))
            arms[name] = {"one_step_pos_err": one_err, "err30": err}
        base = arms["f0"]["err30"]
        for name in arms:
            arms[name]["ratio_to_f0"] = arms[name]["err30"] / base
        res["arms"] = arms

        # ---- equivalent-command diagnostics (scoring only) ----
        diag = {}
        for chg in (U,):
            wc = wind if chg == "wind" else None
            a_star = W.equivalent_command(chg, As, Ss[:, :2], wc)
            a_hat = g_fn(Ss, fU.nxt(Ss, As))
            a_hat_tn = g_fn(Ss, W.step(Ss, As, (chg,), wc))
            inside = np.max(np.abs(a_star), axis=1) <= 1.0
            e = np.linalg.norm(a_hat - a_star, axis=1)
            e_tn = np.linalg.norm(a_hat_tn - a_star, axis=1)
            diag[chg] = {
                "n": int(len(inside)),
                "frac_outside_range": float(1 - inside.mean()),
                "equiv_err_inside_mean": float(e[inside].mean()) if inside.any() else None,
                "equiv_err_outside_mean": float(e[~inside].mean()) if (~inside).any() else None,
                "equiv_err_outside_max": float(e[~inside].max()) if (~inside).any() else None,
                "equiv_err_inside_from_true_next_mean": float(e_tn[inside].mean()) if inside.any() else None,
                "equiv_err_outside_from_true_next_mean": float(e_tn[~inside].mean()) if (~inside).any() else None,
                "a_star_outside_norm_mean": float(np.linalg.norm(a_star[~inside], axis=1).mean()) if (~inside).any() else None,
            }
        res["equiv_diag"] = diag
        timings[f"pair_{p}"] = time.time() - tp
        pairs_out[p] = res
        log(f"pair {p} done: " + ", ".join(f"{k}={arms[k]['ratio_to_f0']:.3f}" for k in arms))

    out = {
        "seed": seed,
        "config": cfg,
        "wind": {"k": wind.k.tolist(), "phi": wind.phi.tolist(), "A": wind.A.tolist(), "scale": wind.scale},
        "g0_note": "plain MLP, output not clipped, no Gauss-Newton refinement",
        "curves": curves,
        "pairs": pairs_out,
        "timings_s": timings,
        "total_s": time.time() - t_all,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final", action="store_true", help="required for seeds 1 to 5")
    args = ap.parse_args()
    if 1 <= args.seed <= 5 and not args.final:
        raise SystemExit("seeds 1 to 5 are final seeds; pass --final deliberately")
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"seed_{args.seed}.json")
    if os.path.exists(path):
        print(f"skip: {path} exists")
        return
    out = run_seed(args.seed, CONFIG, log=lambda m: print(f"[{args.seed}] {m}", flush=True))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, default=float)
    os.replace(tmp, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
