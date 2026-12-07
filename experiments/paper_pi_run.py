"""One (cell, seed) unit of G3 / G5 (internal/THEORY_v2.md 9.4, 9.6).
usage: python3 experiments/paper_pi_run.py acc  CELL SEED TAG     P-acc: existing cross-fitted pipeline with the PI arms and hh_single_1..20
       python3 experiments/paper_pi_run.py cert CELL SEED TAG     P-cert: three-way split (50/30/20), intervals and certificates
       python3 experiments/paper_pi_run.py smoke                  tiny-size smoke test
raw: results/paper/raw/<TAG>_<CELL>_s<SEED>.json (acc, cached per arm) and <TAG>cert_<CELL>_s<SEED>.json (cert). TAG: g5 (GROT cells) or pi (G3)."""
import sys, os, json, time
sys.path.insert(0, "/home/user/world_models/experiments")
from paper_common import *
from cwk import pi_arms
pi_arms.install()

G5_CELLS = ["GROT_E2o", "GROT_E2o_off", "GROT_E2o_weak", "GROT_E1o"]
G3_CELLS = ["E1o_P", "E2o_P", "E3o_P", "E1o_rd2", "E2o_rd2", "E3o_rd2", "MIS_E2o", "MIS_E2o_nooff", "hand_affine100", "E1_nu80_gain_iid50", "cup"]
CFG1 = dict(CFG, threads=1)


def acc_arms(name, tag):
    d = 3 if name.startswith("E3o") else 2
    arms = ["hh_binned_nug"] + (pi_arms.PI_ARMS_D2 if d == 2 else pi_arms.PI_ARMS_D3) + sorted(pi_arms.SINGLE_ARMS, key=lambda s: int(s.split("_")[-1]))
    if tag == "g5":
        arms = ["hh_global"] + arms + ["oracle_kernel_lm"]
    return arms


def run_acc(name, seed, tag, cfg=CFG1, log=print):
    ensure_data(name, log=log)
    w, cell = load_cell(name)
    RN.run_seeds(cell, acc_arms(name, tag), [seed], cfg, tag, log=log, raw=RAWP)


def run_cert(name, seed, tag, cfg=CFG1, log=print):
    path = f"{RAWP}/{tag}cert_{name}_s{seed}.json"
    if os.path.exists(path):
        return
    ensure_data(name, log=log)
    w, cell = load_cell(name)
    res = pi_arms.run_pcert(cell, seed, cfg, log=log)
    json.dump(res, open(path, "w"))
    log(f"[{tag}cert] {name} s{seed} done {res['seconds']:.0f}s")


if __name__ == "__main__":
    log = lambda *x, **k: print(*x, flush=True)
    if sys.argv[1] == "smoke":
        w, cell, tmp = smoke_cell("E2o_P", ["hh_binned_nug"] + pi_arms.PI_ARMS_D2 + ["hh_single_1", "hh_single_2"], "smk", log=log)
        r = json.load(open(f"{tmp}/smk_{cell.name}_s0.json"))
        print({a: round(float(np.mean(v['cup_position'])), 4) for a, v in r['losses'].items()})
        res = pi_arms.run_pcert(cell, 0, SMOKE_CFG, log=log)
        print(json.dumps({k: v for k, v in res.items() if k != "per_bin"})[:600])
        e = res["per_bin"][0]
        print({a: (round(v["lo"], 3), round(v["hi"], 3), round(v["measured"], 3), round(v["ucb_agg"], 3), v["inside"]) for a, v in e["arms"].items()})
        sys.exit(0)
    cmd, name, seed, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    (run_acc if cmd == "acc" else run_cert)(name, seed, tag, log=log)
