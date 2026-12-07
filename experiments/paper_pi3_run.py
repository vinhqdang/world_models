"""One (cell, seed) unit of PREREG v3 (internal/PREREG_v3.md).
usage: python3 experiments/paper_pi3_run.py cert CELL SEED     P-cert with F1, F1+F2, F1B, F3  -> results/paper/raw/pi3cert_<CELL>_s<SEED>.json   (H1, H2, H3 certificate)
       python3 experiments/paper_pi3_run.py acc  CELL SEED     P-acc, H3 arms                   -> results/paper/raw/pi3_<WORLD>_s<SEED>.json (cached per arm)
Round-2 cells (G5 GROT cells, G3 cells) and the H3 replicate cells GROT_*_rep share the same code path (paper_pi_run.py settings: CFG, threads = 1)."""
import sys, os, json, time
sys.path.insert(0, "/home/user/world_models/experiments")
from paper_common import *
from cwk import pi_arms, pi_shift
pi_arms.install()

G5_CELLS = ["GROT_E2o", "GROT_E2o_off", "GROT_E2o_weak", "GROT_E1o"]
REP_CELLS = ["GROT_E2o_rep", "GROT_E2o_off_rep", "GROT_E2o_weak_rep", "GROT_E1o_rep"]
G3_CELLS = ["E1o_P", "E2o_P", "E3o_P", "E1o_rd2", "E2o_rd2", "E3o_rd2", "MIS_E2o", "MIS_E2o_nooff", "hand_affine100", "E1_nu80_gain_iid50", "cup"]
CFG1 = dict(CFG, threads=1)
TAG = "pi3"


def acc_arms():
    return ["hh_global", "hh_binned_nug"] + pi_arms.PI_ARMS_D2 + sorted(pi_arms.SINGLE_ARMS, key=lambda s: int(s.split("_")[-1])) + ["oracle_kernel_lm"]


def run_acc(name, seed, cfg=CFG1, log=print):
    ensure_data(name, log=log)
    w, cell = load_cell(name)
    RN.run_seeds(cell, acc_arms(), [seed], cfg, TAG, log=log, raw=RAWP)


def run_cert(name, seed, cfg=CFG1, log=print):
    path = f"{RAWP}/{TAG}cert_{name}_s{seed}.json"
    if os.path.exists(path):
        return
    ensure_data(name, log=log)
    w, cell = load_cell(name)
    res = pi_shift.run_pcert3(cell, seed, cfg, log=log)
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    log(f"[{TAG}cert] {name} s{seed} done {res['seconds']:.0f}s")


if __name__ == "__main__":
    log = lambda *x, **k: print(*x, flush=True)
    cmd, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    (run_acc if cmd == "acc" else run_cert)(name, seed, log=log)
