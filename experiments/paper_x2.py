"""POST-HOC / EXPLORATORY (not pre-registered): X2/X3 supplementary arms on the original cells, same data and fit seeds.
usage: python3 experiments/paper_x2.py CELL [--seeds 5] [--arms a,b] [--tag x2]
Arms (cwk/posthoc.py): hh_binned_nug_rR, rc_eb_gmm_r4, rc_eb_gmm_b4. Raw files: results/paper/raw/<tag>_<cell>_s<seed>.json
(new prefix; originals untouched). Cell names: E1o_P ... SEALED, or the R3 names (fetch_iid50, hand_affine100, ...)."""
import sys
sys.path.insert(0, "/home/user/world_models/experiments")
from paper_common import *
from cwk import posthoc
posthoc.install()
ARMS = ["hh_binned_nug_rR", "rc_eb_gmm_r4", "rc_eb_gmm_b4"]

if __name__ == "__main__":
    argv = list(sys.argv[1:])
    tag = "x2"
    if "--tag" in argv:
        i = argv.index("--tag")
        tag = argv[i + 1]
        del argv[i:i + 2]
    a = cli(argv)
    arms = a.arms.split(",") if a.arms else ARMS
    log = lambda *x, **k: print(*x, flush=True)
    for n in a.cells:
        R = max(int(load_cell(n, need_dev=False)[1].r or 3), 2)
        use = [x for x in arms if not (R == 4 and x in ("hh_binned_nug_rR", "rc_eb_gmm_r4"))]
        if use != arms:
            log(f"[{n}] true R = 4 = the HH rank: arms {sorted(set(arms) - set(use))} are identical to the originals and are skipped")
        if use:
            run_cell(n, use, range(min(a.seeds, 3 if n == 'E2o_rd' else a.seeds)), tag, log=log)   # E2o_rd has 3 original seeds
