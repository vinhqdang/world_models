"""POST-HOC / EXPLORATORY (not pre-registered): X4 direct estimate of the ceiling-decomposition terms (referee finding I7).
Arm hh_binned_nug_exm = hh_binned_nug (same kernel, same nugget) evaluated with the exact conditional mean instead of the learned
mean (cwk/posthoc.py; privileged). hh_binned_nug_exm - hh_binned_nug is then the mean-predictor term for one common linear rule L.
usage: python3 experiments/paper_x4.py CELL [--seeds 5]   (CELL: E1o_P or one of the nine D2 / Stage 2 cells). Raw: x4_<cell>_s<seed>.json"""
import sys
sys.path.insert(0, "/home/user/world_models/experiments")
from paper_common import *
from cwk import posthoc
posthoc.install()

if __name__ == "__main__":
    a = cli(sys.argv[1:])
    log = lambda *x, **k: print(*x, flush=True)
    for n in a.cells:
        run_cell(n, ["hh_binned_nug_exm"], range(a.seeds), "x4", log=log)
