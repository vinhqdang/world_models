"""Frozen constants of the E1 kill test (DESIGN.md sections 6.1, 8, 13). Everything numeric lives here."""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results", "kill")
RUNS = os.path.join(RESULTS, "runs")

# ---- scene E1, 32 px (6.1) ----
H = 32
T = 12                 # frames per trial
DT = 1 / 15
R_PUCK = 0.10
E_REST = 0.9           # known restitution
L_TRACK = 2.0
PPM = H / L_TRACK      # pixels per metre = 16
R_PX = R_PUCK * PPM    # 1.6 px
READOUT_FRAME = 8
READOUT_BIAS = 0.13    # px, frozen bias correction of the readout functional (13.9)
R_LO, R_HI, MU_LO, MU_HI = 0.25, 4.0, 0.05, 0.8
K_OBJ = 2
HEATMAP_W0 = 1.5   # px; init heatmap width (spec: 1.5)
ENC_PRIOR = 0.0       # intensity-prior skip in the encoder logits (0 = off)
WIDTH_CLAMP = None    # (lo, hi) px bounds on the learned heatmap width, or None
DECODER = "local"   # departure D1 from the 3.1 decoder (see models.Dec)

# ---- trial designs (6.1, 13.1) ----
SLIDE = dict(gap=(1.0, 1.0), v=(0.5, 0.9))
QUERY = dict(gap=(0.05, 0.05), v=(1.2, 2.0))
CONTEXT = dict(gap=(0.06, 0.40), v=(0.5, 1.8))
ID_TYPES = np.array([0, 0, 1, 1, 2, 2])  # slide, slide, query-design, query-design, context-design, context-design
M_ID = 6
Q_FRAMES = READOUT_FRAME + 1   # query trials store frames 0..8

# ---- kill-test splits (8): name -> (n, prior, data seed, has ID trials, has context+query) ----
SPLITS = {
    "tr":    dict(n=6000, prior="pi", seed=1001, id=True,  cq=False),
    "des":   dict(n=500,  prior="U",  seed=1002, id=True,  cq=True),
    "cal":   dict(n=3000, prior="U",  seed=1003, id=True,  cq=True),
    "calpi": dict(n=3000, prior="pi", seed=1004, id=False, cq=True),
    "te_P0": dict(n=1500, prior="pi", seed=1005, id=True,  cq=True),
    "te_P1": dict(n=1500, prior="P1", seed=1006, id=True,  cq=True),
    "te_P3": dict(n=1500, prior="U",  seed=1007, id=True,  cq=True),
}
TEST_PRIORS = {"P0": "te_P0", "P1": "te_P1", "P3": "te_P3"}
YSCALE_SEED = 1099

# ---- ISR hyper-parameters (3, 8) ----
S_LIB = 1024
K_B = 6
D_PHI = 4
ALPHA = 0.1
ALPHA1 = ALPHA2 = 0.05
N_MIN = 40
STAGE_A_STEPS = 6000
STAGE_B_STEPS = 8000
LAMBDA_AG = 0.1
LAMBDA_VAR = 0.1
SEEDS = (0, 1)
TUNE_GRID = [(1e-3, 128), (1e-3, 256), (3e-4, 128), (3e-4, 256)]  # (lr, hidden) (13.11)

# ---- thresholds of the kill test (8.1-8.5) ----
WILSON_VALID = 0.85
WILSON_KILL = 0.80
GATE_DELTA = 0.10      # x Y_scale
