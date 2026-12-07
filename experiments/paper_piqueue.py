"""Resumable claim-based queue for G5 (tag g5) and G3 (tag pi) of internal/THEORY_v2.md section 9 (same pattern as paper_xqueue.py).
usage: python3 experiments/paper_piqueue.py [--only PREFIX] [--release-stale]     (run one worker; start up to 3 in parallel)
Task = one (cell, seed, protocol) unit executed by experiments/paper_pi_run.py; claimed by mkdir results/paper/logs/claims/<name>, log in
results/paper/logs/<name>.log, marked by claims/<name>.done. Results are cached per (cell, seed, arm) / per (cell, seed) inside the units, so a
re-run only does what is missing. G5 tasks come first (seed-major, so complete seeds accumulate); GROT_E1o tasks wait for its data
(logs/ready_GROT_E1o written by paper_gen.py). Resume after an interruption: python3 experiments/paper_piqueue.py --release-stale (when no
other worker runs), then start workers again."""
import sys, os, time, subprocess, shutil
sys.path.insert(0, "/home/user/world_models/experiments")
L = "/home/user/world_models/results/paper/logs"
CL = f"{L}/claims"
os.makedirs(CL, exist_ok=True)
PY = "python3 /home/user/world_models/experiments/paper_pi_run.py"
G5 = ["GROT_E2o", "GROT_E2o_off", "GROT_E2o_weak", "GROT_E1o"]
G3 = ["E1o_P", "E2o_P", "E3o_P", "E1o_rd2", "E2o_rd2", "E3o_rd2", "MIS_E2o", "MIS_E2o_nooff", "hand_affine100", "E1_nu80_gain_iid50", "cup"]
TASKS = []
for s in range(5):
    for c in G5:
        TASKS += [(f"g5_acc_{c}_s{s}", f"{PY} acc {c} {s} g5", c), (f"g5_cert_{c}_s{s}", f"{PY} cert {c} {s} g5", c)]
for s in range(3):
    for c in G3:
        TASKS += [(f"pi_acc_{c}_s{s}", f"{PY} acc {c} {s} pi", c), (f"pi_cert_{c}_s{s}", f"{PY} cert {c} {s} pi", c)]
if "--release-stale" in sys.argv:
    for n in os.listdir(CL):
        if os.path.isdir(f"{CL}/{n}") and not os.path.exists(f"{CL}/{n}.done") and n.split("_")[0] in ("g5", "pi"):
            shutil.rmtree(f"{CL}/{n}")
        if n.startswith(("g5_", "pi_")) and n.endswith(".failed"):
            os.remove(f"{CL}/{n}")
    for n in os.listdir(L):
        if n.startswith(("g5_", "pi_")) and n.endswith(".failed"):
            os.remove(f"{L}/{n}")
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
if only:
    TASKS = [t for t in TASKS if t[0].startswith(only)]


def ready(cell):
    return not cell.startswith("GROT") or os.path.exists(f"{L}/ready_{cell}")


while True:
    todo = [t for t in TASKS if not os.path.exists(f"{CL}/{t[0]}.done") and not os.path.isdir(f"{CL}/{t[0]}") and not os.path.exists(f"{L}/{t[0]}.failed")]
    if not todo:
        print("pi queue empty", flush=True)
        break
    pick = [t for t in todo if ready(t[2])]
    if not pick:
        time.sleep(30)
        continue
    name, cmd, _ = pick[0]
    try:
        os.mkdir(f"{CL}/{name}")
    except FileExistsError:
        continue
    t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(f"{L}/{name}.log", "a") as f:
        rc = subprocess.call(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=env)
    if rc == 0:
        open(f"{CL}/{name}.done", "w").write(f"{time.time() - t0:.0f}")
    else:
        os.rmdir(f"{CL}/{name}")
        open(f"{L}/{name}.failed", "w").write(str(rc))
        time.sleep(5)
