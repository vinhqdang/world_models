"""Resumable claim-based queue for PREREG v3 (H1, H2, H3 units; same pattern as paper_piqueue.py).
usage: python3 experiments/paper_pi3_queue.py [--only PREFIX] [--release-stale]      (one worker; start up to 3-4 in parallel)
Task = one (cell, seed) unit of experiments/paper_pi3_run.py, claimed by mkdir results/paper/logs/claims/<name>, log in results/paper/logs/<name>.log,
marked by claims/<name>.done. Results are cached inside the units. H3 cells wait for logs/ready_<cell> (written by paper_gen.py).
Names: pi3_acc_<cell>_s<k> (H3 P-acc), pi3_cert_<cell>_s<k> (P-cert with F1/F2/F3: H1 on round-2 cells, H3 on the _rep cells)."""
import sys, os, time, subprocess, shutil
L = "/home/user/world_models/results/paper/logs"
CL = f"{L}/claims"
os.makedirs(CL, exist_ok=True)
PY = "python3 /home/user/world_models/experiments/paper_pi3_run.py"
G5 = ["GROT_E2o", "GROT_E2o_off", "GROT_E2o_weak", "GROT_E1o"]
REP = [c + "_rep" for c in G5]
G3 = ["E1o_P", "E2o_P", "E3o_P", "E1o_rd2", "E2o_rd2", "E3o_rd2", "MIS_E2o", "MIS_E2o_nooff", "hand_affine100", "E1_nu80_gain_iid50", "cup"]
TASKS = []
for s in range(5):                      # H3 first (longest), seed-major
    for c in REP:
        TASKS += [(f"pi3_acc_{c}_s{s}", f"{PY} acc {c} {s}", c), (f"pi3_cert_{c}_s{s}", f"{PY} cert {c} {s}", c)]
for s in range(5):
    for c in G5:
        TASKS.append((f"pi3_cert_{c}_s{s}", f"{PY} cert {c} {s}", c))
for s in range(3):
    for c in G3:
        TASKS.append((f"pi3_cert_{c}_s{s}", f"{PY} cert {c} {s}", c))
if "--release-stale" in sys.argv:
    for n in os.listdir(CL):
        if n.startswith("pi3_") and os.path.isdir(f"{CL}/{n}") and not os.path.exists(f"{CL}/{n}.done"):
            shutil.rmtree(f"{CL}/{n}")
    for n in os.listdir(L):
        if n.startswith("pi3_") and n.endswith(".failed"):
            os.remove(f"{L}/{n}")
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
if only:
    TASKS = [t for t in TASKS if t[0].startswith(only)]


def ready(cell):
    return not cell.startswith("GROT") or os.path.exists(f"{L}/ready_{cell}")


while True:
    todo = [t for t in TASKS if not os.path.exists(f"{CL}/{t[0]}.done") and not os.path.isdir(f"{CL}/{t[0]}") and not os.path.exists(f"{L}/{t[0]}.failed")]
    if not todo:
        print("pi3 queue empty", flush=True)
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
