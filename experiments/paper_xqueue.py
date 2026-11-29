"""POST-HOC / EXPLORATORY job queue (X1-X4); same claim-directory pattern as paper_queue.py, separate task names (x_*).
usage: python3 experiments/paper_xqueue.py            (run one worker; start several in parallel, e.g. 3)
A task is claimed by mkdir (atomic), logged to results/paper/logs/<name>.log, marked by claims/<name>.done. A claim directory without
.done left by a killed worker is released at start-up (use --release-stale only when no other worker runs). Results are cached
per (cell, seed, arm) / per parent chunk by the scripts, so re-running a task only does what is missing."""
import sys, os, time, subprocess, shutil
L = "/home/user/world_models/results/paper/logs"
CL = f"{L}/claims"
os.makedirs(CL, exist_ok=True)
PY = "python3 /home/user/world_models/experiments"
# X2/X3 cells in priority order (original runner: R2 cells and R3 cells)
STAGE2 = ["E1_nu50_gain_iid50", "E1_nu80_gain_iid50", "E2_cup_iid50", "E3_fetch_iid50", "E1_nu50_sat_iid50", "E1_nu50_deadzone_iid50",
          "E1_nu50_gain_iid100", "E2_cup_iid100", "E3_fetch_iid100"]
CELLS = ["E1o_P", "E2o_P", "E3o_P", "SEALED", "E2o_rd", "fetch_iid50", "hand_affine100", "cup_iid50", "hand_iid50", "E1o_G", "E2o_G", "E3o_G"]
TASKS = [("x_x1_lin", f"{PY}/paper_x1.py lin")]
TASKS += [(f"x_x1_sim_c{c}", f"{PY}/paper_x1.py sim {c}") for c in range(4)]
TASKS += [(f"x_x23_{n}", f"{PY}/paper_x2.py {n} --seeds 5 --arms hh_binned_nug_rR,rc_eb_gmm_r4") for n in CELLS]
TASKS += [(f"x_x3b_{n}", f"{PY}/paper_x2.py {n} --seeds 5 --arms rc_eb_gmm_b4") for n in CELLS[:4]]
TASKS += [(f"x_x4_{n}", f"{PY}/paper_x4.py {n}") for n in ["E1o_P"] + STAGE2]
TASKS += [(f"x_x1_sim_c{c}", f"{PY}/paper_x1.py sim {c}") for c in range(4, 8)]
TASKS += [(f"x_x3b_{n}", f"{PY}/paper_x2.py {n} --seeds 5 --arms rc_eb_gmm_b4") for n in CELLS[4:]]
if "--release-stale" in sys.argv:
    for n in os.listdir(CL):
        if os.path.isdir(f"{CL}/{n}") and n.startswith("x_") and not os.path.exists(f"{CL}/{n}.done"):
            shutil.rmtree(f"{CL}/{n}")
        if n.startswith("x_") and n.endswith(".failed"):
            os.remove(f"{CL}/{n}")
only = [a for a in sys.argv[1:] if not a.startswith("--")]
if only:
    TASKS = [t for t in TASKS if any(t[0].startswith(o) for o in only)]
while True:
    todo = [t for t in TASKS if not os.path.exists(f"{CL}/{t[0]}.done") and not os.path.isdir(f"{CL}/{t[0]}")
            and not os.path.exists(f"{L}/{t[0]}.failed")]
    if not todo:
        print("x queue empty", flush=True)
        break
    name, cmd = todo[0]
    try:
        os.mkdir(f"{CL}/{name}")
    except FileExistsError:
        continue
    t0 = time.time()
    with open(f"{L}/{name}.log", "a") as f:
        rc = subprocess.call(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT)
    if rc == 0:
        open(f"{CL}/{name}.done", "w").write(f"{time.time() - t0:.0f}")
    else:
        os.rmdir(f"{CL}/{name}")
        open(f"{L}/{name}.failed", "w").write(str(rc))
        time.sleep(5)
