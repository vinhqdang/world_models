import subprocess, sys, pathlib
# usage (on the VM): stage.py SEEDS..  -- train A,B,C, probe, decide
def run(*a):
    print(">>", " ".join(a), flush=True)
    r = subprocess.run([sys.executable, "-I", "-B", *a], cwd="/content").returncode
    print("rc", r, flush=True); return r
seeds = [int(s) for s in sys.argv[1:]]
for s in seeds:
    for arm in "ABC":
        if run("code/train.py","--arm",arm,"--seed",str(s),"--data","data","--out","runs","--data-on-device","--milestones"): sys.exit(1)
        if run("code/probe.py","--data","data","--ckpt",f"runs/{arm}_s{s}/final.pt","--arm",arm,"--seed",str(s),"--ckpt-name","final","--out","results"): sys.exit(1)
    if run("code/probe.py","--data","data","--ckpt",f"runs/init_s{s}.pt","--arm","R","--seed",str(s),"--ckpt-name","init","--out","results"): sys.exit(1)
if 0 in seeds: run("code/probe.py","--data","data","--raw-reference","--out","results")
run("code/decide.py","--results","results")
print("STAGE_DONE", flush=True)
