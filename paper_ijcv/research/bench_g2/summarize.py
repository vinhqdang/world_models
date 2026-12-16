import json, glob, sys, os
scene = sys.argv[1] if len(sys.argv) > 1 else "grav"
ref = json.load(open(f"results/{scene}_reference.json")) if os.path.exists(f"results/{scene}_reference.json") else None
C = ['ID','Z-','Z+','F-','F+','L-','L+']
if ref: print("Rsim_true".ljust(14), "      ", ' '.join(f"{c}:{ref[c]['Rsim_true']:.3f}" for c in C))
for f in sorted(glob.glob(f"results/{scene}_*_s*_n*.json")):
    d = json.load(open(f))
    if d["steps"] < 1000: continue
    print((d['model']+'/'+str(d['steps'])).ljust(14), f"{d['ms_per_step']:6.1f}", ' '.join(f"{c}:{d[c]['median']:.3f}" for c in C),
          "| mean", ' '.join(f"{d[c]['mean']:.2f}" for c in C))
