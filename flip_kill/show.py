"""Print every finished run: weight score (primary), ratio score, outcome choice, easy-scene check."""
import glob, json
for f in sorted(glob.glob('results/*.json')):
    d = json.load(open(f)); p = d.get('proj_mean_pair_acc', d['mean_pair_acc'])
    t = d.get('proj_per_task', d['per_task_pair_acc'])
    print(f"{f[8:-5]:22s} weight {p:.3f} ({' '.join(f'{v:.2f}' for v in t.values())}) ratio {d['mean_pair_acc']:.3f} "
          f"choice {d['lenient_acc']:.3f} easy {d.get('easy_lenient_acc', float('nan')):.3f} min {d['seconds'] / 60:.0f}")
