"""Aggregate training results and apply the pre-registered A criteria (prereg.txt)."""
import json, glob
import numpy as np

R = {}
for f in glob.glob('out/res_*.json'):
    r = json.load(open(f))
    R.setdefault((r['model'], r['setting']), []).append(r)
TAUS = ['0.1', '0.25', '0.5', '0.75', '1.0']
lines = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)


def get(m, s, t, key):
    return np.array([r[f'tau{t}'][key] for r in sorted(R.get((m, s), []), key=lambda r: r['seed'])])


for s in ['s1', 's2']:
    P(f'== setting {s}')
    for key in ['M1', 'M2', 'M3_v', 'g_R2', 'recon']:
        P(f'-- {key} (mean +- sd over seeds; per-seed values)')
        for m in ['EI', 'B0', 'BC']:
            if (m, s) not in R:
                continue
            row = []
            for t in TAUS:
                v = get(m, s, t, key)
                row.append(f'{t}: {v.mean():.4g}+-{v.std(ddof=1) if len(v) > 1 else 0:.2g} {np.round(v, 4).tolist()}')
            P(f'{m:3s} n={len(R[(m, s)])} | ' + ' | '.join(row))
    P('-- CNN velocity (rmse; CNN1 = speed from 1 frame)')
    for m in ['CNN2_256', 'CNN2_full', 'CNN1_full']:
        if (m, s) in R:
            P(f'{m:9s} ' + ' | '.join(f'{t}: {get(m, s, t, "rmse").mean():.3f}+-{get(m, s, t, "rmse").std(ddof=1):.2g}'
                                      for t in TAUS))
    P('-- short-horizon centroid error (px) h=1..5, mean over seeds')
    for m in ['EI', 'B0', 'BC']:
        if (m, s) in R:
            P(f'{m:3s} ' + ' | '.join(
                f'{t}: {np.mean([np.mean(r[f"tau{t}"]["cerr_h"][1:6]) for r in R[(m, s)]]):.2f}' for t in TAUS))

# pre-registered decision on S2
P('== A decision (S2)')
s = 's2'
wins = []


def better(key):
    return (lambda a, b: a < b)


tests = [('M1', '0.1'), ('M1', '0.75'), ('M2', '0.1'), ('M2', '0.75'), ('M2', '0.5'), ('M3_v', '0.1'), ('M3_v', '0.75')]
for key, t in tests:
    ei = get('EI', s, t, key)
    cands = {m: get(m, s, t, key) for m in ['B0', 'BC'] if (m, s) in R}
    bm = min(cands, key=lambda m: cands[m].mean())
    b = cands[bm]
    pooled = np.sqrt((ei.var(ddof=1) + b.var(ddof=1)) / 2)
    margin = max(0.10 * b.mean(), 2 * pooled)
    win = (b.mean() - ei.mean() > margin) and np.all(ei < b.mean())
    if key == 'M3_v' and ('CNN2_256', s) in R:
        c = get('CNN2_256', s, t, 'rmse')
        win = win and ei.mean() < c.mean()
    P(f'{key} tau={t}: EI {ei.mean():.4g} vs best-B {bm} {b.mean():.4g}; margin {margin:.3g}; EI win={win}')
    wins.append(win)
ei = get('EI', s, '0.5', 'M1'); bb = min(get('B0', s, '0.5', 'M1').mean(), get('BC', s, '0.5', 'M1').mean())
id_ok = ei.mean() <= 1.10 * bb
P(f'ID check M1 tau=0.5: EI {ei.mean():.4g} vs best-B {bb:.4g}: ok={id_ok}')
P(f'A-GO = {any(wins) and id_ok}')
open('out/analyze.txt', 'w').write('\n'.join(lines) + '\n')
