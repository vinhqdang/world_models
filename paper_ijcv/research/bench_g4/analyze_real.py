"""B2 analysis: real Physics-IQ vs generated (Cosmos3-Super, Kandinsky-WM) per-clip BKC statistics."""
import json
import numpy as np
from bkc_synth import auroc

D = {k: json.load(open(f'out/bkc_real_{k}.json')) for k in ['piq_real', 'gen_cosmos3', 'gen_kandinsky']}
lines = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)


def rob_disp(rows, eps):
    a = np.array(rows, float)
    d, L = a[:, 1], a[:, 2]
    rho = L / d
    m = np.median(rho)
    return float(np.median(np.abs(rho - m)) / (m + eps))


stats = {}
for k, d in D.items():
    v = [x for x in d.values() if 'error' not in x]
    mov = [x for x in v if x.get('moving')]
    det = [x for x in mov if x['L_med'] >= 1.0]
    stats[k] = mov
    P(f'{k}: clips {len(d)}, errors {len(d) - len(v)}, with motion (>=3 moving pairs) {len(mov)}, '
      f'blur detectable (median L >= 1 px at 360p) {len(det)} = {len(det) / max(len(mov), 1):.2f} of moving clips; '
      f'median over clips of median L {np.median([x["L_med"] for x in mov]):.2f} px, of median d {np.median([x["d_med"] for x in mov]):.2f} px, '
      f'of median rho {np.median([x["rho_med"] for x in mov]):.2f}')

feats = {
    'bkc (MAD/median of rho, prereg)': lambda x: x['bkc'],
    'bkc_eps (MAD/(median+0.1))': lambda x: rob_disp(x['rows'], 0.1),
    'L dispersion': lambda x: x['L_disp'],
    'd dispersion': lambda x: x['d_disp'],
    'median rho': lambda x: x['rho_med'],
    'median L': lambda x: x['L_med'],
    'median displacement d (motion amount)': lambda x: x['d_med'],
}
for g in ['gen_cosmos3', 'gen_kandinsky']:
    P(f'-- AUROC generated ({g}) vs real; score high = generated; also 1-AUROC shown (best direction, post hoc)')
    for name, f in feats.items():
        a = auroc([f(x) for x in stats[g]], [f(x) for x in stats['piq_real']])
        P(f'  {name:40s} {a:.3f}  (flipped {1 - a:.3f})')
open('out/analyze_real.txt', 'w').write('\n'.join(lines) + '\n')
