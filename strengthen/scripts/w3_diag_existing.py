"""W3 diagnosis on existing certificate outputs (results/paper/raw/pi3cert_*.json).
For each (cell, seed, bin, rule, weighting) compute
  z_tot = (measured - theta) / sqrt(se^2 + se_meas^2)
For symmetric rules (lsym, reuse, blind) the risk is identified, so theta is (asymptotically)
unbiased for the model risk and z_tot ~ N(0,1) if (i) the model/basis is right, (ii) the target matches,
(iii) the CLT holds. Strict coverage compares UCB to a noisy measured risk; we decompose the failure."""
import json, glob, sys, numpy as np
from math import erf, sqrt
Phi = lambda x: 0.5*(1+erf(x/sqrt(2)))
rows = []
for f in sorted(glob.glob('/home/user/world_models/results/paper/raw/pi3cert_*.json')):
    d = json.load(open(f))
    for b in d["per_bin"]:
        if b is None: continue
        npar = b.get('n_parents') or 0
        if npar < 1: continue
        for rule, a in b['arms'].items():
            for wt in ('unw', 'f1'):
                c = a['cert']['agg'].get(wt)
                if c is None: continue
                rows.append(dict(cell=d['cell'], seed=d['seed'], bin=b['b'], rule=rule, wt=wt, npar=npar,
                                 theta=c['theta'], se=c['se'], meas=a['measured'], sem=a['se_meas'] if npar > 1 else np.nan,
                                 neff=b['F1']['C']['n_eff'], nC=b['n_C']))
print('triples', len(rows))
import collections
def summ(sel, label):
    th = np.array([r['theta'] for r in sel]); se = np.array([r['se'] for r in sel]); m = np.array([r['meas'] for r in sel])
    sm = np.array([r['sem'] for r in sel]); ok = np.isfinite(sm)
    strict = np.mean(th + 1.645*se >= m)
    z_tot = (m[ok]-th[ok])/np.sqrt(se[ok]**2+sm[ok]**2)
    z_c = (m-th)/se
    # expected strict coverage if theta unbiased & normal, given eval noise: Phi(1.645 se/sqrt(se^2+sm^2))
    exp_strict = np.mean([Phi(1.645*s/np.sqrt(s**2+q**2)) for s, q in zip(se[ok], sm[ok])])
    relbias = np.median((m-th)/m)
    print(f'{label:38s} n={len(sel):4d} strict={strict:.3f} exp_strict_if_unbiased={exp_strict:.3f} '
          f'z_tot mean={z_tot.mean():+.2f} sd={z_tot.std():.2f} P(z_tot>1.645)={np.mean(z_tot>1.645):.3f} '
          f'med (meas-theta)/meas={relbias:+.3f} med se/sem={np.median(se[ok]/sm[ok]):.2f}')
for wt in ('unw', 'f1'):
    for rule in ('pi_lsym', 'reuse', 'blind', 'pi_centre', 'pi_minimax', 'hh_lift'):
        sel = [r for r in rows if r['wt'] == wt and r['rule'] == rule]
        summ(sel, f'{wt} {rule}')
    print()
print('--- by group, f1, pi_lsym ---')
for g, pred in [('GROT init', lambda c: c.startswith('GROT') and not c.endswith('rep')), ('GROT fresh', lambda c: c.endswith('rep')),
                ('earlier', lambda c: not c.startswith('GROT'))]:
    for rule in ('pi_lsym', 'pi_centre', 'pi_minimax'):
        summ([r for r in rows if r['wt'] == 'f1' and r['rule'] == rule and pred(r['cell'])], f'{g} {rule}')
print('--- by parents in bin, f1 pi_lsym ---')
for lo, hi in [(1, 9), (10, 29), (30, 99), (100, 10**6)]:
    summ([r for r in rows if r['wt'] == 'f1' and r['rule'] == 'pi_lsym' and lo <= r['npar'] <= hi], f'parents {lo}-{hi}')
print('--- unweighted, pooled over bins? per (cell,seed) aggregate, pi_lsym unw ---')
json.dump(rows, open('/home/user/world_models/strengthen/out/w3_diag_rows.json', 'w'))
