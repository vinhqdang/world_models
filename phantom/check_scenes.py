"""Scene checks made before any training: outcome shares, how jumpy random actions are, and the harm of a perfect planner
whose action is moved slightly (a scene is unusable when that harm is high, because no model could do well).
Usage: python check_scenes.py --scene edge"""
import argparse

import numpy as np

import scenes3d
from decide_phys import HARM, relative_excess

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
a = ap.parse_args()
s = scenes3d.get_scene(a.scene)
lo, hi = s.lo, s.hi
rng = np.random.default_rng(987)
X = rng.uniform(lo, hi, (2000, 5))
Y = s.simulate(X)
ys = Y.std(0)
print(a.scene, scenes3d.fingerprint(), "outcome std", ys.round(3))
for label, share, (l, h) in s.shares(Y):
    print(f"  {label}: {share:.3f} (allowed {l} to {h})")


def moved(C, r):
    C = C.copy()
    C[:, 2:] = np.clip(C[:, 2:] + rng.uniform(-r, r, (len(C), 3)) * (hi - lo)[2:], lo[2:], hi[2:])
    return C


for r in (0.02, 0.001, 0.0001):
    dist = np.linalg.norm((s.simulate(moved(X[:1000], r)) - Y[:1000]) / ys, axis=1)
    print(f"  action moved by up to {r:g} of range: {np.mean(dist > 1):.3f} of outcomes move > 1 std, median {np.median(dist):.4f}")
near = []
for x in X[:200]:
    y = s.simulate(moved(np.repeat(x[None], 16, 0), 0.02)) / ys
    near.append(np.linalg.norm(y[:, None] - y[None], axis=-1).max() > 1)
print(f"  random actions near a jump: {np.mean(near):.3f}")
p5, p95 = np.percentile(Y, [5, 95], axis=0)
harm = {r: [] for r in (0.0001, 0.001, 0.005)}
for c in rng.uniform(lo[:2], hi[:2], (5, 2)):
    ref = np.concatenate([np.repeat(c[None], 1000, 0), rng.uniform(lo[2:], hi[2:], (1000, 3))], 1)
    ry = s.simulate(ref)
    hid = np.concatenate([np.repeat(c[None], 15, 0), rng.uniform(lo[2:], hi[2:], (15, 3))], 1)
    goals = np.concatenate([s.simulate(hid), rng.uniform(p5, p95, (15, s.dim))])
    cost = np.linalg.norm((ry[:, None] - goals[None]) / ys, axis=-1)
    pick = cost.argmin(0)
    for r in harm:
        got = np.linalg.norm((s.simulate(moved(ref[pick], r)) - goals) / ys, axis=1)
        harm[r].append(np.mean(relative_excess(got, cost.min(0), np.median(cost, 0)) > HARM))
print("  harm of the true best action moved slightly:", {r: round(float(np.mean(v)), 3) for r, v in harm.items()})
