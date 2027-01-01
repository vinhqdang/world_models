"""How wrong is adding two changes when every single-change model is perfect? True functions only, no networks.
Error of adding over 30 steps relative to the error of the normal world, for several friction limits."""
import numpy as np, world as W
rng = np.random.default_rng(900)
wind = W.Wind(900)
for mu in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    W.MU = mu
    row = []
    for U in ("wind", "gain", "dead"):
        s0, c = W.sample_starts(rng, 400), W.sample_commands(rng, 400, 30)
        true, norm = W.rollout((U, "stick"), wind, s0, c), W.rollout((), wind, s0, c)
        s, e = s0.copy(), []
        for t in range(30):
            f = [W.step(s, c[:, t], ch, wind) for ch in ((U,), ("stick",), ())]
            s = f[0] + f[1] - f[2]
            e.append(np.linalg.norm(s[:, :2] - true[:, t + 1, :2], axis=1).mean())
        n = np.linalg.norm(norm[:, 1:, :2] - true[:, 1:, :2], axis=2).mean()
        row.append(f"{U} {np.mean(e)/n:.3f}")
    print("friction", mu, row)
