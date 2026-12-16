"""Does forcing a model's spread to the physical (oracle) spread help? Best case for G3's temperature:
per scene and horizon tau = s_oracle / s_model (a perfect spread estimator). Diagonal-Gaussian moment
approximation of every predictor (same approximation for tau = 1 and tau = oracle, so the comparison is fair).
Also decomposes: Gaussian(oracle mean, model var) and Gaussian(oracle mean, oracle var)."""
import glob, json, re
import numpy as np
from models import energy_score
import sim

H = sim.H
rng = np.random.default_rng(0)


def gauss_es(mu, var, y, S=200):
    eps = rng.standard_normal((S,) + mu.shape)
    return energy_score(mu[None] + np.sqrt(np.maximum(var, 0))[None] * eps, y).mean(0)   # (H,)


def main():
    Ss = np.concatenate([np.load(f"out/oracle_seed7_{s}_100.npz")["samples"] for s in (0, 100, 200)])
    Ss = Ss.reshape(Ss.shape[0], Ss.shape[1], H, 6).astype(np.float64)
    om, ov = Ss.mean(1), Ss.var(1); del Ss
    so = np.sqrt(ov.sum(-1))
    y = np.load("out/test_seed7.npz")["pos"][:, sim.K:].reshape(-1, H, 6)
    rep = {"oracle_gauss": gauss_es(om, ov, y).mean()}
    items = []
    for f in sorted(glob.glob("out/pred_*_s*_n*_t*.npz")):
        d = np.load(f)
        if "mean" in d and d["var"].sum() > 0:
            items.append((re.sub(r"^out/pred_|\.npz$", "", f), d["mean"], d["var"]))
    if glob.glob("out/pred_simbased.npz"):
        d = np.load("out/pred_simbased.npz")
        items.append(("simnoise_boot", d["mean_simnoise_boot"], d["var_simnoise_boot"]))
    for tag, mu, var in items:
        sm = np.sqrt(var.sum(-1))
        tau2 = (so / np.maximum(sm, 1e-9))[..., None] ** 2
        r = dict(es_own=gauss_es(mu, var, y).mean(), es_oracle_spread=gauss_es(mu, var * tau2, y).mean(),
                 es_oracle_mean_own_spread=gauss_es(om, var, y).mean(),
                 mean_err_px=float(np.sqrt(((mu - y) ** 2).sum(-1)).mean()))
        rep[tag] = {k: round(float(v), 3) for k, v in r.items()}
        print(f"{tag:28s}", rep[tag])
    print("oracle (Gaussian approx) ES", round(rep["oracle_gauss"], 3))
    json.dump({k: (v if isinstance(v, dict) else float(v)) for k, v in rep.items()}, open("out/posthoc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
