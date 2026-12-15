import numpy as np
from isr import evaluation as EV, config as C, priors


def _meta(n, rng, p_c1=0.5):
    st = np.where(rng.random(n) < p_c1, 1, 0).astype(np.int8)
    y = rng.normal(10, 3, n)
    return dict(y=y, stratum=st, flag=st.astype(int), theta=np.zeros((n, 2)), nmov=np.full(n, 5))


def test_cell_stats_and_pooling():
    rng = np.random.default_rng(0)
    meta = {p: _meta(n, rng) for p, n in (("P0", 1000), ("P1", 200), ("P3", 1000))}
    preds = {}
    for p in meta:
        y = meta[p]["y"]
        preds[("M", "U", 0, p)] = (y - 1.0, y + 1.0)                      # coverage exactly 1
    ev = EV.Evaluator(meta, preds, 17.0)
    c = ev.stat(("M", "U", 0), "P0", "C1")
    assert c["cov"] == 1.0 and c["n"] == (meta["P0"]["stratum"] == 1).sum() and np.isclose(c["med_w"], 2.0)
    c = ev.stat(("M", "U", 0), "P1", "C1")                                  # n < 300 -> pooled P0 u P3, logged
    assert c["n"] > 300 and len(ev.pool_log) == 1


def test_p_criteria_mechanics():
    rng = np.random.default_rng(1)
    meta = {p: _meta(1500, rng) for p in ("P0", "P1", "P3")}
    preds = {}
    for p, m in meta.items():
        y, st = m["y"], m["stratum"]
        w_isr = np.where(st == 1, 0.5, 8.0)
        w_r2 = np.where(st == 1, 0.2, 7.0)
        preds[("ISR", "U", 0, p)] = (y - w_isr / 2, y + w_isr / 2)
        preds[("R2", "U", -1, p)] = (y - w_r2 / 2, y + w_r2 / 2)
    ev = EV.Evaluator(meta, preds, 17.0)
    r = EV.p_criteria(ev, ("ISR", "U", 0), ("R2", "U", -1), 17.0)
    assert r["P1_pass"] and r["P2_pass"] and r["P3_pass"] and not r["K2_fire"]
    assert np.isclose(r["medX_C1"], 0.3 / 17.0) and np.isclose(r["medEff_C0"], 8.0 / 7.0)
    assert np.isclose(r["delta_isr"], 7.5) and np.isclose(r["delta_r2"], 6.8)


def test_structure_metrics_toy():
    # library on a grid in theta; context identifies mu, null direction = r (unit coord axis 0)
    g = np.linspace(0, 1, 21)
    UR, UM = np.meshgrid(g, g, indexing="ij")
    ul = np.stack([UR.ravel(), UM.ravel()], 1)
    r, mu = priors.from_unit(ul)
    theta_lib = np.stack([r, mu], 1)
    u0 = np.array([[0.5, 0.5]])
    th0 = np.stack(priors.from_unit(u0), 1)
    I = (np.abs(ul[:, 1] - 0.5) < 0.03)[None]                                 # the whole r line at mu = 0.5
    F = np.array([[[0.0, 0.0], [0.0, 1.0]]])                                   # null eigenvector = axis 0
    F[0, 0, 0] = 1e-9
    r3_u = np.stack([np.linspace(0, 1, 500), np.full(500, 0.5)], 1).astype(np.float32)
    out = EV.structure_metrics(theta_lib, I, th0, F, np.array([0]), np.array([6]), (r3_u, np.array([0, 500])))
    assert out["eligible"][0] and out["angle"][0] < 1.0 and out["recovery"][0] > 0.7
    # an ISR set that is a point has no angle (needs >= 5 members) and recovers one bin
    I2 = np.zeros_like(I); I2[0, np.argmin(((ul - 0.5) ** 2).sum(1))] = True
    out2 = EV.structure_metrics(theta_lib, I2, th0, F, np.array([0]), np.array([6]), (r3_u, np.array([0, 500])))
    assert np.isnan(out2["angle"][0]) and out2["recovery"][0] < 0.1
