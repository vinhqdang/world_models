import numpy as np, torch
from isr import config as C, isr as I, training as Tr, models as Mo
from isr.conformal import conformal_quantile


def test_replay_matches_member_loop():
    torch.manual_seed(0)
    model = Tr.ISRModel(32).eval()
    N, S = 3, 7
    kp = torch.cumsum(torch.randn(N, C.T, 2, 2) * 0.5, 1) + 16.0
    z = Mo.states_from_keypoints(kp)
    qk = torch.cumsum(torch.randn(N, C.Q_FRAMES, 2, 2) * 0.5, 1) + 16.0
    qz = Mo.states_from_keypoints(qk)
    phi = torch.randn(S, C.D_PHI)
    L, Y = I.replay(model, phi.numpy(), z, qz, n_ctx=2)
    for i in range(N):
        for j in range(S):
            with torch.no_grad():
                p = Mo.rollout(model.f, z[i:i + 1, 1], torch.zeros(1, 1), phi[j:j + 1], C.T - 2)
                Lij = ((p[0] - z[i, 2:, :, :2]) ** 2).sum()
                q = Mo.rollout(model.f, qz[i:i + 1, 1], torch.zeros(1, 1), phi[j:j + 1], C.READOUT_FRAME - 1)
            assert np.isclose(L[i, j], float(Lij), rtol=1e-4, atol=1e-4)
            assert np.isclose(Y[i, j], float(q[0, -1, 1, 0]), rtol=1e-4, atol=1e-4)


def _toy(n, rng, S=60):
    """Toy world: library member j has parameters (a_j, b_j) in [0,1]^2; the context identifies a only, the readout is b."""
    a = np.linspace(0, 1, 10); b = np.linspace(0, 1, 6)
    A, Bm = np.meshgrid(a, b, indexing="ij")
    theta_lib = np.stack([A.ravel(), Bm.ravel()], 1)                    # 60 members
    th = rng.uniform(0, 1, (n, 2))
    anchor = ((th[:, None, :] - theta_lib[None]) ** 2).sum(-1).argmin(1)
    sigma = 0.01
    # L(j; C) = (a_j - a_true)^2 / sigma^2 * sigma^2*... + noise  (raw, unnormalised squared residual)
    L = ((theta_lib[None, :, 0] - th[:, None, 0]) ** 2) * 100.0 + rng.chisquare(3, (n, 1)) * 0.05
    L = L + rng.uniform(0, 0.02, L.shape)
    Y = np.broadcast_to(theta_lib[None, :, 1], (n, theta_lib.shape[0])).copy()
    y = th[:, 1]
    flag = np.zeros(n, int)
    return th, theta_lib, anchor, L.astype(np.float32), Y.astype(np.float32), y, flag


def test_toy_exact_identified_set_and_coverage():
    rng = np.random.default_rng(0)
    th_lib = _toy(10, rng)[1]
    lib = dict(z=(th_lib - 0.5) * 2, b=(th_lib[:, 0] > 0.5).astype(int) + 2 * (th_lib[:, 1] > 0.5).astype(int))
    C.K_B = 4
    des = _toy(500, rng); cal = _toy(3000, rng); te = _toy(2000, rng)
    d = I.Design(lib, des[3], des[2], des[6], n_cal=3000, n_min=40)
    cal_ = I.Calibrator(d, cal[3], cal[4], cal[2], cal[6], cal[5])
    out = cal_.predict(te[3], te[4], te[6], return_mask=True)
    # the identified set contains the anchor of the test truth with prob >= 1 - alpha1 (Thm 1(i))
    cov_anchor = cal_.anchor_in_set(te[3], te[2], te[6]).mean()
    assert cov_anchor >= 0.93
    # the set spans the unidentified coordinate b fully (columns of the library with the same a) -> hull = [0, 1] + delta
    mask = out["mask"]
    th_l = te[1]
    for i in range(20):
        a_in = th_l[mask[i], 0]
        assert a_in.max() - a_in.min() < 0.5                                 # a is localised by the context
        b_in = th_l[mask[i], 1]
        assert b_in.max() - b_in.min() >= 0.8                                # b is unconstrained: (nearly) full extent
    cov = np.mean((te[5] >= out["lo"]) & (te[5] <= out["hi"]))
    assert cov >= 0.9
    # argmin-only set (NC2) has far smaller width
    nc2 = cal_.predict(te[3], te[4], te[6], argmin_only=True)
    assert np.median(nc2["hi"] - nc2["lo"]) < 0.5 * np.median(out["hi"] - out["lo"])


def test_relative_score_nonempty_and_sigma():
    rng = np.random.default_rng(5)
    th_lib = _toy(10, rng)[1]
    lib = dict(z=(th_lib - 0.5) * 2, b=np.zeros(60, int))
    C.K_B = 1
    des = _toy(400, rng)
    d = I.Design(lib, des[3], des[2], des[6], n_cal=400, n_min=40)
    s = d._rel(des[3])
    assert np.all(s.min(1) == 0)                                              # argmin attains 0: never empty
    a = des[3][np.arange(400), des[2]]
    assert np.isclose(d.sigma2, np.mean(a / (10 * 2 * 2)))


def test_cell_merge_respects_flag_and_min_count():
    rng = np.random.default_rng(2)
    K = 6; C.K_B = K
    z = rng.normal(size=(60, 4)); b = np.arange(60) % K
    lib = dict(z=z, b=b)
    L = rng.exponential(size=(500, 60)).astype(np.float32)
    anchor = rng.integers(0, 12, 500)             # only clusters 0..5 used, unevenly
    flag = (rng.random(500) < 0.5).astype(int)
    d = I.Design(lib, L, anchor, flag, n_cal=3000, n_min=40)
    for f in (0, 1):
        for rep, dd in d.cells[f].items():
            assert all(c >= 40 for c in dd.values())
        assert sorted(sum(d.members[f].values(), [])) == list(range(K))      # every cluster kept, never across flags
