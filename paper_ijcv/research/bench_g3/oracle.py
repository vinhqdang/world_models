"""P3 oracle: exact uniform posterior over initial states consistent with the rendered context
(flat local prior), factorised per ball (one colour channel per ball, no collision in context),
pushed through the simulator."""
import numpy as np
import sim

BOX = 0.9   # proposal half-width around the centroid (px); checked: accepted points must stay inside 0.8


def consistent(c, mask, org):
    """c (N,2) candidate centres; mask (P,P) observed; org (2,) -> (N,) bool."""
    m = sim.disc_mask_patch(c, np.broadcast_to(org, c.shape))
    return (m == mask[None]).all((-1, -2))


def sample_set(cen, mask, org, rng, nwant=3000, nprop=60000):
    acc = []
    tot = 0
    while sum(len(a) for a in acc) < nwant:
        c = cen + rng.uniform(-BOX, BOX, size=(nprop, 2))
        ok = consistent(c, mask, org)
        acc.append(c[ok]); tot += nprop
        if tot > 30 * nprop:
            break
    a = np.concatenate(acc)
    assert np.abs(a - cen).max() < BOX - 0.1, ("set touches proposal box", np.abs(a - cen).max())
    return a, len(a) / tot * (2 * BOX) ** 2


def posterior_ball(cen, mask, org, rng, nsamp):
    """cen (K,2), mask (K,P,P), org (K,2). Returns p0 (nsamp,2), v (nsamp,2)."""
    S0, _ = sample_set(cen[0], mask[0], org[0], rng)
    S2, _ = sample_set(cen[2], mask[2], org[2], rng)
    out = []
    n = 0
    while n < nsamp:
        i = rng.integers(len(S0), size=40000); j = rng.integers(len(S2), size=40000)
        mid = 0.5 * (S0[i] + S2[j])
        ok = consistent(mid, mask[1], org[1])
        out.append(np.concatenate([S0[i][ok], S2[j][ok]], -1)); n += ok.sum()
    pq = np.concatenate(out)[:nsamp]
    p0 = pq[:, :2]; v = 0.5 * (pq[:, 2:] - pq[:, :2])
    return p0, v


def oracle_scene(d, s, rng, nsamp=1000):
    """Exact: joint samples are filtered so that the simulated context reproduces every observed mask."""
    target = nsamp; nsamp = int(nsamp * 2.2)
    P0 = np.zeros((nsamp, sim.NB, 2)); V0 = np.zeros((nsamp, sim.NB, 2))
    for b in range(sim.NB):
        p0, v = posterior_ball(d["cen"][s, :, b], d["mask"][s, :, b], d["org"][s, :, b], rng, nsamp)
        P0[:, b] = p0; V0[:, b] = v
    pos, coll = sim.rollout(P0, V0, sim.T)
    # sanity: posterior samples reproduce the observed context exactly
    ctx_ok = np.ones(nsamp, bool)
    for k in range(sim.K):
        for b in range(sim.NB):
            mk = sim.disc_mask_patch(pos[:, k, b], np.broadcast_to(d["org"][s, k, b], (nsamp, 2)))
            ctx_ok &= (mk == d["mask"][s, k, b][None]).all((-1, -2))
    ctx_ok &= ~coll[:, :sim.K].any(-1)
    frac = ctx_ok.mean()
    assert ctx_ok.sum() >= target, ("too few consistent samples", frac)
    keep = np.flatnonzero(ctx_ok)[:target]
    return pos[keep, sim.K:], P0[keep], V0[keep], frac


def spread(samples):
    """samples (S, H, NB, 2) -> (H,) sqrt trace cov."""
    x = samples.reshape(samples.shape[0], samples.shape[1], -1)
    return np.sqrt(x.var(0).sum(-1))


if __name__ == "__main__":
    import sys, time
    n = int(sys.argv[1]); seed = int(sys.argv[2]); start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    d = dict(np.load(f"out/test_seed{seed}.npz"))
    rng = np.random.default_rng(1000 + seed + start)
    out = dict(samples=[], ctxok=[], P0=[], V0=[])
    t = time.time()
    for s in range(start, start + n):
        smp, P0, V0, ok = oracle_scene(d, s, rng)
        out["samples"].append(smp.astype(np.float32)); out["ctxok"].append(ok)
        out["P0"].append(P0.astype(np.float32)); out["V0"].append(V0.astype(np.float32))
    print("time", time.time() - t, "ctx ok min", min(out["ctxok"]))
    S = np.stack(out["samples"])
    sp = np.stack([spread(x) for x in S])
    print("mean oracle spread by h:", np.round(sp.mean(0), 2))
    print("median:", np.round(np.median(sp, 0), 2))
    np.savez_compressed(f"out/oracle_seed{seed}_{start}_{n}.npz", samples=S, ctxok=np.array(out["ctxok"]),
                        P0=np.stack(out["P0"]), V0=np.stack(out["V0"]))
