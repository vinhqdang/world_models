"""Fast checks for the flip-test scenes, sets and metric."""
import torch

import scenes as S
from run import pair_metrics


def _draw(task, n, seed, kind='nat'):
    g = torch.Generator().manual_seed(seed)
    return S.nuisance(task, n, g), S.sample_m(task, n, kind, g), g


def test_frame0_identical_across_outcomes():
    for t in range(3):
        p, m, _ = _draw(t, 64, 1)
        a, b = S.render(t, p, m, m > 0), S.render(t, p, m, m <= 0)
        assert torch.equal(a[:, 0], b[:, 0]), S.NAMES[t]
        assert not torch.equal(a[:, 1:], b[:, 1:]), S.NAMES[t]


def test_pair_frame0_small_but_nonzero():
    for t in range(3):
        p, a, _ = _draw(t, 64, 2, 'test')
        plus, minus = S.render(t, p, a, a > 0), S.render(t, p, -a, -a > 0)
        d0 = (plus[:, 0] - minus[:, 0]).pow(2).mean((1, 2, 3))
        assert bool((d0 > 0).all()), S.NAMES[t]
        assert float(d0.mean()) < 0.01, (S.NAMES[t], float(d0.mean()))


def test_futures_differ_for_all_tasks_and_test_margins():
    for t in range(3):
        p, a, _ = _draw(t, 200, 3, 'test')
        for m in (a, -a):   # outcome True vs False for the same margin
            v1 = S.render(t, p, m, m > 0)[:, 1:]
            v0 = S.render(t, p, m, m <= 0)[:, 1:]
            d = (v1 - v0).pow(2).mean((1, 2, 3, 4))
            assert float(d.min()) > 2e-4, (S.NAMES[t], float(d.min()))   # smallest seen: ~9e-4 (gap, small ball)


def _blends(vt, va, w):
    return w * vt + (1 - w) * va


def test_metric_perfect_swapped_blends():
    vt, va, oc, tk = S.test_pairs(20, seed=0)
    vt, va = vt.float() / 255, va.float() / 255
    acc = lambda pred: pair_metrics(pred, vt, va, oc, tk)[0]['mean_pair_acc']
    assert acc(vt) == 1.0
    assert acc(va) == 0.0
    assert acc(_blends(vt, va, 0.5)) == 0.0
    assert acc(_blends(vt, va, 0.8)) == 1.0


def test_c_pairs_are_matched():
    b = S.build('C', 300, 3)
    pi, m, oc, tk = b['pair_index'], b['m'], b['outcome'], b['task']
    idx = torch.nonzero(pi >= 0).flatten()
    assert torch.equal(pi[pi[idx]], idx)                    # partner of partner is self
    assert bool((tk[pi[idx]] == tk[idx]).all())
    assert bool((m[pi[idx]] == -m[idx]).all())
    assert bool((oc[pi[idx]] != oc[idx]).all())
    for i in idx.tolist():
        j, t = int(pi[i]), int(tk[i])
        first = int((tk == t).nonzero()[0])
        li, lj = i - first, j - first
        nuis = b['nuis'][t]
        for k in nuis:                                      # identical nuisance for both members
            assert torch.equal(nuis[k][li], nuis[k][lj]), k
        re = S.render(t, {k: v[li:li + 1] for k, v in nuis.items()}, m[i:i + 1], oc[i:i + 1])
        assert torch.equal((re[0] * 255).round().to(torch.uint8), b['video'][i]), i
        if i > 40:
            break


def test_condition_shares_of_near_margins():
    share = {}
    for c in 'PBCG':
        b = S.build(c, 900, 4)
        share[c] = float((b['m'].abs() < 0.25).float().mean())
    nat_share = (0.25 + 2 * (0.25 / 0.6)) / 3   # natural |m|<0.25 share: 0.25 for edge, 0.4167 for gap and seesaw
    assert share['G'] == 0.0
    assert abs(share['P'] - nat_share) < 0.04, share
    assert abs(share['B'] - (0.5 + 0.5 * nat_share)) < 0.04, share
    assert abs(share['C'] - (0.5 + 0.5 * nat_share)) < 0.04, share


def test_train_set_reproducible():
    a = S.make_set('B', 200, 5)
    b = S.make_set('B', 200, 5)
    c = S.make_set('B', 200, 6)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.equal(a[0], c[0])


def test_train_and_test_scenes_disjoint():
    vid, _, _ = S.make_set('P', 300, 0)
    vt, _, _, _ = S.test_pairs(150, seed=0)
    rows = lambda x: {r.numpy().tobytes() for r in x[:, 0].reshape(x.shape[0], -1)}
    assert not (rows(vid) & rows(vt))


def test_margin_sign_from_geometry_matches_outcome():
    for t in range(3):
        p, _, g = _draw(t, 500, 7)
        for kind in ('nat', 'far', 'near'):
            m = S.sample_m(t, 500, kind, g)
            mg = S.margin(t, p, m)
            assert torch.equal(mg > 0, m > 0), (S.NAMES[t], kind)
            assert float((mg - m).abs().max()) < 1e-5, (S.NAMES[t], kind)


def test_seesaw_distances_inside_window():
    p, _, g = _draw(2, 500, 8)
    for mv in (0.6, -0.6, 0.15, -0.05):
        m = torch.full((500,), mv)
        d = S._geo_seesaw({k: v.reshape(-1, 1, 1) for k, v in p.items() if k not in ('col', 'mirror')},
                          m.reshape(-1, 1, 1))
        for key in ('d1', 'd2'):
            assert float(d[key].min()) >= 3 - 1e-4 and float(d[key].max()) <= 12.5 + 1e-4, (mv, key)
