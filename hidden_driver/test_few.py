"""Tests for the few-random-carts experiment. Run: python -m pytest -q test_few.py"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import arms  # noqa: E402
import few  # noqa: E402

pc = arms.pc
DEV_SEED = 901


@pytest.fixture(scope="module")
def world():
    return arms.make_world("linear", 1.0, DEV_SEED)


@pytest.fixture(scope="module")
def rw(world):
    return arms.randomised_world(world, few.N_MAX, DEV_SEED)


def _hide(obj, future: bool = True):
    """Copy of a world with the hidden arrays (wind, true velocity) and, optionally, everything from ORIGIN on set
    to NaN. The push plan of the window is kept by the caller, since predict reads it."""
    out = copy.deepcopy(obj)
    out.wind[:] = np.nan
    out.v[:] = np.nan
    if future:
        out.dx[:, pc.ORIGIN:] = np.nan
        out.vmeas[:, pc.ORIGIN:] = np.nan
        out.push[:, pc.ORIGIN:] = np.nan
    return out


# ----------------------------------------------------------------------------------------- nested carts
def test_random_carts_are_nested_and_the_rest_of_the_log_is_untouched(world, rw):
    for n in few.N_VALUES:
        v = arms._view(rw, n)
        assert v.dx.shape == (n, pc.STEPS)
        assert np.array_equal(v.dx, rw.dx[:n])
        assert np.array_equal(v.push, rw.push[:n])
        assert np.array_equal(v.vmeas, rw.vmeas[:n])
    assert np.array_equal(rw.push[few.N_MAX:], world.push[few.N_MAX:])
    assert np.array_equal(rw.dx[few.N_MAX:], world.dx[few.N_MAX:])
    assert not np.array_equal(rw.push[:few.N_MAX], world.push[:few.N_MAX])


def test_randomised_world_has_six_carts_pushed_at_random(rw):
    assert rw.push.shape == (pc.CARTS, pc.STEPS)


# ----------------------------------------------------------------------------------------- hidden data
def test_lin_and_linres_ignore_hidden_arrays_and_future(world, rw):
    plan = world.plan("steady_30")
    hw, hr = _hide(world), _hide(rw)
    for n in few.N_VALUES:
        a = few.fit_lin(rw, n).predict(world, plan)
        b = few.fit_lin(hr, n).predict(hw, plan)
        assert np.array_equal(a, b) and np.all(np.isfinite(b)), n
        a = few.fit_linres(world, rw, n).predict(world, plan)
        b = few.fit_linres(hw, hr, n).predict(hw, plan)
        assert np.array_equal(a, b) and np.all(np.isfinite(b)), n


def test_short_step_nets_ignore_hidden_arrays_and_future(world, rw):
    plan = world.plan("light_15")
    hw, hr = _hide(world), _hide(rw)
    for n in (1, 3):
        a = few.fit_bal(world, rw, n, DEV_SEED, steps=20).predict(world, plan)
        b = few.fit_bal(hw, hr, n, DEV_SEED, steps=20).predict(hw, plan)
        assert np.all(np.isfinite(b)), n
        assert np.allclose(a, b, rtol=0, atol=1e-12), n
        a = few.fit_only(rw, n, DEV_SEED, steps=20).predict(world, plan)
        b = few.fit_only(hr, n, DEV_SEED, steps=20).predict(hw, plan)
        assert np.allclose(a, b, rtol=0, atol=1e-12), n


def test_finetune_ignores_hidden_arrays_and_future(world, rw):
    plan = world.plan("light_15")
    hw, hr = _hide(world), _hide(rw)
    base_a = pc.build(arms.BASE_NAME, DEV_SEED)
    base_a.steps = 20
    base_a.fit(world)
    base_b = pc.build(arms.BASE_NAME, DEV_SEED)
    base_b.steps = 20
    base_b.fit(hw)
    a = few.fit_ft(base_a, rw, 2, DEV_SEED, steps=20).predict(world, plan)
    b = few.fit_ft(base_b, hr, 2, DEV_SEED, steps=20).predict(hw, plan)
    assert np.all(np.isfinite(b))
    assert np.allclose(a, b, rtol=0, atol=1e-12)


# ----------------------------------------------------------------------------------------- least squares
def test_lin_features_put_the_current_push_first_and_five_lags(world):
    X, y = few.lin_design(world.dx[:3], world.push[:3])
    assert X.shape == ((pc.ORIGIN - 6) * 3, 1 + 2 * few.LIN_LAGS + 1)
    assert np.array_equal(X[:3, 0], world.push[:3, 6])
    assert np.array_equal(X[:, -1], np.ones(len(X)))
    assert np.array_equal(y[:3], world.dx[:3, 6])


def test_linres_recovers_the_push_coefficient_on_a_linear_world_without_wind():
    """Synthetic linear world, no wind: dx_t = 2 push_t + AR terms + noise, the same law in the log and in the
    random carts. The refitted push coefficient must recover 2, and every other coefficient must be the log's."""
    rng = np.random.default_rng(5)
    carts, steps = pc.CARTS, pc.ORIGIN + pc.HORIZON

    def world_like(n_carts):
        push = np.where(rng.random((n_carts, steps)) < 0.3, rng.uniform(0.1, 0.6, (n_carts, steps)), 0.0)
        dx = np.zeros((n_carts, steps))
        for t in range(1, steps):
            dx[:, t] = 2.0 * push[:, t] + 0.4 * dx[:, t - 1] + 0.2 * push[:, t - 1] \
                + rng.normal(0, 0.02, n_carts)
        return SimpleNamespace(dx=dx, push=push, vmeas=dx.copy(), wind=np.zeros_like(dx))

    log = world_like(carts)
    rnd = world_like(few.N_MAX)
    model = few.fit_linres(log, rnd, few.N_MAX)
    assert abs(model.coef[0] - 2.0) < 0.02
    X, y = few.lin_design(log.dx[few.N_MAX:], log.push[few.N_MAX:])
    full = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(model.coef[1:], full[1:], atol=1e-12)


def test_linres_keeps_log_coefficients_and_refits_only_the_push_coefficient(world, rw):
    n = 2
    X, y = few.lin_design(world.dx[n:], world.push[n:])
    log_coef = np.linalg.lstsq(X, y, rcond=None)[0]
    model = few.fit_linres(world, rw, n)
    assert np.array_equal(model.coef[1:], log_coef[1:])
    assert model.coef[0] != log_coef[0]


def test_fit_lin_uses_the_random_carts_only(world, rw):
    """The least squares on n random carts equals the least squares on those rows alone."""
    v = arms._view(rw, 3)
    X, y = few.lin_design(v.dx, v.push)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(few.fit_lin(rw, 3).coef, coef, rtol=0, atol=1e-12)


# ----------------------------------------------------------------------------------------- summary
def _arm_values():
    """Every arm at a fixed value, enough to exercise the summary and the rule."""
    rec = {"base": {"err_in": 1.5, "err_out": 2.0}}
    for fam in few.FAMILIES:
        for n in few.N_VALUES:
            rec[f"{fam}_{n}"] = {"err_in": 0.8, "err_out": 0.9}
    return rec


def _write_worlds(folder: Path, skip=(), simple_n2=None):
    folder.mkdir(parents=True, exist_ok=True)
    for shape in few.SHAPES:
        for strength in few.STRENGTHS:
            for seed in few.SEEDS:
                if (shape, strength, seed) in skip:
                    continue
                rec = _arm_values()
                if simple_n2 and shape in simple_n2:
                    for fam in few.FAMILIES:
                        rec[f"{fam}_2"] = {"err_in": simple_n2[shape], "err_out": 1.0}
                (folder / few.world_name(shape, strength, seed)).write_text(json.dumps(rec))


def test_summary_refuses_when_a_world_is_missing(tmp_path):
    res, out = tmp_path / "res", tmp_path / "out"
    _write_worlds(res, skip={("stiction", 1.5, 305)})
    assert few.summarise(res, out) == 2
    assert not (out / "few_decision.txt").exists()
    assert not (out / "few_results.csv").exists()


def test_summary_refuses_when_a_world_lacks_an_arm(tmp_path):
    res, out = tmp_path / "res", tmp_path / "out"
    _write_worlds(res)
    f = res / few.world_name("linear", 0.5, 301)
    rec = json.loads(f.read_text())
    del rec["linres_6"]
    f.write_text(json.dumps(rec))
    assert few.summarise(res, out) == 2
    assert not (out / "few_decision.txt").exists()


def test_summary_keeps_the_direction_open_when_best_simple_arm_at_two_is_at_least_half(tmp_path):
    res, out = tmp_path / "res", tmp_path / "out"
    _write_worlds(res)
    assert few.summarise(res, out) == 0
    text = (out / "few_decision.txt").read_text()
    assert "stays open" in text and "dropped" not in text
    rows = (out / "few_results.csv").read_text().splitlines()
    assert rows[0].startswith("shape,arm,family,n,")
    assert len(rows) == 1 + len(few.SHAPES) * (1 + len(few.FAMILIES) * len(few.N_VALUES))


def test_summary_drops_the_direction_when_one_shape_is_below_half(tmp_path):
    res, out = tmp_path / "res", tmp_path / "out"
    _write_worlds(res, simple_n2={"stiction": 0.3})
    assert few.summarise(res, out) == 1
    text = (out / "few_decision.txt").read_text()
    assert "the direction is dropped" in text and "stiction" in text


def test_existing_world_file_is_skipped(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / few.world_name("linear", 1.0, DEV_SEED)).write_text("{}")

    def boom(*a, **k):
        raise AssertionError("run_world must not be called for an existing file")

    monkeypatch.setattr(few, "run_world", boom)
    assert few.main(["--shape", "linear", "--strength", "1.0", "--seed", str(DEV_SEED), "--out", str(out)]) == 0
