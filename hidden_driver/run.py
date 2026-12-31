"""Run arms on one world and write one JSON per arm.

    python run.py --shape linear --strength 1.0 --seed 901 --arms base ssm_joint --out <folder>

Output: <out>/<shape>_s<strength>_<seed>_<arm>.json holding the authors' pc.score fields plus err_in, err_out,
seconds and, for the state-space arms, the fitted parameters and log-likelihood. Existing files are skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import arms

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "results"


def out_path(out: Path, shape: str, strength: float, seed: int, arm: str) -> Path:
    return out / f"{shape}_s{strength}_{seed}_{arm}.json"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--shape", choices=["linear", "stiction"], required=True)
    p.add_argument("--strength", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arms", nargs="*", default=list(arms.ARMS), choices=list(arms.ARMS))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for arm in a.arms:
        f = out_path(out, a.shape, a.strength, a.seed, arm)
        if f.exists():
            continue
        rec = arms.timed_fit_score(arm, a.shape, a.strength, a.seed)
        f.write_text(json.dumps(rec))
        print(arm, round(rec["err_in"], 3), round(rec["err_out"], 3), rec["seconds"], flush=True)


if __name__ == "__main__":
    main()
