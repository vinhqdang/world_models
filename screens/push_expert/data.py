"""Env helpers, dataset collection (EXPERT / NOISY) and evaluation-pair construction
for the Meta-World push-v3 kill test. Everything lives in the scratchpad push directory.

Conventions
  obs39 : raw env observation (39-d). Policy reads obs[:3] hand, obs[4:7] puck, obs[-3:] goal.
  s7    : model state  [hand xyz (0:3), gripper (3), puck xyz (4:7)]  = obs39[0:4] ++ obs39[4:7].
  action: [dx, dy, dz, grip] in [-1, 1]. grip = -1 means fingers open (ctrl -1 on r_close).
  rv    : 6-d env random-reset vector [puck x,y,z, goal x,y,z]; the env's reset_model
          places the puck at rv[0:2] and the goal at rv[3:5] (goal z = puck z).
"""
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RESULTS_DIR = os.path.join(HERE, "results")

T_STEPS = 100            # env steps per training episode
BLOCK = 5                # env steps per block
N_TRAIN_EP = 3000
N_DEV_PER_KIND = 100
N_FINAL_PER_KIND = 300
BUDGET = 50              # env steps per evaluation episode
SUCC_HAND = 0.05
SUCC_PUCK = 0.03
MIN_START_GOAL = 0.15    # env rule in reset_model: puck-goal xy distance must be >= 0.15
HAND_LOW = np.array([-0.5, 0.4, 0.05])   # env hand range (hand_low/hand_high of push-v3)
HAND_HIGH = np.array([0.5, 1.0, 0.5])
GRIP_OPEN = -1.0
NPROC = int(os.environ.get("NP","4"))

SPLIT_ID = {"train": 1, "dev": 2, "final": 3, "dev2": 4}
KINDS = ("BASE", "EFFECTOR", "REVERSE")
KIND_ID = {k: i for i, k in enumerate(KINDS)}


def obs7(o39):
    o39 = np.asarray(o39)
    return np.concatenate([o39[0:4], o39[4:7]]).astype(np.float64)


def make_task(tmpl, rv):
    """Build a metaworld Task identical to the template but with our random-reset vector."""
    from metaworld.types import Task

    d = pickle.loads(tmpl.data)
    d["rand_vec"] = np.asarray(rv, dtype=np.float64).copy()
    return Task(env_name=tmpl.env_name, data=pickle.dumps(d))


class PushEnv:
    """One push-v3 env plus expert policy. Not thread-safe; one per process."""

    def __init__(self):
        import metaworld
        from metaworld.policies import SawyerPushV3Policy

        ml = metaworld.MT1("push-v3", seed=0)
        self.env = ml.train_classes["push-v3"]()
        self.tmpl = ml.train_tasks[0]
        self.pol = SawyerPushV3Policy()
        space = self.env._random_reset_space
        self.reset_low = space.low.copy()
        self.reset_high = space.high.copy()

    def reset(self, rv):
        self.env.set_task(make_task(self.tmpl, rv))
        o, _ = self.env.reset()
        return o

    def expert(self, o39, goal=None):
        o = np.array(o39, dtype=np.float64, copy=True)
        if goal is not None:
            o[-3:] = goal
        return np.clip(self.pol.get_action(o), -1, 1).astype(np.float64)

    def step(self, a):
        o, _, _, _, _ = self.env.step(np.asarray(a, dtype=np.float64))
        return o


def sample_rv(rng, pe_bounds):
    """Uniform draw in the env's own random-reset box, rejected until the env's
    start-goal rule holds (the env itself would loop forever on a violating frozen vector)."""
    low, high = pe_bounds
    while True:
        rv = rng.uniform(low, high)
        if np.linalg.norm(rv[:2] - rv[3:5]) >= MIN_START_GOAL:
            return rv


def success_mask(s7_seq, goal7):
    """Boolean per state: hand within 5 cm AND puck within 3 cm of goal (3-d distances)."""
    dh = np.linalg.norm(s7_seq[:, 0:3] - goal7[0:3], axis=-1)
    dp = np.linalg.norm(s7_seq[:, 4:7] - goal7[4:7], axis=-1)
    return (dh <= SUCC_HAND) & (dp <= SUCC_PUCK)


# ----------------------------------------------------------------------------------------
# Training data (EXPERT / NOISY)
# ----------------------------------------------------------------------------------------
def rollout_train(pe, rv, noise_std=None, rng=None):
    o = pe.reset(rv)
    O = [obs7(o)]
    A = []
    for _ in range(T_STEPS):
        a = pe.expert(o)
        if noise_std is not None:
            a = np.clip(a + rng.normal(0.0, 1.0, size=4) * noise_std, -1, 1)
        o = pe.step(a)
        O.append(obs7(o))
        A.append(a)
    return np.asarray(O), np.asarray(A)


_W = None


def _winit():
    global _W
    _W = PushEnv()


def _train_job(job):
    rv, noise_std, seed = job
    rng = None if noise_std is None else np.random.default_rng(seed)
    return rollout_train(_W, rv, noise_std, rng)


def _pool(nproc=NPROC):
    import multiprocessing as mp

    return mp.get_context("spawn").Pool(nproc, initializer=_winit)


def collect_training_data(n=N_TRAIN_EP, nproc=NPROC):
    os.makedirs(DATA_DIR, exist_ok=True)
    base = PushEnv()
    rng = np.random.default_rng(np.random.SeedSequence([SPLIT_ID["train"], 0]))
    rvs = np.stack([sample_rv(rng, (base.reset_low, base.reset_high)) for _ in range(n)])
    t0 = time.time()
    with _pool(nproc) as pool:
        res = pool.map(_train_job, [(rv, None, None) for rv in rvs], chunksize=10)
    O = np.stack([r[0] for r in res])
    A = np.stack([r[1] for r in res])
    np.savez(os.path.join(DATA_DIR, "expert.npz"), obs7=O, act=A, rv=rvs)
    print(f"EXPERT: obs7 {O.shape} act {A.shape} in {time.time() - t0:.1f}s", flush=True)

    # Noise scale from EXPERT actions first (per action coordinate).
    expert_std = A.reshape(-1, 4).std(axis=0)
    noise_std = 1.5 * expert_std
    print("expert action std per coord:", expert_std, "noise std:", noise_std, flush=True)

    jobs = [(rvs[i], noise_std, int(np.random.SeedSequence([SPLIT_ID["train"], 9, i]).generate_state(1)[0]))
            for i in range(n)]
    t0 = time.time()
    with _pool(nproc) as pool:
        res = pool.map(_train_job, jobs, chunksize=10)
    On = np.stack([r[0] for r in res])
    An = np.stack([r[1] for r in res])
    np.savez(os.path.join(DATA_DIR, "noisy.npz"), obs7=On, act=An, rv=rvs, noise_std=noise_std,
             expert_std=expert_std)
    print(f"NOISY: obs7 {On.shape} act {An.shape} in {time.time() - t0:.1f}s", flush=True)


# ----------------------------------------------------------------------------------------
# Evaluation pairs
# ----------------------------------------------------------------------------------------
def _expert_run(pe, rv, n):
    o = pe.reset(rv)
    O7 = [obs7(o)]
    A = []
    for _ in range(n):
        a = pe.expert(o)
        o = pe.step(a)
        O7.append(obs7(o))
        A.append(a)
    return np.asarray(O7), np.asarray(A), o


def _prev_state(O7, t0):
    # true previous block; zero history when t0 == 0
    return O7[t0 - BLOCK] if t0 >= BLOCK else O7[t0]


def _pair_job(job):
    """Returns dict for an accepted pair or None (rejected). All randomness comes from the job."""
    kind = job["kind"]
    rv = job["rv"]
    pe = _W
    if kind == "BASE":
        t0 = job["t0"]
        O7, A, _ = _expert_run(pe, rv, t0 + BLOCK * 5)
        disp = np.linalg.norm(O7[t0 + 25, 4:7] - O7[t0, 4:7])
        if disp < 0.05:
            return None
        return dict(kind=0, t0=t0, start=O7[t0], prev=_prev_state(O7, t0), goal=O7[t0 + 25],
                    ref=A[t0:t0 + 25])

    if kind == "EFFECTOR":
        t0 = job["t0"]
        target = job["target"]
        O7, A, o = _expert_run(pe, rv, t0)
        ref = []
        states = [obs7(o)]
        for _ in range(25):
            hand = o[0:3]
            puck = o[4:7]
            if np.linalg.norm(hand - puck) < 0.04:
                xyz = np.array([0.0, 0.0, 1.0])
            else:
                xyz = np.clip(10.0 * (target - hand), -1, 1)
            a = np.array([xyz[0], xyz[1], xyz[2], GRIP_OPEN], dtype=np.float64)
            ref.append(a)
            o = pe.step(a)
            states.append(obs7(o))
        states = np.asarray(states)
        start = O7[t0]
        hand_moved = np.linalg.norm(states[-1, 0:3] - start[0:3])
        puck_moved = np.linalg.norm(states[-1, 4:7] - start[4:7])
        if hand_moved < 0.08 or puck_moved >= 0.01:
            return None
        return dict(kind=1, t0=t0, start=start, prev=_prev_state(O7, t0), goal=states[-1],
                    ref=np.asarray(ref))

    if kind == "REVERSE":
        u, offset = job["u"], job["offset"]
        O7, _, _ = _expert_run(pe, rv, 60)
        valid = [t for t in range(BLOCK, 61, BLOCK)
                 if np.linalg.norm(O7[t, 4:7] - O7[0, 4:7]) >= 0.05]
        if not valid:
            return None
        t0 = valid[min(int(u * len(valid)), len(valid) - 1)]
        O7, _, o = _expert_run(pe, rv, t0)            # env now at t0
        disp_e = O7[t0, 4:7] - O7[0, 4:7]
        d_hat = disp_e[:2] / np.linalg.norm(disp_e[:2])
        puck_now = O7[t0, 4:7]
        tgt_xy = puck_now[:2] - offset * d_hat
        target = np.array([tgt_xy[0], tgt_xy[1], puck_now[2]])
        ref = []
        states = [obs7(o)]
        for _ in range(25):
            a = pe.expert(o, goal=target)
            ref.append(a)
            o = pe.step(a)
            states.append(obs7(o))
        states = np.asarray(states)
        disp = states[-1, 4:7] - states[0, 4:7]
        dn = np.linalg.norm(disp[:2])
        if np.linalg.norm(disp) < 0.05:
            return None
        cos = float(disp[:2] @ d_hat) / max(dn, 1e-9)
        if cos > -0.7:
            return None
        return dict(kind=2, t0=t0, start=O7[t0], prev=_prev_state(O7, t0), goal=states[-1],
                    ref=np.asarray(ref))
    raise ValueError(kind)


def _make_candidate(kind, rng, bounds):
    rv = sample_rv(rng, bounds)
    if kind == "BASE":
        return dict(kind="BASE", rv=rv, t0=int(5 * rng.integers(0, 13)))
    if kind == "EFFECTOR":
        return dict(kind="EFFECTOR", rv=rv, t0=int(5 * rng.integers(0, 13)),
                    target=rng.uniform(HAND_LOW, HAND_HIGH))
    if kind == "REVERSE":
        return dict(kind="REVERSE", rv=rv, u=float(rng.uniform()), offset=float(rng.uniform(0.06, 0.12)))
    raise ValueError(kind)


def build_pairs(split, n_per_kind, nproc=NPROC, batch=64):
    base = PushEnv()
    bounds = (base.reset_low, base.reset_high)
    del base
    rows = {k: [] for k in ("rv", "t0", "kind", "start", "prev", "goal", "ref")}
    stats = {}
    with _pool(nproc) as pool:
        for kind in KINDS:
            rng = np.random.default_rng(np.random.SeedSequence([SPLIT_ID[split], KIND_ID[kind]]))
            acc = []
            tried = 0
            while len(acc) < n_per_kind:
                cands = [_make_candidate(kind, rng, bounds) for _ in range(batch)]
                tried += len(cands)
                for c, r in zip(cands, pool.map(_pair_job, cands)):
                    if r is not None and len(acc) < n_per_kind:
                        acc.append((c["rv"], r))
            stats[kind] = (len(acc), tried)
            for rv, r in acc:
                rows["rv"].append(rv)
                rows["t0"].append(r["t0"])
                rows["kind"].append(KIND_ID[kind])
                rows["start"].append(r["start"])
                rows["prev"].append(r["prev"])
                rows["goal"].append(r["goal"])
                rows["ref"].append(r["ref"])
    out = {k: np.asarray(v) for k, v in rows.items()}
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez(os.path.join(DATA_DIR, f"pairs_{split}.npz"), **out)
    print(f"pairs[{split}]: " + ", ".join(f"{k}: {a}/{t} tried" for k, (a, t) in stats.items()), flush=True)
    return out


def load_pairs(split):
    z = np.load(os.path.join(DATA_DIR, f"pairs_{split}.npz"))
    return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------------------
# Evaluation execution (worker side)
# ----------------------------------------------------------------------------------------
def _exec_job(job):
    """Reset to the pair's task, run the noiseless expert t0 steps, then the given actions.
    Returns all s7 states of the episode (length t0 + len(actions) + 1)."""
    rv, t0, actions = job
    pe = _W
    o = pe.reset(rv)
    O7 = [obs7(o)]
    for _ in range(t0):
        o = pe.step(pe.expert(o))
        O7.append(obs7(o))
    for a in actions:
        o = pe.step(a)
        O7.append(obs7(o))
    return np.asarray(O7)


def run_exec(pool, rvs, t0s, action_lists):
    jobs = [(rvs[i], int(t0s[i]), np.asarray(action_lists[i]).reshape(-1, 4)) for i in range(len(rvs))]
    return pool.map(_exec_job, jobs, chunksize=4)


if __name__ == "__main__":
    what = sys.argv[1:] or ["train", "pairs"]
    if "train" in what:
        collect_training_data()
    if "pairs" in what:
        build_pairs("dev", N_DEV_PER_KIND)
        build_pairs("final", N_FINAL_PER_KIND)
