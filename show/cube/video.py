"""Ordinary video of the cube world made by the scripted controllers that come with the benchmark. One frame per 5 control steps.
usage: video.py OUT PART EPISODES plan|markov. Saves frames (encoded later), qpos, qvel and actions; no labels are used by any method."""
import os, sys; os.environ.setdefault("MUJOCO_GL", "egl")
import time, numpy as np
from stable_worldmodel.envs.ogbench.cube_env import CubeEnv
from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle
from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle
def make(render=True):
    e = CubeEnv(env_type="single", ob_type="states", width=224, height=224, visualize_info=False, terminate_at_goal=False, mode="data_collection"); e.reset(seed=0); return e
def sample(e, r):
    for k in ("start_position", "start_yaw", "goal_position", "goal_yaw"): e.variation_space["cube"][k].sample()
if __name__ == "__main__":
    out, part, n, kind = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; np.random.seed(7000+part); r = np.random.default_rng(7000+part); e = make(); F, Q, V, A, EP = [], [], [], [], []; t0 = time.time()
    ag = CubePlanOracle(env=e, noise=.1, noise_smoothing=.5) if kind == "plan" else CubeMarkovOracle(env=e, min_norm=.4)
    for ep in range(n):
        ob, info = e.reset(seed=int(r.integers(1 << 30)), options={"variation": ["cube.start_position", "cube.start_yaw", "cube.goal_position", "cube.goal_yaw", "agent.ee_start_position"]}); ag.reset(ob, info); xi = r.uniform(0, .1)
        for t in range(200):
            if t % 5 == 0: F.append(e.render().copy()); Q.append(e._data.qpos.copy()); V.append(e._data.qvel.copy()); EP.append(ep+1000*part)
            a = np.array(ag.select_action(ob, info)); a = np.clip(a+(r.normal(size=5)*[xi, xi, xi, xi*3, xi*10] if kind == "markov" else 0), -1, 1); A.append(a); ob, _, _, _, info = e.step(a)
            if ag.done:
                for k in ("goal_position", "goal_yaw"): e.variation_space["cube"][k].sample()
                ob, info = e.set_new_target(p_stack=0.); ag.reset(ob, info)
    np.savez(f"{out}/{kind}{part}.npz", f=np.array(F), q=np.array(Q), v=np.array(V), a=np.array(A).reshape(-1, 25), e=np.array(EP)); q = np.array(Q)
    print(kind, part, "frames", len(F), "seconds", round(time.time()-t0), "cube range", q[:, -7:-4].min(0).round(2), q[:, -7:-4].max(0).round(2), "lifted share", (q[:, -5] > .03).mean().round(2), "action mean", np.array(A).mean(0).round(2), "sd", np.array(A).std(0).round(2), flush=True)
