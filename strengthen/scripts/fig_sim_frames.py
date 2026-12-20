"""Illustrative figure: frames of the dm_control cells with counterfactual replays (not a result; no claim depends on it).

For one reset state H of each task, two units share H but differ in the hidden physics xi (drawn as in w42_dm.py: MD cells,
link mass and inertia x exp(U[-.5,.5]), damping x exp(U[-1,1])). From the saved state, each unit is replayed under two
constant commands x and x' (the same replay as in w42_dm.py), and the fingertip path is projected into the rendered frame.
Reacher uses the R-NL horizon (50 control steps), finger the F-MD horizon (10 steps).

usage: MUJOCO_GL=egl python3 strengthen/scripts/fig_sim_frames.py   -> paper_sc/figs/results/fig0_sim_frames.pdf
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from dm_control import suite  # noqa: E402
from dm_control.mujoco.engine import Camera  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper_sc", "figs", "results")
W = H_PX = 480
COL = {"x": "#0072B2", "x'": "#D55E00"}          # Okabe-Ito blue / vermillion


class Task:
    def __init__(self, name, task, links, dofs, ksteps, cam, tip, seed):
        self.env = suite.load(name, task, task_kwargs={"random": 0})
        self.p = self.env.physics
        self.m = self.p.model
        self.name, self.links, self.dofs, self.k, self.cam, self.tip = name, links, dofs, ksteps, cam, tip
        self.nsub = self.env._n_sub_steps
        self.nom = dict(mass=self.m.body_mass.copy(), inertia=self.m.body_inertia.copy(), damping=self.m.dof_damping.copy())
        self.seed = seed

    def tip_pos(self):
        d = self.p.named.data
        return np.array(d.xpos["finger"]) if self.name == "reacher" else np.array(d.geom_xpos["fingertip"])

    def set_xi(self, f, g):
        m = self.m
        m.body_mass[:] = self.nom["mass"]; m.body_inertia[:] = self.nom["inertia"]; m.dof_damping[:] = self.nom["damping"]
        for li, bodies in enumerate(self.links):
            for b in bodies:
                bid = m.name2id(b, "body"); m.body_mass[bid] *= f[li]; m.body_inertia[bid] *= f[li]
        for k, dn in enumerate(self.dofs):
            m.dof_damping[m.name2id(dn, "joint")] *= g[k]

    def reset(self):
        self.set_xi(np.ones(2), np.ones(2))
        self.env.task._random = np.random.RandomState(self.seed)
        self.env.reset()
        return self.p.get_state().copy()

    def render(self):
        return self.p.render(H_PX, W, camera_id=self.cam)

    def project(self, pts):
        M = Camera(self.p, H_PX, W, camera_id=self.cam).matrix
        P = np.c_[pts, np.ones(len(pts))] @ M.T
        return P[:, :2] / P[:, 2:3]

    def replay(self, st, x):
        self.p.set_state(st); self.p.forward()
        self.p.set_control(np.clip(x, -1, 1))
        path = [self.tip_pos()]
        for _ in range(self.k):
            self.p.step(self.nsub); path.append(self.tip_pos())
        return np.array(path), self.render()


def panel(axs, T, units, cmds, title):
    st = T.reset()
    start = T.render()
    paths, ends = {}, {}
    for u, (f, g) in units.items():
        T.set_xi(f, g)
        for c, x in cmds.items():
            paths[u, c], ends[u, c] = T.replay(st, np.asarray(x))
    T.set_xi(*units["unit 1"]); T.p.set_state(st); T.p.forward()
    M_pts = {key: T.project(v) for key, v in paths.items()}
    axs[0].imshow(start)
    for (u, c), q in M_pts.items():
        axs[0].plot(q[:, 0], q[:, 1], color=COL[c], lw=1.6, ls="-" if u == "unit 1" else (0, (3, 2)))
        axs[0].plot(q[-1, 0], q[-1, 1], marker="o" if u == "unit 1" else "s", ms=5, mfc=COL[c], mec="white", mew=0.8)
    axs[0].set_title(f"{title}: shared start $H$", fontsize=8)
    for j, (u, c) in enumerate([("unit 1", "x'"), ("unit 2", "x'")]):
        axs[j + 1].imshow(ends[u, c])
        axs[j + 1].set_title(f"{u}, command $x'$, end", fontsize=8)
    for a in axs:
        if T.name == "reacher":
            a.set_xlim(25, 455); a.set_ylim(455, 25)
        else:
            a.set_xlim(0, 480); a.set_ylim(360, 20)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.4)


def main():
    reacher = Task("reacher", "hard", [["arm"], ["hand", "finger"]], ["shoulder", "wrist"], 50, 0, "finger", seed=3)
    finger = Task("finger", "turn_hard", [["proximal"], ["distal"]], ["proximal", "distal"], 10, 0, "fingertip", seed=5)
    units = {"unit 1": (np.exp([-0.4, -0.4]), np.exp([-0.8, -0.8])), "unit 2": (np.exp([0.4, 0.4]), np.exp([0.8, 0.8]))}
    fig, axs = plt.subplots(2, 3, figsize=(6.6, 4.3))
    panel(axs[0], reacher, units, {"x": [0.9, -0.6], "x'": [-0.9, 0.6]}, "reacher")
    panel(axs[1], finger, units, {"x": [0.9, -0.9], "x'": [-0.9, 0.9]}, "finger")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL["x"], lw=1.6, label="command $x$"), Line2D([], [], color=COL["x'"], lw=1.6, label="command $x'$"),
         Line2D([], [], color="0.3", lw=1.6, label="unit 1 (light, little damping)"),
         Line2D([], [], color="0.3", lw=1.6, ls=(0, (3, 2)), label="unit 2 (heavy, damped)")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=7, frameon=False, handlelength=2.2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.07, wspace=0.03, hspace=0.12)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "fig0_sim_frames.pdf"), dpi=300)
    fig.savefig(os.path.join(OUT, "fig0_sim_frames.png"), dpi=150)


if __name__ == "__main__":
    main()
