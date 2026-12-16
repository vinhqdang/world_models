"""E2-G2: MuJoCo planar ball in an arena with a fixed ramp, side view, orthographic camera, 64 px RGB (EGL).
Froude-consistent scaling of the simulator: lengths x lam, timestep and solref time constant x sqrt(lam), solimp width
x lam (DESIGN_G2.md 6.2). Positions are returned in dimensionless units (ball radius 1, origin at the bottom-left
arena corner) so that the G2 models of models_g2.py can be reused unchanged."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco

G = 9.81
R0 = 0.05
IMG = 96


def xml(lam, W, Hb, froude=True, e_damp=0.15, extent_r=21.0, spin=True):
    r = R0 * lam
    sl = np.sqrt(lam) if froude else 1.0
    wl = lam if froude else 1.0
    tc = 0.01 * sl
    ts = 0.002 * sl
    w, h = W * r, Hb * r
    ramp_len, ang = 5.0 * r, np.deg2rad(25)
    # ramp: thin box resting on the floor against the right wall
    rx = w - 0.5 * ramp_len * np.cos(ang)
    rz = 0.5 * ramp_len * np.sin(ang)
    th = 0.2 * r
    E = extent_r * r   # orthographic vertical extent (m) at the mid zoom; overridden per camera below
    return f"""<mujoco><option timestep="{ts}" gravity="0 0 -{G}"/>
<visual><quality offsamples="8"/><headlight ambient="0.6 0.6 0.6" diffuse="0.3 0.3 0.3"/></visual>
<default><geom solref="{tc} {e_damp}" solimp="0.9 0.95 {0.001*wl} 0.5 2" friction="0.5 0 0"/></default>
<worldbody>
<camera name="c" pos="{w/2} {-10*r} {h/2}" xyaxes="1 0 0 0 0 1" projection="orthographic" fovy="{E}"/>
<geom type="box" pos="{w/2} 0 {-r}" size="{w/2+2*r} {2*r} {r}" rgba=".55 .55 .55 1"/>
<geom type="box" pos="{-r} 0 {h/2}" size="{r} {2*r} {h/2+2*r}" rgba=".2 .7 .2 1"/>
<geom type="box" pos="{w+r} 0 {h/2}" size="{r} {2*r} {h/2+2*r}" rgba=".2 .7 .2 1"/>
<geom type="box" pos="{w/2} 0 {h+r}" size="{w/2+2*r} {2*r} {r}" rgba=".2 .7 .2 1"/>
<geom type="box" pos="{rx} 0 {rz}" size="{ramp_len/2} {r} {th}" euler="0 {np.rad2deg(ang)} 0" rgba=".2 .3 .8 1"/>
<body name="ball" pos="{w/2} 0 {h/2}"><joint name="x" type="slide" axis="1 0 0"/><joint name="z" type="slide" axis="0 0 1"/>
{'<joint name="ry" type="hinge" axis="0 1 0"/>' if spin else ''}<geom type="sphere" size="{r}" rgba="1 0 0 1" density="1000"/></body>
</worldbody></mujoco>"""


class Episode:
    def __init__(s, lam, W, Hb, froude=True, spin=True):
        s.lam, s.W, s.Hb = lam, W, Hb
        s.m = mujoco.MjModel.from_xml_string(xml(lam, W, Hb, froude, spin=spin))
        s.nq = s.m.nq
        s.d = mujoco.MjData(s.m)
        s.r = R0 * lam

    def run(s, p0, v0, f, n_frames, act):
        """p0, v0 dimensionless; f fps; act (n_frames, 2) dimensionless impulses after each frame. Returns (n_frames, 2)."""
        Tsec = np.sqrt(s.r / G)
        s.d.qpos[:] = [p0[0] * s.r, p0[1] * s.r, 0][:s.nq]
        s.d.qpos[0] -= s.W * s.r / 2; s.d.qpos[1] -= s.Hb * s.r / 2   # body origin is at the arena centre
        s.d.qvel[:] = [v0[0] * s.r / Tsec, v0[1] * s.r / Tsec, 0][:s.nq]
        mujoco.mj_forward(s.m, s.d)
        dt_frame = 1.0 / f
        n_sub = max(1, int(np.ceil(dt_frame / s.m.opt.timestep - 1e-9)))
        s.m.opt.timestep = dt_frame / n_sub
        out = np.zeros((n_frames, 2))
        for k in range(n_frames):
            out[k] = s.pos()
            if k == n_frames - 1:
                break
            s.d.qvel[:2] += act[k] * s.r / Tsec
            mujoco.mj_step(s.m, s.d, nstep=n_sub)
        return out

    def pos(s):
        x = s.d.qpos[0] + s.W * s.r / 2
        z = s.d.qpos[1] + s.Hb * s.r / 2
        return np.array([x / s.r, z / s.r])


def render_track(ep, traj, extent_m, renderer):
    """Render the dimensionless trajectory traj (F,2) with an orthographic camera of vertical extent extent_m (m) centred
    on the arena; returns tracked centroids (F,2) px (y down), radii (F,), true px positions (F,2), r_px."""
    m, d = ep.m, ep.d
    cam = m.camera("c")
    m.cam_fovy[cam.id] = extent_m
    r_px = IMG * ep.r / extent_m
    cen, rad = np.zeros_like(traj), np.zeros(len(traj))
    for k, p in enumerate(traj):
        d.qpos[:2] = [p[0] * ep.r - ep.W * ep.r / 2, p[1] * ep.r - ep.Hb * ep.r / 2]
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, "c")
        img = renderer.render().astype(np.float32) / 255.0
        w = np.clip((img[..., 0] - np.maximum(img[..., 1], img[..., 2]) - 0.15) / 0.5, 0, 1)
        ys, xs = np.mgrid[0:IMG, 0:IMG] + 0.5
        cen[k] = [(w * xs).sum() / w.sum(), (w * ys).sum() / w.sum()]
        rad[k] = np.sqrt(w.sum() / np.pi)
    # true projection: arena centre at the image centre
    tx = IMG / 2 + (traj[:, 0] - ep.W / 2) * r_px
    ty = IMG / 2 - (traj[:, 1] - ep.Hb / 2) * r_px
    return cen, rad, np.stack([tx, ty], -1), r_px
