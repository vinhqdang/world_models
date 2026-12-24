"""Validity checks V1-V3. Prints numbers, writes OUT/checks.json, saves a few comparison images to OUT.

V1 simulator vs recorded trajectories and video frames (with action-alignment negative controls)
V2 one-step predicted latents vs true next latents (compared with the current latent)
V3 block-position probe on held-out encoded frames
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402


def v1(args, tab, idx, test_eps_global):
    res = {}
    rng = np.random.default_rng(1)
    eps = sorted(rng.choice(len(idx), 150, replace=False).tolist())
    env = C.make_env()
    H = 25  # 5 model steps = 25 env steps
    errs, errs_shift, errs_scale = [], [], []
    for ep in eps:
        st, ac = C.episode_arrays(tab, idx, ep)
        L = len(st)
        for t in range(0, L - H - 1, 5):
            tr = C.sim_run(env, st[t], ac[t:t + H])
            errs.append(np.linalg.norm(tr[-1, 2:4] - st[t + H, 2:4]))
            # negative control 1: actions shifted by one env step
            tr1 = C.sim_run(env, st[t], ac[t + 1:t + 1 + H])
            errs_shift.append(np.linalg.norm(tr1[-1, 2:4] - st[t + H, 2:4]))
            # negative control 2: actions in px instead of env units (x100)
            tr2 = C.sim_run(env, st[t], ac[t:t + H] * 100)
            errs_scale.append(np.linalg.norm(tr2[-1, 2:4] - st[t + H, 2:4]))
    errs, errs_shift, errs_scale = map(np.array, (errs, errs_shift, errs_scale))
    res["starts"] = int(len(errs)); res["episodes"] = len(eps)
    res["block_err_5model_steps_px_median"] = float(np.median(errs))
    res["block_err_5model_steps_px_p95"] = float(np.percentile(errs, 95))
    res["block_err_5model_steps_px_max"] = float(errs.max())
    res["neg_control_action_shift_1step_median_px"] = float(np.median(errs_shift))
    res["neg_control_action_x100_median_px"] = float(np.median(errs_scale))
    # full-trajectory agreement (whole episodes from frame 0)
    full = []
    for ep in eps[:50]:
        st, ac = C.episode_arrays(tab, idx, ep)
        tr = C.sim_run(env, st[0], ac[:-1])
        full.append(np.linalg.norm(tr[:, 2:4] - st[:, 2:4], axis=1).max())
    res["full_episode_block_err_max_px_median_over_50"] = float(np.median(full))
    # rendering: recorded video frame t vs simulator render of state t (and t-1, t+1 for alignment)
    vid_eps = test_eps_global[:20]
    mad = {"t-1": [], "t": [], "t+1": []}
    per_frame = []
    for ep in vid_eps:
        fr = C.read_frames(ep)
        st, _ = C.episode_arrays(tab, idx, ep)
        ren = [C.render_state(env, st[t]) for t in range(len(st))]
        for t in range(1, len(st) - 1):
            per_frame.append(np.abs(fr[t].astype(np.float32) - ren[t]).mean())
            mad["t-1"].append(np.abs(fr[t].astype(np.float32) - ren[t - 1]).mean())
            mad["t+1"].append(np.abs(fr[t].astype(np.float32) - ren[t + 1]).mean())
        if ep == vid_eps[0]:
            for t, name in [(0, "t0"), (len(st) // 2, "tmid"), (len(st) - 1, "tlast")]:
                panel = np.concatenate([fr[t], ren[t], np.abs(fr[t].astype(int) - ren[t].astype(int)).clip(0, 255).astype(np.uint8) * 4], 1)
                cv2.imwrite(str(C.OUT / f"v1_video_vs_sim_ep{ep}_{name}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    per_frame = np.array(per_frame)
    res["render_vs_video_frames"] = {
        "frames": int(len(per_frame)), "episodes": len(vid_eps),
        "mean_abs_diff_0_255_median": float(np.median(per_frame)),
        "mean_abs_diff_0_255_p95": float(np.percentile(per_frame, 95)),
        "mean_abs_diff_if_frame_shifted_t-1": float(np.median(mad["t-1"])),
        "mean_abs_diff_if_frame_shifted_t+1": float(np.median(mad["t+1"])),
    }
    res["V1_pass"] = bool(res["block_err_5model_steps_px_median"] < 2.0
                          and res["render_vs_video_frames"]["mean_abs_diff_0_255_median"]
                          < res["render_vs_video_frames"]["mean_abs_diff_if_frame_shifted_t-1"]
                          and res["render_vs_video_frames"]["mean_abs_diff_0_255_median"]
                          < res["render_vs_video_frames"]["mean_abs_diff_if_frame_shifted_t+1"])
    return res


def v2(model, tab, idx, test_eps):
    """One model step from three real context frames. Latent space: projector output (192-d)."""
    res = {}
    cur, pred_m, true_m, eps_out = [], [], [], []
    for ep in test_eps:
        lat = C.load_latents(ep)
        st, ac = C.episode_arrays(tab, idx, ep)
        L = len(lat)
        for s in range(10, L - 5):
            ctx = lat[[s - 10, s - 5, s]]
            blk = C.action_blocks(ac.astype(np.float64), s - 10, 3)
            past, cand = blk[None, :2], blk[None, 2:3]
            p = C.rollout(model, torch.from_numpy(ctx[None]), torch.from_numpy(past), torch.from_numpy(cand))[0, -1].numpy()
            tr = lat[s + 5]
            cur.append(((lat[s] - tr) ** 2).mean()); pred_m.append(((p - tr) ** 2).mean()); eps_out.append(ep)
    cur, pred_m, eps_out = np.array(cur), np.array(pred_m), np.array(eps_out)
    res["one_step_samples"] = int(len(cur)); res["episodes"] = int(len(set(eps_out.tolist())))
    res["mse_current_latent_to_true_next_mean"] = float(cur.mean())
    res["mse_predicted_to_true_next_mean"] = float(pred_m.mean())
    res["ratio_mean_mse_current_over_predicted"] = float(cur.mean() / pred_m.mean())
    res["ratio_median_per_sample"] = float(np.median(cur / pred_m))
    point, lo, hi = C.cluster_boot(C.group_by_episode(eps_out, cur / pred_m), np.median, n=500)
    res["ratio_median_per_sample_ci95_clustered"] = [lo, hi]
    res["V2_pass"] = bool(res["ratio_mean_mse_current_over_predicted"] >= 3.0)
    return res


def v2_rollout_equivalence(model, tab, idx, ep):
    """Our rollout must match LeWM.rollout (official code path with pixels) on one example."""
    fr = C.read_frames(ep)
    st, ac = C.episode_arrays(tab, idx, ep)
    s = 30
    mean, std = C.MEAN[0], C.STD[0]
    px = (torch.from_numpy(fr[[s - 10, s - 5, s]]).permute(0, 3, 1, 2).float() / 255 - mean) / std
    blk = torch.from_numpy(C.action_blocks(ac.astype(np.float64), s - 10, 4))
    info = {"pixels": px[None, None], "action_history": blk[None, None, :2]}
    out = model.rollout(info, blk[None, None, 2:4])["predicted_emb"][0, 0]
    ours = C.rollout(model, torch.from_numpy(C.encode(model, fr[[s - 10, s - 5, s]]))[None],
                     blk[None, :2], blk[None, 2:4])[0]
    return {"max_abs_diff_vs_LeWM_rollout": float((out - ours).abs().max())}


def v3(tab, idx, probe_eps, test_eps):
    res = {}
    Z, S = [], []
    for ep in probe_eps:
        Z.append(C.load_latents(ep)); S.append(C.episode_arrays(tab, idx, ep)[0])
    probe = C.train_probe(np.concatenate(Z), np.concatenate(S), epochs=40)
    torch.save(probe.state_dict(), C.OUT / "probe.pt")
    eps_out, be, ae, an = [], [], [], []
    for ep in test_eps:
        st = C.episode_arrays(tab, idx, ep)[0]
        p = probe.read(C.load_latents(ep))
        be.append(C.block_err_px(p, st)); ae.append(np.linalg.norm(p[:, :2] - st[:, :2], axis=1))
        an.append(C.angle_err_deg(p, st)); eps_out += [ep] * len(st)
    be_all = np.concatenate(be)
    res["probe_train_frames"] = int(sum(len(z) for z in Z)); res["probe_train_episodes"] = len(probe_eps)
    res["test_frames"] = int(len(be_all)); res["test_episodes"] = len(test_eps)
    res["block_pos_err_px_median"] = float(np.median(be_all))
    res["block_pos_err_px_mean"] = float(be_all.mean())
    res["block_pos_err_px_median_ci95_clustered"] = C.cluster_boot(be, np.median, n=500)[1:]
    res["agent_pos_err_px_median"] = float(np.median(np.concatenate(ae)))
    res["block_angle_err_deg_median"] = float(np.median(np.concatenate(an)))
    res["V3_pass"] = bool(res["block_pos_err_px_median"] < 10.0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default="V1,V2,V3")
    args = ap.parse_args()
    C.set_threads(args.threads)
    C.OUT.mkdir(parents=True, exist_ok=True)
    tab = C.lance_table(); idx = C.episode_index(tab)
    probe_eps, test_eps = C.split_episodes(0)
    out_path = C.OUT / "checks.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    todo = args.only.split(",")
    if "V1" in todo:
        res["V1"] = v1(args, tab, idx, test_eps)
        print("V1", json.dumps(res["V1"], indent=1), flush=True)
    if "V2" in todo or "V3" in todo:
        model = C.build_lewm()
    if "V2" in todo:
        res["V2_rollout_equivalence"] = v2_rollout_equivalence(model, tab, idx, test_eps[0])
        res["V2"] = v2(model, tab, idx, test_eps)
        print("V2", json.dumps(res["V2"], indent=1), res["V2_rollout_equivalence"], flush=True)
    if "V3" in todo:
        res["V3"] = v3(tab, idx, probe_eps, test_eps)
        print("V3", json.dumps(res["V3"], indent=1), flush=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
