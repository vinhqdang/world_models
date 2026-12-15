"""ISR inference for one seed and one (chunk of a) split: best of the 4 tuning configs by D_des completeness loss, library, replay
of every library member on every context (raw score and readout), anchors. usage: python experiments/run_isr.py SEED SPLIT[:a:b]
Chunks are assembled by experiments/run_eval.py (isr_chunks)."""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from isr import config as C, data, training as Tr, isr as I

if __name__ == "__main__":
    seed = int(sys.argv[1]); spec = sys.argv[2]
    torch.set_num_threads(1)
    name, a, b = (spec.split(":") + [None, None])[:3]
    tag = spec.replace(":", "_")
    out = os.path.join(C.DATA, f"isr_seed{seed}_{tag}.npz")
    if os.path.exists(out):
        sys.exit(0)
    cfg, dl = Tr.best_cfg("isr", seed)
    model, ck = I.load_isr(seed, cfg)
    tr = Tr.Bank(seed, "tr")
    phi_tr = I.descriptors(model, tr.id_traj)
    lib = I.build_library(phi_tr, tr.theta.numpy())
    bk = Tr.Bank(seed, name)
    sl = slice(int(a), int(b)) if a is not None else slice(None)
    phi = I.descriptors(model, bk.id_traj)[sl]
    anc = I.anchors(phi, lib)
    t1 = time.time()
    L, Y = I.replay(model, lib["phi"], bk.ctx_z[sl], bk.qry_z[sl])
    dt = (time.time() - t1) / len(L)
    np.savez(out + ".tmp.npz", cfg=cfg, des_loss=dl, lib_phi=lib["phi"], lib_z=lib["z"], lib_b=lib["b"], lib_theta=lib["theta"],
             phi=phi, anchor=anc, L=L, Y=Y, s_per_ctx=dt)
    os.replace(out + ".tmp.npz", out)
    print(seed, spec, f"{dt*1e3:.1f} ms/context", flush=True)
