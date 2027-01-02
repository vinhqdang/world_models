"""Clip features for the cross-domain selection pilot. For every mp4 under DIR: 16 frames spread over the clip through the frozen V-JEPA 2
encoder (ViT-L, 256 px), mean over tokens (1024 numbers); dense optical flow (OpenCV DIS, 320x180) on 8 pairs of consecutive frames, summarised
as a histogram of direction (8) by speed (4) on a 3x3 grid, weighted by nothing but counts (288 numbers); mean brightness.
usage: features.py MODEL_DIR DIR OUT.npz PART PARTS"""
import sys, glob, os, numpy as np, cv2, torch
def frames(path, n=16):
    c = cv2.VideoCapture(path); N = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); out, pairs = [], []
    for i in np.linspace(0, max(N-2, 0), n).astype(int):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, a = c.read(); ok2, b = c.read()
        if not ok: continue
        out.append(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))
        if ok2 and len(out) % 2: pairs.append((a, b))
    return out, pairs
def flow_feature(pairs, dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)):
    H = np.zeros((3, 3, 8, 4))
    for a, b in pairs:
        g = [cv2.cvtColor(cv2.resize(x, (320, 180)), cv2.COLOR_BGR2GRAY) for x in (a, b)]; f = dis.calc(g[0], g[1], None); m, ang = cv2.cartToPolar(f[..., 0], f[..., 1])
        d = np.minimum((ang/(2*np.pi)*8).astype(int), 7); s = np.digitize(m, [.5, 2, 6]); yy, xx = np.mgrid[:180, :320]; np.add.at(H, (yy//60, np.minimum(xx//107, 2), d, s), 1)
    return (H/max(H.sum(), 1)).ravel()
if __name__ == "__main__":
    from transformers import AutoModel
    md, d, out, part, parts = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    m = AutoModel.from_pretrained(md).eval(); mean, std = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    files = sorted(glob.glob(d+"/**/*.mp4", recursive=True))[part::parts]; Z, Fl, Br, ok = [], [], [], []
    if os.path.exists(out): o = np.load(out); Z, Fl, Br, ok = list(o["z"]), list(o["flow"]), list(o["bright"]), list(o["name"])   # resumes
    for k, p in enumerate(files):
        if os.path.relpath(p, d) in ok: continue
        fr, pairs = frames(p)
        if len(fr) < 16: continue
        x = torch.from_numpy(np.stack([cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in fr])).permute(0, 3, 1, 2).float()/255
        Z.append(m.get_vision_features(((x-mean)/std)[None]).mean(1)[0].numpy()); Fl.append(flow_feature(pairs)); Br.append(float(np.mean([f.mean() for f in fr]))); ok.append(os.path.relpath(p, d))
        if k % 20 == 0: print(part, k, len(files), flush=True)
        if k % 20 == 19 or k == len(files)-1: np.savez(out, z=np.array(Z), flow=np.array(Fl), bright=np.array(Br), name=np.array(ok))
