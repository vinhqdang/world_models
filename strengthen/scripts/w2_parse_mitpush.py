"""Parse MIT push dataset (rect1, plywood) json zip (untrusted input; run with python3 -I). Output: npz of per-push summaries."""
import sys, zipfile, json, re, numpy as np
zp, out = sys.argv[1], sys.argv[2]
rows = []
pat = re.compile(r"a=([-\d.]+)_v=([-\d.]+)_i=([-\d.]+)_s=([-\d.]+)_t=([-\d.]+)_rep=(\d+)\.json$")
with zipfile.ZipFile(zp) as z:
    for k, n in enumerate(z.namelist()):
        m = pat.search(n)
        if not m:
            continue
        try:
            d = json.loads(z.read(n))
            ob = np.asarray(d["object_pose"], float); tp = np.asarray(d["tip_pose"], float)
        except Exception:
            continue
        if ob.ndim != 2 or len(ob) < 5:
            continue
        rows.append([float(x) for x in m.groups()] + list(ob[0]) + list(ob[-1]) + list(tp[0, 1:]) + list(tp[-1, 1:]) + [len(ob)])
        if k % 5000 == 0:
            print(k, flush=True)
a = np.array(rows)
np.savez(out, data=a, cols=np.array("a v i s t rep ob0_t ob0_x ob0_y ob0_th obT_t obT_x obT_y obT_th tp0_x tp0_y tp0_th tpT_x tpT_y tpT_th n".split()))
print(a.shape)
