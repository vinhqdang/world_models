"""Thin the G2F hybrid VCF (5_Genotype_Data_All_Years.vcf inside the release zip) to an int8 dosage matrix.
Genotype data only: no trait value is read. The zip is untrusted input, read as data (run with python3 -I).

Every STEP-th variant line (fixed, STEP = 20) is kept; GT '0/0','0/1','1/0','1/1' -> 0, 1, 1, 2 copies of ALT; './.' -> -1.
usage: python3 -I g2f_geno_thin.py <vcf.zip> <out.npz>
"""
import sys
import zipfile

import numpy as np

STEP = 20
zpath, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(zpath)
name = [i.filename for i in z.infolist() if i.filename.endswith(".vcf")][0]
f = z.open(name)
samples, rows, ids, k = None, [], [], 0
for line in f:
    if line.startswith(b"##"):
        continue
    if line.startswith(b"#CHROM"):
        samples = [s.decode() for s in line.rstrip(b"\n").split(b"\t")[9:]]
        continue
    k += 1
    if k % STEP:
        continue
    parts = line.rstrip(b"\n").split(b"\t", 9)
    g = np.frombuffer(parts[9], dtype=np.uint8)
    S = len(samples)
    if len(g) != 4 * S - 1:                  # not fixed width: parse field by field
        flds = parts[9].split(b"\t")
        a = np.array([[x[:1], x[2:3]] for x in flds])
        c0, c2 = np.frombuffer(a[:, 0].tobytes(), np.uint8), np.frombuffer(a[:, 1].tobytes(), np.uint8)
    else:
        c0, c2 = g[0::4], g[2::4]
    dos = (c0 == ord("1")).astype(np.int8) + (c2 == ord("1")).astype(np.int8)
    dos[(c0 == ord(".")) | (c2 == ord("."))] = -1
    rows.append(dos)
    ids.append(parts[2].decode())
X = np.stack(rows, 1)                         # samples x variants
np.savez_compressed(out, X=X, samples=np.array(samples), ids=np.array(ids), n_lines=k, step=STEP)
print("variants read", k, "kept", X.shape[1], "samples", X.shape[0], "missing frac", float(np.mean(X < 0)))
