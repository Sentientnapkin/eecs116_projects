"""fdec.py SCENE K NPZDIR... : error decomposition per flight of a scene: raw ATE; after best yaw about origin; after best
3D rotation about origin; after best translation; Sim3; z share; error growth over time (deciles)."""
import os, sys, glob, numpy as np
from viobench.tools.datasets.sources import episodes
sc, K = sys.argv[1], int(sys.argv[2]); rows = []
def rmse(d): return np.sqrt(np.mean(np.sum(d ** 2, 1)))
def kabsch(A, B, yaw=False):  # rotation R minimising |R A - B|
    if yaw:
        a = np.arctan2(np.sum(A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]), np.sum(A[:, 0] * B[:, 0] + A[:, 1] * B[:, 1]))
        c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    U, S, Vt = np.linalg.svd(B.T @ A); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); return U @ D @ Vt
for Dd in sys.argv[3:]:
    for f in sorted(glob.glob(Dd + f"/*{sc}*.npz")):
        n = os.path.basename(f)[:-4]; zp = os.path.expanduser(f"~/data/s3match/{n}.zip")
        if not os.path.exists(zp): continue
        e = np.load(f)[f"e{K}"][:, :3]; g = next(iter(episodes([zp]))).ground_truth_state()[:, :3]
        d = e - g; r0 = rmse(d)
        ry = rmse((kabsch(e, g, True) @ e.T).T - g); rr = rmse((kabsch(e, g) @ e.T).T - g); rt = rmse(d - d.mean(0))
        dec = [np.linalg.norm(d[int(q * (len(d) - 1))]) for q in (0.1, 0.25, 0.5, 0.75, 1.0)]
        L = np.sum(np.linalg.norm(np.diff(g, axis=0), axis=1))
        rows.append((n, r0, ry, rr, rt, np.sqrt(np.mean(d[:, 2] ** 2)), L, dec))
print("name                 ate  yaw0  rot0  trans  zrms  pathL | |err| at 10/25/50/75/100%")
for r in sorted(rows, key=lambda r: -r[1]): print(f"{r[0]:20s} {r[1]:.2f} {r[2]:.2f} {r[3]:.2f} {r[4]:.2f} {r[5]:.2f} {r[6]:5.0f} | " + " ".join(f"{x:.2f}" for x in r[7]))
a = np.array([r[1:6] for r in rows]); print("mean", a.mean(0).round(3), "n", len(rows))
