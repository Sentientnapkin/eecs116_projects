"""diag.py OUT.json K NPZDIR... : per flight (vpar5 npz, wasm index K) unaligned position error vs time against GT from the zip
(~/data/s3match/<name>.zip). Saves per-frame err / vel err / rot err (decimated x5) and summary features."""
import os, sys, glob, json, numpy as np
from viobench.tools.datasets.sources import episodes
out = sys.argv[1]; K = int(sys.argv[2]); R = {}
def qrot(q):  # quaternion (x,y,z,w)? detect by norm later; returns rotation matrices
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
for D in sys.argv[3:]:
    for f in sorted(glob.glob(D + "/*.npz")):
        n = os.path.basename(f)[:-4]
        if n in R: continue
        z = np.load(f); e = z[f"e{K}"]; fu = z[f"f{K}"]
        zp = os.path.expanduser(f"~/data/s3match/{n}.zip")
        if not os.path.exists(zp): continue
        ep = next(iter(episodes([zp])))
        g = ep.ground_truth_state(); t = np.asarray(ep.frame_times, float); t = t - t[0]
        pe = np.linalg.norm(e[:, :3] - g[:, :3], axis=1); ve = np.linalg.norm(e[:, 7:10] - g[:, 7:10], axis=1)
        Re, Rg = qrot(e[:, 3:7]), qrot(g[:, 3:7])
        rot = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', Re, Rg) - 1) / 2, -1, 1)))
        zerr = e[:, 2] - g[:, 2]
        fps = len(t) / max(t[-1], 1e-9)
        w = int(round(fps))  # 1 s
        d1 = pe[w:] - pe[:-w]
        gs = np.linalg.norm(g[:, 7:10], axis=1)
        R[n] = {"ate": float(np.sqrt(np.mean(pe ** 2))), "fps": fps, "T": float(t[-1]),
                "e3s": float(pe[min(3 * w, len(pe) - 1)]), "e10s": float(pe[min(10 * w, len(pe) - 1)]), "efin": float(pe[-1]),
                "jump1s": float(d1.max()), "tjump": float(t[int(np.argmax(d1))]), "vmax": float(ve.max()), "tvmax": float(t[int(np.argmax(ve))]),
                "vmed": float(np.median(ve)), "rotmax": float(rot.max()), "rotmed": float(np.median(rot)), "zrms": float(np.sqrt(np.mean(zerr ** 2))),
                "xyrms": float(np.sqrt(np.mean(np.sum((e[:, :2] - g[:, :2]) ** 2, 1)))), "v0": float(gs[0]), "gmax": float(gs.max()),
                "scale_path": float(np.sum(np.linalg.norm(np.diff(e[:, :3], axis=0), axis=1)) / max(np.sum(np.linalg.norm(np.diff(g[:, :3], axis=0), axis=1)), 1e-9)),
                "pe": pe[::5].round(3).tolist(), "ve": ve[::5].round(3).tolist(), "rot": rot[::5].round(2).tolist(), "zerr": zerr[::5].round(3).tolist(),
                "fuel": fu[::5].round(0).tolist(), "nan": int(np.isnan(e).any(1).sum())}
        print(n, f"{R[n]['ate']:.3f}", flush=True)
json.dump(R, open(out, "w"))
