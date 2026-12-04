import sys, glob, os, json, numpy as np
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import rotation_vectors
out = {}
for p in sorted(glob.glob(os.path.expanduser("~/vdata/*.zip"))):
    e = read_episode(p)
    cfg, frames = e.adapt((320, 240))
    T = np.array(cfg["T_cam_imu"])
    rv = rotation_vectors(T[None,:3,:3])[0]
    steps = list(e.steps(frames))
    imu = np.concatenate([s[2] for s in steps[:20]])  # first 1 s
    # imu rows: t, gyro3, acc3 ? check shape
    d = {"N": e.num_frames, "fx": cfg["fx"], "fy": cfg["fy"], "cx": cfg["cx"], "cy": cfg["cy"], "t": T[:3, 3].tolist(),
         "rotvec": rv.tolist(), "imu_cols": imu.shape[1]}
    a = imu[:, 1:4]; g = imu[:, 4:7]
    d["gyro_mean_1s"] = g.mean(0).tolist(); d["gyro_std_1s"] = float(g.std(0).mean())
    d["acc_norm_mean_1s"] = float(np.linalg.norm(a, axis=1).mean())
    am = a.mean(0); d["g_dir"] = (am / np.linalg.norm(am)).tolist()
    Y = np.mean([0.299*s[1][...,0].mean()+0.587*s[1][...,1].mean()+0.114*s[1][...,2].mean() for s in steps[::5]])
    d["Y_mean"] = float(Y)
    out[os.path.basename(p)[:-4]] = d
json.dump(out, open(os.path.expanduser("~/vrun/gt.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
