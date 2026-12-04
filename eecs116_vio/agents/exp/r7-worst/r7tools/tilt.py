"""tilt.py OUT.json NAME... : initial tilt error of specific-force alignment: angle between the first IMU window's mean
specific force and true gravity (both in the body frame, from camera_poses_world + T_body_camera)."""
import sys, json, numpy as np, os
from viobench.tools.datasets.sources import episodes
R = {}
for n in sys.argv[2:]:
    p = os.path.expanduser(f"~/data/s3match/{n}.zip")
    if not os.path.exists(p): continue
    ep = next(iter(episodes([p])))
    P = np.asarray(ep.camera_poses_world())[0]; x, y, z, w = P[3:7]
    Rwc = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    Rbc = np.asarray(ep.T_body_camera)[:3, :3]; Rwb = Rwc @ Rbc.T
    imu = np.asarray(ep.imu_window(0)); imu = imu if len(imu) else np.asarray(ep.imu_window(1))
    f = imu[:, 1:4].mean(0); up_b = Rwb.T @ np.array([0, 0, 1.0])
    ang = np.degrees(np.arccos(np.clip(f @ up_b / np.linalg.norm(f), -1, 1)))
    R[n] = {"tilt0": float(ang), "fnorm": float(np.linalg.norm(f)), "nimu": len(imu)}
    print(n, f"{ang:.1f} deg |f| {np.linalg.norm(f):.2f} n {len(imu)}", flush=True)
json.dump(R, open(sys.argv[1], "w"))
