import sys, os, inspect, numpy as np
from viobench.tools.datasets.sources import episodes
ep = next(iter(episodes([sys.argv[1]])))
for a in ("camera_poses_world", "T_body_camera", "imu", "imu_window", "delivered_imu", "frame_times"):
    v = getattr(ep, a); print(a, type(v), (inspect.signature(v) if callable(v) else np.shape(v)))
x = ep.camera_poses_world() if callable(ep.camera_poses_world) else ep.camera_poses_world
print(np.shape(x), np.asarray(x)[0] if np.ndim(x) else x)
i = ep.imu() if callable(ep.imu) else ep.imu; print(type(i), np.shape(i), np.asarray(i)[:2])
