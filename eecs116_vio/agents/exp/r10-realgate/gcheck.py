"""gcheck.py ZIP... : mean specific force of the first 0.5 s in the raw IMU frame and in the r10 virtual frame (Rv = Rd^T R_cam_imu)."""
import sys
import numpy as np
from viobench.tools.datasets.storage import read_episode
Rd = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
for p in sys.argv[1:]:
    e = read_episode(p)
    R = np.array(e.config["imu"]["T_cam_imu"]).reshape(4, 4)[:3, :3]
    Rv = Rd.T @ R
    f = e.imu[:100, 1:4].mean(0)
    print(p.split("/")[-1], "raw", f.round(2), "virtual", (Rv @ f).round(2))
