"""st.py NPZ K [T] : GT vs estimated world velocity, speed, position for the first T s (every 0.25 s)."""
import os, sys, numpy as np
from viobench.tools.datasets.sources import episodes
f, K = sys.argv[1], int(sys.argv[2]); T = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
n = os.path.basename(f)[:-4]; z = np.load(f); e = z[f"e{K}"]
ep = next(iter(episodes([os.path.expanduser(f"~/data/s3match/{n}.zip")]))); g = ep.ground_truth_state()
print(n)
for i in range(0, int(T * 20), 5):
    print(f"t={i/20:4.2f} gv {np.round(g[i,7:10],2)} ev {np.round(e[i,7:10],2)} |g| {np.linalg.norm(g[i,7:10]):.2f} |e| {np.linalg.norm(e[i,7:10]):.2f} gp {np.round(g[i,:3],2)} ep {np.round(e[i,:3],2)}")
