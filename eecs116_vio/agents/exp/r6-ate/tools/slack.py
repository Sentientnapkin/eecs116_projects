"""slack.py DIR [N] : per flight (prof.py npz), the max frame, its fuel, the fuel of the frame before, and the frames
ranked by fuel (top N) with the predecessor's slack (flight max - tot[i-1])."""
import glob, os, sys, numpy as np
rows = []
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    t = np.load(f)['tot'].astype(float); i = int(np.argmax(t)); m = t[i]
    o = np.sort(t)[::-1]
    rows.append((m, os.path.basename(f)[:-4], i, t[i - 1] if i else np.nan, t[i + 1] if i + 1 < len(t) else np.nan, o[1], np.percentile(t, 95)))
rows.sort(reverse=True)
print("flight                 frame   max      prev     next     2nd-max  p95   (M)  prev-slack")
for m, n, i, p, nx, s2, p95 in rows[:int(sys.argv[2]) if len(sys.argv) > 2 else 60]:
    print(f"{n:22s} {i:5d} {m/1e6:.3f}  {p/1e6:.3f}  {nx/1e6:.3f}  {s2/1e6:.3f}  {p95/1e6:.3f}  {(m-p)/1e3:7.0f}k")
