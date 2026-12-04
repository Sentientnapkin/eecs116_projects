"""dp.py STDERR : per frame, the velocity change made by each stage (only > 0.05 m/s shown) and first vision change."""
import sys, numpy as np
L = [l.split() for l in open(sys.argv[1]) if l.startswith("R7 ")]
prev = None; out = []
for l in L:
    f, st = int(l[1]), l[2]; v = np.array(l[3:6], float); fl = " ".join(l[-6:])
    if prev is not None:
        d = np.linalg.norm(v - prev)
        if d > 0.05 and st != "prop": out.append(f"f{f}:{st} {d:.2f}")
    prev = v
print(" | ".join(out[:40]))
