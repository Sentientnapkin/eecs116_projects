"""fuelx.py DIR TAG... : per tag, top-6 per-episode peak fuel, count of frames > 4.5M / 4.7M, and frame index of the max."""
import glob, os, sys
import numpy as np
d = sys.argv[1]
for tag in sys.argv[2:]:
    pk = []; n45 = n47 = 0; idx = []
    for f in sorted(glob.glob(os.path.join(d, tag, "*.npz"))):
        z = np.load(f); fu = z["fuel"]
        pk.append(fu.max()); n45 += (fu > 4.5e6).sum(); n47 += (fu > 4.7e6).sum(); idx.append((fu.max(), int(fu.argmax()), os.path.basename(f)[:9]))
    idx.sort(reverse=True)
    print(f"{tag:8s} top peaks {[round(x/1e6,2) for x in sorted(pk)[::-1][:6]]}  frames>4.5M {n45} >4.7M {n47}  argmax {idx[:3]}")
