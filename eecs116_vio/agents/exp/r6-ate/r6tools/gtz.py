"""gtz.py SETFILE : world-z statistics of the ground truth (altitude std / range, vertical speed RMS vs horizontal) per class."""
import sys, zipfile, io, os
import numpy as np
ids = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
res = {}
for i in ids:
    z = zipfile.ZipFile(os.path.expanduser(f"~/data/s3match/{i}.zip"))
    d = np.loadtxt(io.StringIO(z.read(f"{i}/mav0/state_groundtruth_estimate0/data.csv").decode()), delimiter=",", comments="#")
    t = d[:, 0] * 1e-9; p = d[:, 1:4]
    v = np.gradient(p, t, axis=0)
    res[i] = (p[:, 2].std(), np.ptp(p[:, 2]), np.sqrt((v[:, 2] ** 2).mean()), np.sqrt((v[:, :2] ** 2).sum(1).mean()))
for cl in ("ro", "wa", "fo"):
    a = np.array([v for k, v in res.items() if f"-{cl}-" in k])
    print(cl, len(a), "z std med %.2f  z range med %.2f  vz rms med %.2f  vh rms med %.2f" % tuple(np.median(a, 0)))
