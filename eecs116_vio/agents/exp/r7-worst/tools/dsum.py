import json, sys, numpy as np
R = json.load(open(sys.argv[1])); n = sorted(R, key=lambda k: -R[k]["ate"])
print(len(R), "flights, mean ATE %.3f" % np.mean([R[k]["ate"] for k in R]))
print("name                 ate   e3s  e10s  efin jump1s@t  vmax@t   vmed rotmx rotmd  zrms xyrms  v0  scl")
for k in n[:int(sys.argv[2]) if len(sys.argv) > 2 else 30]:
    r = R[k]; print(f"{k:20s} {r['ate']:.2f} {r['e3s']:5.2f} {r['e10s']:5.2f} {r['efin']:5.2f} {r['jump1s']:4.2f}@{r['tjump']:4.1f} {r['vmax']:4.2f}@{r['tvmax']:4.1f} {r['vmed']:.2f} {r['rotmax']:5.1f} {r['rotmed']:4.1f} {r['zrms']:5.2f} {r['xyrms']:5.2f} {r['v0']:.2f} {r['scale_path']:.2f}")
a = np.array([R[k]["ate"] for k in n]); print("share of sum(ATE) from top 10%%: %.2f ; ATE^2 share %.2f" % (a[:len(a)//10].sum() / a.sum(), (a[:len(a)//10]**2).sum() / (a**2).sum()))
