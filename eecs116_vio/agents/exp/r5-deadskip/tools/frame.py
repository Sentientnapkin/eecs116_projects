"""frame.py DIR IDS FLIGHT FRAME... : phase breakdown (self fuel, calls) of given frames in r4 PROF data, plus PV values 39/43/45."""
import sys, numpy as np
nm = {0: 'step(other)'}
for l in open(sys.argv[2]): i, n = l.split(); nm[int(i)] = n
z = np.load(f"{sys.argv[1]}/{sys.argv[3]}.npz"); seg, cnt, tot, vals = z['seg'], z['cnt'], z['tot'], z['vals']
for k in map(int, sys.argv[4:]):
    s = seg[k]; print(f"frame {k}: tot {tot[k]/1e6:.3f}M clone {int(cnt[k,27]>0)} nb {vals[k,39]} gov {vals[k,43]}k rows {vals[k,45]}")
    print('   ', ', '.join(f"{nm.get(i,i)} {s[i]/1e3:.0f}k({cnt[k,i]:.0f})" for i in np.argsort(-s)[:14] if s[i] > 1e4))
