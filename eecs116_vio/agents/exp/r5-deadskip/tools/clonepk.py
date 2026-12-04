"""clonepk.py DIR : per flight (PROF npz with seg/cnt), the peak frame, whether it is a clone frame (add_clone called),
klt_i fuel + calls on it, and the predecessor's fuel and slack. Also: top-5 frames per flight with clone flags."""
import glob, os, sys, numpy as np
KI, AC = 22, 27
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    z = np.load(f); t = z['tot'].astype(float); seg, cnt = z['seg'], z['cnt']
    cl = cnt[:, AC] > 0; o = np.argsort(-t)[:5]; k = o[0]
    nc = np.flatnonzero(~cl); mx_nc = t[nc].max()
    print(f"{os.path.basename(f)[:-4]:20s} pk {k:5d} {t[k]/1e6:.3f}M clone={int(cl[k])} klt {seg[k,KI]/1e3:.0f}k({int(cnt[k,KI])}) "
          f"prev {t[k-1]/1e6:.3f} slack {(t[k]-t[k-1])/1e3:.0f}k prevclone={int(cl[k-1])} | max non-clone frame {mx_nc/1e6:.3f} | "
          f"clone frac {cl.mean():.2f} klt mean {seg[:,KI].mean()/1e3:.0f}k | top5 " + ' '.join(f"{i}:{t[i]/1e6:.2f}{'c' if cl[i] else ''}" for i in o))
