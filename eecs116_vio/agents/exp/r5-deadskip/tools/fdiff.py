"""fdiff.py DIR : per flight, mean per-frame fuel of each wasm k vs wasm 0, and the change on wasm 0's peak frame."""
import glob, os, sys, numpy as np
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    z = np.load(f); n = len(z['names']); f0 = z['f0']; k0 = int(np.argmax(f0))
    print(f"{os.path.basename(f)[:-4]:20s} mean0 {f0.mean()/1e3:.0f}k " + ' '.join(f"| w{k} mean {100*(z[f'f{k}'].mean()/f0.mean()-1):+.2f}% pk-frame {(z[f'f{k}'][k0]-f0[k0])/1e3:+.1f}k diff p10/p50/p90 " + '/'.join(f"{x/1e3:+.1f}" for x in np.percentile(z[f'f{k}'] - f0, [10, 50, 90])) for k in range(1, n)))
