"""vana5.py DIR... : bitwise parity of every wasm k>0 vs wasm 0 (states incl. NaN rows, as uint64) and per-flight
peak ratio fmax_k / fmax_0; aggregate peak ratio over all flights in all DIRs."""
import glob, os, sys, numpy as np
R = {}
for D in sys.argv[1:]:
    for f in sorted(glob.glob(D + '/*.npz')):
        z = np.load(f); n = len(z['names'])
        for k in range(1, n):
            same = z['e0'].shape == z[f'e{k}'].shape and np.array_equal(z['e0'].view(np.uint64), z[f'e{k}'].view(np.uint64)) and str(z['x0']) == str(z[f'x{k}'])
            R.setdefault(k, []).append((os.path.basename(D), os.path.basename(f)[:-4], same, z['f0'].max(), z[f'f{k}'].max(), str(z[f'x{k}'])))
for k, rows in R.items():
    ns = sum(r[2] for r in rows); r = np.array([r[4] / r[3] for r in rows]); a = max(x[3] for x in rows); b = max(x[4] for x in rows)
    w = rows[int(np.argmax(r))]
    print(f"wasm {k}: identical {ns}/{len(rows)}; aggregate peak {a:.0f} -> {b:.0f} ratio {b/a:.4f}; per-flight ratio median {np.median(r):.4f} worst {r.max():.4f} ({w[0]}/{w[1]}) best {r.min():.4f}; fails {[x[1] for x in rows if x[5]]}")
    for x in rows:
        if not x[2]: print('   DIFFERENT', x[0], x[1])
    top = sorted(rows, key=lambda x: -x[3])[:10]
    print('   top-10 ref peaks:', ' '.join(f"{x[1]}:{x[3]/1e6:.3f}->{x[4]/1e6:.3f}" for x in top))
