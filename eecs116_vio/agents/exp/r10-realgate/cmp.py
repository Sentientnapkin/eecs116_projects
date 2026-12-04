"""cmp.py DIR TAG_A TAG_B : per-episode bitwise state parity and per-frame fuel difference (B - A), plus ATE pairs."""
import glob, os, sys
import numpy as np
d, a, b = sys.argv[1:4]
na = nb = 0
rows = []
for f in sorted(glob.glob(os.path.join(d, a, "*.npz"))):
    g = os.path.join(d, b, os.path.basename(f))
    if not os.path.exists(g):
        continue
    A, B = np.load(f), np.load(g)
    same = A["est"].tobytes() == B["est"].tobytes()
    df = B["fuel"] - A["fuel"]
    na += 1; nb += same
    rows.append((os.path.basename(f)[:-4], same, float(A["ate"]), float(B["ate"]), df.min(), df.max(), A["fuel"].max(), B["fuel"].max()))
for r in rows:
    print(f"{r[0]:32s} same={int(r[1])} ate {r[2]:.4f} {r[3]:.4f}  dfuel [{r[4]:+.0f},{r[5]:+.0f}]  fmax {r[6]:.0f} {r[7]:.0f}")
ea, eb = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
print(f"== {b} vs {a}: {nb}/{na} bit-identical states; mean ATE {ea.mean():.4f} -> {eb.mean():.4f} ({100*(eb.mean()/ea.mean()-1):+.1f}%), "
      f"wins {(eb<ea).sum()}/{len(ea)}; peak fuel {max(r[6] for r in rows):.0f} -> {max(r[7] for r in rows):.0f}")
