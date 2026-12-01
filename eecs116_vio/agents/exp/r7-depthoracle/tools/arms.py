"""arms.py REF_TAG TAG... : paired stats of eval_set.sh runs (results/TAG__heldout_s3.json) vs the reference."""
import json, sys, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[3] / 'results'
ld = lambda t: json.loads((R / f'{t}__heldout_s3.json').read_text())['flights']
ref = ld(sys.argv[1])
for t in sys.argv[2:]:
    c = ld(t); n = sorted(k for k in ref if ref[k]['ate'] is not None and (c.get(k) or {}).get('ate') is not None)
    a = np.array([c[k]['ate'] for k in n]); b = np.array([ref[k]['ate'] for k in n]); d = a - b
    rng = np.random.default_rng(0); bo = np.array([a[i].mean() / b[i].mean() for i in rng.integers(0, len(n), (10000, len(n)))])
    print(f"{t:12s} n={len(n)} mean {a.mean():.4f} vs {b.mean():.4f} ({100 * (a.mean() / b.mean() - 1):+.1f}%, 95% CI "
          f"{100 * (np.percentile(bo, 2.5) - 1):+.1f}..{100 * (np.percentile(bo, 97.5) - 1):+.1f}%)  median {np.median(a):.4f} vs {np.median(b):.4f} "
          f"({100 * (np.median(a) / np.median(b) - 1):+.1f}%)  W/L {int((d < 0).sum())}/{int((d > 0).sum())}  "
          f"peak fuel {max(c[k]['fuel_max'] for k in n):,} vs {max(ref[k]['fuel_max'] for k in n):,}")
    print('             by scene: ' + '  '.join(f"{s} n={sum(f'-{s}-' in k for k in n)} {np.mean([c[k]['ate'] for k in n if f'-{s}-' in k]):.3f} vs {np.mean([ref[k]['ate'] for k in n if f'-{s}-' in k]):.3f} "
          f"({100 * (np.mean([c[k]['ate'] for k in n if f'-{s}-' in k]) / np.mean([ref[k]['ate'] for k in n if f'-{s}-' in k]) - 1):+.1f}%)" for s in ('ro', 'wa', 'fo')))
