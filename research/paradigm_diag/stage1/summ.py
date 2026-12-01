import json, glob, re, statistics as st, sys
from pathlib import Path
W = Path(__file__).parent
def load(n):
    r = json.load(open(W / 'res' / (n + '.json'))); a = [x for x in r if x['ate'] is not None]
    cl = lambda c: st.mean([x['ate'] for x in a if x['setting_class'] == c]) if any(x['setting_class'] == c for x in a) else None
    fz = W / 'res' / (n + '.fuel.json'); pk = max(v['fmax'] for v in json.load(open(fz)).values()) / 1e6 if fz.exists() else None
    wt = lambda: 0.5*cl('room')+0.25*cl('warehouse')+0.25*cl('forest')
    return dict(wate=wt(), n=len(a), ate=st.mean(x['ate'] for x in a), R=cl('room'), F=cl('forest'), W=cl('warehouse'), peak=pk, med=st.median(x['ate'] for x in a))
def rep_groups():
    G = {}
    for p in sorted((W / 'res').glob('*.json')):
        if p.name.endswith('.fuel.json'): continue
        n = p.stem; base = re.sub(r'_s\d+$', '', n); G.setdefault(base, []).append(n)
    return G
V, T = [], []
for base, names in rep_groups().items():
    rs = [load(n) for n in names]; m = {k: (st.mean(r[k] for r in rs) if rs[0][k] is not None else None) for k in ('ate', 'wate', 'R', 'F', 'W', 'peak')}
    m['reps'] = len(rs); m['ate_each'] = [round(r['ate'], 4) for r in rs]; m['name'] = base
    mm = re.match(r'v([ar])_(\d+)_([\d.]+)$', base)
    if mm: m.update(mode='augment' if mm.group(1) == 'a' else 'replace', rate_hz=int(mm.group(2)), sigma=float(mm.group(3))); V.append(m)
    else: T.append(m)
V.sort(key=lambda m: (m['mode'], m['sigma'], m['rate_hz'])); 
json.dump(dict(baseline=dict(ate=0.5334, R=0.280, F=0.700, W=0.552, note='snace_vsc val90 82 flights (OR=1 harness off reproduces 0.5334 exactly)'),
               note='mode augment = A2 kept + oracle body-frame GT velocity N(0,sigma^2 I) via EKF update (V,TH rows); replace = periodic A2 off (LV_PERIOD=0; startup net kept). Rates 20/10/4 Hz = every 1/2/5 frames. reps = number of noise seeds.',
               rows=V), open(W / 'oracle_velocity.json', 'w'), indent=1)
json.dump(dict(rows=T), open(W / 'oracle_tracks_raw.json', 'w'), indent=1)
for m in V: print('%-8s %3dHz s%.2f  %.3f w%.3f R%.3f F%.3f W%.3f  x%d'%(m['mode'], m['rate_hz'], m['sigma'], m['ate'], m['wate'], m['R'], m['F'], m['W'], m['reps']))
for m in T: print(m['name'], '%.3f w%.3f R%.3f F%.3f W%.3f peak %s x%d' % (m['ate'], m['wate'], m['R'], m['F'], m['W'], m['peak'], m['reps']))
