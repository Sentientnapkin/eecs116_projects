"""summ.py RESDIR_KLT TAG=RESDIR[:VISTHR] ...  -> survival table (1/2/5 s), err at survivors, strong-corner 1 s loss (3cc7 twins)"""
import sys, json, glob, os, numpy as np
sets = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sets.json'))); GR = sets['groups']; FS = int(os.environ.get('FS', 1)); T1, T2, T5 = 20 // FS, 40 // FS, 100 // FS
def load(d, thr, eg):
    rows = []
    for f in sorted(glob.glob(d + '/*.npz')):
        name = os.path.basename(f)[:-4]; z = np.load(f)
        for k in z['ks']:
            P, V, G, Z, sc = [z[f'{k}_{a}'] for a in ('pos', 'vis', 'gt', 'gz', 'sc')]
            n = len(sc); err = np.linalg.norm(P - G, axis=2)
            infov = (Z > 0.3) & (G[..., 0] > 8) & (G[..., 0] < 311) & (G[..., 1] > 8) & (G[..., 1] < 231)
            fovc = np.cumprod(infov[:, 1:], 1).astype(bool); fu = fovc.sum(1)  # steps 1..H continuous in FOV
            selfbad = (V[:, 1:] < thr) | (P[:, 1:, 0] <= 8) | (P[:, 1:, 0] >= 311) | (P[:, 1:, 1] <= 8) | (P[:, 1:, 1] >= 231)
            errbad = err[:, 1:] > eg; bad = selfbad | errbad
            first = np.where(bad.any(1), bad.argmax(1), bad.shape[1]); au = first  # alive through step `first` (steps 1..first)
            cause = np.where(first >= bad.shape[1], 0, np.where(selfbad[np.arange(n), np.minimum(first, bad.shape[1] - 1)], 1, 2))
            e = err[:, 1:]
            rows.append(dict(name=name, fu=fu, au=au, cause=cause, sc=sc, e=e))
    return rows
def stats(rows, names, th_strong=None):
    sel = [r for r in rows if r['name'] in names]
    if not sel: return None
    fu = np.concatenate([r['fu'] for r in sel]); au = np.concatenate([r['au'] for r in sel]); ca = np.concatenate([r['cause'] for r in sel]); sc = np.concatenate([r['sc'] for r in sel]); E = np.concatenate([r['e'] for r in sel])
    o = {}
    for T, nm in ((T1, 20), (T2, 40), (T5, 100)):
        den = fu >= T; o[f's{nm}'] = (den & (au >= T)).sum() / max(den.sum(), 1); o[f'n{nm}'] = int(den.sum())
    den = fu >= T5; sv = den & (au >= T5); ee = E[sv, T5 - 1]
    o['med_err5'] = float(np.median(ee)) if len(ee) else np.nan; o['lt1px5'] = float((ee < 1).mean()) if len(ee) else np.nan
    if th_strong is not None:
        st = (sc >= th_strong) & (fu >= T1); lost = st & (au < T1)
        o['strong_n'] = int(st.sum()); o['strong_self'] = float((lost & (ca == 1)).sum() / max(st.sum(), 1)); o['strong_err'] = float((lost & (ca == 2)).sum() / max(st.sum(), 1))
    return o
if __name__ == '__main__':
    eg = float(os.environ.get('EGATE', 3.0)); base = sys.argv[1]
    allr = load(base, 0.5, eg); th = np.percentile(np.concatenate([r['sc'] for r in allr]), 70)
    groups = {'main(fo/wa)': sets['main'], 'rooms': sets['rooms'] + [n for n in sets['twin']], 'twin': sets['twin'], '3cc7': [n for n in sets['twin'] if GR.get(n) == '3cc7']}
    res = {}
    for arg in ['klt=' + base] + sys.argv[2:]:
        tag, rest = arg.split('=', 1); d, _, thr = rest.partition(':'); thr = float(thr) if thr else 0.5
        rows = load(d, thr, eg) if tag != 'klt' else allr
        meta = json.load(open(d + '/meta.json')) if os.path.exists(d + '/meta.json') else {}
        for g, names in groups.items():
            o = stats(rows, set(names), th)
            if o: res[(tag, g)] = o
    print(f'EGATE={eg}  strong thr(min-eig,p70)={th:.4g}')
    for g in groups:
        kl = res.get(('klt', g))
        if not kl: continue
        print(f'## {g}  (seeds den1s={kl["n20"]}, 5s={kl["n100"]})')
        for (tag, gg), o in res.items():
            if gg != g: continue
            r5 = o['s100'] / kl['s100'] if kl['s100'] > 0 else float('nan')
            print(f'{tag:16s} 1s {o["s20"]:.3f} 2s {o["s40"]:.3f} 5s {o["s100"]:.3f} ({r5:.2f}x)  err5 med {o["med_err5"]:.2f} <1px {o["lt1px5"]:.2f} | strong1s lost self {o["strong_self"]:.3f} err {o["strong_err"]:.3f} tot {o["strong_self"] + o["strong_err"]:.3f} (n{o["strong_n"]})')
