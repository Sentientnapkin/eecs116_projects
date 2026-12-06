"""autocorr.py RUN ARM [ARM...] : val90 velocity RMSE, z-rms, error autocorrelation lags 1..40 (anchors, 0.25 s) from runs/RUN/ARM_valpred.npz"""
import sys, json, numpy as np
run = sys.argv[1]; v90 = set(l.strip() for l in open('/data/backups/rganapa/Sebastian/tmp/v90ids_pb.txt')); out = {}
for arm in sys.argv[2:]:
    d = np.load(f'runs/{run}/{arm}_valpred.npz'); names = d['names']; fid = d['fid']; pos = d['pos']
    e = d['mu'] - d['y']; z = e / np.exp(0.5 * d['lv'])
    m90 = np.array([names[f] in v90 for f in fid]); ac = np.zeros(40); cnt = 0; num = np.zeros(40); den = 0
    for f in np.unique(fid[m90]):
        i = np.nonzero(fid == f)[0]; i = i[np.argsort(pos[i])]; x = e[i]
        den += (x * x).sum()
        for L in range(1, 41):
            if len(x) > L: num[L - 1] += (x[L:] * x[:-L]).sum()
    ac = num / den
    out[arm] = dict(rmse3d_val90=float(np.sqrt((e[m90] ** 2).sum(-1).mean())), zrms=float(np.sqrt((z[m90] ** 2).mean())),
                    ac=[round(float(v), 3) for v in ac], ac_sum_1_40=float(ac.sum()))
    print(arm, 'rmse', round(out[arm]['rmse3d_val90'], 4), 'zrms', round(out[arm]['zrms'], 3), 'ac@1,4,8,20,40', [round(float(ac[i]), 3) for i in (0, 3, 7, 19, 39)], 'sum', round(float(ac.sum()), 2))
json.dump(out, open(f'runs/{run}/autocorr.json', 'w'))
