import sys,json,glob,os
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/s2_iter')
from s2lib import *
FUEL=0.86
def row(n,r,ref=None):
    t=r.get('twin') or {}
    return f"{n:12s} R {r['R']:.3f} W {r['W']:.3f} F {r['F']:.3f} wt {r['wt']:.4f} plain {r['plain']:.4f} peakL {r['peak']:.2f} srvEst {r['peak']*FUEL:.2f} | twin cal {t.get('cal',0):.3f} gain {t.get('gain',0):.3f} tpeakS {t.get('peakS',0):.2f} nf {r['nfail']}"
rows={'B149':summarize([f'st_s1B149_r{k}' for k in range(3)]),'g38d100':summarize([f'st_g38d100_r{k}' for k in range(3)])}
for n,r in rows.items(): print(row(n,r))
for f in sorted(glob.glob(str(S2/'res/*.json'))):
    n=os.path.basename(f)[:-5];print(row(n,json.load(open(f))))
