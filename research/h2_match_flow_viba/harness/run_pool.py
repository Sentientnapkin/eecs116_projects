"""python run_pool.py TAG '{cfg json}' [frontend=klt] [workers=20] -> out/TAG/{traj/*.npy, ate.json, summary.txt}; scores vs sf80 mean3 (causal unaligned ATE)."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
tag, cfg = sys.argv[1], json.loads(sys.argv[2]); fe_name = sys.argv[3] if len(sys.argv) > 3 else 'klt'; W = int(sys.argv[4]) if len(sys.argv) > 4 else 20
OUT = H2 + f'out/{tag}/'; os.makedirs(OUT + 'traj', exist_ok=True)
def get_fe():
    if fe_name == 'klt':
        from fe_klt import KLT; return KLT()
    from fe_cache import CachedFE; return CachedFE(fe_name)
def job(fid):
    from vba import VBA
    t = time.time(); fl = Flight(fid)
    try:
        v = VBA(fl, get_fe(), cfg); o = v.run(); np.save(OUT + f'traj/{fid}.npy', o)
        a = float(np.sqrt(np.mean(np.sum((o[:, :3] - fl.gt[:, 1:4]) ** 2, 1)))); a = a if np.isfinite(a) else 99.
        return fid, a, v.nreset, time.time() - t
    except Exception as e:
        import traceback; traceback.print_exc(); return fid, 99., -1, 0
def finish():
    res = [json.load(open(OUT + f'res/{f}.json')) if os.path.exists(OUT + f'res/{f}.json') else [f, 99., -1, 0] for f in ALL]
    d = {f: a for f, a, _, _ in res}; json.dump(dict(ate=d, resets={f: r for f, _, r, _ in res}, sec={f: s for f, _, _, s in res}, cfg=cfg), open(OUT + 'ate.json', 'w'))
    sf = json.load(open(H2 + 'sf80/ate_mean3.json')); from score import table
    a, b = table(d), table(sf)
    lines = [f'{tag} cfg={cfg} fe={fe_name}'] + [f'  {k:9s} {a[k]:.4f}  sf80 {b[k]:.4f}  d={a[k]-b[k]:+.4f}' for k in ('Rooms', 'w13', 'rest26', 'Forest', 'weighted')]
    lines.append(f"  divergences(>2m): {len(a['div'])} {a['div']}  resets total {sum(r for _,_,r,_ in res if r>0)}  mean sec/flight {np.mean([s for _,_,_,s in res]):.0f}")
    open(OUT + 'summary.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
if __name__ == '__main__':
    # usage: run_pool.py TAG CFG FE W   (launcher: spawns W single-thread subprocesses, no multiprocessing/semlock)
    import subprocess
    os.makedirs(OUT + 'res', exist_ok=True)
    if len(sys.argv) > 5 and sys.argv[5] == 'one':
        r = job(sys.argv[6]); json.dump(r, open(OUT + f'res/{r[0]}.json', 'w')); sys.exit()
    ps = []; todo = list(ALL)
    while todo or ps:
        while todo and len(ps) < W:
            f = todo.pop(0); ps.append(subprocess.Popen([sys.executable, __file__, tag, json.dumps(cfg), fe_name, str(W), 'one', f]))
        ps = [p for p in ps if p.poll() is None]; time.sleep(1)
    finish()
