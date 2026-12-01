"""harvest.py NAME : pull per-flight fuel (max/mean) and ORS stderr stats out of gen3/evals/p1_NAME, write res/NAME.fuel.json, delete the eval dir."""
import sys, glob, json, re, shutil, numpy as np
from pathlib import Path
n = sys.argv[1]; E = Path('/data/backups/rganapa/Sebastian/gen3/evals/p1_' + n); out = {}
for fp in glob.glob(str(E / 'val90/*/*/report/logs/*/fuel.npy')):
    fid = Path(fp).parents[3].name; f = np.load(fp).ravel(); d = Path(fp).parent
    ors = None
    for sp in d.glob('stderr.txt'):
        m = re.findall(r'ORS (\d+) (\d+) (\d+) ([\d.]+)', sp.read_text(errors='ignore'))
        if m: ors = [float(x) for x in m[-1]]
    out[fid] = dict(fmax=float(f.max()), fmean=float(f.mean()), n=int(len(f)), fsum=float(f.sum()), ors=ors)
json.dump(out, open(Path(__file__).parent / 'res' / (n + '.fuel.json'), 'w'))
shutil.rmtree(E, ignore_errors=True)
