import sys,json
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/s2_iter')
from s2lib import *
sub=__import__('pathlib').Path('/data/backups/rganapa/Sebastian/tmp/sub60')
lib.evalpool('st_nullc',lib.S/'builds/s2_null_closed/solution.wasm',sub,workers=10)
ref={r['id']:r['ate'] for r in json.load(open(G/'evals/st_s1B149_r0__val749.json'))}
d=json.load(open(G/'evals/st_nullc__sub60.json'))
print('closed vs B149 maxdiff',max(abs(r['ate']-ref[r['id']]) for r in d if r['ate'] is not None),len(d))
lib.evalpool('st_nullo',lib.S/'builds/s2_null_open/solution.wasm',sub,workers=10)
import os,time
while not os.path.exists(G/'evals/st_s2_b149d100_r0__val749.json'): time.sleep(60)
ref={r['id']:r['ate'] for r in json.load(open(G/'evals/st_s2_b149d100_r0__val749.json'))}
d=json.load(open(G/'evals/st_nullo__sub60.json'))
print('open vs b149d100 maxdiff',max(abs(r['ate']-ref[r['id']]) for r in d if r['ate'] is not None))
