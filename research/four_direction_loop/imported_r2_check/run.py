import os,json,hashlib,subprocess,pathlib,numpy as np
R=pathlib.Path(__file__).resolve().parent
P=R.parents[2];B=pathlib.Path('/data/backups/rganapa/Sebastian');G=B/'gen3';PY=B/'venv-teacher/bin/python'
F=G/'research/round4_20261127/fuel'; candidate=P/'eecs116_vio/agents/exp/r2-fuelexact/r2-fuelexact.wasm'
def atomic(d):
 p=R/'status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
state={'status':'running','phase':'identity','candidate_sha256':sha(candidate),'source_commit':'26e46304','test745_opened':False}
try:
 if state['candidate_sha256']!='83c1957883af70b2e6b1a0b0f01a40d1b5c05b3fee0bee1fc547b48e2d6ac6fd':raise RuntimeError('candidate hash differs')
 atomic(state);env={**os.environ,'MAXF':'1200','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
 with (R/'identity.log').open('w') as log:subprocess.run([str(PY),str(F/'trajectory_gate.py'),str(candidate),str(R/'identity.json')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
 identity=json.loads((R/'identity.json').read_text())
 if identity['status']!='pass' or len(identity['rows'])!=6 or any(x['frames']!=1200 for x in identity['rows']):raise RuntimeError('parity gate failed')
 state.update(phase='fuel',identity=identity);atomic(state)
 flights=R/'flights.txt';flights.write_text(''.join(str(F/'panel6'/(x+'.zip'))+'\n' for x in (F/'profile_ids.txt').read_text().splitlines()))
 with (R/'fuel.log').open('w') as log:subprocess.run([str(PY),str(G/'research/i1/prof_run.py'),str(candidate),str(flights),str(R/'frames'),'2'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
 rows=[]
 for x in (F/'profile_ids.txt').read_text().splitlines():
  with np.load(R/'frames'/(x+'.npz')) as z:
   a=z['tot'];rows.append({'id':x,'frames':len(a),'peak':int(a.max()),'mean':float(a.mean()),'p95':float(np.percentile(a,95))})
  if len(a)!=1200:raise RuntimeError('incomplete fuel run')
 state.update(status='complete',phase='complete',fuel=rows,peak_fuel=max(x['peak'] for x in rows));atomic(state)
except BaseException as e:
 state.update(status='failed',error=repr(e));atomic(state);raise
