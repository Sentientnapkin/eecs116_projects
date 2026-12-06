#!/usr/bin/env python3
"""Freeze six corrected-depth24 control pairs before expanded noise runs."""
import hashlib, json, time
from pathlib import Path

ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
ST=ROOT/'research/stage1_20261128'; SRC=ST/'depth_validation'; OUT=ST/'depth_noise_expanded'
EPISODES=['s3v3va-ro-9300005','s3v3va-ro-9300009',
          's3v3va-wa-9300305','s3v3va-wa-9300300',
          's3v3va-fo-9300457','s3v3va-fo-9300452']
CLASSES={'ro':'room','wa':'warehouse','fo':'forest'}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def score_row(path,ep):
 p=Path(path)
 if not p.is_file(): raise RuntimeError(f'baseline score missing: {p}')
 d=json.loads(p.read_text()); rows=[r for r in d.get('rows',[]) if r.get('episode')==ep]
 if len(rows)!=1: raise RuntimeError(f'{ep}: expected one baseline score row in {p}')
 r=rows[0]
 if not r.get('completed') or r.get('error') or r.get('failure') or r.get('ate_full') is None or r.get('filled_full',0):
  raise RuntimeError(f'{ep}: incomplete or invalid historical score row: {r}')
 return {'score_path':str(p),'score_sha256':sha(p),'ate_full_m':float(r['ate_full']),
         'filled_full':int(r.get('filled_full',0)),
         'fuel':{k:r.get(k) for k in ('peak_fuel_per_frame','median_fuel_per_frame','p95_fuel_per_frame')},
         'frames':r.get('frames'),'duration_s':r.get('duration_s')}

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 status_path=SRC/'status.json'; status=json.loads(status_path.read_text())
 if status.get('status')!='complete' or len(status.get('episodes',{}))!=24: raise RuntimeError('corrected-depth24 baseline is not complete')
 rows={}
 for ep in EPISODES:
  x=status['episodes'].get(ep)
  if not x or x.get('status')!='complete': raise RuntimeError(f'{ep}: missing completed depth24 baseline')
  if x.get('anchor_ate') is not None and x.get('off_ate_identical_to_anchor') is not True:
   raise RuntimeError(f'{ep}: available no-depth anchor comparison is not exact')
  if not x.get('active_sha256'): raise RuntimeError(f'{ep}: perfect-depth active binary hash missing')
  ref=Path(x['reference']['npz'])
  local_zip=Path('/data/backups/rganapa/Sebastian/gen3/out/keep')/(ep+'.zip')
  if not ref.is_file() or not local_zip.is_file(): raise RuntimeError(f'{ep}: required local depth or evaluator asset missing')
  class_code=ep.split('-')[1]
  rows[ep]={'class':CLASSES[class_code],'baseline_status':'complete',
    'depth_npz':str(ref),'depth_npz_sha256':sha(ref),'evaluator_zip':str(local_zip),'evaluator_zip_sha256':sha(local_zip),
    'no_depth':score_row(x['off']['scores'],ep),'perfect_depth':score_row(x['active']['scores'],ep),
    'no_depth_anchor_match':x.get('off_ate_identical_to_anchor'),
    'anchor_ate_m':x.get('anchor_ate'),
    'corrected_depth24_active_wasm_sha256':x['active_sha256'],
    'protocol_flags':x['flags'],'class_code':class_code}
 gate={'criterion':'all six episodes have completed paired no-depth/perfect-depth results; every available frozen-anchor comparison is exact',
       'all_passed':True,'flight_count':len(rows),'class_count':len(CLASSES),
       'anchor_match_count':sum(v['no_depth_anchor_match'] is True for v in rows.values()),
       'anchor_unavailable_count':sum(v['no_depth_anchor_match'] is None for v in rows.values()),
       'paired_no_depth_to_perfect_depth_delta_m':{ep:rows[ep]['perfect_depth']['ate_full_m']-rows[ep]['no_depth']['ate_full_m'] for ep in EPISODES}}
 receipt={'status':'frozen_before_noise','frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
   'source_status_path':str(status_path),'source_status_sha256':sha(status_path),
   'source_metadata':'completed corrected depth24 screen; immutable control values reused only when source/protocol hash matches; some older anchors were not retained',
   'selection':'fixed 2 development flights/class: ro 9300005,9300009; wa 9300305,9300300; fo 9300457,9300452',
   'gate':gate,'episodes':rows,'no_test745_or_submission':True}
 p=OUT/'frozen_cohort.json';p.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
 print(json.dumps({'status':receipt['status'],'sha256':sha(p),'gate':gate},indent=2))

if __name__=='__main__':main()
