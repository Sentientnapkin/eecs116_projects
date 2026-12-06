#!/usr/bin/env python3
"""Research-only frozen-panel persistent measurement bias experiment."""
import os, sys, json, hashlib, re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'research/stage2_translation_adapter')]
import fusion_harness as fh
from research.single_model.run_variant import run_guest_fast
BASE=ROOT/'research/stage2_translation_512_evaluation/artifacts/512'
F=['s3v3va-fo-9300553','s3v3va-ro-9300205','s3v3va-wa-h9500095']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cal():
 pred=json.loads((BASE/'cal24_predictions.json').read_text()); rec=json.loads((BASE/'records/cal24_records.json').read_text()); lookup={(r['flight_id'],tuple(r['raw_indices'])):r for r in pred['rows'] if r['horizon_frames']==10}; seq=[]
 for f in rec:
  e=[]
  with np.load(f['path'],allow_pickle=False) as z:
   for j,h in enumerate(z['input_horizon_frames']):
    a=int(z['input_frame_index_a'][j])*5;b=int(z['input_frame_index_b'][j])*5
    if int(h)==10 and b%10==0:
     p=lookup[(f['id'],(a,b))]; assert p['row_index']==j and p['frame_pair']==[a,b] and np.allclose(p['timestamps_s'],z['input_endpoint_times_s'][j],atol=1e-9,rtol=0)
     e.append(np.array(p['prediction_body_m'])-z['label_gt_body_displacement_m'][j])
  assert len(e)==119; seq.append(e)
 x=np.array(seq); means=x.mean(1); within=float(np.mean(np.var(x,axis=1,ddof=1))); between=float(np.mean(np.var(means,axis=0,ddof=1))); B=max(0.,between-within/119); W=within
 return {'mean':x.mean((0,1)).tolist(),'bias_variance_m2':B,'white_variance_m2':W,'between_flight_mean_variance':between,'within_flight_variance':within,'flight_count':24,'events_per_flight':119,'note':'random-intercept method of moments, isotropic; subtracts within/119 under iid assumption; residual autocorrelation violates that assumption'}
def patch(dst):
 orig(dst); s=dst.read_text(); assert '#define CORE 18' in s;s=s.replace('#define CORE 18','#define CORE 24',1)
 s=s.replace('static double vk_nom[3];','static double bias_nom[3];\nstatic double vk_nom[3];',1)
 needle='    rot_right(R0, dx + TH0);'; assert needle in s;s=s.replace(needle,'    for (int i=0;i<3;i++) bias_nom[i]+=dx[18+i];\n'+needle,1)
 needle='    D = CORE;\n    double gm[3]';assert needle in s;s=s.replace(needle,'    D = CORE;\n    memset(bias_nom,0,sizeof bias_nom); for(int i=0;i<3;i++) Pm[(18+i)*MAXD+18+i]=PB_VAR;\n    double gm[3]',1)
 needle='memset(Pm, 0, sizeof Pm); D = CORE;\n    double ts = MOVE_TILT_STD';assert needle in s;s=s.replace(needle,'memset(Pm, 0, sizeof Pm); D = CORE;\n    memset(bias_nom,0,sizeof bias_nom); for(int i=0;i<3;i++) Pm[(18+i)*MAXD+18+i]=PB_VAR;\n    double ts = MOVE_TILT_STD',1)
 needle='  fprintf(stderr,"RT_EVENT %d %d\\n",k,target);'; assert needle in s
 code='''  const double mu[3]={PB_M0,PB_M1,PB_M2};
  for(int i=0;i<3;i++){r[i]-=mu[i]+bias_nom[i];or_H[i*MAXD+18+i]=1;}
  double a[3][4];for(int i=0;i<3;i++){for(int j=0;j<3;j++){double v=(i==j?OR_RT_ABS*OR_RT_ABS:0);for(int x=0;x<D;x++)for(int y=0;y<D;y++)v+=or_H[i*MAXD+x]*Pm[x*MAXD+y]*or_H[j*MAXD+y];a[i][j]=v;}a[i][3]=r[i];}
  for(int i=0;i<3;i++){double d=a[i][i];if(d<=0){fprintf(stderr,"RT_BAD_NIS %d\\n",k);return;}for(int j=i;j<4;j++)a[i][j]/=d;for(int x=i+1;x<3;x++){double t=a[x][i];for(int j=i;j<4;j++)a[x][j]-=t*a[i][j];}}
  double v[3];for(int i=2;i>=0;i--){v[i]=a[i][3];for(int j=i+1;j<3;j++)v[i]-=a[i][j]*v[j];}double nis=0;for(int i=0;i<3;i++)nis+=r[i]*v[i];fprintf(stderr,"RT_NIS %d %.12g\\n",k,nis);
'''
 s=s.replace(needle,code+needle,1);dst.write_text(s)
def truth_predictions(pred,calib,mode):
 import copy
 p=copy.deepcopy(pred); rec={r['id']:r for r in json.loads((BASE/'records/original24_records.json').read_text())}; rng=np.random.default_rng(20261129)
 for f in F:
  bypair={}
  with np.load(rec[f]['path'],allow_pickle=False) as z:
   for j,h in enumerate(z['input_horizon_frames']):
    if int(h)==10:
     a=int(z['input_frame_index_a'][j])*5;b=int(z['input_frame_index_b'][j])*5; bypair[(a,b)]=z['label_gt_body_displacement_m'][j].copy()
  bias=rng.normal(0,np.sqrt(calib['bias_variance_m2']),3)
  for r in p['rows']:
   if r['flight_id']==f and r['horizon_frames']==10:
    val=bypair[tuple(r['raw_indices'])]
    if mode=='noisy':val=val+np.array(calib['mean'])+bias+rng.normal(0,np.sqrt(calib['white_variance_m2']),3)
    r['prediction_body_m']=val.tolist()
 return p
def main():
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'); assert json.loads((HERE/'synthetic.json').read_text())['passed']
 c=cal(); predpath=BASE/'original24_predictions.json'; pred=json.loads(predpath.read_text()); assert pred['checkpoint_sha256']==json.loads((BASE/'cal24_predictions.json').read_text())['checkpoint_sha256']; assert pred['split']=='frozen-24-VAL' and not pred['skipped_rows']
 assert sha(BASE/'checkpoint_best_69ffceb359c933d3.pt')==pred['checkpoint_sha256']; old=json.loads((ROOT/'research/stage2_translation_adapter/artifacts/val_predictions.json').read_text()); lookup={(r['flight_id'],tuple(r['frame_pair'])):r for r in old['rows']};assert len(lookup)==len(pred['rows'])
 for r in pred['rows']:
  o=lookup[(r['flight_id'],tuple(r['frame_pair']))];assert r['input_sha256']==o['input_sha256'] and r['timestamps_s']==o['timestamps_s'] and r['horizon_frames']==o['horizon_frames']
 global orig;orig=fh.patch_source;fh.patch_source=patch
 baseflags=(fh.SEB/'gen3/agents/anchors/builds/snace6e1/flags.txt').read_text().strip();common=' '.join(x for x in baseflags.split() if not x.startswith(('AN_ACE=','AN_DTH=','AN_CEF=')))+' AN_ACE=0 CLONE_EVERY=10 MAX_CLONES=8 OR=1 OR_CACHED=1 OR_RT_ON=1 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_EXACT_AGE=1 OR_NK=0 OR_SCALE=0 OR_VEL_ON=0 OR_GRAV_ON=0 OR_BG_ON=0 OR_BA_ON=0 OR_ROT_ON=0 OR_DZ_ON=0 VKC=0'
 flags=common+f' OR_RT_ABS={np.sqrt(c["white_variance_m2"]):.12g} PB_VAR={c["bias_variance_m2"]:.12g}'+''.join(f' PB_M{i}={v:.12g}' for i,v in enumerate(c['mean']))
 result={'status':'running','calibration':c,'prediction_sha256':sha(predpath),'checkpoint_sha256':pred['checkpoint_sha256'],'arms':{}}
 path=HERE/'results.json'
 if path.exists():
  result=json.loads(path.read_text());assert result['calibration']==c and result['prediction_sha256']==sha(predpath)
 path.write_text(json.dumps(result,indent=2)+'\n')
 # Freeze synthetic seed and parameters before any panel access. Order controls, exact oracle, matched-model noisy oracle, learned.
 for arm in ['control','perfect','noisy','learned']:
  p=truth_predictions(pred,c,arm) if arm in ['perfect','noisy'] else pred
  for f in F:
   key=f+'/'+arm
   if key in result['arms']:continue
   root=HERE/'artifacts'/f; pool=root/'pool';pool.mkdir(parents=True,exist_ok=True);link=pool/(f+'.zip');link.unlink(missing_ok=True);link.symlink_to((fh.KEEP/(f+'.zip')).resolve()); header=fh.make_header(p,f)
   wasm=fh.build(f,header,arm,flags+f' CACHED_ON={int(arm!="control")}',output_root=root); score=run_guest_fast(wasm,pool,root/'runs',workers=1,name=f+'_'+arm); row=json.loads(score.read_text())['rows'][0];assert row['completed'] and not row.get('failure') and not row.get('filled_full',0)
   logs=list((score.parent/f/'report/logs').glob('*/stderr.txt'));assert len(logs)==1;s=logs[0].read_text();events=[tuple(map(int,x)) for x in re.findall(r'^RT_EVENT (\d+) (\d+)$',s,re.M)];assert events==[(k,k-10) for k in range(10,1200,10)] and not re.findall(r'^RT_(?:SKIP|BAD)',s,re.M)
   nis=[float(x) for x in re.findall(r'^RT_NIS \d+ ([\d.eE+-]+)$',s,re.M)];assert len(nis)==119
   result['arms'][key]={'ate_m':float(row['ate_full']),'nis_mean':float(np.mean(nis)),'nis_gt_95_fraction':float(np.mean(np.array(nis)>7.8147279)),'events':events,'wasm_sha256':sha(wasm),'score':str(score),'log':str(logs[0])};path.write_text(json.dumps(result,indent=2)+'\n');print(key,row['ate_full'],flush=True)
 result['status']='complete';path.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
