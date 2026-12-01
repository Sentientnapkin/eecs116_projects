#!/usr/bin/env python3
import os,sys,json,hashlib,re,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'research/stage2_translation_adapter')]
import fusion_harness as fh
from research.single_model.run_variant import run_guest_fast
BASE=ROOT/'research/stage2_translation_512_evaluation/artifacts/512'
FLIGHTS=['s3v3va-fo-9300553','s3v3va-ro-9300205','s3v3va-wa-h9500095']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fit():
 pred=json.loads((BASE/'cal24_predictions.json').read_text()); rec=json.loads((BASE/'records/cal24_records.json').read_text()); lookup={(r['flight_id'],tuple(r['raw_indices'])):r for r in pred['rows'] if r['horizon_frames']==10}; seq=[]
 for f in rec:
  es=[]
  with np.load(f['path'],allow_pickle=False) as z:
   for j,h in enumerate(z['input_horizon_frames']):
    a=int(z['input_frame_index_a'][j])*5;b=int(z['input_frame_index_b'][j])*5
    if int(h)==10 and b%10==0:
     r=lookup[(f['id'],(a,b))]; assert r['row_index']==j and r['frame_pair']==[a,b] and np.allclose(r['timestamps_s'],z['input_endpoint_times_s'][j],atol=1e-9,rtol=0)
     es.append(np.array(r['prediction_body_m'])-z['label_gt_body_displacement_m'][j])
  assert len(es)==119;seq.append(np.array(es))
 x=np.stack(seq);mu=x.mean((0,1)); y=x-mu;rho=float(np.sum(y[:,:-1]*y[:,1:])/np.sum(y[:,:-1]**2));sigma=float(np.sqrt(np.mean(y*y)))
 return {'mean':mu.tolist(),'rho':rho,'sigma':sigma,'corr_axes':[float(np.corrcoef(y[:,:-1,i].ravel(),y[:,1:,i].ravel())[0,1]) for i in range(3)],'n_flights':len(seq),'n_pairs':x.shape[0]*x.shape[1]}
def synthetic(rho,sig):
 rng=np.random.default_rng(20261128); n=100000; b=rng.normal(0,sig,(n,3)); q=rng.normal(0,sig*math.sqrt(1-rho*rho),(n,3)); c=rho*b+q; w=c-rho*b
 # AR noise precision and innovation model checked against direct multivariate Gaussian conditioning.
 nis=np.sum(w*w,axis=1)/(sig*sig*(1-rho*rho));corr=[float(np.corrcoef(w[:,i],b[:,i])[0,1]) for i in range(3)]
 # Jacobian of linearized old and current displacement with respect to positions.
 H=np.array([[-1-rho,1.,rho]]); v=np.array([.2,-.3,.7]);eps=1e-6
 fun=lambda u: (u[1]-u[0])-rho*(u[0]-u[2]);fd=np.array([(fun(v+np.eye(3)[i]*eps)-fun(v-np.eye(3)[i]*eps))/(2*eps) for i in range(3)])
 return {'samples':n,'innovation_nis_mean':float(nis.mean()),'expected_nis':3,'innovation_old_noise_corr':corr,'jacobian_max_fd_error':float(np.max(np.abs(fd-H[0]))),'passed':bool(abs(nis.mean()-3)<.03 and max(map(abs,corr))<.012 and np.max(np.abs(fd-H[0]))<1e-8)}
def patch(dst):
 orig(dst);s=dst.read_text();needle='  fprintf(stderr,"RT_EVENT %d %d\\n",k,target);'
 code='''  #define CA_BIAS(i) ((i)==0?CA_B0:((i)==1?CA_B1:CA_B2))
  double sd=OR_RT_ABS; int haveprev=0;
  if(k>=20) {
   int prev=-1, pmatches=0;
   for(int ci2=0;ci2<nclones;ci2++) if(or_cfr[clones[ci2].id&1023]==k-20){prev=ci2;pmatches++;}
   if(pmatches!=1 || !cached_prediction_valid[k-10]) { fprintf(stderr,"RT_SKIP_PREV %d %d matches=%d\\n",k,k-20,pmatches); return; }
   double dp[3],hp[3],sp[9]; for(int i=0;i<3;i++) dp[i]=clones[c].p[i]-clones[prev].p[i];
   m3tvec(clones[prev].R,dp,hp);skew(hp,sp);
   for(int i=0;i<3;i++) { r[i]-=CA_RHO*(cached_prediction[k-10][i]-CA_BIAS(i)-hp[i]);
    for(int j=0;j<3;j++) {
     or_H[i*MAXD+CORE+6*c+3+j]-=CA_RHO*clones[prev].R[3*j+i];
     or_H[i*MAXD+CORE+6*prev+3+j]+=CA_RHO*clones[prev].R[3*j+i];
     or_H[i*MAXD+CORE+6*prev+j]-=CA_RHO*sp[3*i+j];
    }
   }
   sd*=sqrt(1-CA_RHO*CA_RHO);haveprev=1;
  }
  for(int i=0;i<3;i++) r[i]-=CA_BIAS(i);
  /* Innovation covariance H P H^T + R, Gaussian elimination for pre-update NIS. */
  double a[3][4];for(int i=0;i<3;i++){for(int j=0;j<3;j++){double v=(i==j?sd*sd:0);for(int x=0;x<D;x++)for(int y=0;y<D;y++)v+=or_H[i*MAXD+x]*Pm[x*MAXD+y]*or_H[j*MAXD+y];a[i][j]=v;}a[i][3]=r[i];}
  for(int i=0;i<3;i++){double d=a[i][i]; if(d<=0){fprintf(stderr,"RT_BAD_NIS %d\\n",k);return;}for(int j=i;j<4;j++)a[i][j]/=d;for(int x=i+1;x<3;x++){double t=a[x][i];for(int j=i;j<4;j++)a[x][j]-=t*a[i][j];}}
  double v[3];for(int i=2;i>=0;i--){v[i]=a[i][3];for(int j=i+1;j<3;j++)v[i]-=a[i][j]*v[j];}double nis=0;for(int i=0;i<3;i++)nis+=r[i]*v[i];
  fprintf(stderr,"RT_NIS %d %.12g %d\\n",k,nis,haveprev);
'''
 assert needle in s;s=s.replace(needle,code+needle,1);s=s.replace('{ double sd=OR_RT_ABS; s1_rt_try++;','{ s1_rt_try++;',1);dst.write_text(s)
def main():
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 predpath=BASE/'original24_predictions.json'; pred=json.loads(predpath.read_text());cal=fit();syn=synthetic(cal['rho'],cal['sigma']);assert syn['passed'];(HERE/'calibration_synthetic.json').write_text(json.dumps({'calibration':cal,'synthetic':syn},indent=2)+'\n')
 assert pred['schema']=='stage2-scaling-causal-predictions-v1' and pred['split']=='frozen-24-VAL' and not pred['skipped_rows']; assert sha(BASE/'checkpoint_best_69ffceb359c933d3.pt')==pred['checkpoint_sha256']
 assert pred['checkpoint_sha256']==json.loads((BASE/'cal24_predictions.json').read_text())['checkpoint_sha256']
 # Match original 96 causal input hashes and frame identities; timestamps/pairs are checked by harness.
 old=json.loads((ROOT/'research/stage2_translation_adapter/artifacts/val_predictions.json').read_text()); om={(r['flight_id'],tuple(r['frame_pair'])):r for r in old['rows']};assert len(om)==len(pred['rows'])
 for r in pred['rows']:
  o=om[(r['flight_id'],tuple(r['frame_pair']))];assert r['input_sha256']==o['input_sha256'] and r['timestamps_s']==o['timestamps_s'] and r['horizon_frames']==o['horizon_frames']
 global orig;orig=fh.patch_source;fh.patch_source=patch
 baseflags=(fh.SEB/'gen3/agents/anchors/builds/snace6e1/flags.txt').read_text().strip();common=' '.join(x for x in baseflags.split() if not x.startswith(('AN_ACE=','AN_DTH=','AN_CEF=')))+' AN_ACE=0 CLONE_EVERY=10 MAX_CLONES=8 OR=1 OR_CACHED=1 OR_RT_ON=1 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_EXACT_AGE=1 OR_NK=0 OR_SCALE=0 OR_VEL_ON=0 OR_GRAV_ON=0 OR_BG_ON=0 OR_BA_ON=0 OR_ROT_ON=0 OR_DZ_ON=0 OR_ALT_ON=0'
 # Exactly one predeclared model: CAL24 bias, scalar pooled AR(1) and stationary RMS sigma.
 flags=common+f' OR_RT_ABS={cal["sigma"]:.12g} CA_RHO={cal["rho"]:.12g}' + ''.join(f' CA_B{i}={v:.12g}' for i,v in enumerate(cal['mean']))
 # Preprocessor function-like macro is avoided; literal indexed array generated in private source.
 result=json.loads((HERE/'results.json').read_text()) if (HERE/'results.json').exists() else {'calibration':cal,'synthetic':syn,'prediction_sha256':sha(predpath),'checkpoint_sha256':pred['checkpoint_sha256'],'control_source':'existing identical no-measurement policy','arms':{}}
 assert result['prediction_sha256']==sha(predpath) and result['calibration']==cal
 result['status']='running'
 out=HERE/'artifacts'; controls=json.loads((ROOT/'research/stage2_translation_adapter/artifacts/fusion_status.json').read_text())['arms']
 for f in FLIGHTS:
  for arm in ['control','ar1','naive']:
   if (f+'/'+arm) in result['arms']: continue
   root=out/f;pool=root/'pool';pool.mkdir(parents=True,exist_ok=True);link=pool/(f+'.zip');link.unlink(missing_ok=True);link.symlink_to((fh.KEEP/(f+'.zip')).resolve());header=fh.make_header(pred,f)
   armflags=flags if arm!='naive' else common+' OR_RT_ABS=0.35 CA_RHO=0 CA_B0=0 CA_B1=0 CA_B2=0'
   wasm=fh.build(f,header,arm,armflags+f' CACHED_ON={int(arm!="control")}',output_root=root);score=run_guest_fast(wasm,pool,root/'runs',workers=1,name=f+'_'+arm);row=json.loads(score.read_text())['rows'][0];assert row['completed'] and not row.get('failure') and not row.get('filled_full',0)
   logs=list((score.parent/f/'report/logs').glob('*/stderr.txt'));assert len(logs)==1;s=logs[0].read_text();events=[tuple(map(int,x)) for x in re.findall(r'^RT_EVENT (\d+) (\d+)$',s,re.M)];assert events==[(k,k-10) for k in range(10,1200,10)] and not re.findall(r'^RT_(?:SKIP|BAD)',s,re.M)
   nis=[float(x) for x in re.findall(r'^RT_NIS \d+ ([\d.eE+-]+) \d+$',s,re.M)];assert len(nis)==119
   ate=float(row['ate_full']);oldctl=controls[f+'/same_policy_no_measurement']['ate_full_m'];
   if arm=='control':assert abs(ate-oldctl)<1e-10,(ate,oldctl)
   result['arms'][f+'/'+arm]={'ate_m':ate,'delta_vs_control_m':ate-oldctl,'events':events,'nis_mean':float(np.mean(nis)),'nis_p95':float(np.quantile(nis,.95)),'nis_gt_chi2_95_fraction':float(np.mean(np.array(nis)>7.8147279)),'score':str(score),'log':str(logs[0]),'wasm_sha256':sha(wasm)};(HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(f,arm,ate,flush=True)
 result['status']='complete';(HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
