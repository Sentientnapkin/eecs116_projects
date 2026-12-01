#!/usr/bin/env python3
"""Build/run local cached-prediction diagnostic WASM; no NN inference in WASM fuel."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; SEB=ROOT.parent
FIX=ROOT/'research/stage2_translation_full/high_compute_audit/relative_translation_oracle/fixed_schedule'
SRC=FIX/'source_fixed_schedule.c'; TOOL=SEB/'tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'
NATIVE=Path('/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native')
PY=SEB/'venv-teacher/bin/python'; KEEP=SEB/'gen3/out/keep'
EXPECTED=[(k,k-10) for k in range(10,1200,10)]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def selected_ids():
 m=json.loads((ROOT/'research/stage2_translation_pilot/fixed_manifest.json').read_text())
 out={}
 for r in m['val']:
  eid=r['id']; cls={'fo':'forest','ro':'room','wa':'warehouse'}[eid.split('-')[1]]
  out.setdefault(cls,eid)
 if set(out)!={'forest','room','warehouse'}: raise RuntimeError('frozen24VAL missing a setting class')
 return out

def make_header(predictions, flight):
 rows=[r for r in predictions['rows'] if r['flight_id']==flight and r['horizon_frames']==10]
 by_end={}
 for r in rows:
  a,b=map(int,r['raw_indices'])
  if b-a!=10 or r['frame_pair']!=[a,b]: raise RuntimeError(f'{flight}: nonexact K10 row {r}')
  if b%10==0: by_end[b]=np.asarray(r['prediction_body_m'],float)
 if sorted(by_end)!=list(range(10,1200,10)):
  miss=sorted(set(range(10,1200,10))-set(by_end)); extra=sorted(set(by_end)-set(range(10,1200,10)))
  raise RuntimeError(f'{flight}: expected exactly119 K10 `(k-10,k)` rows; missing={miss[:8]} extra={extra[:8]}')
 lines=['/* Generated from checkpoint-hashed causal predictions; body displacement, older frame. */','static const double cached_prediction[1200][3] = {']
 for k in range(1200):
  v=by_end.get(k,np.zeros(3)); lines.append(' {%0.9g,%0.9g,%0.9g},'%(v[0],v[1],v[2]))
 lines+=['};','static const unsigned char cached_prediction_valid[1200] = {']
 lines.append(' '+','.join('1' if k in by_end else '0' for k in range(1200)))
 lines+=['};']
 return '\n'.join(lines)+'\n'

def patch_source(dst):
 s=SRC.read_text()
 # Cached branch has no GT table lookup, GT pose channel, or GT feature callback.
 mark='/* ===================== i3 ORACLE HARNESS (offline diagnostics ONLY; reads an embedded GT table) ===================== */'
 s=s.replace(mark,mark+'\n#ifndef OR_CACHED\n#define OR_CACHED 0\n#endif\n#if OR_CACHED\n#include \"cached_predictions.h\"\n#endif\n')
 s=s.replace('static const unsigned char or_blob[] = {\n#embed OR_TAB\n};', '#if !OR_CACHED\nstatic const unsigned char or_blob[] = {\n#embed OR_TAB\n};\n#endif')
 start=s.index('static void or_gt('); end=s.index('static void or_init(',start)
 old=s[start:end]
 s=s[:start]+'#if !OR_CACHED\n'+old+'#endif\n'+s[end:]
 start=s.index('static void or_init('); end=s.index('static void or_pre(',start)
 s=s[:start]+'''static void or_init(const double *imu) {
#if OR_CACHED
    (void)imu; or_i=0; or_k=0; memset(or_s,0,sizeof or_s); or_cnt=0;
    s1_rt_try=s1_rt_ok=s1_rt_bad=s1_rt_exact_miss=0; memset(s1_rt_age,0,sizeof s1_rt_age);
    or_cadds=or_cmap_bad=0; for(int oi=0;oi<1024;oi++)or_cfr[oi]=-1;
#else
'''+s[start+len('static void or_init(const double *imu) {\n'):end]+'''#endif
}
'''+s[end:]
 start=s.index('static void or_step(void) {'); end=s.index('/* GT-pose triangulation',start)
 old=s[start:end]
 cached='''#if OR_CACHED
static void or_step(void) {
#if OR_RT_ON
 int k=or_k, target=k-OR_RT_SPAN;
 if(k>0 && or_sched(k,OR_RT_EV,OR_RT_EV,1<<30)) {
  int c=-1, matches=0;
  for(int ci=0;ci<nclones;ci++) if(or_cfr[clones[ci].id&1023]==target){c=ci;matches++;}
  if(matches!=1 || !cached_prediction_valid[k]) { s1_rt_exact_miss++; fprintf(stderr,"RT_SKIP %d %d\\n",k,target); return; }
  int ci=clones[c].id&1023; double z[3],h[3],r[3],sk[9];
  memcpy(z,cached_prediction[k],sizeof z);
  double tmp[3]={pos[0]-clones[c].p[0],pos[1]-clones[c].p[1],pos[2]-clones[c].p[2]};
  m3tvec(clones[c].R,tmp,h); skew(h,sk); memset(or_H,0,sizeof or_H);
  for(int i=0;i<3;i++){ r[i]=z[i]-h[i]; for(int j=0;j<3;j++){
   or_H[i*MAXD+P+j]=clones[c].R[3*j+i];
   or_H[i*MAXD+CORE+6*c+3+j]=-clones[c].R[3*j+i];
   or_H[i*MAXD+CORE+6*c+j]=sk[3*i+j];
  }}
  fprintf(stderr,"RT_EVENT %d %d\\n",k,target);
#if CACHED_ON
  { double sd=OR_RT_ABS; s1_rt_try++; s1_rt_age[OR_RT_SPAN<63?OR_RT_SPAN:63]++; s1_rt_ok+=or_upd(r,3,sd); }
#endif
 }
#endif
}
#else
'''
 s=s[:start]+cached+old+'#endif\n'+s[end:]
 start=s.index('static int or_feat('); brace=s.index('{',start); end=s.index('\n}',brace)+2
 old=s[start:end]
 stub='''static int or_feat(Obs *o, const int *ci, double *pf, double *dz) {
#if OR_CACHED
 (void)o; (void)ci; (void)pf; (void)dz; return 0;
#else
'''+old[brace+1:-1]+'''\n#endif
}'''
 s=s[:start]+stub+s[end:]
 dst.write_text(s)

def build(flight,header,arm,flags,output_root=None):
 output_root=Path(output_root) if output_root else HERE/'artifacts'/'fusion'
 out=output_root/flight/arm; src=out/'src'; src.mkdir(parents=True,exist_ok=True)
 patched=src/'solution.c'; patch_source(patched); shutil.copyfile(FIX/'CMakeLists.template',src/'CMakeLists.txt'); (src/'cached_predictions.h').write_text(header)
 cflags=' '.join('-D'+x for x in flags.split())
 env=os.environ.copy(); env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CMAKE_BUILD_PARALLEL_LEVEL='1')
 commands=[['cmake','-S',str(src),'-B',str(src/'build'),f'-DCMAKE_TOOLCHAIN_FILE={TOOL}',f'-DVIOBENCH_NATIVE_DIR={NATIVE}',f'-DCMAKE_C_FLAGS={cflags}'],['cmake','--build',str(src/'build'),'--parallel','1']]
 for i,cmd in enumerate(commands):
  with (out/f'build_{i}.log').open('w') as log: subprocess.run(cmd,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
 wasm=out/'solution.wasm'; shutil.copyfile(src/'build/solution.wasm',wasm); return wasm

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--predictions',default=str(HERE/'artifacts/val_predictions.json')); ap.add_argument('--synthetic-smoke',action='store_true'); ap.add_argument('--flight',default=None,help='single flight id for bounded synthetic harness smoke'); ap.add_argument('--local-oracle-label-artifact',action='store_true'); ap.add_argument('--sigma',type=float,default=0.35); ap.add_argument('--output-root',default=None); ap.add_argument('--status-output',default=None); ap.add_argument('--checkpoint-status',default=None); ap.add_argument('--model-name',default='96_intermediate'); ap.add_argument('--allow-external-predictions',action='store_true'); args=ap.parse_args()
 predpath=Path(args.predictions); pred=json.loads(predpath.read_text())
 if pred.get('schema')!='causal-finite-relative-translation-v1': raise RuntimeError('wrong prediction artifact schema')
 if args.local_oracle_label_artifact:
  if pred.get('split')!='frozen-24-VAL-local-oracle-label' or pred.get('provenance')!='label_gt_body_displacement_m' or pred.get('deployment_eligible') is not False or pred.get('inference_eligible') is not False:
   raise RuntimeError('oracle controls require an explicitly marked target-only local artifact')
 elif pred.get('split')!='frozen-24-VAL': raise RuntimeError('wrong prediction artifact split')
 if not args.synthetic_smoke and not args.local_oracle_label_artifact:
  stpath=Path(args.checkpoint_status) if args.checkpoint_status else ROOT/'research/stage2_translation_intermediate/artifacts/training_status.json'
  st=json.loads(stpath.read_text())
  if st.get('status')!='training_complete' or st.get('epoch_completed')!=200 or pred.get('checkpoint_sha256')!=st.get('best_checkpoint_sha256'):
   raise RuntimeError('production fusion requires final 200-epoch best checkpoint export')
 if not (args.synthetic_smoke or args.allow_external_predictions or predpath.resolve().is_relative_to((HERE/'artifacts').resolve())): raise RuntimeError('refusing predictions outside adapter artifacts')
 cap=subprocess.run([str(ROOT/'research/stage1_20261128/storage/capacity_gate.py'),'check'],capture_output=True,text=True,timeout=30)
 if cap.returncode: raise RuntimeError('capacity gate failed: '+cap.stdout[-500:]+cap.stderr[-500:])
 if not (0 < args.sigma <= 1.0): raise ValueError('sigma must be in (0,1] m')
 ids=selected_ids(); ids={k:v for k,v in ids.items() if args.flight is None or v==args.flight}
 if args.flight and args.flight not in ids.values(): raise RuntimeError('requested smoke flight is not in frozen24VAL')
 manifest=json.loads((ROOT/'research/stage2_translation_intermediate/data_manifest.json').read_text())
 records={r['id']:r for r in manifest['data_shards']['val']}; baseflags=(SEB/'gen3/agents/anchors/builds/snace6e1/flags.txt').read_text().strip()
 common=' '.join(x for x in baseflags.split() if not x.startswith(('AN_ACE=','AN_DTH=','AN_CEF=')))+' AN_ACE=0 CLONE_EVERY=10 MAX_CLONES=8 OR=1 OR_CACHED=1 OR_RT_ON=1 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS='+str(args.sigma)+' OR_RT_EXACT_AGE=1 OR_NK=0 OR_SCALE=0 OR_VEL_ON=0 OR_GRAV_ON=0 OR_BG_ON=0 OR_BA_ON=0 OR_ROT_ON=0 OR_DZ_ON=0 OR_ALT_ON=0 OR_POS_ON=0'
 local_oracle=bool(args.local_oracle_label_artifact)
 status_path=Path(args.status_output) if args.status_output else (HERE/'artifacts/fusion_status.json' if not local_oracle else HERE/'artifacts/local_oracle/fusion_status.json')
 output_root=Path(args.output_root) if args.output_root else (HERE/'artifacts/fusion' if not local_oracle else HERE/'artifacts/local_oracle/builds')
 measurement_arm='oracle_translation' if local_oracle else 'cached_translation'
 summary={'status':'running','model_name':args.model_name,'scope':'local oracle target-only backend diagnostic; not inference/deployment input' if local_oracle else 'local cached-prediction filter diagnostic; no neural inference in WASM; no GT measurement/pose/tilt channel; frozen24VAL only','local_oracle_label_artifact':local_oracle,'synthetic_only':bool(args.synthetic_smoke),'model_results_valid':not bool(args.synthetic_smoke or local_oracle),'prediction_artifact':str(predpath.resolve()),'prediction_sha256':sha(predpath),'checkpoint_sha256':pred.get('checkpoint_sha256'),'covariance_sigma_m':args.sigma,'fuel_scope':'WASM filter only; excludes neural model inference','clone_policy':{'AN_ACE':0,'CLONE_EVERY':10,'MAX_CLONES':8,'events':'exact (k-10,k), k=10,...,1190'},'arms':{}}
 status_path.parent.mkdir(parents=True,exist_ok=True); status_path.write_text(json.dumps(summary,indent=2)+'\n')
 sys.path.insert(0,str(ROOT)); from research.single_model.run_variant import run_guest_fast
 for cls,eid in ids.items():
  if not (KEEP/f'{eid}.zip').is_file(): raise RuntimeError(f'missing local VAL archive {eid}')
  header=make_header(pred,eid); pool=output_root/eid/'pool'; pool.mkdir(parents=True,exist_ok=True)
  link=pool/f'{eid}.zip'; link.unlink(missing_ok=True); link.symlink_to((KEEP/f'{eid}.zip').resolve())
  for arm,cached in [('same_policy_no_measurement',0),(measurement_arm,1)]:
   wasm=build(eid,header,arm,common+f' CACHED_ON={cached}',output_root=output_root)
   score=run_guest_fast(wasm,pool,output_root/'runs',workers=1,name=f'{eid}_{arm}')
   data=json.loads(score.read_text()); rows=data['rows']
   if len(rows)!=1 or not rows[0].get('completed') or rows[0].get('failure') or rows[0].get('ate_full') is None or rows[0].get('filled_full',0): raise RuntimeError(f'{eid}/{arm}: trajectory incomplete')
   logs=list((score.parent/eid/'report/logs').glob('*/stderr.txt'))
   if len(logs)!=1: raise RuntimeError(f'{eid}/{arm}: stderr missing')
   log=logs[0].read_text(errors='replace'); events=[tuple(map(int,x)) for x in re.findall(r'^RT_EVENT (\d+) (\d+)$',log,re.M)]; skips=re.findall(r'^RT_SKIP (\d+) (\d+)$',log,re.M)
   if events!=EXPECTED or skips: raise RuntimeError(f'{eid}/{arm}: exact event gate failed events={len(events)} skips={len(skips)}')
   summary['arms'][f'{eid}/{arm}']={'status':'complete','score_path':str(score),'ate_full_m':rows[0]['ate_full'],'events':len(events),'event_pairs':events,'skips':skips,'wasm_sha256':sha(wasm),'workers':1}
   status_path.parent.mkdir(parents=True,exist_ok=True); status_path.write_text(json.dumps(summary,indent=2)+'\n')
  a=summary['arms'][f'{eid}/same_policy_no_measurement']['ate_full_m']; b=summary['arms'][f'{eid}/{measurement_arm}']['ate_full_m']
  summary['arms'][f'{eid}/paired_delta_m']=b-a
 summary.update(status='complete',completed_flights=len(ids),completed_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())
 status_path.parent.mkdir(parents=True,exist_ok=True); status_path.write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps({'status':summary['status'],'flights':len(ids),'arms':summary['arms']},indent=2))
if __name__=='__main__': main()
