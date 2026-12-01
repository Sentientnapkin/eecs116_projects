#!/usr/bin/env python3
"""One-class-per-scene MSCKF track trace, gated by binary and coordinate parity."""
import os, sys, json, hashlib, zipfile, csv, io, re, subprocess, shutil
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
GEN=Path('/data/backups/rganapa/Sebastian/gen3')
PY='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
VIOPY='/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python'
TARGETS=['s3v3va-fo-9300479','s3v3va-ro-9300009','s3v3va-wa-9300313']
IDX=[50,105,165,220,280,335,395,450,510,565,625,680,740,795,855,910,970,1025,1085,1145]
OUT=HERE/'snace6e1_depth_comparison.json'; STATUS=HERE/'actual_status.json'
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def set_status(**kw):
 d=json.loads(STATUS.read_text()) if STATUS.exists() else {}
 if kw.get('status') in ('running','complete'):d.pop('error',None)
 d.update(kw);STATUS.write_text(json.dumps(d,indent=2)+'\n')
def image_audit(sid, zip_path, npz_path):
 import cv2
 z=zipfile.ZipFile(zip_path); base=f'{sid}/mav0/cam0/'
 rows=list(csv.reader(io.StringIO(z.read(base+'data.csv').decode())))
 data=np.load(npz_path); frames=data['rgb']; cacheidx=data['cache_frame_indices']; camidx=data['source_camera_indices']
 cache=np.load(f'/data/backups/rganapa/Sebastian/gen3/agents/net/cache/val/{sid}.npz')['frames0']
 if not np.array_equal(frames,cache[cacheidx]): raise RuntimeError(f'{sid}: label grayscale/cache frame mismatch')
 audits=[]
 source_corr=[]
 for li,ci in enumerate(camidx):
  row=rows[int(ci)+1]; ts=int(row[0]); target=float(data['midpoint_times'][li])
  # VIOBench camera timestamps are mid-exposure for these archived episodes.
  delta=target-ts/1e9
  if abs(delta)>1e-6: raise RuntimeError(f'{sid}: camera/depth timestamp mismatch at {ci}: {delta}')
  raw=cv2.imdecode(np.frombuffer(z.read(base+'data/'+row[1]),np.uint8),cv2.IMREAD_GRAYSCALE)
  if raw is None or raw.shape!=(480,640):raise RuntimeError(f'{sid}: unexpected raw image size at {ci}')
  down=cv2.resize(raw,(128,96),interpolation=cv2.INTER_AREA).astype(np.float32)
  ref=frames[li].astype(np.float32)
  corr=float(np.corrcoef(down.ravel(),ref.ravel())[0,1])
  if corr<.98:raise RuntimeError(f'{sid}: raw/cached frame image correlation too low at source index {ci}: {corr}')
  source_corr.append(corr)
  audits.append({'label_index':li,'source_camera_index':int(ci),'source_timestamp_ns':ts,'label_midpoint_s':target,'camera_to_label_time_error_s':delta,'cache_frame_index':int(cacheidx[li])})
 return {'frames':audits,'raw_image_downsample_corr_min':min(source_corr),'raw_image_downsample_corr_mean':float(np.mean(source_corr)),'label_rgb_equals_frames0_cache_exact':True,'source_png_resolution':[640,480]}

def run_guest(wasm, pool, out, name):
 sys.path.insert(0,str(ROOT))
 from research.single_model.run_variant import run_guest_fast
 return Path(run_guest_fast(Path(wasm),Path(pool),Path(out),workers=1,name=name))

def tum_files(score_path):
 root=score_path.parent
 files=list(root.rglob('*.tum'))+list(root.rglob('twist.txt'))
 return {p.relative_to(root).as_posix():sha(p) for p in files}

def parse_trace(folder):
 records={}; cur=None
 for p in folder.rglob('*'):
  if not p.is_file() or p.suffix not in ('.log','.txt'): continue
  try: lines=p.read_text(errors='ignore').splitlines()
  except OSError: continue
  for line in lines:
   if line.startswith('DTR '):
    _,frame,w,h,n=line.split(); cur={'frame':int(frame),'width':int(w),'height':int(h),'live_count':int(n),'tracks':[]};records[cur['frame']]=cur
   elif line.startswith('DTP ') and cur is not None:
    _,slot,x,y,obs,fx,fy=line.split()
    cur['tracks'].append({'slot':int(slot),'x_px':float(x),'y_px':float(y),'clone_observations_retained':int(obs),'lk_residual_x_px':float(fx),'lk_residual_y_px':float(fy)})
 return records

def sparse_metrics(sid, label_path, trace_rows):
 data=np.load(label_path); edge=data['edge']; valid=data['valid']; z=data['depth'].astype(np.float32)
 H,W=z.shape[1:]; allrows=[]
 for j,(source_idx,frame) in enumerate(zip(data['source_camera_indices'],IDX,strict=True)):
  item=trace_rows.get(frame)
  if item is None: raise RuntimeError(f'{sid}: trace missing requested raw camera frame {frame}')
  if (item['width'],item['height'])!=(320,240): raise RuntimeError(f'{sid}: unexpected estimator image size')
  ps=[]; ys=[]; rejects={'outside':0,'invalid_center':0,'boundary_3x3':0,'target_range':0}
  # Pixel-center scaling from estimator 320x240 to label/cache 128x96.
  for t in item['tracks']:
   x=(t['x_px']+.5)*W/item['width']-.5; y=(t['y_px']+.5)*H/item['height']-.5
   if not (0<=x<W-1 and 0<=y<H-1): rejects['outside']+=1; continue
   xi=int(np.floor(x+.5)); yi=int(np.floor(y+.5))
   if not valid[j,yi,xi] or not np.isfinite(z[j,yi,xi]) or z[j,yi,xi]<=0: rejects['invalid_center']+=1; continue
   y0=max(0,yi-1);y1=min(H,yi+2);x0=max(0,xi-1);x1=min(W,xi+2)
   if edge[j,y0:y1,x0:x1].any() or (~valid[j,y0:y1,x0:x1]).any(): rejects['boundary_3x3']+=1;continue
   gt=float(z[j,yi,xi])
   if not(.1<=gt<=100):rejects['target_range']+=1;continue
   py=(y+.5)*24/H-.5; px=(x+.5)*32/W-.5
   # Exact bilinear at the track's pixel-center location on the cached 64x48 depth grid.
   # Model prediction is loaded once in main and passed via the module-global depth prediction.
   pred=DEPTHS[sid][j]; ox=np.clip((x+.5)/2-.5,0,63); oy=np.clip((y+.5)/2-.5,0,47)
   xa=int(ox);xb=min(xa+1,63);ya=int(oy);yb=min(ya+1,47);dx=ox-xa;dy=oy-ya
   p=float(pred[ya,xa]*(1-dx)*(1-dy)+pred[ya,xb]*dx*(1-dy)+pred[yb,xa]*(1-dx)*dy+pred[yb,xb]*dx*dy)
   ps.append(p);ys.append(gt)
  row={'asset':sid,'label_frame':j,'source_camera_index':int(source_idx),'estimator_frame_no':frame,'detected_live_tracks':len(item['tracks']),'accepted':len(ys),'rejects':rejects,'track_obs_count_median':float(np.median([t['clone_observations_retained'] for t in item['tracks']])) if item['tracks'] else None,'resolution':[item['width'],item['height']]}
  if ys:
   p=np.asarray(ps);q=np.asarray(ys);rat=p/q;sc=float(np.median(q/p))
   row.update(abs_rel=float(np.mean(np.abs(rat-1))),signed_rel_bias=float(np.mean(rat-1)),median_pred_gt=float(np.median(rat)),log_rmse=float(np.sqrt(np.mean(np.log(p/q)**2))),inverse_depth_mae=float(np.mean(np.abs(1/p-1/q))),per_frame_oracle_scale=sc,oracle_scaled_abs_rel=float(np.mean(np.abs(p*sc/q-1))))
  allrows.append(row)
 return allrows

def main():
 set_status(status='running',pid=os.getpid(),workers=1,targets=TARGETS)
 pool=HERE/'three_val_zips';pool.mkdir(exist_ok=True)
 audits={}; labels={}
 manifests={}
 for stage in ('bootstrap','expanded'):
  mp=ROOT/f'research/stage2_depth_full/dataset_manifest_{stage}.json'
  d=json.loads(mp.read_text()); manifests[stage]={'path':str(mp),'sha256':sha(mp),'roster':{r['id']:r for r in d['splits']['val']}}
 if set(manifests['bootstrap']['roster'])!=set(manifests['expanded']['roster']) or any(manifests['bootstrap']['roster'][s]['sha256']!=manifests['expanded']['roster'][s]['sha256'] for s in manifests['bootstrap']['roster']):
  raise RuntimeError('bootstrap and expanded immutable validation rosters differ')
 for sid in TARGETS:
  zp=GEN/'out/keep'/f'{sid}.zip'; rec=manifests['expanded']['roster'][sid]; lp=Path(rec['path'])
  if not zp.exists() or not lp.exists(): raise FileNotFoundError(f'missing local required archive/label: {zp} / {lp}')
  if sha(lp)!=rec['sha256']:raise RuntimeError(f'{sid}: immutable manifest label hash mismatch')
  link=pool/zp.name
  if not link.exists():link.symlink_to(zp)
  audits[sid]=image_audit(sid,zp,lp);labels[sid]=lp
 pub=GEN/'agents/anchors/builds/snace6e1/solution.wasm';base=HERE/'baseline.wasm';trace=HERE/'trace.wasm'
 if not base.exists() or not trace.exists():raise FileNotFoundError('isolated snace6e1 baseline/trace builds are required')
 if sha(base)!=sha(pub):raise RuntimeError('isolated baseline binary differs from frozen snace6e1 published wasm')
 score_base=run_guest(base,pool,HERE/'eval_baseline','depth_msckf_e1_base')
 score_trace=run_guest(trace,pool,HERE/'eval_trace','depth_msckf_e1_trace')
 hb=tum_files(score_base);ht=tum_files(score_trace)
 parity={'baseline_tum_and_twist_hashes':hb,'trace_tum_and_twist_hashes':ht,'all_pose_twist_hashes_identical':hb==ht}
 if not hb or hb!=ht:raise RuntimeError('snace6e1 trace-on/off pose/twist parity failed; sparse metrics suppressed')
 tracks_by_asset={};trace_meta={}
 for sid in TARGETS:
  tdir=next((HERE/'eval_trace').glob('*/'+sid)); tr=parse_trace(tdir);expected=set(IDX)
  if not expected.issubset(tr):raise RuntimeError(f'{sid}: missing trace frames {sorted(expected-set(tr))}')
  tracks_by_asset[sid]=tr
  trace_meta[sid]={'source_zip_sha256':sha(pool/f'{sid}.zip'),'frame_traces':len(expected),'frame_resolution':[320,240]}
 (HERE/'snace6e1_track_dump.json').write_text(json.dumps({'estimator':'snace6e1','source_sha256':sha(GEN/'agents/anchors/base_sn.c'),'estimator_binary_sha256':sha(pub),'trace_binary_sha256':sha(trace),'tracks_by_asset':tracks_by_asset},indent=2)+'\n')
 import torch
 sys.path.insert(0,str(ROOT/'research/stage2_depth_full')); from model import build_model
 torch.set_num_threads(1); outputs={}
 global DEPTHS
 for stage in ('bootstrap','expanded'):
  ckpath=ROOT/f'research/stage2_depth_full/artifacts/{stage}/checkpoint_best.pt'
  status=json.loads((ROOT/'research/stage2_depth_full/pipeline_status.json').read_text())
  gate=status.get('phases',{}).get(f'train_{stage}_gate',{})
  if gate.get('status')!='passed' or gate.get('best_checkpoint_sha256')!=sha(ckpath):raise RuntimeError(f'{stage} checkpoint is not complete/manifested')
  ck=torch.load(ckpath,map_location='cpu',weights_only=False);net=build_model(torch);net.load_state_dict(ck['model']);net.eval();DEPTHS={}
  for sid,lp in labels.items():
   a=np.load(lp);meta=json.loads(lp.with_suffix('.json').read_text());K=np.asarray(meta['K_128x96'],np.float32);yy,xx=np.mgrid[0:96,0:128].astype(np.float32);frames=[]
   for gray in a['rgb']:
    inp=np.stack([gray.astype(np.float32)/255,(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1]],0).astype(np.float32)[None]
    with torch.inference_mode():frames.append(np.exp(net(torch.from_numpy(inp)).numpy()[0]))
   DEPTHS[sid]=frames
  all_metrics=[]
  for sid in TARGETS:all_metrics.extend(sparse_metrics(sid,labels[sid],tracks_by_asset[sid]))
  scored=[r for r in all_metrics if r.get('accepted',0)>0]
  keys=['abs_rel','signed_rel_bias','median_pred_gt','log_rmse','inverse_depth_mae','per_frame_oracle_scale','oracle_scaled_abs_rel']
  per_asset={sid:{'frames':sum(r['asset']==sid for r in all_metrics),'live_tracks':sum(r['detected_live_tracks'] for r in all_metrics if r['asset']==sid),'accepted':sum(r['accepted'] for r in all_metrics if r['asset']==sid),**{k:float(np.mean([r[k] for r in all_metrics if r['asset']==sid and k in r])) for k in keys if any(r['asset']==sid and k in r for r in all_metrics)}} for sid in TARGETS}
  outputs[stage]={'checkpoint_sha256':sha(ckpath),'checkpoint_epoch':ck.get('epoch'),'frames':all_metrics,
    'aggregate':{'frames_in_denominator':len(all_metrics),'frames_with_accepted_tracks':len(scored),'live_tracks':sum(r['detected_live_tracks'] for r in all_metrics),'accepted_features':sum(r['accepted'] for r in all_metrics),'track_depth_coverage':float(sum(r['accepted'] for r in all_metrics)/max(1,sum(r['detected_live_tracks'] for r in all_metrics))),'rejects':{k:sum(r['rejects'][k] for r in all_metrics) for k in ('outside','invalid_center','boundary_3x3','target_range')},'mean_per_scored_frame_abs_rel':float(np.mean([r['abs_rel'] for r in scored])),'mean_per_scored_frame_signed_rel_bias':float(np.mean([r['signed_rel_bias'] for r in scored])),'mean_per_scored_frame_log_rmse':float(np.mean([r['log_rmse'] for r in scored])),'mean_per_scored_frame_oracle_scale':float(np.mean([r['per_frame_oracle_scale'] for r in scored])),'mean_per_scored_frame_oracle_scaled_abs_rel':float(np.mean([r['oracle_scaled_abs_rel'] for r in scored]))},
    'equal_asset_mean':{k:float(np.mean([v[k] for v in per_asset.values() if k in v])) for k in keys if any(k in v for v in per_asset.values())},'by_asset':per_asset}
 result={'schema':1,'label':'snace6e1 estimator, same exported tracks scored against bootstrap and expanded depth checkpoints','estimator_name':'snace6e1','method':'frozen actual MSCKF point tracks at exact raw camera indices; trace-only build; no GT/depth is fed to estimator',
  'source':str(GEN/'agents/anchors/base_sn.c'),'source_sha256':sha(GEN/'agents/anchors/base_sn.c'),'published_binary':str(pub),'published_binary_sha256':sha(pub),'baseline_build_sha256':sha(base),'trace_build_sha256':sha(trace),'compile_flags':(GEN/'agents/anchors/builds/snace6e1/flags.txt').read_text().strip(),
  'validation_assets':TARGETS,'manifest_hashes':{k:v['sha256'] for k,v in manifests.items()},'immutable_val_roster_sha256_by_asset':{sid:manifests['expanded']['roster'][sid]['sha256'] for sid in manifests['expanded']['roster']},'archive_frame_and_image_identity':audits,'trace_provenance':trace_meta,'pose_twist_parity':parity,
  'track_dump':str(HERE/'snace6e1_track_dump.json'),'coord_transform':'u128=(u320+0.5)*128/320-0.5; v96=(v240+0.5)*96/240-0.5; K equals immutable labels/cache K; label RGB exactly equals frames0 at selected cache indices',
  'ground_truth_semantics':'nearest integer pixel center; reject invalid center, any invalid/edge within 3x3, and Z outside [0.1,100] m; bilinear sample predicted 64x48 depth at transformed track center',
  'track_quality':'Obs.n retained clone observations (capped by MAX_OBS) plus LK residual velocity; no reliable age or independent confidence field in this build',
  'results_by_depth_stage':outputs}
 OUT.write_text(json.dumps(result,indent=2)+'\n');set_status(status='complete',result=str(OUT),pose_twist_parity=True,track_dump=str(HERE/'snace6e1_track_dump.json'))

if __name__=='__main__':
 try:main()
 except Exception as e:
  set_status(status='failed',error=f'{type(e).__name__}: {e}')
  raise
