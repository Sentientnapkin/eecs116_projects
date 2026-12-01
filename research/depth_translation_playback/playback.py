#!/usr/bin/env python3
"""Lockstep sensor-only local VAL playback into identical factor-on/off WASM guests."""
import argparse,hashlib,io,json,sys,time
from pathlib import Path
import numpy as np,cv2,yaml
ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
sys.path[:0]=['/dev/shm/sebastian-vio/viobench',str(ROOT/'research/depth_translation_runtime'),str(ROOT/'research/depth_translation_fusion')]
from runtime import DepthTranslationRuntime
from host import DepthFactorHost
from viobench.tools.datasets import storage
from viobench.tools.datasets.episode import Episode,FrameSequence
from viobench.tools.abi.config import guest_config
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.sandbox import Sandbox


def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

class SensorEpisode:
 def __init__(self,path,limit):
  self.path=Path(path);self.tree=storage._open(path);manifest=json.loads(self.tree.read_bytes('episode.json'));self.origin=int(manifest['origin_ns']);self.config=manifest['config'];self.name=manifest['name'];cfg=self.config;assert (cfg['image']['width'],cfg['image']['height'])==(640,480)
  csv=self.tree.read_bytes('mav0/cam0/data.csv').decode();lines=[line.split(',') for line in csv.splitlines() if line and not line.startswith('#')];self.stamps=np.array([int(x[0])-self.origin for x in lines[:limit]],np.int64);self.names=[x[1] for x in lines[:limit]]
  ins,rows=storage._read_csv(self.tree.read_bytes('mav0/imu0/data.csv'));self.imu_ns=ins-self.origin;self.imu=np.column_stack([self.imu_ns/1e9,rows[:,4:7],rows[:,1:4]]);self.Tbc=np.asarray(yaml.safe_load(self.tree.read_bytes('mav0/cam0/sensor.yaml'))['T_BS']['data'],float).reshape(4,4);self.channels=cfg['image']['channels'];self.interval=float(1/cfg['episode']['frame_rate_hz']);self.times=self.stamps/1e9
  if len(self.stamps)<2 or np.any(np.diff(self.stamps)<=0) or not np.array_equal(np.rint(self.times*1e9).astype(np.int64),self.stamps):raise ValueError('camera time cannot be represented exactly at ns resolution')
  cam=cfg['camera'];self.K=np.array([[cam['fx']*.2,0,(cam['cx']+.5)*.2-.5],[0,cam['fy']*.2,(cam['cy']+.5)*.2-.5],[0,0,1.]])
 def image(self,i):return storage.decode_png(self.tree.read_bytes('mav0/cam0/data/'+self.names[i]),self.channels)
 def window(self,i):
  # Exact pinned Episode.imu_window selection, including its 1 us tolerance.
  prev=self.times[i-1] if i else self.times[0]-self.interval;t=self.times[i];lo=np.searchsorted(self.imu[:,0],prev+1e-6,side='right');hi=np.searchsorted(self.imu[:,0],t+1e-6,side='right');packet=self.imu[lo:hi];ns=self.imu_ns[lo:hi]
  if len(ns) and np.max(ns)>self.stamps[i]:raise RuntimeError('pinned delivery includes a post-exposure IMU sample; refusing noncausal playback')
  return packet,ns
 def guest(self,res):
  w,h=res
  if (w,h) not in ((320,240),(640,480)):raise ValueError('unsupported guest resolution')
  c=self.config['camera'];sx=w/640;sy=h/480
  return guest_config(w,h,c['fx']*sx,c['fy']*sy,(c['cx']+.5)*sx-.5,(c['cy']+.5)*sy-.5,np.linalg.inv(self.Tbc))
 def truth(self):
  # This is called only after both estimator arms have finished.
  gt_ns,rows=storage._read_csv(self.tree.read_bytes('mav0/state_groundtruth_estimate0/data.csv'));gt=np.column_stack([(gt_ns-self.origin)/1e9,rows[:,1:4],rows[:,5:8],rows[:,4]])
  shape=(480,640) if self.channels==1 else (480,640,3);dummy=FrameSequence(lambda i:None,len(self.times),shape)
  e=Episode(self.name,self.config,self.times,dummy,self.imu,gt,self.Tbc);return e.ground_truth_relative()[:,:3]

class CausalGyro:
 def __init__(self):self.R=np.eye(3);self.t=None;self.w=None
 def to(self,ns,packet,exposure):
  for stamp,row in zip(ns,packet):
   stamp=int(stamp)
   if stamp>exposure or (self.t is not None and stamp<self.t):raise ValueError('noncausal gyro stream')
   if self.t is not None and stamp>self.t:self.R=self.R@cv2.Rodrigues(self.w*((stamp-self.t)*1e-9))[0]
   self.t=stamp;self.w=row[4:7].copy()
  if self.t is None:raise ValueError('first exposure has no delivered IMU')
  if exposure>self.t:self.R=self.R@cv2.Rodrigues(self.w*((exposure-self.t)*1e-9))[0];self.t=int(exposure)
  return self.R.copy()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--frames',type=int,default=1200);ap.add_argument('--wasm',type=Path,default=ROOT/'research/depth_translation_fusion/build/out/solution.wasm');ap.add_argument('--sigma-m',type=float,default=.35);ap.add_argument('--gate',type=float,default=11.345);ap.add_argument('--stage',choices=('expanded','full'),default='expanded');a=ap.parse_args()
 if a.frames<11 or a.frames>1200:ap.error('frames must be between 11 and 1200')
 if 'test' in str(a.archive).lower():ap.error('TEST archives are not authorized')
 a.output.mkdir(parents=True,exist_ok=True);ep=SensorEpisode(a.archive,a.frames);N=len(ep.stamps);engine=Engine();guests={name:Sandbox(a.wasm,engine,log_dir=a.output/name) for name in ('off','on')};assert guests['off'].resolution==guests['on'].resolution;res=guests['on'].resolution;config=ep.guest(res)
 for guest in guests.values():guest.init(config)
 rt=DepthTranslationRuntime(stage=a.stage,interval_ns=1,max_gap_ns=1_000_000_000);guest=guests['on'];exp=guest.instance.exports(guest.store);host=DepthFactorHost(lambda *x:guest._guard(lambda:exp['dt_queue'](guest.store,*x)),sigma_m=a.sigma_m,gate=a.gate);gyro=CausalGyro();states={k:np.full((N,13),np.nan) for k in guests};fuel={k:np.zeros(N,np.int64) for k in guests};counts={'runtime_windows':0,'runtime_valid':0,'queued':0,'accepted':0,'gate_rejected':0,'missing_clone':0,'missed_endpoint':0,'queue_failed':0};events=[];started=time.time()
 for i,(ts,t) in enumerate(zip(ep.stamps,ep.times)):
  packet,ins=ep.window(i);R=gyro.to(ins,packet,int(ts));source=ep.image(i);frame=cv2.resize(source,res,interpolation=cv2.INTER_AREA) if res!=(640,480) else source
  if frame.ndim==2:frame=np.repeat(frame[...,None],3,axis=2)
  measurement=None
  if i%10==0:
   frame320=frame if res==(320,240) else cv2.resize(frame,(320,240),interpolation=cv2.INTER_AREA); mean=frame320.astype(np.float32).mean(axis=2);gray=np.clip(np.floor(cv2.resize(mean,(128,96),interpolation=cv2.INTER_AREA)+.5),0,255).astype(np.uint8);measurement=rt.push(int(ts),gray,ep.K,R,ep.Tbc)
   if measurement is not None:counts['runtime_windows']+=1;counts['runtime_valid']+=int(measurement['valid'])
  queued=host.before_step(float(t),measurement)
  if measurement is not None and measurement['valid']:
   counts['queued' if queued else 'queue_failed']+=1
  for name,g in guests.items():
   st=g.step(float(t),frame,packet);states[name][i]=np.r_[st.pose,st.twist];fuel[name][i]=st.fuel
  if queued:
   status=guest._guard(lambda:exp['dt_status'](guest.store));key={2:'accepted',3:'gate_rejected',4:'missing_clone',5:'missed_endpoint'}.get(status)
   if key is None:raise RuntimeError('queued factor did not resolve: '+str(status))
   counts[key]+=1;events.append({'frame':i,'start_timestamp_ns':measurement['start_timestamp_ns'],'end_timestamp_ns':measurement['end_timestamp_ns'],'status':status})
  if (i+1)%100==0:print(f'{ep.name}: {i+1}/{N}',flush=True)
 truth=ep.truth();scores={}
 for name in guests:
  finite=np.isfinite(states[name]).all(axis=1);squared=np.sum((states[name][:,:3]-truth)**2,axis=1);scores[name]={'finite_states':int(finite.sum()),'frames':N,'ate_m':float(np.sqrt(np.mean(squared))) if finite.all() else None,'peak_fuel':int(fuel[name].max())}
  if not finite.all():raise RuntimeError('non-finite state')
 np.savez_compressed(a.output/'trajectories.npz',timestamps_ns=ep.stamps,truth_camera0_m=truth,off=states['off'],on=states['on'],fuel_off=fuel['off'],fuel_on=fuel['on'])
 result={'episode':ep.name,'frames':N,'archive_sha256':sha(a.archive),'wasm_sha256':sha(a.wasm),'checkpoint_sha256':rt.checkpoint_sha256,'playback_sha256':sha(__file__),'arm_scores':scores,'ate_on_minus_off_m':scores['on']['ate_m']-scores['off']['ate_m'],'counts':counts,'events':events,'sigma_m':a.sigma_m,'gate':a.gate,'frame_stride':10,'elapsed_s':time.time()-started,'timing':'exact camera CSV ns relative to archive origin; pinned delivered IMU windows; future IMU rejected','scoring':'unaligned RMSE camera relative position after both arms finish; no GT consumed by producer or filter'}
 (a.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
