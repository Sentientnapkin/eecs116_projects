#!/usr/bin/env python3
"""Bounded solver and sensor-only streaming smoke; no labels or ground truth loaded."""
import argparse,json
import numpy as np
from runtime import DepthTranslationRuntime,solve_translation

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cache',default='/data/backups/rganapa/Sebastian/gen3/agents/net/cache/val/s3v3va-wa-9300313.npz');ap.add_argument('--checkpoint');a=ap.parse_args()
 rng=np.random.default_rng(5);xyz=np.c_[rng.uniform(-2,2,(50,2)),rng.uniform(3,12,50)];t=np.array([.3,-.1,.07]);rays=(xyz+t)/(xyz+t)[:,2,None];rays[:5,:2]+=.2;est,diag=solve_translation(xyz,rays,np.eye(3),seed=4);assert est is not None and np.linalg.norm(est-t)<1e-7 and diag['inliers']>=45
 # Exercise the body lever-arm identity with a nonzero camera offset and rotation.
 angle=.12;R10=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1.]]);rbc=np.array([.2,-.1,.05]);d=np.array([.4,.05,-.03]);lever=R10.T@rbc-rbc;tcam=-R10@(d+lever);assert np.linalg.norm(-R10.T@tcam-lever-d)<1e-12
 raw=np.load(a.cache,allow_pickle=False);f=raw['frames0'];rot=raw['Rcum0'];fx,fy,cx,cy=raw['K'];K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]);T=raw['Tbc'];rt=DepthTranslationRuntime(checkpoint=a.checkpoint)
 # Synthetic timestamps exercise the API only, not flight timing accuracy.
 assert rt.push(0,f[0],K,rot[0],T) is None
 try:rt.push(0,f[1],K,rot[1],T);raise AssertionError('duplicate accepted')
 except ValueError:pass
 assert rt.push(250_000_000,f[1],K,rot[1],T) is None
 out=rt.push(500_000_000,f[2],K,rot[2],T);assert out is not None and out['start_timestamp_ns']==0 and out['end_timestamp_ns']==500_000_000 and out['dt_ns']==500_000_000
 gap=rt.push(2_000_000_000,f[3],K,rot[3],T);assert gap['reason']=='window_gap' and not gap['valid']
 print(json.dumps({'synthetic_solver_error_m':float(np.linalg.norm(est-t)),'synthetic_solver_inliers':diag['inliers'],'synthetic_lever_closure_m':float(np.linalg.norm(-R10.T@tcam-lever-d)),'sensor_frame_smoke':out,'gap_test':gap,'timestamp_note':'API exercise uses synthetic timestamps'},indent=2,allow_nan=False))
if __name__=='__main__':main()
