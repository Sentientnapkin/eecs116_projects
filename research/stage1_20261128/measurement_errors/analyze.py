#!/usr/bin/env python3
"""Bounded error audit of already cached K5 learned velocity predictions."""
import hashlib, json, struct, sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path('/data/backups/rganapa/Sebastian')
PRED=ROOT/'gen3/research/overnight_20261127/gpu/seed6_wide/ctx5/ctx5_val_predictions.npz'
LEARN=ROOT/'gen3/research/round4_20261127/learned'
STRONG=ROOT/'gen3/research/round4_20261127/strong'
OUT=HERE/'measurement_error_audit.json'

def readtable(path, ids):
    raw=path.read_bytes(); nf=struct.unpack_from('<i',raw,0)[0]
    hb=(4+32*nf+3)&~3; out={}
    for i,name in enumerate(ids):
        n,off=struct.unpack_from('<ii',raw,4+32*i+24)
        out[name]=np.frombuffer(raw,dtype='<f4',count=n*23,offset=hb+4*off).reshape(n,23)
    return out

def rotation(q):
    x,y,z,w=q.T; R=np.empty((len(q),3,3),np.float64)
    R[:,0,0]=1-2*(y*y+z*z); R[:,0,1]=2*(x*y-z*w); R[:,0,2]=2*(x*z+y*w)
    R[:,1,0]=2*(x*y+z*w); R[:,1,1]=1-2*(x*x+z*z); R[:,1,2]=2*(y*z-x*w)
    R[:,2,0]=2*(x*z-y*w); R[:,2,1]=2*(y*z+x*w); R[:,2,2]=1-2*(x*x+y*y)
    return R

def acf1(a):
    if len(a)<3:return None
    a=a-a.mean(0); den=np.sum(a*a)
    return float(np.sum(a[:-1]*a[1:])/den) if den>0 else None

def summarize(rows):
    E=np.concatenate([r['body'] for r in rows]); W=np.concatenate([r['world'] for r in rows]); S=np.concatenate([r['sigma'] for r in rows])
    # Residual component correlations refer to successive 0.25s K5 target steps.
    ac=[acf1(r['world']) for r in rows if len(r['world'])>=3]
    per=[np.linalg.norm(r['world'].mean(0)) for r in rows]
    return {'n_predictions':int(len(E)), 'mean_body_error_norm_mps':float(np.linalg.norm(E,axis=1).mean()),
      'body_signed_mean_residual_xyz_mps':E.mean(0).tolist(),'body_signed_bias_norm_mps':float(np.linalg.norm(E.mean(0))),
      'world_signed_mean_residual_xyz_mps':W.mean(0).tolist(),'world_signed_bias_norm_mps':float(np.linalg.norm(W.mean(0))),
      'mean_per_flight_world_bias_norm_mps':float(np.mean(per)),
      'world_horizontal_error_rmse_mps':float(np.sqrt(np.mean(W[:,0]**2+W[:,1]**2))),
      'world_vertical_signed_bias_rmps':float(W[:,2].mean()),'world_vertical_error_rmse_mps':float(np.sqrt(np.mean(W[:,2]**2))),
      'mean_predicted_sigma_xyz_mps':S.mean(0).tolist(),'per_axis_normalized_residual_rms':np.sqrt(np.mean((E/S)**2,axis=0)).tolist(),
      'mean_within_flight_lag1_world_error_correlation':float(np.mean(ac)) if ac else None,
      'flights_with_autocorrelation':len(ac),'window_overlap_fraction':0.8,
      'mean_flight_bias_norm_dispersion_mps':float(np.std(per,ddof=1)) if len(per)>1 else None}

def main():
    pred=np.load(PRED,allow_pickle=True); names=pred['flight_names'].tolist(); result={
      'status':'complete','source':'existing seed6-wide ctx5 cached validation predictions; existing screen/confirm learned-table binaries',
      'prediction_cache_sha256':hashlib.sha256(PRED.read_bytes()).hexdigest(),
      'label_policy':'cached y and existing diagnostic table used only as error labels; neither is an input to inference or this analysis; no GT future compensation',
      'timing':'pos indexes context window; target b=pos+1 is inserted at raw frame 5*b (0.05s raw cadence), giving 0.25s between predictions; model context spans five 0.25s-separated images (~1s); target timestamp defines nominal error delay; exact wall-clock inference latency is unavailable',
      'frame_policy':'body errors are prediction minus label; world errors rotate body residual by ground-truth orientation at target frame for diagnostic decomposition only; world z treated as gravity vertical (z-up convention)',
      'cohorts':{}, 'model_comparison':{'A2_L2':'not available in inspected cached predictions','A2_kd':'not available in inspected cached predictions','claim':'not compared; no inference or new data run'}}
    for cohort in ('screen','confirm'):
        manifest=json.loads((STRONG/f'{cohort}_manifest.json').read_text()); ids=[x['id'] for x in manifest]
        tab=readtable(LEARN/f'{cohort}_learned_table.bin',ids); flights=[]
        for name in ids:
            fid=names.index(name); sel=np.flatnonzero(pred['fid']==fid); p=pred['pos'][sel].astype(int)
            mu=pred['mu'][sel].astype(np.float64); lv=pred['lv'][sel].astype(np.float64); y=pred['y'][sel].astype(np.float64)
            k=5*(p+1); valid=(p>=3)&(k<len(tab[name])); p=p[valid];k=k[valid];mu=mu[valid];lv=lv[valid];y=y[valid]
            assert len(k)>0 and np.allclose(tab[name][k,16:19],mu,atol=1e-7,rtol=0),name
            e=mu-y; R=rotation(tab[name][k,3:7].astype(np.float64)); w=np.einsum('nij,nj->ni',R,e)
            sigma=np.exp(.5*np.clip(lv,-12,5));
            flights.append({'episode':name,'body':e,'world':w,'sigma':sigma,'positions':p,
              'prediction_count':len(p),'mean_signed_speed_error_mps':float(np.mean(np.linalg.norm(mu,axis=1)-np.linalg.norm(y,axis=1))),
              'body_bias_xyz_mps':e.mean(0).tolist(),'body_bias_norm_mps':float(np.linalg.norm(e.mean(0))),
              'world_bias_xyz_mps':w.mean(0).tolist(),'world_bias_norm_mps':float(np.linalg.norm(w.mean(0))),
              'per_axis_normalized_residual_rms':np.sqrt(np.mean((e/sigma)**2,axis=0)).tolist(),
              'world_error_lag1_correlation':acf1(w),
              'actual_window_gap_positions':np.unique(np.diff(p)).tolist() if len(p)>1 else []})
        pooled=summarize(flights)
        result['cohorts'][cohort]={'pooled':pooled,'per_flight':[{k:v for k,v in x.items() if k not in ('body','world','sigma','positions')} for x in flights],
          'calibration_comparison':{'pooled_per_axis_normalized_rms':pooled['per_axis_normalized_residual_rms'],
            'median_per_flight_per_axis_normalized_rms':np.median(np.array([x['per_axis_normalized_residual_rms'] for x in flights]),axis=0).tolist(),
            'note':'RMS 1 is nominal variance calibration if lv is log variance and residual samples are independent; overlap correlation makes uncertainty of pooled averages larger.'}}
    result['correlation_and_frequency']={'adjacent_prediction_gap_seconds':0.25,'five_image_context_span_seconds_approx':1.0,
      'overlap_fraction_for_adjacent_windows':0.8,'interpretation':'Adjacent windows share 4 of 5 images. Reported lag-one correlation is empirical world-frame error correlation, not an independence assumption. For an average of repeated errors, estimated variance inflation is 1+2*sum(rho_k) over available positive lags; this audit reports lag one only and does not assert an effective sample size or tune a confidence multiplier from three flights.',
      'three_flight_warning':'No calibration or efficacy claim is based on a three-flight pilot.'}
    result['accuracy_delay_causal_analysis']={'observed':'Errors are indexed against the target frame b=pos+1; fixed image context and 0.25s output cadence are known. No cached outputs at multiple artificial delays or wall-clock latency measurements were available.',
      'causal_limit':'Cannot estimate accuracy change caused by delay from one target alignment. Future-label compensation would be leakage and was not used.',
      'theoretical_distinction':'A model bias persists in body/world residual means as a function of target motion or context. Process-noise growth with delay instead reflects uncertainty in propagating the state between measurement timestamp and use time; delayed-measurement replay with timestamp-correct propagation would be needed to separate them.'}
    tmp=OUT.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2)+'\n'); tmp.replace(OUT)
    print(json.dumps({'output':str(OUT),'cohorts':{k:{'n':v['pooled']['n_predictions'],'mean_error':v['pooled']['mean_body_error_norm_mps'],'body_bias_norm':v['pooled']['body_signed_bias_norm_mps'],'world_bias_norm':v['pooled']['world_signed_bias_norm_mps'],'lag1':v['pooled']['mean_within_flight_lag1_world_error_correlation'],'norm_rms':v['pooled']['per_axis_normalized_residual_rms']} for k,v in result['cohorts'].items()}},indent=2))
if __name__=='__main__': main()
