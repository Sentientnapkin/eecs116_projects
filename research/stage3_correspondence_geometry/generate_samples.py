#!/usr/bin/env python3
"""Generate confidence examples from an audited manifest and existing exact track rays."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import evaluate as ev

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True,help='JSON with val list of records id/path/sha256/class/asset_key');ap.add_argument('--tracks',type=Path,required=True,help='Directory of renderer track JSONs');ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();records=json.loads(a.manifest.read_text())['val'];samples=[];hashes={}
 for rec in records:
  eid=rec['id'];assert ev.e.sha(rec['path'])==rec['sha256']; tf=a.tracks/(eid+'.json'); hashes[eid]=ev.e.sha(tf); tracks=json.loads(tf.read_text()); raw=np.load(ev.g.CACHE/(eid+'.npz'));labels=np.load(rec['path']);K=labels['K'].astype(float);Rbc=raw['Tbc'][:3,:3];assert len(tracks)==len(labels['cache_frame_indices'])
  for j,t in enumerate(tracks):
   ci=int(labels['cache_frame_indices'][j]);end=ci+2;wid=f'{eid}:{j}:{ci}->{end}';assert t['window_id']==wid;p=np.asarray(t['p']).reshape(-1,2);true=np.asarray(t['projected']).reshape(-1,2);vis=np.asarray(t['visible'],bool)&np.isfinite(true).all(axis=1);Rg=Rbc.T@(raw['Rcum0'][end].T@raw['Rcum0'][ci])@Rbc;qq,keep,fb,photo=ev.guided(raw['frames0'][ci],raw['frames0'][end],p,K,Rg)
   for i in np.flatnonzero(keep & np.isfinite(fb) & np.isfinite(photo)):
    error=float(np.linalg.norm(qq[i]-true[i])) if vis[i] else None;samples.append({'track_index':int(i),'flight':eid,'asset_key':rec['asset_key'],'scene':rec['class'],'window':wid,'fb_px':float(fb[i]),'photometric':float(photo[i]),'matched_displacement_px':float(np.linalg.norm(qq[i]-p[i])),'visible':bool(vis[i]),'error_px':error,'correct_2px':bool(error is not None and error<=2)})
  print(eid,flush=True)
 a.output.write_text(json.dumps({'features':'gyro-guided LK retained tracks only; labels use renderer visibility and 2px threshold','manifest_sha256':ev.e.sha(a.manifest),'track_sha256':hashes,'generator_sha256':ev.e.sha(__file__),'samples':samples},allow_nan=False)+'\n')
if __name__=='__main__':main()
