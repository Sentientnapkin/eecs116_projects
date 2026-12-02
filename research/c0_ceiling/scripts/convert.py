"""Convert flight zips to EuRoC/TUM style folder under data/<id>/ (gray PNG, imu.csv, gt_rel.tum, times.txt, flights.json)."""
import sys, glob, json, zipfile, os
import numpy as np, cv2
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
OUT=R+'c0_ceiling/data/'
def one(z):
    name=os.path.basename(z)[:-4]; d=OUT+name
    if os.path.exists(d+'/DONE'): return name
    os.makedirs(d+'/images',exist_ok=True)
    e=read_episode(z,frames='none')
    zf=zipfile.ZipFile(z)
    rows=zf.read(f'{name}/mav0/cam0/data.csv').decode().strip().splitlines()[1:]
    fns=[r.split(',')[1].strip() for r in rows]; assert len(fns)==e.num_frames==1200
    for i,f in enumerate(fns):
        im=cv2.imdecode(np.frombuffer(zf.read(f'{name}/mav0/cam0/data/{f}'),np.uint8),cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(f'{d}/images/{i:04d}.png',im)
    np.savetxt(d+'/times.txt',e.frame_times,fmt='%.6f')
    imu=e.imu; np.savetxt(d+'/imu.csv',np.column_stack([np.round(imu[:,0]*1e9).astype(np.int64),imu[:,4:7],imu[:,1:4]]),fmt='%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f',header='t_ns,wx,wy,wz,ax,ay,az')
    g=e.ground_truth_relative(); np.savetxt(d+'/gt_rel.tum',np.column_stack([e.frame_times,g]),fmt='%.6f')
    T=np.asarray(e.T_body_camera); cam=e.config['camera']
    json.dump(dict(id=name,fx=cam['fx'],fy=cam['fy'],cx=cam['cx'],cy=cam['cy'],T_body_cam=T.tolist(),start=e.meta['flight'].get('start'),
      path_len=float(np.linalg.norm(np.diff(g[:,:3],axis=0),axis=1).sum())),open(d+'/meta.json','w'))
    open(d+'/DONE','w').write('1'); return name
if __name__=='__main__' and len(sys.argv)>1: one(sys.argv[1])
elif __name__=='__main__':
    ids=json.load(open(R+'p0b_forest_oracle/pool_ids.json'))
    zs=sorted(glob.glob(R+'final_accum/pools/val90/*-ro-*.zip'))+sorted(glob.glob(R+'p0b_forest_oracle/pool/*.zip'))
    groups={'room':[os.path.basename(z)[:-4] for z in zs if '-ro-' in z]}
    fo=[os.path.basename(z)[:-4] for z in zs if '-fo-' in z]
    groups['w13']=[f for f in fo if f in ids['worst13']]; groups['rest26']=[f for f in fo if f not in ids['worst13']]
    json.dump(groups,open(R+'c0_ceiling/flights.json','w'),indent=0); print({k:len(v) for k,v in groups.items()})
    open(R+'c0_ceiling/ziplist.txt','w').write('\n'.join(zs))
