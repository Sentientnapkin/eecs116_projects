import zipfile,json,glob,numpy as np,sys
G='/data/backups/rganapa/Sebastian/gen3/'
rows=[]
for k in range(3):
    pass
base=G+'evals/fa_cal40_r%d/val749/fa_cal40_r%d-618d1b9c/'
def rd(zf,ep):
    z=zipfile.ZipFile(zf);return np.loadtxt(z.open(f'{ep}/mav0/state_groundtruth_estimate0/data.csv'),delimiter=',',skiprows=1)
out=[]
for zf in sorted(glob.glob(G+'pools/val749/*-ro-*.zip')):
    ep=zf.split('/')[-1][:-4]
    ates=[];rpes=[]
    for k in range(3):
        try:
            r=json.load(open(base%(k,k)+ep+'/report/report.json'))['episodes'][0]['metrics']
            ates.append(r['ate_rmse']);rpes.append(r['rpe_translation_rmse'] if 'rpe_translation_rmse' in r else np.nan)
        except Exception as e: pass
    g=rd(zf,ep);q=g[:,4:8]  # w x y z
    # relative rotation over 10 samples (50 ms)
    s=10
    w,x,y,z=q[:-s].T;w2,x2,y2,z2=q[s:].T
    # q1^-1 q2 scalar
    dw=w*w2+x*x2+y*y2+z*z2
    ang=2*np.arccos(np.clip(np.abs(dw),0,1))/(s*0.005)
    p=g[:,1:4];path=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
    out.append(dict(ep=ep,ate=float(np.mean(ates)) if ates else None,rpe=float(np.nanmean(rpes)) if rpes else None,w_mean=float(ang.mean()),w_p90=float(np.percentile(ang,90)),w_max=float(ang.max()),frac1=float((ang>1).mean()),path=float(path)))
json.dump(out,open('sel_all.json','w'))
print(len(out),list(out[0].keys()))
