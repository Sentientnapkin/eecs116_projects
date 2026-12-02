import zipfile,glob,sys,numpy as np,json
P=sys.argv[1]; out={}
for z in sorted(glob.glob(P+'/*.zip')):
    Z=zipfile.ZipFile(z); n=z.split('/')[-1][:-4]
    import io
    d=np.loadtxt(io.StringIO(Z.read(f'{n}/mav0/imu0/data.csv').decode()),delimiter=',',comments='#')
    w=np.linalg.norm(d[:,1:4],axis=1)
    # per-frame (20Hz) rotation angle approx = mean|w| over 10 samples * .05
    k=len(w)//10; a=w[:k*10].reshape(k,10).mean(1)*0.05
    out[n]=(float(a.max()),float(np.percentile(a,95)),float(a.mean()))
v=np.array(list(out.values())); print('flights',len(v)); print('max angle/frame pct 50/90/99',np.percentile(v[:,0],[50,90,99])); 
allp=v[:,1];print('p95 per flight med',np.median(allp))
json.dump(out,open(sys.argv[2],'w'))
