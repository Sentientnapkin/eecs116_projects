import numpy as np,json,glob,os,sys
g=json.load(open('../room_rpe_forensics/fate_groups.json'))
files=sorted(glob.glob('/data/backups/rganapa/Sebastian/tmp/k1cache/twin/*.npz'));files=[f for f in files if not f.endswith('.tmp.npz')]
names=[os.path.basename(f)[:-4] for f in files]
th=np.percentile(np.load('res/base_main.seeds.npy')[:,1],70)
for tag in sys.argv[1:]:
    s=np.load('res/%s.seeds.npy'%tag);out=[]
    for G in ('3cc7','bffc','500bc'):
        m=np.array([g[names[int(i)-1]]==G for i in s[:,0]]);ss=s[m]
        st=ss[:,1]>=th;den=st&(ss[:,3]>=20);au=ss[:,2];ca=ss[:,4];d5=(ss[:,3]>=100)
        out.append('%s strong n%d self %.3f err %.3f | surv5s %.3f'%(G,den.sum(),(den&(au<20)&(ca==1)).sum()/den.sum(),(den&(au<20)&(ca==2)).sum()/den.sum(),(d5&(au>=100)).sum()/max(d5.sum(),1)))
    print(tag,' || '.join(out))
