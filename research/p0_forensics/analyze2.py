"""p0 stage 2: buckets, per-env tables, kick event attribution -> REPORT tables (stdout) + kicks.json"""
import json,numpy as np,collections as C
H='/data/backups/rganapa/Sebastian/eecs116_projects/research/p0_forensics'
R=json.load(open(H+'/flights.json'))
ctl=[x for x in R.values() if x['group']=='median']
p75=lambda k,f=lambda x,k:x[k]:np.percentile([f(x,k) for x in ctl],75)
dpm_hi=np.percentile([x['dpm'] for x in ctl],75);rpe_hi=np.percentile([x['rpe'] for x in ctl],90);sim_hi=np.percentile([x['sim3'] for x in ctl],75)
print('thresholds (control p75/p90/-): dpm %.4f rpe %.3f sim3 %.3f'%(dpm_hi,rpe_hi,sim_hi))
for k,x in R.items():
    r=x['sim3']/x['ate']
    x['bucket']='A' if (x['dpm']>dpm_hi and x['rpe']<=rpe_hi and r<0.5) else 'B' if (x['rpe']>rpe_hi and r>=0.5) else 'C'
    x['kick']=x['share3']>0.6
    x['type']='kick' if x['kick'] else 'gradual'
def tab(rows,keyf,keys):
    print('| group | n | mean ATE | kick | gradual | A | B | C |\n|---|---|---|---|---|---|---|---|')
    for g in keys:
        v=[x for x in rows if keyf(x)==g]
        if v:print('| %s | %d | %.2f | %d | %d | %d | %d | %d |'%(g,len(v),np.mean([x['ate'] for x in v]),sum(x['kick'] for x in v),sum(not x['kick'] for x in v),*[sum(x['bucket']==b for x in v) for b in'ABC']))
W=[x for x in R.values() if x['group']=='worst'];M=ctl
print('\n## overall');tab(list(R.values()),lambda x:x['group'],['worst','median'])
print('\n## worst30 by env');tab(W,lambda x:x['cls'],['room','warehouse','forest'])
print('\n## median30 by env');tab(M,lambda x:x['cls'],['room','warehouse','forest'])
print('\n## worst30 by regime');tab(W,lambda x:x['regime'],sorted({x['regime'] for x in W}))
print('\n## worst30 by start');tab(W,lambda x:x['start'],sorted({x['start'] for x in W}))
print('\n## worst30 median stats by bucket');
for b in 'ABC':
    v=[x for x in W if x['bucket']==b]
    if v:print(b,len(v),'ATE %.2f sim3 %.2f rpe %.3f dpm %.4f dist %.0f scale %.3f rot %.1f deg share3 %.2f'%tuple(np.mean([x[k] for x in v]) for k in('ate','sim3','rpe','dpm','dist','scale','rotrmse','share3')))
# ATE mass in kick flights
tot=sum(x['ate'] for x in W);print('worst30 ATE mass in kick flights %.2f'%(sum(x['ate'] for x in W if x['kick'])/tot))
# event attribution
def feats(a,b,d,Z,S,med):
    """events for kick window frames a..b. Row i of Z/S <-> frame i+1. Peak = frame of max single-frame error step in window;
    local events are +-2 frames around the peak, window events over the whole window."""
    n=len(Z);za=max(a-1,0);zb=min(max(b-1,za+1),n-1)
    st=np.linalg.norm(np.diff(d[a:b+1],axis=0),axis=1) if b>a else np.zeros(1)
    pk=a+int(np.argmax(st)) if len(st) else a;pz=min(max(pk-1,0),n-1);l0=max(pz-2,0);l1=min(pz+2,n-1)
    live=S[:,1];rows=S[:,5];det=S[:,17];pa=max(za-20,0)
    out={}
    out['track_drop']=bool(za>pa and live[za:zb+1].min()<0.6*np.median(live[pa:za+1]))
    out['low_tracks(<8)']=bool(live[za:zb+1].min()<8)
    out['fast_yaw']=bool(Z[za:zb+1,2].max()>max(2*np.median(Z[:,2]),1.0))
    out['a2_apply@peak']=bool(Z[l1,3]-Z[max(l0-1,0),3]>0)
    out['a2_fire@peak']=bool(Z[l1,4]-Z[max(l0-1,0),4]>0)
    out['msckf_burst']=bool(rows[l0:l1+1].sum()>3*med['rows5'])
    out['msckf_starved']=bool(rows[za:zb+1].sum()==0)
    out['refill']=bool(det[l0:l1+1].sum()>3*med['det5'])
    out['clone_change']=bool(Z[l1,5]!=Z[max(l0-1,0),5])
    return out,pk
ev_names=['track_drop','low_tracks(<8)','fast_yaw','a2_apply@peak','a2_fire@peak','msckf_burst','msckf_starved','refill','clone_change']
K=[];base=C.Counter();nbase=0;kc=C.Counter();nk=0;allk=C.Counter();nall=0
for fid,x in R.items():
    z=np.load(f'{H}/traj/{fid}.npz');Z=z['Z'];S=z['S'];n=min(len(Z),len(S))
    Z=Z[:n];S=S[:n]
    med=dict(rows5=max(np.median([S[i:i+5,5].sum() for i in range(0,n-5,5)]),1),det5=max(np.median([S[i:i+5,17].sum() for i in range(0,n-5,5)]),1));d=z['d']
    for i in range(10,n-21,10):  # base rate over all 1 s windows
        f,_=feats(i+1,i+21,d,Z,S,med);nbase+=1
        for k,v in f.items():base[k]+=v
    for rank,kk in enumerate(x['kicks']):
        if rank>=3 or kk['b']<=kk['a']:continue
        f,pk=feats(kk['a'],kk['b'],d,Z,S,med)
        # yaw change within window
        rot=z['rot'];dyaw=float(np.degrees(rot[kk['b']]-rot[kk['a']]))
        rec=dict(fid=fid,cls=x['cls'],rank=rank,t0=kk['t0'],jump=kk['jump'],drot_deg=dyaw,flight_kick=x['kick'],group=x['group'],peak_t=float(z['ft'][pk]),events=[k for k,v in f.items() if v],live_min=float(S[max(kk['a']-1,0):kk['b'],1].min()),gyro_max=float(Z[max(kk['a']-1,0):kk['b'],2].max()))
        K.append(rec)
        if x['kick'] and x['group']=='worst':
            nk+=1
            for k,v in f.items():kc[k]+=v
        if x['group']=='worst':
            nall+=1
            for k,v in f.items():allk[k]+=v
json.dump(dict(flights=R,kicks=K),open(H+'/kicks.json','w'),indent=1)
print('\n## event co-occurrence (fraction of windows): base = all 1 s windows (%d), kick-flight top-3 windows (%d, worst30 only), all worst30 top-3 windows (%d)'%(nbase,nk,nall))
print('| event | base rate | kick windows | lift | all worst top3 |\n|---|---|---|---|---|')
for e in ev_names:
    b=base[e]/nbase;k=kc[e]/max(nk,1);print('| %s | %.2f | %.2f | %.1fx | %.2f |'%(e,b,k,k/max(b,1e-9),allk[e]/max(nall,1)))
none=sum(1 for r in K if r['flight_kick'] and r['group']=='worst' and not r['events']);print('kick windows with no flagged event:',none,'/',nk)
print('\n## largest kicks (worst30, kick flights)')
print('| flight | env | t0 | jump m | d rot deg | live_min | gyro_max | events |\n|---|---|---|---|---|---|---|---|')
for r in sorted([r for r in K if r['flight_kick'] and r['group']=='worst' and r['rank']==0],key=lambda r:-r['jump'])[:15]:
    print('| %s | %s | %.1f | %.2f | %.1f | %d | %.2f | %s |'%(r['fid'],r['cls'],r['t0'],r['jump'],r['drot_deg'],r['live_min'],r['gyro_max'],','.join(r['events']) or '-'))
print('\n## startup vs later (top-3 windows, t0<3 s = startup)')
for g,lab in(('worst','worst30'),('median','median30')):
    for sub,f in(('kick flights',lambda r:r['flight_kick']),('all flights',lambda r:True)):
        v=[r for r in K if r['group']==g and f(r)]
        if v:print(lab,sub,'windows',len(v),'startup(t0<3s) %.2f'%np.mean([r['t0']<3 for r in v]),'median jump m %.2f'%np.median([r['jump'] for r in v]))
late=[r for r in K if r['group']=='worst' and r['flight_kick'] and r['t0']>=3]
print('\n## non-startup kick windows in worst30 kick flights: n=%d'%len(late))
for r in sorted(late,key=lambda r:-r['jump']):print('  %s %s t0=%.1f peak=%.1f jump=%.2f drot=%.1f live_min=%d gyro_max=%.2f %s'%(r['fid'],r['cls'],r['t0'],r['peak_t'],r['jump'],r['drot_deg'],r['live_min'],r['gyro_max'],','.join(r['events'])))
c=C.Counter(e for r in late for e in r['events']);print('non-startup event counts',dict(c))
# per-flight kick list, worst30
print('\n## worst30 per flight');print('| flight | env | ATE | sim3 | RPE | dpm | share1 | share3 | type | bucket | t0 of top kick |\n|---|---|---|---|---|---|---|---|---|---|---|')
for k,x in sorted(W,key=lambda x:-x['ate']) if False else sorted(R.items(),key=lambda kv:-kv[1]['ate']):
    if x['group']!='worst':continue
    print('| %s | %s | %.2f | %.2f | %.3f | %.3f | %.2f | %.2f | %s | %s | %.1f |'%(k,x['cls'],x['ate'],x['sim3'],x['rpe'],x['dpm'],x['share1'],x['share3'],x['type'],x['bucket'],x['kicks'][0]['t0']))
