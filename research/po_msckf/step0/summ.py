import numpy as np,json,sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P0='/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/'
res=np.load(P0+'step0/s0_res.npy',allow_pickle=True)[0]
D=180/np.pi
def grp(f): return 'forest' if '-fo-' in f else 'room'
out=[]
def P(s=''): out.append(s); print(s)
cols=['g38','dpvo','gyro+bg_true0','gyro+bg_smooth11s(oracle incl. noise)','gyro+g38bg(t)','gyro+g38bg0','gyro+bg_cubic(t)']
keys=['ey','ed','g_bg0','g_bgt','g_bge','g_bge0','g_bgp']
P('## (1) |yaw error| (deg), mean over flights, at times / frame-mean over the flight')
for g in ('forest','room'):
    fs=[f for f in res if grp(f)==g]
    P(f'\n{g} (n={len(fs)}): flight duration median {np.median([res[f]["T"][-1] for f in fs]):.1f}s')
    P('| t(s) | '+' | '.join(cols)+' |'); P('|---|'+'---|'*len(cols))
    for tt in (5,10,20,30,'mean','final'):
        row=[]
        for k in keys:
            v=[]
            for f in fs:
                r=res[f]; a=np.abs(r[k])*D
                if tt=='mean': v.append(np.nanmean(a))
                elif tt=='final': v.append(a[np.isfinite(a)][-1])
                else:
                    i=np.searchsorted(r['T'],tt)
                    if i<r['N']: v.append(a[i])
            row.append(f'{np.nanmean(v):.2f}' if v else 'n/a')
        P(f'| {tt} | '+' | '.join(row)+' |')
P('\n## (2a) b_gz (about gravity axis, body frame) estimated vs truth')
for g in ('forest','room'):
    fs=[f for f in res if grp(f)==g]
    e0=[np.mean(np.abs(res[f]['bge'][:20]-res[f]['bgt'][:20])) for f in fs]; ee=[np.mean(np.abs(res[f]['bge']-res[f]['bgt'])) for f in fs]
    ef=[np.mean(np.abs(res[f]['bge'][-60:]-res[f]['bgt'][-60:])) for f in fs]
    ep=[np.mean(np.abs(res[f]['bge']-res[f]['bgp'])) for f in fs]; P(f'{g}: |bgz err| vs CUBIC truth: mean {np.mean(ep)*1e3:.2f} mrad/s')
    tr=[np.ptp(res[f]['bgt']) for f in fs]; sg=[res[f]['sigbgz'][-1] for f in fs]
    P(f'{g}: |bgz err| first 1s {np.mean(e0)*1e3:.2f} mrad/s, mean {np.mean(ee)*1e3:.2f}, last 3s {np.mean(ef)*1e3:.2f}; truth bgz range {np.mean(tr)*1e3:.2f}; filter sigma_bgz final {np.mean(sg)*1e3:.2f} mrad/s')
P('\n## (2b) do updates move yaw / b_gz toward truth?  cum. toward-truth fraction of |motion| (sum -sign(err)*d / sum|d|); net yaw correction sum (deg) toward truth')
for g in ('forest','room'):
    fs=[f for f in res if grp(f)==g]
    for name,key in (('visual MSCKF','dyw1'),('other (IMU pseudo/net/ZUPT)','dyw2')):
        tw=[];net=[];ab=[]
        for f in fs:
            r=res[f]; e=r['ey'][:-1]; d=r[key][1:]  # error before update at frame k+1 ~ ey[k]
            s=-np.sign(e)*d; tw.append(s.sum()/max(np.abs(d).sum(),1e-12)); net.append(s.sum()*D); ab.append(np.abs(d).sum()*D)
        P(f'{g} {name}: yaw toward-truth fraction {np.mean(tw):+.3f}, net toward-truth {np.mean(net):+.2f} deg, total |motion| {np.mean(ab):.2f} deg')
    for name,ci in (('visual','0'),('other','1')):
        tw=[];net=[];ab=[]
        for f in fs:
            r=res[f]; e=(r['bge']-r['bgt'])[:-1]; d=r['dbz'][1:,int(ci)]
            s=-np.sign(e)*d; tw.append(s.sum()/max(np.abs(d).sum(),1e-12)); net.append(s.sum()*1e3); ab.append(np.abs(d).sum()*1e3)
        P(f'{g} {name} b_gz updates: toward-truth fraction {np.mean(tw):+.3f}, net {np.mean(net):+.3f} mrad/s, total |motion| {np.mean(ab):.3f} mrad/s')
# yaw error slope decomposition (forest): yaw error growth rate vs expectation from bg error
P('\n## (2c) yaw-error growth: fit mean d(yaw err)/dt (deg/min) per source')
for g in ('forest','room'):
    fs=[f for f in res if grp(f)==g]
    def slope(key): return np.mean([np.polyfit(res[f]['T'][np.isfinite(res[f][key])],res[f][key][np.isfinite(res[f][key])],1)[0]*D*60 for f in fs])
    P(f'{g}: g38 {slope("ey"):+.2f}  dpvo {slope("ed"):+.2f}  gyro+true bg(t) {slope("g_bgt"):+.2f}  gyro+g38 bg(t) {slope("g_bge"):+.2f}  gyro+true bg0 {slope("g_bg0"):+.2f}  (abs mean of per-flight slopes: g38 {np.mean([abs(np.polyfit(res[f]["T"],res[f]["ey"],1)[0])*D*60 for f in fs]):.2f})')
P('\n## (2d) filter yaw sigma (body z, deg) vs actual |yaw err| (deg), mean over flight')
for g in ('forest','room'):
    fs=[f for f in res if grp(f)==g]
    P(f'{g}: sigma_yaw {np.mean([np.mean(res[f]["sigyaw"]) for f in fs])*D:.2f}, |err| {np.mean([np.mean(np.abs(res[f]["ey"])) for f in fs])*D:.2f}, ratio rms(err/sigma) {np.mean([np.sqrt(np.mean((res[f]["ey"]/res[f]["sigyaw"])**2)) for f in fs]):.2f}; pure-gyro ARW (0.07 rad/s/sample@200Hz) 1-sigma at 30s {0.07*np.sqrt(0.005*30)*D:.2f} deg, 60s {0.07*np.sqrt(0.005*60)*D:.2f} deg')
# DPVO cov span
S=json.load(open(P0+'step0/dpvo_span.json')) if __import__('os').path.exists(P0+'step0/dpvo_span.json') else None
if S: P('\n## (3) DPVO window span (s): '+json.dumps(S))
open(P0+'step0/summary.txt','w').write('\n'.join(out))
# plots: worst forest 4 + 2 rooms
fig,ax=plt.subplots(3,2,figsize=(13,10))
sel=sorted([f for f in res if grp(f)=='forest'],key=lambda f:-np.abs(res[f]['ey'][-1]))[:4]+[f for f in res if grp(f)=='room'][:2]
for a,f in zip(ax.ravel(),sel):
    r=res[f]
    for k,l in zip(keys,cols): a.plot(r['T'],np.array(r[k])*D,label=l,lw=1)
    a.set_title(f[-14:]+f' sig_bgz {r["sigbgz"][-1]*1e3:.1f}mrad/s'); a.set_xlabel('t (s)'); a.set_ylabel('yaw err (deg)')
ax[0,0].legend(fontsize=6); plt.tight_layout(); plt.savefig(P0+'step0/yaw_err.png',dpi=90)
fig,ax=plt.subplots(2,3,figsize=(14,7))
for a,f in zip(ax.ravel(),sel):
    r=res[f]; a.plot(r['T'],r['bgt']*1e3,label='truth b_gz'); a.plot(r['T'],r['bge']*1e3,label='g38 b_gz'); a.set_title(f[-14:]); a.set_ylabel('mrad/s')
ax[0,0].legend(); plt.tight_layout(); plt.savefig(P0+'step0/bgz.png',dpi=90)
