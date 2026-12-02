"""twin_score.py NAME[,NAME2...] : twin_72 scorer. NAME resolves to evals st_NAME_r{0,1,2}__'+os.environ.get('TWV','v2')+'_72.json.
episode ATE = mean over the 3 twins of each server episode (and over reps); reports mean, top-5 tail (mean of 5 worst episodes),
R/W/F, Forest-3 (server eps 21-23), peak fuel, claimed gain = score_live.gain(peak, mean*K) with K = twin->server factor (default 1/1.0 calibrated on auto727/F_sp10/gslvlj)."""
import json,sys,os,statistics as st
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum')
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import score_live as SL
G='/data/backups/rganapa/Sebastian/gen3/evals/'
M=json.load(open('/data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin/twin_members_'+os.environ.get('TWV','v2')+'.json'))['twin72']
K=1/1.0
def load(n):
    reps=[f for k in range(3) if os.path.exists(f:=G+f'st_{n}_r{k}__'+os.environ.get('TWV','v2')+'_72.json')]
    runs=[{r['id']:r for r in json.load(open(f))} for f in reps]
    return runs
def stats(n,K=K):
    runs=load(n)
    if not runs:return None
    ep=[];pk=0;fails=0
    for ids in M:
        v=[r[i]['ate'] for r in runs for i in ids if i in r and r[i]['ate'] is not None]
        ep.append(st.mean(v) if v else float('nan'))
    for r in runs:
        for x in r.values():
            pk=max(pk,x.get('peak') or 0)
    mean=st.mean(ep);tail=st.mean(sorted(ep)[-5:])
    g=SL.gain(pk,mean*K)
    return dict(n=n,reps=len(runs),mean=mean,tail5=tail,R=st.mean(ep[:12]),W=st.mean(ep[12:18]),F=st.mean(ep[18:]),F3=st.mean(ep[20:23]),peakM=pk/1e6,gain=g,ep=ep,
                mean24=st.mean([st.mean([r[ids[0]]['ate'] for r in runs]) for ids in M]))
if __name__=='__main__':
    print(f'{"build":12s} rep  mean  tail5  R     W     F     F21-23 mean24 peakM  claimedGain(K={K:.2f})')
    for n in sys.argv[1].split(','):
        s=stats(n)
        if s:print(f'{n:12s} {s["reps"]}  {s["mean"]:.3f} {s["tail5"]:.3f} {s["R"]:.3f} {s["W"]:.3f} {s["F"]:.3f}  {s["F3"]:.3f} {s["mean24"]:.3f} {s["peakM"]:.2f}  {s["gain"]:.3f}')
