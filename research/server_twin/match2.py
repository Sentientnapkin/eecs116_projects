import json,glob,os,math,sys
G='/data/backups/rganapa/Sebastian/gen3/evals/st_fc2nodef_r0/'
S=json.load(open('r6_govb70_server24.json'))['episodes']
cand={}
for rp in glob.glob(G+'*/*/*/report/report.json'):
    fid=rp.split('/')[-3]
    d=json.load(open(rp));e=d['episodes'][0]['metrics'];s=d['summary']
    cand[fid]=dict(ate=e['ate_rmse'],sim3=e['sim3_ate_rmse'],rpe=e['rpe_translation_rmse'],dpm=e['drift_per_metre'],fuel=s['fuel_per_frame_max']/1e6,dist=e['distance_travelled'])
cls=lambda f:f.split('-')[1]
M=json.load(open('twin_members.json'));old24=M['twin24']
def eclass(i):return 'ro' if i<12 else 'wa' if i<18 else 'fo'
lg=lambda x:math.log(max(x,1e-4))
def dist(s,c):
    return (2*(lg(s['ate'])-lg(c['ate']))**2+1*(lg(s['sim3_ate'])-lg(c['sim3']))**2+1*(lg(s['rpe'])-lg(c['rpe']))**2+1*(lg(s['drift_per_m'])-lg(c['dpm']))**2+0.5*(lg(s['max_fuel_M'])-lg(c['fuel']))**2)
pairs=[]
for i,s in enumerate(S):
    for f,c in cand.items():
        if cls(f)==eclass(i): pairs.append((dist(s,c),i,f))
pairs.sort();used=set();mem=[[] for _ in S]
for d,i,f in pairs:
    if f in used or len(mem[i])>=3: continue
    mem[i].append((f,round(d,3)));used.add(f)
out={'twin24':[m[0][0] for m in mem],'twin72':[[f for f,_ in m] for m in mem],'dist':[[d for _,d in m] for m in mem],'server_ids':[s['episode'] for s in S],'ncand':len(cand)}
json.dump(out,open('twin_members_v2.json','w'),indent=0)
import statistics as st
def corr(a,b):
    ma,mb=st.mean(a),st.mean(b);return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
sa=[s['ate'] for s in S]
t24=[cand[m[0][0]]['ate'] for m in mem];t72=[st.mean(cand[f]['ate'] for f,_ in m) for m in mem]
print('ncand',len(cand));print('twin24 mean',st.mean(t24),'server',st.mean(sa),'pearson',corr(sa,t24),'logP',corr([lg(x) for x in sa],[lg(x) for x in t24]))
print('twin72 mean',st.mean(t72),'pearson',corr(sa,t72),'logP',corr([lg(x) for x in sa],[lg(x) for x in t72]))
for i,s in enumerate(S):print(i+1,s['episode'],s['ate'],[round(cand[f]['ate'],3) for f,_ in mem[i]],mem[i][0][1])
