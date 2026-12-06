import json,glob,math,statistics as st
E0='/data/backups/rganapa/Sebastian/gen3/evals/'
def load(name):
    c={}
    for rp in glob.glob(E0+name+'/*/*/*/report/report.json'):
        fid=rp.split('/')[-3];d=json.load(open(rp));e=d['episodes'][0]['metrics'];s=d['summary']
        c[fid]=dict(ate=e['ate_rmse'],sim3=e['sim3_ate_rmse'],rpe=e['rpe_translation_rmse'],dpm=e['drift_per_metre'],fuel=s['fuel_per_frame_max']/1e6)
    return c
A=load('st_fc2nodef_r0');B=load('st_g38d100_r0')
SA=json.load(open('r6_govb70_server24.json'))['episodes'];SB=json.load(open('g38d100_server24.json'))['episodes']
cand=sorted(set(A)&set(B));print('cand',len(cand),'A',len(A),'B',len(B))
lg=lambda x:math.log(max(x,1e-4))
def d(s,c,fw):return 2*(lg(s['ate'])-lg(c['ate']))**2+(lg(s['sim3_ate'])-lg(c['sim3']))**2+(lg(s['rpe'])-lg(c['rpe']))**2+(lg(s['drift_per_m'])-lg(c['dpm']))**2+fw*(lg(s['max_fuel_M'])-lg(c['fuel']*(0.83 if fw<0.5 else 1)))**2
ecl=lambda i:'ro' if i<12 else 'wa' if i<18 else 'fo'
pairs=[]
for i in range(24):
    for f in cand:
        if f.split('-')[1]==ecl(i): pairs.append((d(SA[i],A[f],.3)+d(SB[i],B[f],.3),i,f))
pairs.sort();used=set();mem=[[] for _ in range(24)]
for dd,i,f in pairs:
    if f in used or len(mem[i])>=3: continue
    mem[i].append((f,round(dd,2)));used.add(f)
out={'twin24':[m[0][0] for m in mem],'twin72':[[f for f,_ in m] for m in mem],'dist':[[x for _,x in m] for m in mem],'server_ids':[s['episode'] for s in SA]}
json.dump(out,open('twin_members_v3.json','w'))
def corr(a,b):
    ma,mb=st.mean(a),st.mean(b);return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
for nm,C,S in(('r6',A,SA),('g38d100',B,SB)):
    sv=[e['ate'] for e in S];t=[st.mean(C[f]['ate'] for f,_ in m) for m in mem]
    print(nm,'twin72 mean %.3f srv %.3f pearson %.2f'%(st.mean(t),st.mean(sv),corr(sv,t)))
dv=[b['ate']-a['ate'] for a,b in zip(SA,SB)];dt=[st.mean(B[f]['ate']-A[f]['ate'] for f,_ in m) for m in mem];print('delta corr %.2f'%corr(dv,dt),'srv %.3f twin %.3f'%(st.mean(dv),st.mean(dt)))
import os
os.makedirs('pools/v3_72',exist_ok=True)
for m in mem:
    for f,_ in m:
        src=f'/data/backups/rganapa/Sebastian/gen3/pools/val749/{f}.zip'
        if not os.path.exists(src):src=os.path.abspath(f'zips/{f}.zip')
        dd=f'pools/v3_72/{f}.zip'
        if not os.path.lexists(dd):os.symlink(os.path.realpath(src),dd)
print(len(os.listdir('pools/v3_72')),[m[0][1] for m in mem])
