import json,glob,os,numpy as np
W=os.path.dirname(os.path.abspath(__file__));ids=json.load(open(W+'/pool_ids.json'));w13=set(ids['worst13']);v90=set(ids['val90_forest'])-w13
ref={r['id']:r['ate'] for r in json.load(open('/data/backups/rganapa/Sebastian/gen3/evals/fa_ta_g7_m3_r0__val749.json'))}
ref.update({r['id']:r['ate'] for r in json.load(open('/data/backups/rganapa/Sebastian/gen3/evals/fa_ta_g7_m3_r0__val90.json'))})
order=['base0','base1','bg','ba','bgba','ori_full','ori_yaw','ori_tilt','prune_d20','prune_d30','prune_r05','prune_r15','all3']
R={}
for n in order:
    f=W+'/res/%s.json'%n
    if os.path.exists(f): R[n]={r['id']:r['ate'] for r in json.load(open(f)) if r['ate'] is not None}
def m(d,s): v=[d[i] for i in s if i in d]; return (np.mean(v),len(v)) if v else (float('nan'),0)
print('ref(fa_ta_g7)  w13 %.3f  rest26 %.3f'%(m(ref,w13)[0],m(ref,v90)[0]))
print('%-10s %7s %7s %7s  %s'%('oracle','w13','rest26','all39','d_w13 d_rest26  (vs base1)'))
for n,d in R.items():
    a,b,c=m(d,w13)[0],m(d,v90)[0],m(d,w13|v90)[0]
    b1=R.get('base1')
    ex=''
    if b1 and n!='base1': ex='%+.3f %+.3f'%(a-m(b1,w13)[0],b-m(b1,v90)[0])
    print('%-10s %7.3f %7.3f %7.3f  %s'%(n,a,b,c,ex))
