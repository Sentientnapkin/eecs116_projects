import json,glob,os,sys,numpy as np
W=os.path.dirname(os.path.abspath(__file__));ids=json.load(open(W+'/../p0b_forest_oracle/pool_ids.json'));w13=set(ids['worst13'])
def L(n):
    f=W+'/res/%s.json'%n
    return {r['id']:r['ate'] for r in json.load(open(f)) if r['ate'] is not None} if os.path.exists(f) else None
def grp(names):
    ds=[L(n) for n in names]; ds=[d for d in ds if d]
    if not ds: return None
    ids_=set.intersection(*[set(d) for d in ds]); mm=lambda s:np.mean([np.mean([d[i] for d in ds]) for i in s if i in ids_])
    return mm(ids_&w13),mm(ids_-w13),mm(ids_),len(ds)
for arg in sys.argv[1:]:
    g=grp(arg.split('+'))
    print('%-34s w13 %.3f rest26 %.3f all %.3f (%d reps)'%((arg,)+g) if g else arg+' missing')
