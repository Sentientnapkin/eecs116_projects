import json,glob,os,re,statistics as st
W=os.path.dirname(os.path.abspath(__file__));ids=json.load(open(W+'/pool_ids.json'));w13=set(ids['worst13']);rest=set(ids['val90_forest'])-w13
def load(f): return {r['id']:(r['ate'],r.get('setting_class') or '') for r in json.load(open(f)) if r['ate'] is not None}
def m(v): return sum(v)/len(v) if v else float('nan')
print('FOREST pool')
for f in sorted(glob.glob(W+'/res/*_forest_r1.json')):
    n=os.path.basename(f)[:-15]; d=load(f); a=[d[i][0] for i in w13 if i in d]; b=[d[i][0] for i in rest if i in d]
    print('%-8s w13 %.3f rest26 %.3f all39 %.3f (n=%d)'%(n,m(a),m(b),m(a+b),len(a+b)))
print('VAL90 (mean over reps) plain / weighted(R,F,W equal) / R F W')
names=sorted({os.path.basename(f).rsplit('_v90_',1)[0] for f in glob.glob(W+'/res/*_v90_r*.json')})
for n in names:
    reps=[load(f) for f in sorted(glob.glob(W+'/res/%s_v90_r*.json'%n))]
    ids2=set.intersection(*[set(r) for r in reps]); pf={i:m([r[i][0] for r in reps]) for i in ids2}; cl={i:reps[0][i][1] for i in ids2}
    cls={c:m([pf[i] for i in ids2 if cl[i]==c]) for c in ('room','forest','warehouse')}
    wt=.5*cls['room']+.25*cls['forest']+.25*cls['warehouse']
    print('%-8s reps %d n %d plain %.4f weighted %.4f  R %.3f F %.3f W %.3f'%(n,len(reps),len(ids2),m(list(pf.values())),wt,cls['room'],cls['forest'],cls['warehouse']))
for f in sorted(glob.glob(W+'/res/*.orl')):
    L=open(f).read().strip().split('\n')
    # last line per flight unknown; report sample average of ORY of final-ish lines
    ys=[float(re.search(r'yaw ([\d.]+) pos ([\d.]+)',l).group(1)) for l in L if 'ORY' in l]; ps=[float(re.search(r'yaw ([\d.]+) pos ([\d.]+)',l).group(2)) for l in L if 'ORY' in l]
    print(os.path.basename(f),'mean|yaw| %.4f mean pos err %.3f (over logged lines)'%(m(ys),m(ps)))
