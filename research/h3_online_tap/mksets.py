import json,glob,os
CK='/data/backups/rganapa/Sebastian/tmp/k1cache/'
n=lambda d:[os.path.basename(f)[:-4] for f in sorted(glob.glob(CK+d+'/*.npz')) if not f.endswith('.tmp.npz')]
g=json.load(open('../room_rpe_forensics/fate_groups.json'))
tw=n('twin'); main=n('val90')+n('p0b')
import random; random.seed(0); mi=sorted(random.sample(main,14)); ro=sorted(random.sample(n('val90ro'),8))
json.dump(dict(twin=tw,main=mi,rooms=ro,all=tw+mi+ro,smoke=tw[:1],groups={k:g.get(k) for k in tw}),open('sets.json','w'),indent=1)
print(len(tw),len(mi),len(ro))
