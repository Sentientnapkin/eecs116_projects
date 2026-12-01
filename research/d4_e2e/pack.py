# pack train (nested 250 ⊂ 1000 flights, seed 0) + val90 into one npz each; frames 2x2 avg -> 48x64 uint8
import json,numpy as np,random,sys
A='/data/backups/rganapa/Sebastian/gen3/agents/net/'
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
excl=set(l.split()[0] for l in open('/data/backups/rganapa/Sebastian/eecs116_projects/eecs116_vio/stage3/ids_excl_nb_twin.txt'))
meta=[json.loads(l) for l in open(A+'cache/train_meta.jsonl')]
ids=sorted(m['id'] for m in meta if m['quality']=='ok' and m['id'] not in excl and m['id'].startswith('s3'))
print(len(ids),'candidates'); random.Random(0).shuffle(ids); ids=ids[:1000]
open('train1000_ids.txt','w').write('\n'.join(ids)+'\n'); open('train250_ids.txt','w').write('\n'.join(ids[:250])+'\n')
def pack(names,d,out):
    S={k:[] for k in 'fr R f g vb V'.split()}; Tb=[];K=[];fl=[];ph=[]
    for i,n in enumerate(names):
        z=np.load(d+n+'.npz')
        for p in (0,2):
            if f'frames{p}' not in z: continue
            fr=z[f'frames{p}'].astype(np.float32); fr=fr.reshape(len(fr),48,2,64,2).mean((2,4))
            S['fr'].append(np.round(fr).astype(np.uint8)); S['R'].append(z[f'Rcum{p}']); S['f'].append(z[f'fmean{p}']); S['g'].append(z[f'gmean{p}']); S['vb'].append(z[f'vb{p}']); S['V'].append(z[f'Vint{p}'])
            Tb.append(z['Tbc']); K.append(z['K']/2); fl.append(i); ph.append(p)
    L=[len(x) for x in S['fr']]; print(out,len(L),'seqs',min(L),max(L))
    np.savez(out,names=np.array(names),fl=np.array(fl),ph=np.array(ph),Tbc=np.stack(Tb),K=np.stack(K),L=np.array(L),**{k:np.stack([np.pad(x,[(0,max(L)-len(x))]+[(0,0)]*(x.ndim-1)) for x in v]) for k,v in S.items()})
pack(ids,A+'cache/train/','train1000.npz')
M=json.load(open(R+'snace_residual_motion/dataset/val90_manifest.json'))['val']
pack([m['id'] for m in M],A+'cache/val/','val90.npz')
