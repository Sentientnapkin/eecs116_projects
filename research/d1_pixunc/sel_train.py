import json,random
m=json.load(open('/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/train384_manifest.json'))['train']
tw=set(open('/data/backups/rganapa/Sebastian/eecs116_projects/eecs116_vio/stage3/ids_excl_nb_twin.txt').read().split())
random.seed(116)
out=[]
for e in ('room','forest','warehouse'):
    r=[x for x in m if x['environment']==e and x['id'] not in tw]; random.shuffle(r); out+=r[:64]
json.dump(out,open('train192.json','w'));print(len(out),sum(x['id'] in tw for x in m))
