import json,glob,os
G='/data/backups/rganapa/Sebastian/gen3/evals'
for pool,n in (('val90','82'),('val749','749')):
    r={}
    for f in glob.glob(f'{G}/fa_ta_g7_m3_r0/{pool}/*/*/report/report.json'):
        d=json.load(open(f)); r[f.split('/')[-3]]=d['summary']['rpe_translation_rmse_median']
    k=sorted(r,key=lambda x:-r[x])[:max(1,len(r)//10)]
    json.dump({'all':len(r),'top10':k,'rpe':{i:r[i] for i in k}},open(f'top10_{pool}.json','w'));print(pool,len(r),len(k),[round(r[i],3) for i in k[:3]],round(sorted(r.values())[len(r)//2],3))
