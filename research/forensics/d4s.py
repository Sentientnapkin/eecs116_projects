import json,numpy as np
r=json.load(open('d4.json'))
def grp(name,sel):
    R=[x for x in r if sel(x)]
    o=dict(n=len(R),ate_off=np.mean([x['ate_off'] for x in R]),ate_cnn=np.mean([x['ate_cnn'] for x in R]),better=sum(x['ate_cnn']<x['ate_off'] for x in R),
      top10_int=np.mean([x['top10_share_int'] for x in R]),frac_sec_better=np.mean([x['frac_sec_cnn_better'] for x in R]))
    for k in ['used','age','pm_pos_sd','pm_vel_sd','acc']:
        o['sp_int_'+k]=np.nanmean([x['sp_int_'+k] for x in R]);o['sp_dsq_'+k]=np.nanmean([x['sp_dsq_'+k] for x in R])
    for h in [1,5,10]:
        for arm in ['off','cnn']:
            D=[x['dec']['%s_%d'%(arm,h)] for x in R];n=np.array([d['n'] for d in D]);mse=np.array([d['mse'] for d in D])
            bias2=np.array([d['bias2'] for d in D]);var=np.array([d['var'] for d in D])
            bias_unb=bias2-var/np.maximum(n-1,1)
            o['%s_%d_mse_cm'%(arm,h)]=float(np.sqrt((mse*n).sum()/n.sum())*100)
            o['%s_%d_bias_share'%(arm,h)]=float((bias_unb*n).sum()/(mse*n).sum())
            o['%s_%d_scale'%(arm,h)]=float(sum(d['sumDDG'] for d in D)/sum(d['sumDG2'] for d in D))
            o['%s_%d_normratio'%(arm,h)]=float(np.mean([d['norm_ratio'] for d in D]))
            o['%s_%d_gtn'%(arm,h)]=float(np.mean([d['gtn'] for d in D]))
    return o
G={'fo':grp('fo',lambda x:x['env']=='fo'),'ro':grp('ro',lambda x:x['env']=='ro'),'wa':grp('wa',lambda x:x['env']=='wa'),
   'wa_9300313':grp('w',lambda x:x['id']=='s3v3va-wa-9300313'),'wa_excl':grp('w',lambda x:x['env']=='wa' and x['id']!='s3v3va-wa-9300313'),'all':grp('a',lambda x:True)}
json.dump(G,open('d4_summary.json','w'),indent=1)
for k,v in G.items():print(k,{a:round(float(b),3) for a,b in v.items()})
