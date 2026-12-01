#!/usr/bin/env python3
"""Fixed-checkpoint image-input perturbation audit on frozen Stage 2 pilot VAL."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1] / 'stage2_translation_pilot'
sys.path.insert(0, str(PILOT))
import train_pilot as pilot

SEED = 116
BATCH = 256

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def construct_pairs(flights, order, mode, train_pixel_mean=None, donors=None):
    pairs=[]; aux=[]; labels=[]; keys=[]
    val_flights=[i for i,f in enumerate(flights) if f['split']=='val']
    val_rank={fi:r for r,fi in enumerate(val_flights)}
    for fi,j in order:
        fi=int(fi); j=int(j); f=flights[fi]
        if mode == 'shuffled_flights':
            donor=donors[fi]
            # Match a deterministically sampled row rank within the donor flight.
            dj=j % len(flights[donor]['input_duration_s'])
            df=flights[donor]
            a=int(df['input_frame_index_a'][dj]); b=int(df['input_frame_index_b'][dj])
            pair=np.stack([df['images0'][a],df['images0'][b]])
        else:
            a=int(f['input_frame_index_a'][j]); b=int(f['input_frame_index_b'][j])
            pair=np.stack([f['images0'][a],f['images0'][b]])
            if mode == 'swapped_pair': pair=pair[::-1].copy()
            elif mode == 'zero_mask': pair=np.zeros_like(pair)
            elif mode == 'train_mean_mask': pair=np.full_like(pair, train_pixel_mean)
        pairs.append(pair); aux.append(pilot.features(f,np.array([j]))[0]); labels.append(f['label_gt_body_displacement_m'][j]); keys.append((fi,j))
    return (np.asarray(pairs,dtype=np.float32)/255., np.asarray(aux,dtype=np.float32), np.asarray(labels,dtype=np.float32), keys)

def predict_mode(torch, model, flights, order, mode, mean_value=None, donors=None):
    result={}
    for start in range(0,len(order),BATCH):
        batch=order[start:start+BATCH]
        p,a,_,keys=construct_pairs(flights,batch,mode,mean_value,donors)
        with torch.no_grad(): pred=model(torch.from_numpy(p),torch.from_numpy(a)).cpu().numpy()
        for key,val in zip(keys,pred): result.setdefault(key[0],{})[key[1]]=val
    return result

def metrics(flights, order, pred, base=None):
    allowed=sorted(set(int(fi) for fi,j in order)); rows={}; allerr=[]; allresp=[]
    for fi in allowed:
        f=flights[fi]; ix=np.array(sorted(pred[fi]),dtype=int)
        y=f['label_gt_body_displacement_m'][ix]; p=np.stack([pred[fi][int(j)] for j in ix]); e=np.linalg.norm(p-y,axis=1); row={'examples':int(len(ix))}
        for h in (5,10):
            m=f['input_horizon_frames'][ix]==h
            row[f'K{h}_count']=int(m.sum()); row[f'K{h}_error_norm_mean_m']=float(e[m].mean())
        row['error_norm_mean_m']=float(e.mean()); row['error_norm_median_m']=float(np.median(e)); row['error_norm_p90_m']=float(np.quantile(e,.9))
        if base is not None:
            bp=np.stack([base[fi][int(j)] for j in ix]); resp=np.linalg.norm(p-bp,axis=1)
            row['prediction_response_norm_mean_m']=float(resp.mean())
            row['prediction_response_norm_p50_p90_p95_p99_m']=[float(np.quantile(resp,q)) for q in (.5,.9,.95,.99)]
            row['mean_signed_error_change_m']=float((e-np.linalg.norm(bp-y,axis=1)).mean())
            allresp.extend(resp.tolist())
        rows[f['id']]=row; allerr.extend(e.tolist())
    out={'flight_count':len(rows),'example_count':int(sum(r['examples'] for r in rows.values())),
         'flight_weighted_error_norm_mean_m':float(np.mean([r['error_norm_mean_m'] for r in rows.values()])),
         'flight_weighted_K5_error_norm_mean_m':float(np.mean([r['K5_error_norm_mean_m'] for r in rows.values()])),
         'flight_weighted_K10_error_norm_mean_m':float(np.mean([r['K10_error_norm_mean_m'] for r in rows.values()])),
         'pooled_error_norm_p50_p90_p95_p99_m':[float(np.quantile(allerr,q)) for q in (.5,.9,.95,.99)],'per_flight':rows}
    if base is not None:
        out['flight_weighted_prediction_response_norm_mean_m']=float(np.mean([r['prediction_response_norm_mean_m'] for r in rows.values()]))
        out['pooled_prediction_response_norm_p50_p90_p95_p99_m']=[float(np.quantile(allresp,q)) for q in (.5,.9,.95,.99)]
        out['flight_weighted_signed_error_change_m']=float(np.mean([r['mean_signed_error_change_m'] for r in rows.values()]))
    return out

def main():
    import torch
    torch.set_num_threads(1); torch.manual_seed(SEED); np.random.seed(SEED)
    status=json.loads((PILOT/'training_status.json').read_text())
    manifest_hash=sha(PILOT/'fixed_manifest.json'); receipt_hash=sha(PILOT/'metadata_join_receipt.json')
    checkpoint=PILOT/'best_small_pair_cnn.pt'; checkpoint_hash=sha(checkpoint)
    inv=json.loads((PILOT/'artifact_hashes.json').read_text())
    if manifest_hash != status['manifest_sha256'] or manifest_hash != inv['fixed_manifest_sha256']: raise RuntimeError('manifest hash mismatch')
    if receipt_hash != status['dataset_receipt_sha256'] or receipt_hash != inv['metadata_join_receipt_sha256']: raise RuntimeError('receipt hash mismatch')
    expected=status['arms']['small_pair_cnn']['checkpoint_sha256']
    if checkpoint_hash != expected or checkpoint_hash != inv['best_checkpoint_sha256']: raise RuntimeError('checkpoint hash mismatch')
    m,flights=pilot.load_data()
    # Confirm exact pilot VAL shard hashes against the completed provenance inventory.
    shard_hashes=inv['sha256']
    for rec in m['val']:
        rel=f"data/val_{rec['id']}.npz"
        if sha(PILOT/rel) != shard_hashes[rel]: raise RuntimeError(f'validation shard hash mismatch: {rel}')
    val=pilot.items(flights,'val')
    if len(val) != status['val_examples'] or len(set(int(fi) for fi,j in val)) != 24: raise RuntimeError('frozen validation membership/count mismatch')
    Net=pilot.model_defs(torch); model=Net().cpu()
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if ck.get('manifest_sha256') != manifest_hash: raise RuntimeError('checkpoint manifest binding mismatch')
    model.load_state_dict(ck['state_dict']); model.eval()
    # Train-only scalar pixel mean from the training image arrays. No feature/label scaler is fitted here.
    means=[]
    for f in flights:
        if f['split']=='train': means.append(float(np.mean(f['images0'],dtype=np.float64)))
    train_mean=float(np.mean(means))
    rng=np.random.default_rng(SEED)
    val_ids=[i for i,f in enumerate(flights) if f['split']=='val']; perm=val_ids.copy(); rng.shuffle(perm)
    donors={src:dst for src,dst in zip(val_ids,perm)}
    # Prevent accidental identity flight donors; rotate by one if the permutation includes fixed points.
    if any(donors[k]==k for k in donors):
        perm=val_ids[1:]+val_ids[:1]; donors={src:dst for src,dst in zip(val_ids,perm)}
    start=time.time()
    base=predict_mode(torch,model,flights,val,'normal')
    conditions={'zero_mask':predict_mode(torch,model,flights,val,'zero_mask'),
                'train_mean_mask':predict_mode(torch,model,flights,val,'train_mean_mask',train_mean),
                'swapped_pair':predict_mode(torch,model,flights,val,'swapped_pair'),
                'shuffled_flights':predict_mode(torch,model,flights,val,'shuffled_flights',donors=donors)}
    out={'audit':'fixed-checkpoint validation image perturbation diagnostic','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'seed':SEED,'device':'cpu','torch_threads':1,'batch_size':BATCH,
         'provenance':{'checkpoint_sha256':checkpoint_hash,'checkpoint_epoch':ck['epoch'],'manifest_sha256':manifest_hash,'receipt_sha256':receipt_hash,'val_flight_count':len(val_ids),'val_example_count':len(val),'val_ids':[flights[i]['id'] for i in val_ids],'checkpoint_parameter_count':sum(p.numel() for p in model.parameters()),'checkpoint_recorded_parameter_count':status['arms']['small_pair_cnn']['parameter_count'],'val_shards_hash_verified':len(m['val'])},
         'inputs':{'normal':'original cached endpoint image pair and unchanged auxiliary features','zero_mask':'both image channels zero; unchanged auxiliary features','train_mean_mask':f'both image channels set to train-only scalar mean intensity {train_mean:.8f}/255; unchanged auxiliary features','swapped_pair':'exchange endpoint image channels only; auxiliary features unchanged','shuffled_flights':'both endpoint channels replaced by a donor VAL flight pair at same row index modulo donor length; each VAL flight gets a distinct other VAL donor, seed 116; auxiliary features unchanged'},
         'interpretation_limits':['These are input perturbations, not physically consistent counterfactuals.','Masked pixel inputs are out-of-distribution; error change is not model quality on a new data distribution.','Response measures input sensitivity and does not establish causal physical observability.','The 24-flight VAL was used for declared early stopping and is a development holdout.'],
         'elapsed_seconds':None,'normal':metrics(flights,val,base),'conditions':{k:metrics(flights,val,v,base) for k,v in conditions.items()}}
    out['elapsed_seconds']=time.time()-start
    (HERE/'results.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':'complete','val_examples':len(val),'elapsed_seconds':out['elapsed_seconds'],'normal_error_m':out['normal']['flight_weighted_error_norm_mean_m'],'response':{k:v['flight_weighted_prediction_response_norm_mean_m'] for k,v in out['conditions'].items()}},indent=2))
if __name__=='__main__': main()
