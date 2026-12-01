#!/usr/bin/env python3
"""Metadata-only membership and exact-flight audit; never opens archives/images."""
import hashlib, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path('/data/backups/rganapa/Sebastian')
GEN3=ROOT/'gen3'
TRAIN=GEN3/'agents/smallnet/lists/trainall4.txt'
VAL=GEN3/'agents/smallnet/netv2lists'
STRONG=GEN3/'research/round4_20261127/strong'
TWIN=GEN3/'twin_hf/twin'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ids_from_list(p):
    out=[]
    for line in p.read_text().splitlines():
        s=line.strip().split()
        if s: out.append(s[0])
    return out
def manifest(name):
    p=STRONG/name; x=json.loads(p.read_text()); return p,x
train=ids_from_list(TRAIN)
screenp,screen=manifest('screen_manifest.json')
confp,confirm=manifest('confirm_manifest.json')
def twin_ids(p):
    out=[]
    for line in p.read_text().splitlines():
        s=line.strip().split()
        if len(s)>1 and s[0].isdigit(): out.append(s[1])
    return out
t24=twin_ids(TWIN/'twin24.txt'); t120=twin_ids(TWIN/'twin120.txt')
train_set=set(train); scr={x['id'] for x in screen}; con={x['id'] for x in confirm}; all_eval=scr|con
out={
 'evidence': {str(TRAIN): {'rows':len(train),'unique_ids':len(train_set),'sha256':sha(TRAIN)},
             str(screenp): {'rows':len(screen),'sha256':sha(screenp)},
             str(confp): {'rows':len(confirm),'sha256':sha(confp)},
             str(TWIN/'twin24.txt'):{'rows':len(t24),'unique_ids':len(set(t24)),'sha256':sha(TWIN/'twin24.txt')},
             str(TWIN/'twin120.txt'):{'rows':len(t120),'unique_ids':len(set(t120)),'sha256':sha(TWIN/'twin120.txt')}},
 'exact_flight_membership': {
  'screen_train_overlap':sorted(scr&train_set), 'screen_train_overlap_count':len(scr&train_set),
  'confirm_train_overlap':sorted(con&train_set), 'confirm_train_overlap_count':len(con&train_set),
  'twin24_train_overlap_count':len(set(t24)&train_set),'twin24_train_overlap':sorted(set(t24)&train_set),
  'twin120_train_overlap_count':len(set(t120)&train_set),'twin120_train_overlap':sorted(set(t120)&train_set),
  'screen_twin24_overlap':sorted(scr&set(t24)), 'confirm_twin24_overlap':sorted(con&set(t24)),
  'screen_confirm_exact_id_overlap':sorted(scr&con),
  'twin120_screen_overlap_count':len(set(t120)&scr),'twin120_confirm_overlap_count':len(set(t120)&con)},
 'scene_identity': {'verified_scene_key_count':0,'status':'not established from available local manifests/lists; class labels are not scene identities','meaning':'No claim of scene-disjointness or unseen-scene generalization is supported.'},
 'val_cohort': {'expected_rows':749,'expected_path':str(VAL),'available':VAL.exists(),'verified_scene_heldout_rows':0,'note':'Netv2lists path is absent in both referenced locations; cannot certify a scene-held-out validation cohort.'},
 'candidate_supplementary_manifest': {'path':'candidate_scene_heldout.json','candidate_count':0,'coverage_count':0,'reason':'No candidate can be certified scene-held-out from available metadata; no outcome/ATE-based selection performed.'},
 'policy': {'screen_confirm':'episode-disjoint, scene overlap unknown/unresolved','twin24_twin120':'proxy diagnostics include development/training-source candidates; not generalization tests','stage3_TEST745':'not inspected; remains prohibited'}
}
(HERE/'membership_receipts.json').write_text(json.dumps(out,indent=2)+'\n')
(HERE/'candidate_scene_heldout.json').write_text(json.dumps({'status':'empty_unverified','selection_rule':'verified non-membership in all 9682 training flights plus verified actual-scene identity separation','episodes':[],'coverage_count':0},indent=2)+'\n')
print(json.dumps(out,indent=2))
