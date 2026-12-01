#!/usr/bin/env python3
"""Fixed-five backend schedule export and 0/4-frame exact-pair replay."""
import hashlib,json,re,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
import run_schedule_export as common
common.ROOT=HERE; common.POOL=HERE/'pool'
FLAGS=common.FLAGS+' AN_ACE=1 AN_DTH=0 AN_CEF=5'
common.FLAGS=FLAGS
EP=common.EP

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');t.replace(p)
def main():
 if not (HERE/'pool'/f'{EP}.zip').is_file():raise RuntimeError('cached warehouse ZIP missing')
 src=common.patch_export().read_text()
 old='''#if S1_EXPORT
    if (s1_seen_clone_adds != or_cadds) {
        s1_seen_clone_adds=or_cadds;
        if (nclones >= 2) {
            int a=0,b=nclones-1, ia=clones[a].id, ib=clones[b].id;
            int ka=or_cfr[ia & 1023], kb=or_cfr[ib & 1023];
            if (ka >= 0 && kb > ka) fprintf(stderr,"S1SCHED %d %d %d %d %d\\n",or_k,ka,kb,ia,ib);
            else fprintf(stderr,"S1SCHEDMISS %d %d %d %d %d\\n",or_k,ka,kb,ia,ib);
        }
    }
#endif
'''
 new='''#if S1_FIXED_EXPORT
    if (or_k >= 10 && or_k <= 1190 && or_k % 10 == 0) {
        int a=-1,b=-1;
        for(int c=0;c<nclones;c++){int id=clones[c].id,fr=or_cfr[id&1023];if(fr==or_k-10)a=c;if(fr==or_k)b=c;}
        if(a>=0&&b>=0)fprintf(stderr,"S1FIX5MAP %d %d %d %d %d\\n",or_k,or_k-10,or_k,clones[a].id,clones[b].id);
        else fprintf(stderr,"S1FIX5MISS %d %d %d\\n",or_k,or_k-10,or_k);
    }
#endif
'''
 if src.count(old)!=1:raise RuntimeError('fixed5 exporter hook mismatch')
 src=src.replace(old,new)
 export_src=HERE/'source_fixed5_export.c';export_src.write_text(src)
 base={'status':'running','started':time.time(),'episode':EP,'backend':'AN_ACE=1 AN_DTH=0 AN_CEF=5','pair_schedule':'raw pairs (k-10,k), k=10,20,...,1190','delay_frames':[0,4],'noise':'zero injected; EKF assumed sd=0.002m','workers':2,'cached_zip':str(HERE/'pool'/f'{EP}.zip'),'arms':{}}
 atomic(HERE/'status.json',base)
 # Fixed-cadence no-oracle control on the same modified source, with instrumentation off.
 control=common.build('s1sched_fixed5_control',export_src,'OR=1 OR_RT_ON=0')
 cs=common.evaluate('fixed5_control',control); cate=common.good_score(cs,control)
 base['arms']['fixed5_no_oracle_control']={'ate':cate,'score':str(cs),'source_sha256':sha(export_src),'wasm_sha256':sha(control),'compile_flags':(control.parent/'flags.txt').read_text().strip()}
 atomic(HERE/'status.json',base)
 exp=common.build('s1sched_fixed5_export',export_src,'OR=1 S1_FIXED_EXPORT=1 OR_RT_ON=0')
 es=common.evaluate('fixed5_export',exp); eate=common.good_score(es,exp); log=common.stderr(es)
 maps=[dict(generation_raw_frame=int(k),reference_raw_frame=int(a),current_raw_frame=int(b),reference_clone_id_at_export=int(c),current_clone_id_at_export=int(d)) for k,a,b,c,d in re.findall(r'S1FIX5MAP (\d+) (\d+) (\d+) (\d+) (\d+)',log)]
 misses=[dict(generation_raw_frame=int(k),reference_raw_frame=int(a),current_raw_frame=int(b)) for k,a,b in re.findall(r'S1FIX5MISS (\d+) (\d+) (\d+)',log)]
 expected=[(k,k-10,k) for k in range(10,1191,10)]
 if len(maps)+len(misses)!=len(expected):raise RuntimeError(f'export schedule accounting {len(maps)}+{len(misses)} != {len(expected)}')
 fixed=[r for r in maps if (r['generation_raw_frame'],r['reference_raw_frame'],r['current_raw_frame']) in expected]
 frozen={'schema':'stage1-fixed5-raw-frame-pairs-v1','backend':'AN_ACE=1 AN_DTH=0 AN_CEF=5','baseline_reference':'snace6e1 remains separate','episode':EP,'episode_end_raw_frame':1199,'generation_rule':'predeclared current k=10,20,...,1190 and reference raw frame k-10','delivery_rule':'due raw frame k+arm_delay; exact clone ID and raw-frame mapping required at delivery','ground_truth_use':'only at generation after both exact endpoint raw frames resolve','rows':fixed,'generation_unavailable':misses}
 blob=(json.dumps(frozen,indent=2,sort_keys=True)+'\n').encode();(HERE/'frozen_schedule.json').write_bytes(blob); fs=hashlib.sha256(blob).hexdigest()
 base.update(schedule_frozen=True,schedule_sha256=fs,schedule_rows=len(fixed),generation_unavailable=len(misses),export_ate=eate,export_score=str(es),export_source_sha256=sha(export_src),export_wasm_sha256=sha(exp),control_export_exact_ate_identity=(cate==eate),expected_rows=len(expected))
 atomic(HERE/'FROZEN_RECEIPT.json',{'schedule_sha256':fs,'rows':len(fixed),'expected_rows':len(expected),'frozen_before_active_replays':True,'control_ate':cate,'export_ate':eate})
 atomic(HERE/'status.json',base)
 if len(fixed)!=119 or misses or cate!=eate:raise RuntimeError(f'fixed-five schedule/control gate failed: coverage={len(fixed)}/119 misses={len(misses)} control/export parity={cate==eate}')
 # Exact same frozen rows in both replay builds.
 for delay in (0,4):
  rptext=common.make_replay_source(common.patch_export(),fixed,delay,1199)
  rp=HERE/f'source_fixed5_replay{delay}.c';rp.write_text(rptext)
  name=f's1sched_fixed5_d{delay}'
  wasm=common.build(name,rp,'OR=1 S1_REPLAY=1 OR_RT_ON=0')
  score=common.evaluate(f'fixed5_d{delay}',wasm);ate=common.good_score(score,wasm);txt=common.stderr(score)
  ev=[dict(gen=int(a),ref_raw=int(b),cur_raw=int(c),ref_id=int(d),cur_id=int(e),due=int(f)) for a,b,c,d,e,f in re.findall(r'S1REPLAYGEN (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)',txt)]
  genmiss=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c)) for a,b,c in re.findall(r'S1REPLAYGENMISS (\d+) (\d+) (\d+)',txt)]
  applied=[dict(frame=int(a),ref_id=int(b),cur_id=int(c),ref_raw=int(d),cur_raw=int(e)) for a,b,c,d,e in re.findall(r'S1REPLAYAPPLY (\d+) (\d+) (\d+) (\d+) (\d+)',txt)]
  drops=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c),reason=int(d)) for a,b,c,d in re.findall(r'S1REPLAYDROP (\d+) (-?\d+) (-?\d+) (\d+)',txt)]
  pending=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c),due=int(d)) for a,b,c,d in re.findall(r'S1REPLAYPENDING (\d+) (\d+) (\d+) (\d+)',txt)]
  arm={'delay_frames':delay,'ate':ate,'score':str(score),'source_sha256':sha(rp),'wasm_sha256':sha(wasm),'compile_flags':(wasm.parent/'flags.txt').read_text().strip(),'scheduled_rows':len(fixed),'generation_misses':genmiss,'generated_events':ev,'applied_events':applied,'dropped_events':drops,'pending_events':pending,'generated':len(ev),'applied':len(applied),'dropped':len(drops),'pending':len(pending),'accounting_closed':len(ev)==len(applied)+len(drops)+len(pending),'exact_schedule':[(x['ref_raw'],x['cur_raw'],x['gen']) for x in ev]==[(x['reference_raw_frame'],x['current_raw_frame'],x['generation_raw_frame']) for x in fixed],'due_frames_exact':all(x['due']==x['gen']+delay for x in ev)}
  base['arms'][f'delay{delay}']=arm;base['active_arm']=f'delay{delay}';atomic(HERE/'status.json',base)
  if genmiss or len(ev)!=119 or len(applied)!=119 or drops or pending or not arm['exact_schedule'] or not arm['accounting_closed'] or not arm['due_frames_exact']:
   base['status']='coverage_failed';base['coverage_failure']=f'delay{delay} exact fixed-pair coverage failed';atomic(HERE/'status.json',base);return
 a,b=base['arms']['delay0'],base['arms']['delay4']
 base['coverage']={'schedule_rows':119,'delay0_applied':a['applied'],'delay4_applied':b['applied'],'same_exact_raw_pairs':a['exact_schedule'] and b['exact_schedule'],'coverage_all_pairs_both_arms':True,'causal_ate_claim_allowed':True}
 base.update(status='fixed5_replay_complete',finished=time.time())
 atomic(HERE/'status.json',base)
if __name__=='__main__':main()
