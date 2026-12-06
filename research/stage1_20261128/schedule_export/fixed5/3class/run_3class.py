#!/usr/bin/env python3
"""Three-class fixed-five exact-pair replay; only starts after warehouse gate passes."""
import hashlib,json,re,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
F5=HERE.parent; PARENT=F5.parent
sys.path.insert(0,str(PARENT));import run_schedule_export as common
common.ROOT=HERE;common.POOL=HERE/'pool'
fixed5_status=json.loads((F5/'status.json').read_text())
if fixed5_status.get('status')!='fixed5_replay_complete' or not fixed5_status.get('coverage',{}).get('coverage_all_pairs_both_arms'):raise RuntimeError('warehouse fixed-five exact-pair gate not passed')
rows=json.loads((F5/'frozen_schedule.json').read_text())['rows']
EPISODES=sorted(p.stem for p in (HERE/'pool').glob('*.zip'))
if len(EPISODES)!=3:raise RuntimeError('expected the three cached room/forest/warehouse flights')
BASE_FLAGS=common.FLAGS+' AN_ACE=1 AN_DTH=0 AN_CEF=5';common.FLAGS=BASE_FLAGS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');t.replace(p)
def logs_for(score):
 base=Path(score).parent; out={}
 for ep in EPISODES:
  fs=list((base/ep/'report/logs').glob('*/stderr.txt'))
  if len(fs)!=1:raise RuntimeError(f'{ep}: expected exactly one stderr file, found {len(fs)}')
  out[ep]=fs[0].read_text(errors='replace')
 return out
def rows_for(score,wasm):
 d=json.loads(Path(score).read_text())
 if d.get('guest',{}).get('sha256')!=sha(wasm):raise RuntimeError('guest wasm hash mismatch')
 got={r.get('episode'):r for r in d.get('rows',[])}
 if set(got)!=set(EPISODES):raise RuntimeError(f'incomplete rows: got {sorted(got)} expected {EPISODES}')
 for ep,r in got.items():
  if r.get('error') or r.get('ate_full') is None or r.get('filled_full',0):raise RuntimeError(f'incomplete/fill row {ep}: {r}')
 return {ep:r['ate_full'] for ep,r in got.items()}
def main():
 st={'status':'running','started':time.time(),'episodes':EPISODES,'classes':['forest','room','warehouse'],'backend':'AN_ACE=1 AN_DTH=0 AN_CEF=5','schedule_sha256':sha(F5/'frozen_schedule.json'),'pair_schedule':'k=10,20,...,1190; pair(k-10,k)','delay_frames':[0,4],'noise':'zero injected; EKF assumed sd=0.002m','workers':2,'arms':{}}
 atomic(HERE/'status.json',st)
 # Reuse fixed-five exporter source and control wasm; same cached ZIPs, no downloads.
 export_src=F5/'source_fixed5_export.c';control=Path('/data/backups/rganapa/Sebastian/gen3/research/i3/builds/s1sched_fixed5_control/solution.wasm');exporter=Path('/data/backups/rganapa/Sebastian/gen3/research/i3/builds/s1sched_fixed5_export/solution.wasm')
 ctrl_score=common.evaluate('fixed5_3class_control',control); control_ates=rows_for(ctrl_score,control);st['arms']['fixed5_no_oracle_control']={'ates':control_ates,'score':str(ctrl_score),'wasm_sha256':sha(control)};atomic(HERE/'status.json',st)
 exp_score=common.evaluate('fixed5_3class_export',exporter); export_ates=rows_for(exp_score,exporter); exp_logs=logs_for(exp_score)
 export_audit={}
 for ep,txt in exp_logs.items():
  maps=[tuple(map(int,x)) for x in re.findall(r'S1FIX5MAP (\d+) (\d+) (\d+) (\d+) (\d+)',txt)]
  misses=[tuple(map(int,x)) for x in re.findall(r'S1FIX5MISS (\d+) (\d+) (\d+)',txt)]
  expected=[(k,k-10,k) for k in range(10,1191,10)]
  rows_exact=[m for m in maps if m[:3] in expected]
  if len(rows_exact)!=119 or misses:raise RuntimeError(f'{ep}: fixed5 exporter availability failed {len(rows_exact)}/119, misses={len(misses)}')
  export_audit[ep]={'maps':[{'generation_raw_frame':k,'reference_raw_frame':a,'current_raw_frame':b,'reference_clone_id_at_export':c,'current_clone_id_at_export':d} for k,a,b,c,d in rows_exact],'misses':misses,'rows':len(rows_exact)}
  if control_ates[ep]!=export_ates[ep]:raise RuntimeError(f'{ep}: control/export inert ATE mismatch')
 # Freeze explicit per-episode control mapping before active arms.
 frozen={'schema':'stage1-fixed5-3class-schedule-v1','backend':st['backend'],'source_schedule_sha256':st['schedule_sha256'],'episodes':export_audit,'raw_pair_rule':'(k-10,k), k=10,20,...,1190','delay_frames':[0,4],'ground_truth':'queried only at each replay generation after exact raw-frame resolution'}
 frozen_bytes=(json.dumps(frozen,indent=2,sort_keys=True)+'\n').encode();(HERE/'frozen_schedule_3class.json').write_bytes(frozen_bytes); fs=hashlib.sha256(frozen_bytes).hexdigest()
 st.update(schedule_sha256=fs,schedule_frozen=True,control_export_exact_ate_identity=True,control_ates=control_ates,export_ates=export_ates,export_audit={ep:{'rows':v['rows'],'misses':len(v['misses'])} for ep,v in export_audit.items()},export_score=str(exp_score));atomic(HERE/'FROZEN_RECEIPT.json',{'schedule_sha256':fs,'all_episodes':EPISODES,'rows_per_episode':119,'control_export_exact_ate_identity':True,'frozen_before_active_arms':True});atomic(HERE/'status.json',st)
 # exact shared rows across all 3 episodes and both arms.
 common_rows=[{'generation_raw_frame':k,'reference_raw_frame':k-10,'current_raw_frame':k} for k in range(10,1191,10)]
 for delay in (0,4):
  src=common.make_replay_source(common.patch_export(),common_rows,delay,1199);rp=HERE/f'source_3class_d{delay}.c';rp.write_text(src)
  name=f's1sched_fixed5_3class_d{delay}';wasm=common.build(name,rp,'OR=1 S1_REPLAY=1 OR_RT_ON=0')
  score=common.evaluate(f'fixed5_3class_d{delay}',wasm);ates=rows_for(score,wasm); logs=logs_for(score); per={}
  all_ok=True
  for ep,txt in logs.items():
   ev=[dict(gen=int(a),ref_raw=int(b),cur_raw=int(c),ref_id=int(d),cur_id=int(e),due=int(f)) for a,b,c,d,e,f in re.findall(r'S1REPLAYGEN (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)',txt)]
   miss=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c)) for a,b,c in re.findall(r'S1REPLAYGENMISS (\d+) (\d+) (\d+)',txt)]
   applied=[dict(frame=int(a),ref_id=int(b),cur_id=int(c),ref_raw=int(d),cur_raw=int(e)) for a,b,c,d,e in re.findall(r'S1REPLAYAPPLY (\d+) (\d+) (\d+) (\d+) (\d+)',txt)]
   drops=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c),reason=int(d)) for a,b,c,d in re.findall(r'S1REPLAYDROP (\d+) (-?\d+) (-?\d+) (\d+)',txt)]
   pending=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c),due=int(d)) for a,b,c,d in re.findall(r'S1REPLAYPENDING (\d+) (\d+) (\d+) (\d+)',txt)]
   exact=[(x['gen'],x['ref_raw'],x['cur_raw']) for x in ev]==[(k,k-10,k) for k in range(10,1191,10)]
   closed=len(ev)==len(applied)+len(drops)+len(pending)
   due=all(x['due']==x['gen']+delay for x in ev)
   ok=len(ev)==119 and not miss and len(applied)==119 and not drops and not pending and exact and closed and due
   all_ok=all_ok and ok
   per[ep]={'ate':ates[ep],'generated':len(ev),'generation_misses':miss,'applied':len(applied),'dropped':drops,'pending':pending,'exact_schedule':exact,'accounting_closed':closed,'due_frames_exact':due,'generated_events':ev,'applied_events':applied}
  st['arms'][f'delay{delay}']={'ates':ates,'score':str(score),'source_sha256':sha(rp),'wasm_sha256':sha(wasm),'compile_flags':(wasm.parent/'flags.txt').read_text().strip(),'per_episode':per,'all_119_pairs_applied_all_episodes':all_ok};atomic(HERE/'status.json',st)
  if not all_ok:st['status']='coverage_failed';st['causal_ate_claim_allowed']=False;atomic(HERE/'status.json',st);return
 st['coverage']={'rows_per_episode':119,'all_episodes_both_delays_exactly_matched':True,'causal_ate_claim_allowed':True,'comparisons':'paired diagnostic only; three episodes across 3 classes'}
 st.update(status='fixed5_3class_replay_complete',finished=time.time());atomic(HERE/'status.json',st)
if __name__=='__main__':main()
