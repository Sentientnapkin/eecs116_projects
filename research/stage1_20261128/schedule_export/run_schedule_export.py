#!/usr/bin/env python3
"""Freeze a baseline clone-pair schedule, then replay it at 0 and 4 raw frames."""
from __future__ import annotations
import hashlib, json, os, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STAGE=ROOT.parent
S=Path('/data/backups/rganapa/Sebastian')
G=S/'gen3'
EECS=S/'eecs116_projects'
PY=S/'venv-teacher/bin/python'
BASE=S/'tmp/stage1_relative_translation.c'
BASE_WASM=G/'agents/anchors/builds/snace6e1/solution.wasm'
FLAGS=(G/'agents/anchors/builds/snace6e1/flags.txt').read_text().strip()
MK=G/'research/i3/tools/mk.py'
BUILD=G/'research/i3/builds'
DELAY=STAGE/'translation_delay/source_delay0.c'
POOL=ROOT/'pool'
EP='s3v3va-wa-9300305'
EXPECTED_SRC='8e946e63bf7c9e008bf3e3e68d43978bbada3041c24c3f02d067074e43df8537'
EXPECTED_WASM='1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,obj):
    tmp=Path(str(p)+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n'); tmp.replace(p)
def patch_export():
    src=DELAY.read_text()
    src=src.replace('typedef struct { int valid, ref_id, cur_id, due_k, age; double z[3], sd; } S1RTEvent;', 'typedef struct { int valid, ref_id, cur_id, due_k, age, ref_raw, cur_raw; double z[3], sd; } S1RTEvent;')
    old='''#if OR_RT_ON
    if (s1_seen_clone_adds != or_cadds) { s1_seen_clone_adds=or_cadds; s1_rt_generate_event(t); }
    s1_rt_deliver();
#endif
'''
    new='''#if S1_EXPORT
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
    if src.count(old)!=1: raise RuntimeError('export hook site mismatch')
    src=src.replace(old,new)
    src=src.replace('fprintf(stderr, "\\nORV %d %ld %ld %ld\\n", or_i, or_vlook, or_vtry, or_vok);', 'fprintf(stderr,"\\nS1END %d\\n",or_k); fprintf(stderr, "\\nORV %d %ld %ld %ld\\n", or_i, or_vlook, or_vtry, or_vok);')
    out=ROOT/'source_export.c'; out.write_text(src); return out

def build(name,src,defs):
    d=BUILD/name; dest=d/'solution.wasm'; full=FLAGS+' '+defs
    with (ROOT/(name+'.build.log')).open('w') as log:
        subprocess.run([str(PY),str(MK),name,full,str(src)],stdout=log,stderr=subprocess.STDOUT,timeout=1800,check=True)
    return dest

def evaluate(name,wasm):
    os.environ.update(VIOBENCH_PNG_CACHE='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0,str(EECS))
    from research.single_model import run_variant as rv
    return rv.run_guest_fast(wasm,POOL,ROOT/'runs',workers=2,name=name)

def stderr(score):
    files=list((Path(score).parent/EP/'report/logs').glob('*/stderr.txt'))
    if len(files)!=1: raise RuntimeError(f'expected one stderr log, got {files}')
    return files[0].read_text(errors='replace')
def good_score(score,wasm):
    d=json.loads(Path(score).read_text()); rows=d.get('rows',[])
    if d.get('guest',{}).get('sha256')!=sha(wasm) or len(rows)!=1 or rows[0].get('error') or rows[0].get('ate_full') is None or rows[0].get('filled_full',0):
        raise RuntimeError('invalid/incomplete one-warehouse result')
    return rows[0]['ate_full']

def main():
    if sha(BASE)!=EXPECTED_SRC or sha(BASE_WASM)!=EXPECTED_WASM: raise RuntimeError('frozen baseline source/wasm mismatch')
    if not (POOL/(EP+'.zip')).is_file(): raise RuntimeError('cached warehouse archive unavailable')
    st={'status':'running','started_utc':time.time(),'baseline_source_sha256':sha(BASE),'baseline_wasm_sha256':sha(BASE_WASM),'episode':EP,'workers':2,'input':'existing cached local ZIP','arms':{}}
    atomic(ROOT/'status.json',st)
    try:
        src=patch_export(); st['export_source_sha256']=sha(src); atomic(ROOT/'status.json',st)
        ew=build('s1sched_export',src,'OR=1 S1_EXPORT=1 OR_RT_ON=0')
        st['export_wasm_sha256']=sha(ew); atomic(ROOT/'status.json',st)
        es=evaluate('s1sched_export',ew); ate=good_score(es,ew); logs=stderr(es)
        rows=[dict(generation_raw_frame=int(a),reference_raw_frame=int(b),current_raw_frame=int(c),reference_clone_id_at_export=int(d),current_clone_id_at_export=int(e)) for a,b,c,d,e in re.findall(r'S1SCHED (\d+) (\d+) (\d+) (\d+) (\d+)',logs)]
        misses=re.findall(r'S1SCHEDMISS (\d+) (-?\d+) (-?\d+) (\d+) (\d+)',logs)
        ends=re.findall(r'S1END (-?\d+)',logs)
        if not ends: raise RuntimeError('missing episode end frame marker')
        end=max(map(int,ends))
        # Exclude rows with no four-frame delivery before end; retain exact reason in receipt.
        eligible=[r for r in rows if r['generation_raw_frame']+4 < end]
        excluded=[r for r in rows if r['generation_raw_frame']+4 >= end]
        if len(rows)<20 or not eligible: raise RuntimeError('unexpectedly small exported schedule')
        sched={'schema':'stage1-fixed-raw-frame-endpoint-schedule-v1','baseline_wasm_sha256':EXPECTED_WASM,'export_source_sha256':sha(src),'export_wasm_sha256':sha(ew),'episode':EP,'episode_end_raw_frame':end,'generation_rule':'one row per successful baseline clone addition with exact oldest/newest retained endpoint raw frames; no intervention enabled','ground_truth_use':'not queried by exporter','delivery_rule':'due_raw_frame = generation_raw_frame + arm_delay; at generation arm must resolve exact endpoint raw frames to retained clones; at delivery exact endpoint clone IDs and raw-frame mappings must remain present','rows':eligible,'excluded_due_after_episode':excluded,'generation_unavailable_count':len(misses)}
        schedule_bytes=(json.dumps(sched,indent=2,sort_keys=True)+'\n').encode(); (ROOT/'frozen_schedule.json').write_bytes(schedule_bytes)
        frozen_sha=hashlib.sha256(schedule_bytes).hexdigest()
        st.update(schedule_frozen=True,schedule_sha256=frozen_sha,schedule_path=str(ROOT/'frozen_schedule.json'),schedule_rows=len(eligible),export_rows=len(rows),excluded_due_after_episode=len(excluded),generation_unavailable=len(misses),episode_end_raw_frame=end,export_score=str(es),export_ate=ate)
        atomic(ROOT/'status.json',st)
        (ROOT/'FROZEN_RECEIPT.json').write_text(json.dumps({'schedule_sha256':frozen_sha,'schedule_bytes':len(schedule_bytes),'baseline_wasm_sha256':EXPECTED_WASM,'export_wasm_sha256':sha(ew),'rows':len(eligible),'episode':EP,'frozen_before_active_arms':True},indent=2)+'\n')
        # Baseline-to-exporter parity is exact because exporter is inert beyond logs.
        base_scores=STAGE/'relative_translation/runs/s1rt_anchor-1a169f28/scores.json'
        inert_scores=STAGE/'relative_translation/runs/s1rt_control-1c8daed2/scores.json'
        bd=json.loads(base_scores.read_text()); brow=[r for r in bd.get('rows',[]) if r.get('episode')==EP]
        if bd.get('guest',{}).get('sha256')!=EXPECTED_WASM or len(brow)!=1 or brow[0].get('error') or brow[0].get('ate_full') is None or brow[0].get('filled_full',0): raise RuntimeError('cached baseline warehouse result invalid')
        base_ate=brow[0]['ate_full']
        idata=json.loads(inert_scores.read_text()); irow=[r for r in idata.get('rows',[]) if r.get('episode')==EP]
        if len(irow)!=1 or irow[0].get('error') or irow[0].get('ate_full') is None or irow[0].get('filled_full',0): raise RuntimeError('cached inert control warehouse result invalid')
        inert_ate=irow[0]['ate_full']
        if inert_ate!=base_ate: raise RuntimeError('cached baseline/inert-control exact ATE identity failed')
        if base_ate!=ate: raise RuntimeError(f'baseline/export ATE mismatch: {base_ate} vs {ate}')
        st['arms']['baseline_export_inert']={'ate':ate,'baseline_cached_ate':base_ate,'inert_control_ate':inert_ate,'exact_ate_identity':True,'score':str(es),'wasm_sha256':sha(ew)}; atomic(ROOT/'status.json',st)
        # Replay source gets the frozen raw-pair list embedded. Schedule SHA is verified before source creation.
        for delay in (0,4):
            replay=make_replay_source(src,eligible,delay,end)
            rp=ROOT/f'source_replay{delay}.c'; rp.write_text(replay)
            name=f's1sched_replay_d{delay}'
            wasm=build(name,rp,'OR=1 S1_REPLAY=1 OR_RT_ON=0')
            score=evaluate(name,wasm); replay_ate=good_score(score,wasm); txt=stderr(score)
            ev=[dict(gen=int(a),ref_raw=int(b),cur_raw=int(c),ref_id=int(d),cur_id=int(e),due=int(f)) for a,b,c,d,e,f in re.findall(r'S1REPLAYGEN (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)',txt)]
            genmiss=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c)) for a,b,c in re.findall(r'S1REPLAYGENMISS (\d+) (\d+) (\d+)',txt)]
            applied=[dict(frame=int(a),ref_id=int(b),cur_id=int(c),ref_raw=int(d),cur_raw=int(e)) for a,b,c,d,e in re.findall(r'S1REPLAYAPPLY (\d+) (\d+) (\d+) (\d+) (\d+)',txt)]
            drops=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c),reason=int(d)) for a,b,c,d in re.findall(r'S1REPLAYDROP (\d+) (-?\d+) (-?\d+) (\d+)',txt)]
            pending=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c),due=int(d)) for a,b,c,d in re.findall(r'S1REPLAYPENDING (\d+) (\d+) (\d+) (\d+)',txt)]
            if len(ev)+len(genmiss)!=len(eligible): raise RuntimeError(f'delay {delay}: generated plus generation-missed {len(ev)+len(genmiss)} rows, expected {len(eligible)}')
            if len(applied)+len(drops)+len(pending)!=len(ev): raise RuntimeError(f'delay {delay}: event accounting mismatch')
            if any(x['due']!=x['gen']+delay for x in ev): raise RuntimeError('due-frame mismatch')
            st['arms'][f'delay{delay}']={'delay_frames':delay,'ate':replay_ate,'score':str(score),'wasm_sha256':sha(wasm),'scheduled_rows':len(eligible),'generation_misses':len(genmiss),'generation_miss_events':genmiss,'generated':len(ev),'applied':len(applied),'dropped':len(drops),'pending':len(pending),'generated_events':ev,'applied_events':applied,'dropped_events':drops,'pending_events':pending,'exact_schedule_identity': [ (x['ref_raw'],x['cur_raw']) for x in ev ] == [(x['reference_raw_frame'],x['current_raw_frame']) for x in eligible]}
            st['active_arm']=f'delay{delay}'; atomic(ROOT/'status.json',st)
        a=st['arms']['delay0']; b=st['arms']['delay4']
        pair0=[(x['ref_raw'],x['cur_raw']) for x in a['generated_events']]
        pair4=[(x['ref_raw'],x['cur_raw']) for x in b['generated_events']]
        st['coverage']={'schedule_pairs':len(eligible),'delay0_generated_pairs':len(pair0),'delay4_generated_pairs':len(pair4),'delay0_generation_misses':a['generation_misses'],'delay4_generation_misses':b['generation_misses'],'delay0_applied':a['applied'],'delay4_applied':b['applied'],'delay0_vs_delay4_generated_pair_sequences_equal':pair0==pair4,'both_arms_all_pairs_applied':a['applied']==len(eligible) and b['applied']==len(eligible),'causal_ate_claim_allowed':a['applied']==len(eligible) and b['applied']==len(eligible) and pair0==pair4}
        st.update(status='replay_complete',finished_utc=time.time(),next_gate='coverage report; causal ATE claim only if every scheduled exact pair is applied in both arms')
    except BaseException as e:
        st.update(status='failed',error=repr(e),updated_utc=time.time()); raise
    finally: atomic(ROOT/'status.json',st)

def make_replay_source(exportsrc,rows,delay,end):
    src=Path(exportsrc).read_text()
    src=src.replace('#ifndef S1_EXPORT\n', '#ifndef S1_EXPORT\n')
    # Inject a fixed schedule table and replay event functions immediately before oracle scheduler.
    table='static const int s1_nrows=%d;\nstatic const int s1_sched[%d][4]={\n%s\n};\nstatic const int S1_DELAY=%d;\n' % (len(rows),len(rows),',\n'.join('{%d,%d,%d,%d}'%(r['generation_raw_frame'],r['reference_raw_frame'],r['current_raw_frame'],r['generation_raw_frame']+delay) for r in rows),delay)
    marker='static int or_sched(int k, int ev, int t0, int t1)'
    src=src.replace(marker,table+marker,1)
    hook='''#if S1_EXPORT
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
    replay='''#if S1_REPLAY
    for(int si=0;si<s1_nrows;si++) if(s1_sched[si][0]==or_k) {
        int a=-1,b=-1;
        for(int c=0;c<nclones;c++){ int id=clones[c].id, fr=or_cfr[id&1023]; if(fr==s1_sched[si][1]) a=c; if(fr==s1_sched[si][2]) b=c; }
        if(a<0 || b<0) { fprintf(stderr,"S1REPLAYGENMISS %d %d %d\\n",or_k,s1_sched[si][1],s1_sched[si][2]); continue; }
        int ia=clones[a].id,ib=clones[b].id; double Ra[9],pa[3],Rb[9],pb[3],d[3],z[3];
        or_gt(s1_sched[si][1],Ra,pa,0,0,0); or_gt(s1_sched[si][2],Rb,pb,0,0,0);
        for(int j=0;j<3;j++)d[j]=pb[j]-pa[j]; m3tvec(Ra,d,z);
        int q=-1; for(int j=0;j<16;j++)if(!s1_q[j].valid){q=j;break;} if(q<0){fprintf(stderr,"S1REPLAYDROP %d %d %d 3\\n",or_k,s1_sched[si][1],s1_sched[si][2]);continue;}
        s1_q[q].valid=1;s1_q[q].ref_id=ia;s1_q[q].cur_id=ib;s1_q[q].due_k=s1_sched[si][3];s1_q[q].age=s1_sched[si][2]-s1_sched[si][1];s1_q[q].ref_raw=s1_sched[si][1];s1_q[q].cur_raw=s1_sched[si][2];s1_q[q].sd=0.002;
        for(int j=0;j<3;j++)s1_q[q].z[j]=z[j];
        fprintf(stderr,"S1REPLAYGEN %d %d %d %d %d %d\\n",or_k,s1_sched[si][1],s1_sched[si][2],ia,ib,s1_q[q].due_k);
    }
    for(int q=0;q<16;q++)if(s1_q[q].valid && s1_q[q].due_k<=or_k){
        int a=-1,b=-1; for(int c=0;c<nclones;c++){if(clones[c].id==s1_q[q].ref_id)a=c;if(clones[c].id==s1_q[q].cur_id)b=c;}
        int ka=a>=0?or_cfr[clones[a].id&1023]:-1,kb=b>=0?or_cfr[clones[b].id&1023]:-1;
        if(a<0||b<0||ka!=s1_q[q].ref_raw||kb!=s1_q[q].cur_raw){fprintf(stderr,"S1REPLAYDROP %d %d %d 1\\n",or_k,ka,kb);s1_q[q].valid=0;continue;}
        double d[3],h[3],sk[9],r[3];for(int j=0;j<3;j++)d[j]=clones[b].p[j]-clones[a].p[j];m3tvec(clones[a].R,d,h);skew(h,sk);memset(or_H,0,sizeof or_H);int ca=CORE+6*a,cb=CORE+6*b;
        for(int i=0;i<3;i++){r[i]=s1_q[q].z[i]-h[i];for(int j=0;j<3;j++){or_H[i*MAXD+ca+j]=sk[3*i+j];or_H[i*MAXD+ca+3+j]=-clones[a].R[3*j+i];or_H[i*MAXD+cb+3+j]=clones[a].R[3*j+i];}}
        or_upd(r,3,s1_q[q].sd);fprintf(stderr,"S1REPLAYAPPLY %d %d %d %d %d\\n",or_k,s1_q[q].ref_id,s1_q[q].cur_id,ka,kb);s1_q[q].valid=0;
    }
#endif
'''
    if src.count(hook)!=1: raise RuntimeError('replay hook source mismatch')
    src=src.replace(hook,replay)
    src=src.replace('fprintf(stderr, \"\\nORV %d %ld %ld %ld\\n\", or_i, or_vlook, or_vtry, or_vok);', 'for(int sq=0;sq<16;sq++) if(s1_q[sq].valid) fprintf(stderr,\"S1REPLAYPENDING %d %d %d %d\\n\",or_k,s1_q[sq].ref_raw,s1_q[sq].cur_raw,s1_q[sq].due_k); fprintf(stderr,\"\\nS1END %d\\n\",or_k); fprintf(stderr, \"\\nORV %d %ld %ld %ld\\n\", or_i, or_vlook, or_vtry, or_vok);')
    return src

if __name__=='__main__': main()
