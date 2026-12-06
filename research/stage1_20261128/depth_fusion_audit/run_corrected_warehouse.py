#!/usr/bin/env python3
"""Build dense depth transport and run one isolated warehouse estimator pilot."""
import os, json, shutil, subprocess, hashlib, re, sys, tempfile
from pathlib import Path
import numpy as np

ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
GEN=Path('/data/backups/rganapa/Sebastian/gen3')
ST=ROOT/'research/stage1_20261128'
D=ST/'depth'; T=ST/'depth_fusion_audit'
EP='s3v3va-wa-9300300'; NPZ=D/f'out/{EP}_depth320.npz'
SHM=Path('/dev/shm/stage1_depth_fusion_audit_warehouse_depth16.bin')
TOOL='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'
CLANG='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/bin/clang'
NAT='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'
CM=ROOT/'research/single_model/linejac/CMakeLists.txt'
I3=GEN/'research/i3'; BASE0=(I3/'builds/r4_clone_or0_gate/flags.txt').read_text().strip()
BASE1=(I3/'builds/r4_clone_control/flags.txt').read_text().strip()
SRC=(D/'builds/r4_depth_oracle.c').read_text()
env=os.environ.copy(); env['PATH']='/data/backups/rganapa/Sebastian/venv-teacher/bin:'+env.get('PATH','')
sys.path.insert(0,str(ROOT)); from research.single_model import run_variant as RV

def build(name, base, active=False):
    b=T/'builds'/name; work=b/'src'; work.mkdir(parents=True,exist_ok=True)
    s=SRC
    if active:
        old='''    if (frame < 0 || frame >= 1200) return 0;
    double u = (u640 + 0.5) * 0.5 - 0.5, v = (v480 + 0.5) * 0.5 - 0.5;
    int x = (int)lrint(u), y = (int)lrint(v);
    if (x < 0 || x >= 320 || y < 0 || y >= 240) return 0;
    unsigned int key = ((unsigned int)frame * 240u + (unsigned int)y) * 320u + (unsigned int)x;
    size_t lo = 0, hi = STAGE1_DEPTH_ENTRY_COUNT;
    while (lo < hi) { size_t mid = lo + (hi - lo) / 2; if (stage1_depth_entries[mid].key < key) lo = mid + 1; else hi = mid; }
    if (lo == STAGE1_DEPTH_ENTRY_COUNT || stage1_depth_entries[lo].key != key) return 0;
    *z = stage1_depth_entries[lo].zmm * 0.001;
    return *z > 0.05;'''
        new='''    if (frame < 0 || frame >= 1200 || !isfinite(u640) || !isfinite(v480)) return 0;
    double u = u640, v = v480; /* these variables are guest-native 320x240 pixels */
    if (u < 0 || v < 0 || u >= 319 || v >= 239) return 0;
    int x=(int)floor(u), y=(int)floor(v); double a=u-x,b=v-y;
    size_t base=((size_t)frame*240u+(size_t)y)*320u+(size_t)x;
    float q[4];
    for(int i=0;i<4;i++) { unsigned int k=(i>=2?320u:0u)+(i&1); unsigned int h=(unsigned int)stage1_depth_blob[2*(base+k)]|((unsigned int)stage1_depth_blob[2*(base+k)+1]<<8); unsigned int sign=(h&0x8000u)<<16, e=(h>>10)&31u, m=h&1023u, bits;
      if(e==0) { if(!m) bits=sign; else { int sh=0; while((m&1024u)==0){m<<=1;sh++;} m&=1023u; bits=sign|((unsigned int)(113-sh)<<23)|(m<<13); } }
      else if(e==31) bits=sign|0x7f800000u|(m<<13); else bits=sign|((e+112u)<<23)|(m<<13);
      memcpy(&q[i],&bits,4); if(!isfinite(q[i]) || q[i]<=0) return 0;
    }
    double lo=fmin(fmin(q[0],q[1]),fmin(q[2],q[3])), hi=fmax(fmax(q[0],q[1]),fmax(q[2],q[3]));
    double sorted[4]={q[0],q[1],q[2],q[3]};
    for(int i=0;i<4;i++) for(int j=i+1;j<4;j++) if(sorted[j]<sorted[i]) { double t=sorted[i]; sorted[i]=sorted[j]; sorted[j]=t; }
    double med=(sorted[1]+sorted[2])*0.5;
    if(hi-lo>fmax(0.03,0.01*med)) return 0;
    *z=(1-a)*(1-b)*q[0]+a*(1-b)*q[1]+(1-a)*b*q[2]+a*b*q[3]; return *z>0.05;'''
        if old not in s: raise RuntimeError('dense lookup patch anchor missing')
        s=s.replace(old,new)
        s=s.replace('#include "depth_table.h"','#include <stdint.h>\nextern const unsigned char stage1_depth_blob[];')
        asm=work/'depth_blob.S'
        asm.write_text('.section .rodata.stage1_depth,"",@\n.global stage1_depth_blob\nstage1_depth_blob:\n.incbin "'+str(SHM)+'"\n.size stage1_depth_blob, .-stage1_depth_blob\n')
    (work/'solution.c').write_text(s)
    cm=CM.read_text()
    if active:
        cm=cm.replace('project(gp_msckf_c1_exact C)','project(gp_msckf_c1_exact C ASM)')
        cm += '\nset_source_files_properties(depth_blob.S PROPERTIES COMPILE_FLAGS "--target=wasm32-wasi")\ntarget_sources(solution PRIVATE depth_blob.S)\ntarget_link_options(solution PRIVATE "-Wl,--initial-memory=268435456" "-Wl,--max-memory=2147483648")\n'
    (work/'CMakeLists.txt').write_text(cm)
    flags=base+' DEPTH_ORACLE_ON=1 DEPTH_USE='+('1' if active else '0')+' DEPTH_TRACE=0 DEPTH_SIGMA_FRAC=0.10 DEPTH_SIGMA_MIN=0.005'+(' DENSE_DEPTH_TRANSPORT=1' if active else '')
    (b/'flags.txt').write_text(flags+'\n')
    cfg=['cmake','-S',str(work),'-B',str(b/'build'),f'-DCMAKE_TOOLCHAIN_FILE={TOOL}',f'-DVIOBENCH_NATIVE_DIR={NAT}',f'-DCMAKE_C_FLAGS={" ".join("-D"+x for x in flags.split())}']
    for cmd in (cfg,['cmake','--build',str(b/'build')]):
        p=subprocess.run(cmd,capture_output=True,text=True,env=env)
        if p.returncode: raise RuntimeError(name+' failed: '+p.stdout[-3000:]+' '+p.stderr[-3000:])
    wasm=b/'solution.wasm'; shutil.copy(b/'build/solution.wasm',wasm)
    return wasm,hashlib.sha256(wasm.read_bytes()).hexdigest(),flags

def evaluate(name, wasm):
    sp=RV.run_guest_fast(wasm,D/'pool',T/'runs',workers=1,name=name)
    dat=json.loads(sp.read_text()); row=next(r for r in dat['rows'] if r.get('episode')==EP)
    logs=list((sp.parent/EP/'report/logs').glob('*/stderr.txt')); txt=logs[0].read_text(errors='replace') if logs else ''
    m=re.search(r'DROW\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)',txt)
    return {'scores':str(sp),'ate_full':row.get('ate_full'),'filled_full':row.get('filled_full'),'drow':list(map(int,m.groups())) if m else None,'stderr':str(logs[0]) if logs else None}

def main():
    gate=subprocess.run([sys.executable,str(ST/'storage/capacity_gate.py'),'check'],capture_output=True,text=True)
    if gate.returncode: raise RuntimeError('capacity gate failed '+gate.stdout+gate.stderr)
    # The selected warehouse label has no invalid pixels; retain exact float16 payload.
    with np.load(NPZ) as zf:
        dep=zf['depth']; valid=zf['valid']; assert dep.shape==(1200,240,320) and bool(valid.all())
        dep.tofile(SHM)
    if SHM.stat().st_size!=184320000: raise RuntimeError('unexpected raw payload size')
    (T/'transport.json').write_text(json.dumps({'status':'raw_binary_staged','npz':str(NPZ),'shm_payload':str(SHM),'bytes':SHM.stat().st_size,'shape':[1200,240,320],'dtype':'float16','invalid_encoding':'not needed; selected map all valid','capacity_gate':gate.stdout.strip()},indent=2)+'\n')
    w0,h0,_=build('or0_compileout',BASE0,False)
    expected0='1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'
    if h0!=expected0: raise RuntimeError('OR0 parity hash failure: '+h0)
    w1,h1,_=build('or1_off',BASE1,False)
    expected1='f8131669518475085cb72bf185b83a405810eed66e244950f6fd56f0773f9aa0'
    if h1!=expected1: raise RuntimeError('active-off parity hash failure: '+h1)
    off=evaluate('dense_or1_off',w1)
    on,ha,flags=build('warehouse_dense_finite10',BASE1,True)
    active=evaluate('warehouse_dense_finite10',on)
    anchor=json.loads((D/'runs/anchor-1a169f28/scores.json').read_text())['rows'][0]
    result={'status':'one_warehouse_dense_transport_estimator_pilot','episode':EP,'capacity_gate':gate.stdout.strip(),'transport':{'bytes':SHM.stat().st_size,'wasm_size':on.stat().st_size,'map_shape':[1200,240,320],'format':'embedded float16 little-endian via WASM assembler .incbin','staging':'/dev/shm only','memory_bound_bytes':'184320000 blob plus small memory'},'parity':{'or0_hash':h0,'or0_expected':expected0,'or0_identical':h0==expected0,'or1_off_hash':h1,'or1_off_expected':expected1,'or1_off_identical':h1==expected1,'off_ate':off['ate_full'],'anchor_ate':anchor['ate_full'],'off_ate_identical':off['ate_full']==anchor['ate_full']},'active':{'sha256':ha,'flags':flags,**active},'ate_delta_vs_anchor':active['ate_full']-anchor['ate_full'] if active['ate_full'] is not None else None,'baseline_anchor_score_path':str(D/'runs/anchor-1a169f28/scores.json')}
    result['process']={'status':'complete'}
    (T/'status.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    SHM.unlink(missing_ok=True)
if __name__=='__main__': main()
