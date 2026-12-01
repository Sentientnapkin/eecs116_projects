#!/usr/bin/env python3
"""Atomic shared reservation gate for Stage-1 dataset materialization."""
import argparse, fcntl, json, os, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
MANIFEST = STAGE / 'manifest.json'
INFRA = STAGE / 'infrastructure_status.json'
DB = HERE / 'reservations.json'
LOCK = HERE / '.capacity.lock'
CAP = 600_000_000_000
HEADROOM = 20_000_000_000

def now(): return datetime.now(timezone.utc).isoformat()
def load(path, default):
    try: return json.loads(path.read_text())
    except FileNotFoundError: return default

def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(obj, f, indent=2, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        try: os.unlink(name)
        except FileNotFoundError: pass

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check')
    r=sub.add_parser('reserve'); r.add_argument('name'); r.add_argument('bytes', type=int)
    x=sub.add_parser('release'); x.add_argument('name')
    sub.add_parser('list')
    a=p.parse_args()
    with LOCK.open('a+') as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        manifest=load(MANIFEST,{})
        infra=load(INFRA,{})
        db=load(DB, {'reservations':{}, 'updated_utc':now()})
        rules=manifest.get('rules',{})
        cap=int(rules.get('dataset_storage_cap_bytes',CAP))
        storage=infra.get('storage',{})
        # Complete dataset-only accounting must explicitly be asserted by the audit.
        audit=infra.get('dataset_storage_audit',{})
        known=audit.get('known_occupied_bytes') if audit.get('complete') is True else None
        reservations=db.get('reservations',{})
        reserved=sum(int(v['bytes']) for v in reservations.values())
        if a.cmd=='list':
            print(json.dumps({'cap_bytes':cap,'known_occupied_bytes':known,'reservations':reservations,'reserved_bytes':reserved,'headroom_bytes':HEADROOM},indent=2)); return 0
        if a.cmd=='release':
            if a.name not in reservations: print('reservation not found',file=sys.stderr); return 2
            del reservations[a.name]
        elif a.cmd=='reserve':
            if a.bytes <= 0 or not a.name.strip(): print('name and positive byte count required',file=sys.stderr); return 2
            if a.name in reservations: print('reservation name already exists',file=sys.stderr); return 2
            if known is None:
                print('DENIED: dataset-only occupied-byte audit is incomplete; no download/materialization reservation issued',file=sys.stderr); return 3
            if known + reserved + a.bytes + HEADROOM > cap:
                print('DENIED: request plus current reservations and safety headroom exceeds cap',file=sys.stderr); return 3
            reservations[a.name]={'bytes':a.bytes,'created_utc':now(),'owner_pid':os.getpid()}
        else:
            if known is None:
                print('BLOCKED: dataset-only occupied-byte audit is incomplete; downloads/materialization are blocked')
                return 3
            print(f'OK: occupied={known} reserved={reserved} cap={cap} safety_headroom={HEADROOM}')
            return 0
        db={'reservations':reservations,'updated_utc':now(),'cap_bytes':cap,'headroom_bytes':HEADROOM}
        atomic(DB,db)
        # Mirror compact gate state to the shared infrastructure status for all workers.
        infra['capacity_gate']={'path':str(HERE/'capacity_gate.py'),'reservations_path':str(DB),'cap_bytes':cap,'reserved_bytes':sum(int(v['bytes']) for v in reservations.values()),'headroom_bytes':HEADROOM,'updated_utc':now()}
        atomic(INFRA,infra)
        print(json.dumps(db,indent=2))
        return 0
if __name__=='__main__': raise SystemExit(main())
