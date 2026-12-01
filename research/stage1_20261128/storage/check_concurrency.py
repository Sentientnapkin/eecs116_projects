#!/usr/bin/env python3
"""Exercise reservation serialization in an isolated temporary directory."""
import contextlib, importlib.util, io, json, multiprocessing as mp, sys, tempfile
from pathlib import Path

SCRIPT = Path(__file__).with_name('capacity_gate.py')
def attempt(argv, outq):
    mod = sys.modules['capacity_gate_test_module']
    sys.argv = ['capacity_gate.py', *argv]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try: outq.put(mod.main())
        except SystemExit as e: outq.put(int(e.code))

def main():
    spec=importlib.util.spec_from_file_location('capacity_gate_test_module', SCRIPT)
    mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory(prefix='capacity-gate-check-') as td:
        root=Path(td); mod.HERE=root; mod.STAGE=root
        mod.MANIFEST=root/'manifest.json'; mod.INFRA=root/'infrastructure_status.json'; mod.DB=root/'reservations.json'; mod.LOCK=root/'.lock'
        mod.MANIFEST.write_text(json.dumps({'rules':{'dataset_storage_cap_bytes':600_000_000_000}}))
        mod.INFRA.write_text(json.dumps({'dataset_storage_audit':{'complete':True,'known_occupied_bytes':0}}))
        ctx=mp.get_context('fork'); q=ctx.Queue()
        ps=[ctx.Process(target=attempt,args=(['reserve','same-job','1000000'],q)) for _ in range(2)]
        for p in ps:p.start()
        for p in ps:p.join(10)
        if any(p.is_alive() for p in ps):
            for p in ps:p.terminate(); p.join()
            raise SystemExit('FAIL: reservation processes hung')
        results=sorted(q.get(timeout=2) for _ in ps)
        state=json.loads(mod.DB.read_text())
        if results != [0,2] or list(state['reservations']) != ['same-job']:
            raise SystemExit(f'FAIL: unexpected results {results}, state={state}')
        print('PASS: two simultaneous same-name requests serialized; exactly one reservation committed')
if __name__=='__main__': main()
