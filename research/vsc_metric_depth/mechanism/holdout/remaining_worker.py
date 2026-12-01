"""Complete roster-unique flights while the original pair finish their current jobs."""
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

work=Path(__file__).resolve().parent
repo=work.parents[3]
spec=importlib.util.spec_from_file_location('new_asset_simulator',repo/'gen3/g3.py')
gen=importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
worker,workers=map(int,sys.argv[1:3])
target=work/'generated'
roster=json.loads((work/'roster.json').read_text())['flights']
for row in roster[3:][worker::workers]:
    eid=row['id']
    if (target/'ep'/f'{eid}.zip').exists():
        continue
    start=time.monotonic()
    try:
        gen.one(row,target)
        status='ok'
    except Exception as exc:
        traceback.print_exc()
        status=f'failed: {exc!r}'
    with (target/'log.jsonl').open('a') as log:
        log.write(json.dumps({'id':eid,'status':status,'s':round(time.monotonic()-start,1),'w':worker+2})+'\n')
    print(eid,status,flush=True)
