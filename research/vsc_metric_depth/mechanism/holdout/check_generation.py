import json
from pathlib import Path

work=Path(__file__).resolve().parent
roster=json.loads((work/'roster.json').read_text())['flights']
status={}
for line in (work/'generated/log.jsonl').read_text().splitlines():
    row=json.loads(line)
    status[row['id']]=row['status']
expected={r['id'] for r in roster}
available={r for r in expected if status.get(r)=='ok' and (work/'generated/ep'/f'{r}.zip').is_file()}
print(f'{len(available)}/{len(expected)} generated',flush=True)
if available!=expected:
    raise RuntimeError({r:status.get(r,'missing') for r in sorted(expected-available)})
