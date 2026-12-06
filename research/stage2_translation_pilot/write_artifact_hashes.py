#!/usr/bin/env python3
"""Record the input, source, and output artifact hashes without self-reference."""
import hashlib,json,os
from pathlib import Path
D=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
paths=[D/n for n in ('fixed_manifest.json','metadata_join_receipt.json','status.json','training_status.json','launcher_status.json','RESULTS.md',
 'select_manifest.py','build_dataset.py','audit_environment.py','stage1_loader_diagnostic.py','train_pilot.py','train_worker.py','launch_train.py','write_artifact_hashes.py','best_small_pair_cnn.pt')]
paths += sorted((D/'data').glob('*.npz'))
records={str(p.relative_to(D)):sha(p) for p in paths if p.is_file()}
out={'status':'complete','sha256':records,'shard_count':len(list((D/'data').glob('*.npz'))),
 'shard_bytes':sum(p.stat().st_size for p in (D/'data').glob('*.npz')),
 'fixed_manifest_sha256':sha(D/'fixed_manifest.json'),'metadata_join_receipt_sha256':sha(D/'metadata_join_receipt.json'),
 'best_checkpoint_sha256':sha(D/'best_small_pair_cnn.pt')}
t=D/'artifact_hashes.json.tmp';t.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');os.replace(t,D/'artifact_hashes.json')
print(json.dumps({k:out[k] for k in ('status','shard_count','shard_bytes','fixed_manifest_sha256','metadata_join_receipt_sha256','best_checkpoint_sha256')},indent=2))
