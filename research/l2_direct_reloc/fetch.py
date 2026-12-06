import csv,glob,os,random,sys
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('HF_HOME','/data/backups/rganapa/Sebastian/tmp/hf')
from huggingface_hub import hf_hub_download
M=glob.glob('/data/backups/rganapa/Sebastian/tmp/hf/hub/datasets--SentientNapkin--viobench-stage3/snapshots/*/manifest.csv')[0]
r=[x for x in csv.DictReader(open(M)) if x['split']=='train' and x['setting_class']=='room' and x['path'].startswith('raw/train/')]
random.Random(0).shuffle(r); r=r[:int(sys.argv[1])]
D='/data/backups/rganapa/Sebastian/eecs116_projects/research/l2_direct_reloc/train_zips'
def f(x):
    t=D+'/'+os.path.basename(x['path'])
    if os.path.exists(t): return
    try:
        p=hf_hub_download('SentientNapkin/viobench-stage3',x['path'],repo_type='dataset',local_dir=D+'/.dl'); os.replace(p,t)
    except Exception as e: print('ERR',x['id'],e,flush=True)
with ThreadPoolExecutor(6) as ex: list(ex.map(f,r))
open(D+'/DONE','w').write('ok')
