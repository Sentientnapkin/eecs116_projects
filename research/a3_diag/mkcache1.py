import sys; sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/single_model/learned_c')
import prep2; from pathlib import Path
prep2.CACHE=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/a3_diag/cache1'); prep2.PHASES=(0,1)
for n in ['s3v3va-fo-9300451','s3v3va-ro-9300035','s3v3va-wa-9300327']:
    print(prep2.one(dict(name=n,dir='/data/backups/rganapa/Sebastian/eecs116_projects/research/a3_diag/pool3',role='val')))
