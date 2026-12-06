import json,sys
sys.path.insert(0,'pylib')
rs=[json.loads(l) for l in open('sweepA_results.jsonl')]
ok=[r for r in rs if 'cal' in r and r['nfail']==0]
print('A',len(rs),'ok',len(ok))
best=9;
for r in sorted(ok,key=lambda r:r['peakS']):
    if r['cal']<best: best=r['cal'];print('  F',r['tag'],round(r['cal'],3),round(r['peakS'],2),round(r['gain'],2))
import optuna;from optuna.storages import JournalStorage;from optuna.storages.journal import JournalFileBackend
optuna.logging.set_verbosity(optuna.logging.ERROR)
s=optuna.load_study(study_name='B',storage=JournalStorage(JournalFileBackend('sweepB.journal')))
t=sorted([x for x in s.trials if x.value is not None and x.value<40],key=lambda x:x.value)
print('B trials',len(s.trials),'ok',len(t))
for x in t[:5]:
    r=x.user_attrs['res'];print('  ',x.number,round(x.value,4),round(r['cal'],3),round(r['peakS'],2),round(r['gain'],2))
