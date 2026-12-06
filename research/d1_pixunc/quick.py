import numpy as np,glob
from metrics import auroc as roc_auc_score
from scipy.stats import spearmanr
e=[];k=[]
for f in glob.glob('data/val90/*.npz'):
    d=np.load(f);e.append(d['e']);k.append(d['kr'])
e=np.concatenate(e);k=np.concatenate(k);print(len(e),np.median(e),np.percentile(e,[90,99]),(e>2).mean())
print('AUROC klt-resid vs e>2',roc_auc_score(e>2,k),'spearman',spearmanr(e,k)[0])
