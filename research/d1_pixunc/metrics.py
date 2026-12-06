import numpy as np
from scipy.stats import rankdata,spearmanr
def auroc(y,s):
    r=rankdata(s);n1=y.sum();n0=len(y)-n1;return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
