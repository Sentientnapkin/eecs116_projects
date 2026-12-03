import sys, os
sys.path.insert(0, os.path.expanduser("/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r9-realprobe2"))
import numpy as np, mkeps2 as m
from viobench.tools.datasets.storage import read_episode
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
base = {"rho":0.01,"k1":0.0,"gscale":1.0,"gbias":[0.002,-0.004,0.001],"abias":[0.01,0.02,-0.03],"gsig":0.01,"asig":0.05}
cfg = {
 "v_683_lag12": ([(1,683)], {**base,"dt":0.012,"dup_at":[100,101,102,300,450]}),
 "v_2400_lag12": ([(2,1200),(236,1200)], {**base,"dt":0.012,"dup_at":[200,201,900,1500,2100],"lp":(30.0,"zero")}),
}
for n,(parts,p) in cfg.items():
    E=[(read_episode(m.SRC[s]),k) for s,k in parts]
    print(n, m.build(n,E,p,out,seed=4242), flush=True)
