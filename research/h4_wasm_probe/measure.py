"""python measure.py WASM NSTEPS OUT.json : synthetic-frame steps with lifted limits; per-step fuel + wall."""
import sys,json,numpy as np
from viobench.tools.runner.sandbox import Limits,Sandbox
from viobench.tools.abi.config import default_guest_config
w,n,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]
sb=Sandbox(w,limits=Limits(step_fuel=10**13,step_wall_seconds=900,init_fuel=10**12,init_wall_seconds=900))
W,H=sb.resolution; sb.init(default_guest_config(width=W,height=H))
f=np.random.default_rng(0).integers(0,255,(H,W,3),dtype=np.uint8); R=[]
for k in range(n):
    t=(k+1)*0.05; ts=t-0.05+0.005*np.arange(1,11)
    imu=np.column_stack([ts,np.zeros((10,2)),np.full(10,9.81),np.zeros((10,3))])
    r=sb.step(t,f,imu); R.append((r.fuel,r.wall_seconds*1e3))
json.dump(dict(wasm=w,init_fuel=sb.init_fuel,init_wall_s=sb.init_wall_seconds,steps=R),open(out,'w'))
print(w.split('/')[-2],'init %.2fs'%sb.init_wall_seconds,'maxfuel %.3fG'%(max(x[0] for x in R)/1e9),'sumfuel %.3fG'%(sum(x[0] for x in R)/1e9),'maxwall %.0fms sumwall %.0fms'%(max(x[1] for x in R),sum(x[1] for x in R)),flush=True)
