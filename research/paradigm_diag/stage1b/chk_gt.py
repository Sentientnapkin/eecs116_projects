import sys; sys.path.insert(0,'.')
import numpy as np, gtlib
fid=sys.argv[1]
E=gtlib.load_episode(fid)
print(fid,len(E['ti']),len(E['tg']),E['ti'][:3],E['tg'][:3])
for off in (-1,0,1):
    ea,eg,ok=gtlib.bias_residuals(E,off)
    # high-pass: subtract 1s moving mean, report std
    def hp(e):
        b,_=gtlib.smooth_bias(E['ti'],e,ok,1.0); r=(e-b)[ok]; return r.std(0)
    print('gyro off',off,'hp std',hp(eg),'mean',eg[ok].mean(0),' acc hp std',hp(ea))
