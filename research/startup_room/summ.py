import json,numpy as np
D=json.load(open('diag.json'));print(len(D))
for env in('ro','fo','wa'):
  for st in('hover','mid-flight'):
    r=[x for x in D if x['env']==env and x['start']==st]
    if not r:continue
    m=lambda k,i=None:np.mean([x[k] if i is None else x[k][i] for x in r])
    print(env,st,len(r),'pe@.5/1/3/5/10',[round(m('pe',i),3) for i in range(5)],'rms3 %.3f rms10 %.3f all %.3f'%(m('rms3'),m('rms10'),m('rmsall')),'dv@.1/1/3/10',[round(m('dv',i),3) for i in range(4)],'tilt',[round(m('tilt',i),2) for i in range(4)],'yaw',[round(np.mean([abs(x['yaw'][i]) for x in r]),2) for i in range(4)],'spd0 %.2f'%m('spd0'))
