"""twin_score3.py NAME,... : twin_72 scorer with scene-level server calibration (r6_govb70 + g38d100 server scene means) and server fuel = local*0.83.
calibrated mean = (12*R*fR + 6*W*fW + 6*F*fF)/24 where f = mean over {fc2nodef, g38d100} of server_scene/twin_scene. gain = score_live.gain(0.83*localpeak, calibrated mean)."""
import sys,json,statistics as st
import twin_score2 as T
SRV={'fc2nodef':(0.2785,0.2508,0.5518),'g38d100':(0.2242,0.2795,0.6283)}
def factors():
    r=[T.stats(n) for n in SRV]
    return [st.mean(SRV[n][i]/s[k] for n,s in zip(SRV,r)) for i,k in enumerate('RWF')]
f=factors()
FUEL=4.8/5.54  # server max / twin_72 local peak for g38d100 (0.866); = 0.83 on val749 peaks
B={'a':['616b85ed75c0','4fb55ea93a6f','ea5ede02321a'],'b':['bffcea9dd795','3cc7fd3d0bae','500bc1fdb426']}
ids=T.M and json.load(open('twin_members_'+__import__('os').environ.get('TWV','v2')+'.json'))['server_ids']
if __name__=='__main__':
    print('scene factors R/W/F %.3f %.3f %.3f'%tuple(f))
    print(f'{"build":10s} raw   tail5 cal   R     W     F     m24   peakL  gain   bucketA(616b,4fb5,ea5e)  bucketB(bffc,3cc7,500b)')
    for n in sys.argv[1].split(','):
        s=T.stats(n)
        if not s: continue
        cal=(12*s['R']*f[0]+6*s['W']*f[1]+6*s['F']*f[2])/24
        g=T.SL.gain(s["peakM"]*1e6*FUEL,cal)
        ba=' '.join('%.2f'%s['ep'][ids.index(h)] for h in B['a']);bb=' '.join('%.2f'%s['ep'][ids.index(h)] for h in B['b'])
        print(f'{n:10s} {s["mean"]:.3f} {s["tail5"]:.3f} {cal:.3f} {s["R"]:.3f} {s["W"]:.3f} {s["F"]:.3f} {s["mean24"]:.3f} {s["peakM"]:.2f} {g:.3f}  {ba}  {bb}')
