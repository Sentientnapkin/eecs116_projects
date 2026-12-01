"""cvt_test.py PT CFG : compare the generated scalar C (native gcc) with torch on 24 val samples (f3+imu)."""
import sys, subprocess, struct, numpy as np, torch, torch.nn.functional as F
import lvt, mkvt, lv4
from lvt import *
pt, cs = sys.argv[1], sys.argv[2]; cfg = parse(cs)[0]
open('/tmp/vt_net.c', 'w').write('#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n' + mkvt.gen(pt, cs))
vk = set(l.strip() for l in open(lv4.A2 / 'lists/val749.txt')); vf = [f for f in sorted((lv4.A / 'cache/val').glob('*.npz')) if f.stem in vk][:40:2]
Dd = add_gw(D(vf, 'cpu', (0,))); st = Dd.starts(); g = st[torch.randperm(len(st), generator=torch.Generator().manual_seed(0))[:24]]
g = g[(Dd.pos[g] > 6)]
net = make(cfg); net.load_state_dict(torch.load(pt, map_location='cpu')); net.eval()
img, vec, tgt, imu = batch(Dd, g, False, None, cfg)
with torch.no_grad(): mu, lv = net(img, vec, imu)
a, b = g, g + 1; c = g - 1
fr = F.avg_pool2d(Dd.frames[torch.stack([a, b, c], 1).view(-1)].float().view(len(g), 3, 96, 128), 2)
out = open('/tmp/vt_in.bin', 'wb')
for i in range(len(g)):
    for j in range(3):
        pad = np.zeros((50, 66), np.float32); pad[1:49, 1:65] = fr[i, j].numpy(); out.write(pad.tobytes())
    Rbc = Dd.Rbc.double()
    for x in (b[i], c[i]):
        Rb = Dd.R[a[i]].double().T @ Dd.R[x].double(); out.write((Rbc.T @ Rb @ Rbc).numpy().astype(np.float64).tobytes())
    K = Dd.K[g[i]].double().numpy(); fx = K[0] / 0.4; cx = (K[2] + 0.5) / 0.4 - 0.5; cy = (K[3] + 0.5) / 0.4 - 0.5
    out.write(np.array([fx, cx, cy], np.float64).tobytes()); out.write(vec[i].numpy().astype(np.float32).tobytes()); out.write(imu[i].numpy().astype(np.float32).tobytes())
out.close()
open('/tmp/vt_main.c', 'w').write('#include "/tmp/vt_net.c"\nint main(){FILE*f=fopen("/tmp/vt_in.bin","rb");static float gg[3][3300];while(1){if(fread(gg,4,9900,f)!=9900)break;fread(vt_Rab,8,9,f);fread(vt_Rac,8,9,f);double k[3];fread(k,8,3,f);vt_fx=k[0];vt_cx=k[1];vt_cy=k[2];fread(vt_vec,4,19,f);fread(vt_imu,4,42,f);vt_g[0]=gg[0];vt_g[1]=gg[1];vt_g[2]=gg[2];vt_prep();vt_forward();for(int i=0;i<6;i++)printf("%.6f ",vt_out[i]);printf("\\n");}}\n')
subprocess.check_call(['gcc', '-O2', '-o', '/tmp/vt_main', '/tmp/vt_main.c', '-lm'])
res = np.array([[float(x) for x in l.split()] for l in subprocess.check_output(['/tmp/vt_main']).decode().strip().split('\n')])
ref = torch.cat([mu[:, 1], lv[:, 1]], 1).numpy()
print('n', len(res), 'max|d mu|', np.abs(res[:, :3] - ref[:, :3]).max(), 'max|d lv|', np.abs(res[:, 3:] - ref[:, 3:]).max(), 'mu scale', np.abs(ref[:, :3]).mean())
