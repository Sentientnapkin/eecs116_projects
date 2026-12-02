"""gen.py SHAPE PREC -> hdr/SHAPE_PREC.h (layer table) + blobs/SHAPE_PREC.bin (dummy weights); prints MACs/params.
Layer: kind 0 = weighted GEMM (conv via implicit im2col copy if conv=1), 1 = act x act GEMM, 2 = elementwise (n elems, c vec-ops per 4 elems), 3 = depthwise k*k conv.
ops fields: kind,M,N,K,reps,conv,woff(elements)"""
import sys, json, numpy as np
from pathlib import Path
R8=lambda x:(x+7)//8*8; R16=lambda x:(x+15)//16*16; R4=lambda x:(x+3)//4*4
class Net:
    def __init__(s): s.L=[]; s.params=0; s.woff=0
    def gemm(s,M,N,K,conv=0,reps=1,w=True,name=''):
        M,N,K=R4(M),R8(N),R16(K)
        o=s.woff
        if w: s.woff+=N*K; s.params+=N*K
        s.L.append((0 if w else 1,M,N,K,reps,conv,o,name))
    def conv(s,Cin,Cout,k,Ho,Wo,name=''): s.gemm(Ho*Wo,Cout,k*k*Cin,conv=1,name=name)
    def ew(s,n,c,name=''): s.L.append((2,R4(n),0,0,c,0,0,name))
    def dw(s,C,k,H,W,name=''):
        o=s.woff; s.woff+=C*k*k; s.params+=C*k*k; s.L.append((3,H*W,C,k*k,1,0,o,name))
    def macs(s):
        t=0
        for kd,M,N,K,r,c,o,_ in s.L:
            if kd in(0,1): t+=M*N*K*r
            elif kd==3: t+=M*N*K
        return t
    def ewcount(s): return sum(l[1]*l[4] for l in s.L if l[0]==2)
def convnextv2(n,d,H,W,nb,tag=''):
    for _ in range(nb):
        n.dw(d,7,H,W); n.ew(H*W*d,8); n.gemm(H*W,4*d,d); n.ew(H*W*4*d,10); n.ew(H*W*4*d,4); n.gemm(H*W,d,4*d)
def basic_enc(n,H,W,widths,cout):  # RAFT/DPVO style BasicEncoder, 1/4 res output
    h2,w2=H//2,W//2; h4,w4=H//4,W//4
    n.conv(3,widths[0],7,h2,w2)
    for _ in range(4): n.conv(widths[0],widths[0],3,h2,w2)
    n.conv(widths[0],widths[1],3,h4,w4)
    for _ in range(3): n.conv(widths[1],widths[1],3,h4,w4)
    n.conv(widths[1],widths[2],3,h4,w4)
    for _ in range(3): n.conv(widths[2],widths[2],3,h4,w4)
    n.conv(widths[2],cout,1,h4,w4)
def build(shape,H=240,W=320):
    n=Net(); info={}
    if shape=='a_dpvo':   # fnet(128)+inet(384) + update operator (per edge, 2 iters) + DINO-VO heads (per patch)
        basic_enc(n,H,W,(32,64,128),128); basic_enc(n,H,W,(32,64,128),384)
        E,IT,P=600,2,96
        for _ in range(IT):
            n.gemm(E,384,768,w=True)       # corr+ctx fuse  (weights shared across iters: counted per use below)
        n.params-=0
        # update op: GRU(384) with 2 temporal conv1d + gate linears, ~4.0M params; applied per edge per iter
        # approximate as: 6 Linear 384x(768) style shared weights -> declare explicitly:
        n.L=n.L[:-IT]  # replace with single weight set reused
        n.woff-=IT*384*768; n.params-=IT*384*768
        up=[(768,384)]*3+[(384,384)]*4+[(384,128)]  # K,N list ~ 3*295k+4*147k+49k = 1.52M ... scaled below
        o=n.woff
        for it in range(IT):
            for K,N in up*3: # 3 GRU-like stacks (repeat structure)
                n.L.append((0,R4(E),R8(N),R16(K),1,0,o+0,'upd'))
        w=sum(R8(N)*R16(K) for K,N in up*3); n.woff+=w; n.params+=w
        # DINO-VO heads on 96 patches: wide MLP heads ~10M params
        n.gemm(P*4,2048,1152); n.gemm(P*4,2048,2048); n.gemm(P*4,512,2048)  # 2.4+4.2+1.0M; widened below
        n.gemm(P*4,1024,1024); n.gemm(P*4,1024,1024); n.gemm(P*4,256,512)
        n.ew(P*4*2048,10)
        info['note']='fnet/inet BasicEncoder@1/4 res; update op 600 edges x2 iters; heads on 96 patches x4'
    elif shape=='b_jamma':
        h,w=H//2,W//2
        n.conv(3,32,3,h,w)                   # stem 1/2
        n.conv(32,40,4,H//4,W//4); convnextv2(n,40,H//4,W//4,2)
        n.conv(40,80,2,H//8,W//8); convnextv2(n,80,H//8,W//8,2)
        n.conv(80,160,2,H//16,W//16); convnextv2(n,160,H//16,W//16,3)
        # coarse 1/8 tokens: fuse 1/16 up + 1/8 -> 256 dim
        L=(H//8)*(W//8)*2; d=256; di=512
        n.gemm(H//8*W//8,d,160+80)
        for blk in range(4):   # joint Mamba on 2 images' interleaved tokens, fwd+bwd scans
            n.gemm(L,2*di,d); n.dw(di,4,L,1) if False else None
            n.ew(L*di,4)                     # conv1d(4) approx
            n.gemm(L,16+32,di); n.gemm(L,di,16)   # x_proj, dt_proj
            n.ew(L*di*16*2,6)                # selective scan fwd+bwd, d_state 16 (exp+fma per elem)
            n.ew(L*di,6)                     # gating silu
            n.gemm(L,d,di)
        # coarse match: dual-softmax 1200x1200x256, fine refine on 200 matches (small) 
        n.gemm(H//8*W//8,H//8*W//8,d,w=False); n.ew((H//8*W//8)**2,10)
        n.gemm(200,128,256); n.gemm(200,64,128)
        info['note']='ConvNeXtV2 encoder x1 img/KF, Mamba on pair tokens (2400), coarse corr 1200x1200x256'
    elif shape=='c1_alltracker':
        h8,w8=H//8,W//8
        n.conv(3,52,4,H//4,W//4); convnextv2(n,52,H//4,W//4,2)
        n.conv(52,104,2,h8,w8); convnextv2(n,104,h8,w8,2)
        n.conv(104,208,2,H//16,W//16); convnextv2(n,208,H//16,W//16,6)
        n.conv(208,352,2,H//32,W//32); convnextv2(n,352,H//32,W//32,2)
        C=224; K1=R16(9*(C+81+64)); K2=R16(9*C)
        n.gemm(h8*w8,C,9*(C+81+64),conv=1); o1=n.woff-C*K1
        n.gemm(h8*w8,C,9*C,conv=1); o2=n.woff-C*K2
        for it in range(3):
            n.L.append((0,R4(h8*w8),C,K1,1,1,o1,'ref')); n.L.append((0,R4(h8*w8),C,K2,1,1,o2,'ref'))
        n.gemm(h8*w8,h8*w8,64,w=False)   # global corr 1200x1200x64
        info['note']='ConvNeXt-ish encoder ~5M + 4-iter conv refinement ~1.2M @1/8 res, 1 query-frame pair per KF'
    elif shape=='c2_memfof':
        h8,w8=H//8,W//8; h4,w4=H//4,W//4
        for _ in range(2):   # fnet + cnet, one new frame per KF
            n.conv(3,64,7,H//2,W//2); n.conv(64,96,3,h4,w4)
            for _ in range(2): n.conv(96,96,3,h4,w4)
            n.conv(96,192,3,h8,w8)
            for _ in range(3): n.conv(192,192,3,h8,w8)
            n.conv(192,320,3,h8,w8); n.conv(320,320,3,h8,w8)
        n.gemm(h8*w8,h8*w8,256,w=False,reps=2); n.ew((h8*w8)**2,4)   # corr to 2 neighbour frames
        sizes=[(9*(128+256+192),256)]*4+[(9*256,512)]
        o0=n.woff; wsz=sum(R8(N)*R16(K) for K,N in sizes); n.woff+=wsz; n.params+=wsz
        n.gemm(h8*w8,256,9*(81*2+64),conv=1)   # motion encoder
        for it in range(4):
            for K,N in sizes: n.L.append((0,R4(h8*w8),R8(N),R16(K),1,1,o0,'gru'))
            n.ew(h8*w8*256*3,8)
        info['note']='fnet+cnet cached per frame, corr to 2 neighbours, 4 ConvGRU iters @1/8 (update op ~6.5M)'
    elif shape=='g_gemm':
        n.gemm(4096,256,1024); info['note']='micro: 4096x256x1024 GEMM'
    elif shape=='g_gemmc':
        n.gemm(4800,128,1152,conv=1); info['note']='micro: conv-style 4800x128x1152 (tile copy)'
    elif shape=='g_gemms':
        n.gemm(300,300,64,w=False,reps=24); info['note']='micro: attention-style 300x300x64 x24'
    elif shape=='g_ew':
        n.ew(1<<20,10); info['note']='micro: 1M elems x 10 vec-op pairs'
    elif shape=='g_dw':
        n.dw(128,7,4800,1); info['note']='micro: dw7x7 4800 px x128 ch'
    elif shape=='d_vits16':
        T=(H//16)*(W//16); d=384
        n.gemm(T,d,16*16*3,conv=1)
        for _ in range(12):
            n.ew(T*d,8); n.gemm(T,3*d,d)
            n.gemm(T,T,64,w=False,reps=6); n.ew(T*T*6,14); n.gemm(T,64,T,w=False,reps=6)
            n.gemm(T,d,d); n.ew(T*d,8); n.gemm(T,4*d,d); n.ew(T*4*d,10); n.gemm(T,d,4*d)
        info['note']='ViT-S/16 @320x240 -> 300 tokens, 12 layers, dim384, 6 heads (DINOv2/v3-S layout)'
    tgt={'c1_alltracker':6.3e6,'c2_memfof':16e6}.get(shape)
    if tgt and n.params<tgt: info['padded_unread_params']=int(tgt-n.params); n.woff+=int(tgt-n.params); n.params=int(tgt)
    return n,info
if __name__=='__main__':
    shape,prec=sys.argv[1],sys.argv[2]; n,info=build(shape)
    Path('hdr').mkdir(exist_ok=True)
    mx0=max([l[1]*l[2] for l in n.L if l[0] in(0,1)]+[4800*128]);mk0=max([l[3] for l in n.L]+[16]);ewm=max([l[1] for l in n.L if l[0]==2]+[0])
    rows=','.join('{%d,%d,%d,%d,%d,%d,%d}'%l[:7] for l in n.L)
    Path(f'hdr/{shape}.h').write_text(f'static const int LAYERS[][7]={{{rows}}};\n#define NLAYERS {len(n.L)}\n#define MAXMN {mx0}\n#define MAXK {mk0}\n#define BLOBN {n.woff}\n')
    rng=np.random.default_rng(1); nw=max(n.woff,1<<18)
    if prec=='f32': b=(rng.standard_normal(nw,dtype=np.float32)*0.05).astype(np.float32)
    else: b=rng.integers(-60,60,nw,dtype=np.int8)
    b.tofile(f'blobs/{shape}_{prec}.bin')
    mx=mx0;mk=mk0
    Path(f'hdr/{shape}.json').write_text(json.dumps(dict(shape=shape,params=n.params,GMAC=n.macs()/1e9,ew_Gelem=n.ewcount()/1e9,layers=len(n.L),maxMN=mx,maxK=mk,**info)))
    print(shape,'params %.2fM GMAC %.3f ew %.3fG layers %d'%(n.params/1e6,n.macs()/1e9,n.ewcount()/1e9,len(n.L)),info)
