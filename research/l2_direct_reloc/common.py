import numpy as np, cv2, math
FX0=375.6941777563998; CX0=319.5; CY0=239.5   # 640x480 intrinsics (all room flights share? checked per flight in prep)
def q2m(q):
    x,y,z,w=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def m2q(R):
    from math import sqrt
    t=np.trace(R)
    if t>0: s=sqrt(t+1)*2; return np.array([(R[2,1]-R[1,2])/s,(R[0,2]-R[2,0])/s,(R[1,0]-R[0,1])/s,0.25*s])
    i=np.argmax(np.diag(R)); j,k=(i+1)%3,(i+2)%3
    s=sqrt(R[i,i]-R[j,j]-R[k,k]+1)*2; q=np.zeros(4); q[i]=0.25*s; q[j]=(R[j,i]+R[i,j])/s; q[k]=(R[k,i]+R[i,k])/s; q[3]=(R[k,j]-R[j,k])/s; return q
def rotang(R): return math.degrees(math.acos(max(-1,min(1,(np.trace(R)-1)/2))))
def intr(W,H,fx=FX0,cx=CX0,cy=CY0):
    s=640.0/W; return fx/s,(cx+0.5)/s-0.5,(cy+0.5)/s-0.5
def gray(png_bytes):
    return cv2.imdecode(np.frombuffer(png_bytes,np.uint8),cv2.IMREAD_GRAYSCALE)
def small(g,W,H): return cv2.resize(g,(W,H),interpolation=cv2.INTER_AREA)
def densify(u,v,z,H,W,sig=None):
    """sparse (u,v px at HxW res, camera z) -> dense inverse depth (H,W) by multi-scale normalized convolution + confidence."""
    k=W/80.0
    if len(z)<4: return np.ones((H,W),np.float32),np.zeros((H,W),np.float32)
    S=np.zeros((H,W),np.float32); D=np.zeros((H,W),np.float32)
    ui=np.clip(np.round(u).astype(int),0,W-1); vi=np.clip(np.round(v).astype(int),0,H-1)
    inv=1.0/np.maximum(np.asarray(z,np.float32),0.2)
    np.add.at(S,(vi,ui),inv); np.add.at(D,(vi,ui),1.0)
    out=np.zeros((H,W),np.float32); conf=np.zeros((H,W),np.float32); done=np.zeros((H,W),bool)
    for sg,wc in ((3.0*k,1.0),(6.0*k,0.5),(12.0*k,0.25)):
        n=cv2.GaussianBlur(S,(0,0),sg); d=cv2.GaussianBlur(D,(0,0),sg); thr=0.35/(2*np.pi*sg*sg)*3
        ok=(d>thr)&~done; out[ok]=(n/np.maximum(d,1e-9))[ok]; conf[ok]=(np.minimum(d/thr,2)/2*wc)[ok]*1.0; done|=ok
    out[~done]=np.median(inv)
    return out.astype(np.float32),conf.astype(np.float32)
