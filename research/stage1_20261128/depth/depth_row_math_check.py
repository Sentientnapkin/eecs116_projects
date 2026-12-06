from pathlib import Path
import json, numpy as np
rng=np.random.default_rng(116)
def skew(v): return np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0.]])
def exp(w):
 t=np.linalg.norm(w); K=skew(w)
 return np.eye(3)+K if t<1e-12 else np.eye(3)+np.sin(t)/t*K+(1-np.cos(t))/t**2*(K@K)
# Verify the optical-axis z row with nonidentity camera-to-body extrinsics and a nonzero camera lever arm.
Rb=exp(rng.normal(size=3)); Rbc=exp(rng.normal(size=3)); pb=rng.normal(size=3); pbc=rng.normal(size=3); P=rng.normal(size=3)+np.array([0,0,8.]);
def h(P,Rb,pb):
 Rwc=Rb@Rbc; pwc=pb+Rb@pbc; return (Rwc.T@(P-pwc))[2]
v=Rb.T@(P-pb); row=Rbc.T[2,:]; Htheta=row@skew(v); Hp=-(Rbc.T@Rb.T)[2,:]; Hf=(Rb@Rbc).T[2,:]
eps=1e-6; fd=[]
for j in range(3):
 d=np.zeros(3);d[j]=eps
 fd.append((h(P,Rb@exp(d),pb)-h(P,Rb@exp(-d),pb))/(2*eps))
fdp=[]
for j in range(3):
 d=np.zeros(3);d[j]=eps
 fdp.append((h(P,Rb,pb+d)-h(P,Rb,pb-d))/(2*eps))
fdf=[]
for j in range(3):
 d=np.zeros(3);d[j]=eps
 fdf.append((h(P+d,Rb,pb)-h(P-d,Rb,pb))/(2*eps))
# Verify augmented nuisance elimination: pixel rows + depth row preserve the Schur projected information.
n=5; Af=rng.normal(size=(2*n+1,3)); Hx=rng.normal(size=(2*n+1,9)); rr=rng.normal(size=2*n+1); Q,_=np.linalg.qr(Af,mode='complete'); qres=Q[:,3:].T@rr; qH=Q[:,3:].T@Hx; Pn=np.eye(2*n+1)-Af@np.linalg.solve(Af.T@Af,Af.T); info=qH.T@qH; target=Hx.T@Pn@Hx
out={'depth_z_jacobian_max_abs_error':float(np.max(np.abs(np.array(fd)-Htheta))),'depth_z_clone_position_jacobian_max_abs_error':float(np.max(np.abs(np.array(fdp)-Hp))),'depth_z_feature_point_jacobian_max_abs_error':float(np.max(np.abs(np.array(fdf)-Hf))),'augmented_qr_projected_information_max_abs_error':float(np.max(np.abs(info-target))),'augmented_rows':2*n+1,'post_elimination_rows':2*n-2,'metric':'optical-axis z, meters','measurement_residual':'z_render - z_pred'}
Path='research/stage1_20261128/depth/depth_row_math_check.json';open(Path,'w').write(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
