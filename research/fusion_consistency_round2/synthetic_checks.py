#!/usr/bin/env python3
"""Numerical contract checks for source_fixed_schedule.c relative displacement update."""
import json
import numpy as np

def skew(x):
    x,y,z=x; return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])
def exp(v):
    a=np.linalg.norm(v)
    if a<1e-12: return np.eye(3)+skew(v)
    K=skew(v/a); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K

def observe(Rc, pc, p): return Rc.T@(p-pc)

rng=np.random.default_rng(116)
Rc=exp(np.array([.41,-.27,.63])); p=np.array([1.2,-.4,2.1]); pc=np.array([-.3,.7,.2]); h=observe(Rc,pc,p)
H=np.zeros((3,9)); H[:,:3]=skew(h); H[:,3:6]=Rc.T; H[:,6:9]=-Rc.T
# Error coordinates [right clone attitude, current position, clone position].
errs=[]
eps=1e-7
for j in range(9):
    d=np.zeros(9); d[j]=eps
    yp=observe(Rc@exp(d[:3]),pc+d[6:9],p+d[3:6])
    d[j]=-eps
    ym=observe(Rc@exp(d[:3]),pc+d[6:9],p+d[3:6])
    errs.append(np.linalg.norm((yp-ym)/(2*eps)-H[:,j]))
# Common world translation and rotation gauge directions.
Ntrans=np.zeros((9,3)); Ntrans[3:6]=np.eye(3); Ntrans[6:9]=np.eye(3)
# Common infinitesimal world rotation: dtheta_c=Rc^T w; dp=w x p, dpc=w x pc.
Nrot=np.zeros((9,3)); Nrot[:3]=Rc.T; Nrot[3:6]=-skew(p); Nrot[6:9]=-skew(pc)
# Consistent linear Gaussian update must preserve PSD; compare standard covariance form.
A=rng.normal(size=(9,9)); P=A@A.T+0.2*np.eye(9); B=rng.normal(size=(3,3)); Rn=B@B.T+0.05*np.eye(3)
S=H@P@H.T+Rn; K=np.linalg.solve(S,(P@H.T).T).T
I=np.eye(9); Ppost=(I-K@H)@P@(I-K@H).T+K@Rn@K.T
# Nonlinear matched check: inject correction on SO(3), then verify local error coordinate reset Jacobian by finite difference.
delta=np.array([.38,-.22,.31]); theta=np.linalg.norm(delta); D=skew(delta); J=np.eye(3)-(1-np.cos(theta))/theta**2*D+(theta-np.sin(theta))/theta**3*(D@D)
reset_err=[]
for j in range(3):
    e=np.zeros(3); e[j]=1e-7
    # True rotation R Exp(delta+e); new nominal R Exp(delta); new local error is Log(Exp(-delta)Exp(delta+e)).
    def log(R):
        c=np.clip((np.trace(R)-1)/2,-1,1); a=np.arccos(c)
        if a<1e-12:return np.zeros(3)
        return a/(2*np.sin(a))*np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])
    got=log(exp(-delta)@exp(delta+e))/1e-7
    reset_err.append(np.linalg.norm(got-J[:,j]))
# Matched nonlinear one-step EKF: exact SO(3)+Euclidean truth observation, update, re-inject, relinearize.
Rnom=exp(np.array([-.12,.24,.18])); pnom=np.array([.4,-.7,1.2]); pc_nom=np.array([-.2,.3,.1])
truth_d=np.array([.09,-.06,.04,.12,-.08,.05,-.04,.03,.06])
Rtrue=Rnom@exp(truth_d[:3]); ptrue=pnom+truth_d[3:6]; pct=pc_nom+truth_d[6:9]
z=observe(Rtrue,pct,ptrue); h0=observe(Rnom,pc_nom,pnom)
Hm=np.zeros((3,9)); Hm[:,:3]=skew(h0); Hm[:,3:6]=Rnom.T; Hm[:,6:9]=-Rnom.T
Am=rng.normal(size=(9,9)); Pm0=Am@Am.T+0.1*np.eye(9); Rmeas=.015*np.eye(3)
Sm=Hm@Pm0@Hm.T+Rmeas; Km=np.linalg.solve(Sm,(Pm0@Hm.T).T).T; dm=Km@(z-h0)
Rnew=Rnom@exp(dm[:3]); pnew=pnom+dm[3:6]; pcnew=pc_nom+dm[6:9]
post_res=float(np.linalg.norm(z-observe(Rnew,pcnew,pnew))); pre_res=float(np.linalg.norm(z-h0))
Jm=np.eye(9); Jm[:3,:3]=np.eye(3)-(1-np.cos(np.linalg.norm(dm[:3])))/np.linalg.norm(dm[:3])**2*skew(dm[:3])+(np.linalg.norm(dm[:3])-np.sin(np.linalg.norm(dm[:3])))/np.linalg.norm(dm[:3])**3*(skew(dm[:3])@skew(dm[:3])) if np.linalg.norm(dm[:3])>1e-12 else np.eye(3)
Pj=(np.eye(9)-Km@Hm)@Pm0@(np.eye(9)-Km@Hm).T+Km@Rmeas@Km.T
Pj=Jm@Pj@Jm.T
result={
 "relative_observation":"h=Rc^T(p-pc)",
 "analytic_H":"[skew(h), Rc^T, -Rc^T] for [right clone dtheta, dp, dpc]",
 "finite_difference_max_column_error":float(max(errs)),
 "translation_gauge_max_abs_HN":float(np.max(np.abs(H@Ntrans))),
 "world_rotation_gauge_max_abs_HN":float(np.max(np.abs(H@Nrot))),
 "joseph_update_min_eigenvalue":float(np.linalg.eigvalsh(Ppost).min()),
 "matched_SO3_reset_J":"Jr(delta) exact SO(3) right Jacobian",
 "reset_jacobian_fd_max_column_error":float(max(reset_err)),
 "matched_nonlinear_ekf_pre_residual":pre_res,
 "matched_nonlinear_ekf_post_residual":post_res,
 "matched_nonlinear_ekf_residual_reduction":post_res/pre_res,
 "matched_joseph_reset_min_eigenvalue":float(np.linalg.eigvalsh(Pj).min()),
 "seed":116,
}
print(json.dumps(result,indent=2))
