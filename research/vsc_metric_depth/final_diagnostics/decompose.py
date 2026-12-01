#!/usr/bin/env python3
"""Rank-aware decomposition of a whitened bearing-plus-one-depth linear factor."""
import numpy as np

def null_rows(f, x, r, tol=1e-10):
    u,s,vh=np.linalg.svd(f,full_matrices=True)
    rank=int(np.sum(s > tol * max(s[0] if len(s) else 0,1e-300)))
    return u[:,rank:].T@x, u[:,rank:].T@r, rank, (u,s,vh)

def decompose(bf,bx,br,df,dx,dr,tol=1e-10):
    hb,rb,rank,(u,s,vh)=null_rows(bf,bx,br,tol)
    # A depth component along an unobservable landmark direction eliminates
    # that component rather than contributing one state constraint.
    missing=df - (df@vh[:rank].T)@vh[:rank]
    if np.linalg.norm(missing)>tol*max(np.linalg.norm(df),1e-300):
        return hb,rb,None,rank
    a=(df@vh[:rank].T / s[:rank])@u[:,:rank].T if rank else np.zeros(len(br))
    sd=np.sqrt(1+a@a)
    return hb,rb,((dx-a@bx)/sd,(dr-a@br)/sd),rank

def update(P,H,r):
    S=np.eye(len(r))+H@P@H.T
    K=np.linalg.solve(S,H@P).T
    return K@r, P-K@H@P

def check(bf,bx,br,df,dx,dr,P):
    hb,rb,conditional,rank=decompose(bf,bx,br,df,dx,dr)
    ha,ra,arank,_=null_rows(np.vstack((bf,df)),np.vstack((bx,dx)),np.r_[br,dr])
    h=np.vstack((hb,conditional[0])) if conditional else hb
    r=np.r_[rb,conditional[1]] if conditional else rb
    infoerr=np.max(np.abs(h.T@h-ha.T@ha)); rhserr=np.max(np.abs(h.T@r-ha.T@ra))
    da,pa=update(P,ha,ra); db,pb=update(P,h,r)
    return {'rank':rank,'augmented_rank':arank,'conditional_exists':conditional is not None,
            'info_error':float(infoerr),'rhs_error':float(rhserr),
            'delta_error':float(np.max(np.abs(da-db))), 'cov_error':float(np.max(np.abs(pa-pb)))}
