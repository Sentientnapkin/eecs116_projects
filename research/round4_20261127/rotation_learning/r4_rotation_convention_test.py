"""Synthetic parity check for camera extrinsics, SO(3) direction, and anchors."""
import sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, '/dev/shm/sebastian-vio/viobench')
from r4_rotation_labels import rotation_labels

def so3_exp(v):
    t=np.linalg.norm(v)
    if t<1e-12:return np.eye(3)
    x,y,z=v/t;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*(K@K)

def main():
    # Six camera frames make one exact 0 -> 5 label. Body rotates 0.2 rad about
    # world z, with a nontrivial body-from-camera extrinsic to catch omissions.
    Rbc=so3_exp(np.array([0.27,-0.18,0.11]))
    Tbc=np.eye(4);Tbc[:3,:3]=Rbc
    q=np.array([[0.,0.,0.,1.],[0.,0.,np.sin(.1),np.cos(.1)]])
    gt=np.column_stack(([0.,.25],np.zeros((2,3)),q))
    ep=SimpleNamespace(frame_times=np.arange(6)*.05,ground_truth=gt,T_body_camera=Tbc)
    ia,ib,R=rotation_labels(ep)
    expected=Rbc.T @ so3_exp(np.array([0.,0.,.2])) @ Rbc
    err=np.linalg.norm(R[0]-expected)
    assert ia.tolist()==[0] and ib.tolist()==[5],(ia,ib)
    assert err < 1e-6,err
    print({'status':'pass','anchor_pair':[int(ia[0]),int(ib[0])], 'matrix_fro_error':float(err)})

if __name__=='__main__':main()
