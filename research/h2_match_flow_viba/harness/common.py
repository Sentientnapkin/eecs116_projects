"""Shared data access + SO(3) utils for the H2 VI-BA harness (numpy only)."""
import os
for _k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[_k]="1"
import json, glob, numpy as np
R_ROOT = '/data/backups/rganapa/Sebastian/eecs116_projects/research/'
C0 = R_ROOT + 'c0_ceiling/'
H2 = R_ROOT + 'h2_match_flow_viba/'
FL = json.load(open(C0 + 'flights.json'))
ALL = FL['room'] + FL['w13'] + FL['rest26']
RBC = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.]])   # body<-cam rotation (T_body_cam, zero lever arm)

def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

def exp_so3(w):
    w = np.asarray(w, float); th = np.linalg.norm(w)
    if th < 1e-9: return np.eye(3) + hat(w)
    K = hat(w / th); return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

def exp_so3_b(w):  # w (B,3) -> (B,3,3)
    th = np.linalg.norm(w, axis=-1); th2 = np.maximum(th, 1e-12)
    K = np.zeros(w.shape[:-1] + (3, 3)); k = w / th2[..., None]
    K[..., 0, 1] = -k[..., 2]; K[..., 0, 2] = k[..., 1]; K[..., 1, 0] = k[..., 2]
    K[..., 1, 2] = -k[..., 0]; K[..., 2, 0] = -k[..., 1]; K[..., 2, 1] = k[..., 0]
    s = np.sin(th)[..., None, None]; c = (1 - np.cos(th))[..., None, None]
    small = (th < 1e-9)[..., None, None]
    Ws = np.zeros_like(K); Ws[..., 0, 1] = -w[..., 2]; Ws[..., 0, 2] = w[..., 1]; Ws[..., 1, 0] = w[..., 2]
    Ws[..., 1, 2] = -w[..., 0]; Ws[..., 2, 0] = -w[..., 1]; Ws[..., 2, 1] = w[..., 0]
    out = np.eye(3) + s * K + c * (K @ K)
    return np.where(small, np.eye(3) + Ws, out)

def log_so3(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7: return 0.5 * v
    if np.pi - th < 1e-4:
        A = (R + np.eye(3)) / 2; i = np.argmax(np.diag(A)); a = A[:, i] / np.sqrt(A[i, i]); w = a * th
        return w if np.dot(w, v) >= 0 else -w
    return th / (2 * np.sin(th)) * v

def log_so3_b(R):  # (B,3,3)
    return np.stack([log_so3(r) for r in R])

def quat2R(q):  # x y z w
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def R2quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2; return np.array([(R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s, s/4])
    i = np.argmax(np.diag(R)); j, k = (i+1) % 3, (i+2) % 3
    s = np.sqrt(R[i,i]-R[j,j]-R[k,k]+1)*2; q = np.zeros(4)
    q[i] = s/4; q[3] = (R[k,j]-R[j,k])/s; q[j] = (R[j,i]+R[i,j])/s; q[k] = (R[k,i]+R[i,k])/s
    return q

class Flight:
    """One VIOBench flight: images (lazy), IMU in the camera frame, intrinsics, sf80 causal estimate, GT."""
    def __init__(s, fid, sf80_rep=0):
        s.id = fid; s.dir = C0 + f'data/{fid}/'
        m = json.load(open(s.dir + 'meta.json')); s.fx, s.fy, s.cx, s.cy = m['fx'], m['fy'], m['cx'], m['cy']
        s.K = np.array([[s.fx, 0, s.cx], [0, s.fy, s.cy], [0, 0, 1.]])
        s.tcam = np.loadtxt(s.dir + 'times.txt'); s.n = len(s.tcam)
        d = np.loadtxt(s.dir + 'imu.csv', delimiter=',', comments='#')
        s.timu = d[:, 0] / 1e9; s.gyr = d[:, 1:4] @ RBC; s.acc = d[:, 4:7] @ RBC   # rows: (RBC.T @ v)^T = v^T RBC
        s.gt = np.loadtxt(s.dir + 'gt_rel.tum')
        s.sf = None; s.sf_rep = sf80_rep
    def sf80(s):
        if s.sf is None:
            p = glob.glob(f'/data/backups/rganapa/Sebastian/gen3/evals/h2_sf80_r{s.sf_rep}/pool61/*/{s.id}/report/logs/*/estimate.tum')[0]
            d = np.loadtxt(p); s.sf = (d[:, 1:4], np.stack([quat2R(q) for q in d[:, 4:8]]))
        return s.sf
    def img(s, k):
        import cv2
        return cv2.imread(s.dir + f'images/{k:04d}.png', cv2.IMREAD_GRAYSCALE)
    def bearing(s, px):  # (N,2) -> (N,3) unit
        b = np.stack([(px[:, 0] - s.cx) / s.fx, (px[:, 1] - s.cy) / s.fy, np.ones(len(px))], 1)
        return b / np.linalg.norm(b, axis=1, keepdims=True)
