"""gtlib.py: load a val90 episode (GT 200 Hz body poses, IMU), estimate true IMU biases by LS (GT-derived specific force / rate)."""
import zipfile, io, json, glob
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
POOL = '/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90/'
G = 9.81
def load_episode(fid):
    z = zipfile.ZipFile(POOL + fid + '.zip')
    def csv(n):
        return np.loadtxt(io.StringIO(z.read(f'{fid}/mav0/{n}/data.csv').decode()), delimiter=',', comments='#')
    gt = csv('state_groundtruth_estimate0'); imu = csv('imu0'); cam = np.genfromtxt(io.StringIO(z.read(f'{fid}/mav0/cam0/data.csv').decode()), delimiter=',', comments='#', usecols=0)
    ep = json.loads(z.read(f'{fid}/episode.json'))
    q = gt[:, [5, 6, 7, 4]]  # xyzw from w x y z
    return dict(tg=gt[:, 0] * 1e-9, pg=gt[:, 1:4], Rg=Rot.from_quat(q), ti=imu[:, 0] * 1e-9, gyro=imu[:, 1:4], acc=imu[:, 4:7], tc=cam * 1e-9, ep=ep)

def true_imu(E, gyro_off=0):
    """GT specific force (body) and body rate interpolated to the IMU sample times. Returns f_true (N,3), w_true (N,3), valid mask."""
    tg, pg, Rg, ti = E['tg'], E['pg'], E['Rg'], E['ti']
    dt = 0.005
    a_w = np.zeros_like(pg); a_w[1:-1] = (pg[2:] - 2 * pg[1:-1] + pg[:-2]) / dt**2
    Rm = Rg.as_matrix()
    f_g = np.einsum('nji,nj->ni', Rm, a_w + np.array([0, 0, G]))  # R^T (a - g), g=(0,0,-G)
    rv = (Rg[:-1].inv() * Rg[1:]).as_rotvec() / dt               # rate over (t_i, t_i+dt): at the midpoint
    tw = tg[:-1] + dt / 2 + gyro_off * dt
    f = np.stack([np.interp(ti, tg[1:-1], f_g[1:-1, i]) for i in range(3)], 1)
    w = np.stack([np.interp(ti, tw, rv[:, i]) for i in range(3)], 1)
    ok = (ti > tg[2]) & (ti < tg[-3])
    return f, w, ok

def bias_residuals(E, gyro_off=-1):
    f, w, ok = true_imu(E, gyro_off)
    ea = E['acc'] - f; eg = E['gyro'] - w
    return ea, eg, ok

def smooth_bias(t, e, ok, T=4.0):
    """centred moving average of residual e over window T seconds (ok-masked); returns bias estimate and its variance factor 1/N."""
    n = int(round(T / 0.005)); k = np.ones(n)
    m = ok.astype(float)[:, None]
    num = np.stack([np.convolve(e[:, i] * ok, k, 'same') for i in range(3)], 1)
    den = np.convolve(ok.astype(float), k, 'same')[:, None]
    return num / np.maximum(den, 1), 1.0 / np.maximum(den, 1)
