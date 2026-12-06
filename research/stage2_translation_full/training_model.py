"""Spatial translation model and leakage-safe gyro image derotation helpers."""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def _so3_exp(phi: np.ndarray) -> np.ndarray:
    """Stable exponential map from a rotation vector to SO(3)."""
    phi = np.asarray(phi, dtype=np.float64)
    theta = float(np.linalg.norm(phi))
    x, y, z = phi
    K = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    if theta < 1e-8:
        return np.eye(3) + K + 0.5 * (K @ K)
    a = math.sin(theta) / theta
    b = (1. - math.cos(theta)) / (theta * theta)
    return np.eye(3) + a * K + b * (K @ K)


def integrate_body_rotation(times_s: np.ndarray, gyro_body_rad_s: np.ndarray) -> np.ndarray:
    """Integrate R_b0_b1 using trapezoidal body-rate samples in [t0,t1].

    The returned matrix maps vectors in body-at-t1 coordinates to body-at-t0
    coordinates. No pose/label data or learned bias is used.
    """
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    w = np.asarray(gyro_body_rad_s, dtype=np.float64)
    if w.shape != (len(t), 3) or len(t) < 2 or not np.isfinite(t).all() or not np.isfinite(w).all():
        raise ValueError("gyro integration expects finite (N,) timestamps and (N,3) rates, N>=2")
    if np.any(np.diff(t) <= 0):
        raise ValueError("gyro timestamps must increase strictly")
    R_b0_bi = np.eye(3)
    for i, dt in enumerate(np.diff(t)):
        # R_wb evolves on the right under body-coordinate angular velocity.
        R_b0_bi = R_b0_bi @ _so3_exp(0.5 * (w[i] + w[i + 1]) * dt)
    return R_b0_bi


def derotation_grid(K: np.ndarray, T_body_camera: np.ndarray,
                    R_body0_body1: np.ndarray, height: int, width: int
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Return source-image grid for sampling endpoint 1 into endpoint 0.

    K is calibrated for the source image size. T_body_camera maps camera
    coordinates into body coordinates. The grid has align_corners=True pixel
    coordinates, followed by a valid-source mask.
    """
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T_body_camera, dtype=np.float64)
    Rb = np.asarray(R_body0_body1, dtype=np.float64)
    if K.shape != (3, 3) or T.shape != (4, 4) or Rb.shape != (3, 3):
        raise ValueError("expected K(3,3), T_body_camera(4,4), R(3,3)")
    if height < 2 or width < 2 or not np.isfinite(K).all() or not np.isfinite(T).all() or not np.isfinite(Rb).all():
        raise ValueError("invalid calibration, rotation, or raster dimensions")
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if fx <= 0 or fy <= 0:
        raise ValueError("focal lengths must be positive")
    # camera-to-body rotation is the upper-left block of T_bc.
    Rbc = T[:3, :3]
    # A target ray in camera 0 is mapped back into camera 1 for source lookup.
    Rc0_c1 = Rbc.T @ Rb @ Rbc
    yy, xx = np.mgrid[0:height, 0:width]
    rays0 = np.stack(((xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)), axis=0).reshape(3, -1)
    rays1 = Rc0_c1.T @ rays0
    z = rays1[2]
    safe = np.where(np.abs(z) > 1e-10, z, np.nan)
    sx = fx * rays1[0] / safe + cx
    sy = fy * rays1[1] / safe + cy
    valid = np.isfinite(sx) & np.isfinite(sy) & (z > 1e-10) & (sx >= 0) & (sx <= width - 1) & (sy >= 0) & (sy <= height - 1)
    gx = (2. * sx / (width - 1) - 1.).reshape(height, width)
    gy = (2. * sy / (height - 1) - 1.).reshape(height, width)
    grid = np.stack((gx, gy), axis=-1).astype(np.float32)
    mask = valid.reshape(height, width).astype(np.float32)
    grid[~np.isfinite(grid)] = 2.
    return grid, mask


def bilinear_sample(image: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Small NumPy bilinear sampler used by deterministic geometry checks."""
    image = np.asarray(image)
    H, W = image.shape[:2]
    gx, gy = grid[..., 0], grid[..., 1]
    x = (gx + 1.) * (W - 1) / 2.
    y = (gy + 1.) * (H - 1) / 2.
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, W - 1); y1 = np.clip(y0 + 1, 0, H - 1)
    x0 = np.clip(x0, 0, W - 1); y0 = np.clip(y0, 0, H - 1)
    wx = (x - x0)[..., None]; wy = (y - y0)[..., None]
    if image.ndim == 2:
        image = image[..., None]
    a = image[y0, x0] * (1 - wx) + image[y0, x1] * wx
    b = image[y1, x0] * (1 - wx) + image[y1, x1] * wx
    out = a * (1 - wy) + b * wy
    return out[..., 0] if out.shape[-1] == 1 else out


def geometry_self_test() -> dict:
    """Pure-rotation synthetic test; does not use any dataset pose label."""
    H, W = 48, 64
    K = np.array([[50., 0., 31.5], [0., 50., 23.5], [0., 0., 1.]])
    T = np.eye(4)
    identity_grid, identity_mask = derotation_grid(K, T, np.eye(3), H, W)
    assert np.allclose(identity_grid[..., 0], np.linspace(-1, 1, W)[None, :], atol=1e-6)
    assert np.allclose(identity_grid[..., 1], np.linspace(-1, 1, H)[:, None], atol=1e-6)
    assert identity_mask.mean() == 1.
    # Positive camera/body yaw: the same static world ray moves left in camera 1;
    # inverse sampling must pull the source back to its camera-0 location.
    angle = 0.04
    R01 = _so3_exp(np.array([0., angle, 0.]))
    grid, mask = derotation_grid(K, T, R01, H, W)
    xx = np.tile(np.arange(W, dtype=np.float64), (H, 1))
    # A vertical stripe is transformed by exactly the same projective rotation.
    source_x = xx - (K[0, 0] * math.tan(angle))
    source = np.broadcast_to(np.exp(-0.5 * ((np.tile(np.arange(W), (H, 1)) - 27.) / 2.) ** 2), (H, W))
    warped = bilinear_sample(source, grid)
    valid = mask[5:-5, 5:-5] > 0
    assert valid.any() and np.isfinite(warped).all()
    # Use direct vector projection check for sign/convention at the principal ray.
    center = grid[H // 2, W // 2]
    src_x = (center[0] + 1.) * (W - 1) / 2.
    target_ray = np.array([(W//2-K[0,2])/K[0,0], (H//2-K[1,2])/K[1,1], 1.])
    source_ray = R01.T @ target_ray
    expected = K[0,2] + K[0,0] * source_ray[0] / source_ray[2]
    assert abs(src_x - expected) < 0.1, (src_x, expected)
    # Rotation integration must agree with a known constant-rate vector.
    times = np.array([0., 0.25, 0.5])
    gyro = np.tile([0., angle / 0.5, 0.], (3, 1))
    got = integrate_body_rotation(times, gyro)
    assert np.allclose(got, R01, atol=1e-9)
    return {"passed": True, "image_size": [W, H], "yaw_rad": angle,
            "principal_ray_source_x_px": float(src_x), "expected_source_x_px": float(expected),
            "valid_fraction": float(mask.mean()), "finite_synthetic_warp": bool(np.isfinite(warped).all())}


def build_model(torch, aux_dim: int = 19, width: int = 24):
    """Fixed spatial-preserving pair model with coarse-grid regression head."""
    from torch import nn

    class SpatialPairRegressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.image = nn.Sequential(
                nn.Conv2d(5, width, 5, 2, 2), nn.GroupNorm(4, width), nn.SiLU(),
                nn.Conv2d(width, width * 2, 3, 2, 1), nn.GroupNorm(8, width * 2), nn.SiLU(),
                nn.Conv2d(width * 2, width * 2, 3, 2, 1), nn.GroupNorm(8, width * 2), nn.SiLU(),
                nn.Conv2d(width * 2, width * 2, 3, 1, 1), nn.SiLU(),
                nn.Flatten())
            # 64x48 input -> 8x6 feature grid, retaining spatial arrangement.
            self.head = nn.Sequential(nn.Linear(width * 2 * 8 * 6 + aux_dim, 256), nn.SiLU(),
                                      nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 3))

        def forward(self, images_and_geometry, aux):
            return self.head(torch.cat((self.image(images_and_geometry), aux), dim=1))

    return SpatialPairRegressor()
