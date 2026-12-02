# L1 yaw CNN - v0 report (offline only; v1/v2 not run: no physical signal)
Data: cache of 64x48 gray frames + gyro-integrated (LS-bias-corrected) and GT camera rotations. Train = val749_p2a minus val90 minus p0b pool (618 train + 40 inner-val flights); eval val90 (82) and p0b forest pool (39). No raw/test. Cache: /data/backups/rganapa/Sebastian/tmp/l1cache. Code: prep.py, l1lib.py, train.py.
Model: DW-separable CNN, 427k MACs (also 1.7M/3M ablations), 3-ch input [I_t, warped I_{t-k}, diff], outputs 3D residual rotvec (cam-t frame) + 3 log-var; yaw = projection on world-up. Label = true residual vs gyro-integrated; synthetic yaw drift U(+-S deg) + 0.4 deg tilt, 20% un-augmented.
Natural gyro residual over k=15-30 (0.75-1.5 s): 0.18 deg yaw RMS (0.34 deg 3D) -- ~0.1-0.2 px at 64x48. True rotation 15 deg/s median.
## val90 yaw RMSE (deg), net / gyro-only
| run | cfg | aug (S) all / fo / ro / wa | natural (no injected drift) all |
| v0a 60k | 427k MAC, k15-30, S3 | 1.50/1.29/1.72/1.51 vs 1.79 | 0.57 vs 0.18 |
| v0b 200k | same | 1.47 vs 1.79 | 0.58 vs 0.18 |
| v0c 100k | 1.7M MAC | 1.39 vs 1.79 | 0.58 vs 0.18 |
| v0f 150k | 3M MAC | 1.43 vs 1.79 | 0.57 vs 0.18 |
| v0d 100k | k5-10 (parallax small) | 1.03 vs 1.79 | 0.53 vs 0.15 |
| v0e 100k | S1.5 | 0.87 vs 0.97 | 0.31 vs 0.18 |
p0b Forest (aug S3): v0a 1.34, v0c 1.20, v0d 0.75 vs 1.79. Bias ~0 (|b|<0.06 deg). Calibration: z2 mean 1.1-1.4 under aug (slightly overconfident), 0.1-0.7 on natural residuals (underconfident; sigma ~1.2-1.5 deg predicted).
## Conclusion
Net only detects drifts >~1 deg (cuts error 16-45% on injected 1.8 deg RMS drift, generalizes Forest/Warehouse/Room, bias-free) but is 2-3x WORSE than the raw gyro on natural 0.18 deg residuals; its predicted sigma (>=1.2 deg) is far above gyro error, so an EKF update would carry ~zero information. Scaling capacity 7x and steps 3x gives no change; shorter k helps only by reducing parallax, which defeats the k=15-30 purpose. Resolution/parallax-limited, not capacity-limited. Per protocol (no v0 physical signal after debugging) -> killed; v1 filter injection and v2 export not built. Remaining yaw info is likely only via far/infinity points (P4).
