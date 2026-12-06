# Actual-clone K5 fusion diagnostic

Development diagnostic only: one 1,200-frame flight per environment, full unaligned ATE. Dense epoch-74 predictions and interpolated ground truth are frozen; no inference, training, new confirmation, or production deployment. Each arm greedily schedules five frames after a clone actually added by vision, nonoverlapping, requiring a unique surviving exact-timestamp anchor. All feedback, vision, and adaptive clones remain live. This is a shared scheduling policy, not a fixed-history comparison: warehouse off and CNN share only 14/196 anchor-endpoint frame pairs, versus room 150/150. Updates are relative anchor-body displacement factors, isotropic variance 0.0064 m², chi-square gate 11.345.

Post-vision below means immediately after `vision(frame)` completes including visual update and any oldest-clone marginalization, but **before** the `NET_SLICE` neural microsteps and conditional post-vision `lc_step` of the A2 velocity network. Earlier propagation, IMU measurements and any pre-vision `lc_step` have happened. The separate post-A2 placement is after those microsteps and conditional `lc_step`, before output; monitor and hardening follow. The names refer to the A2 velocity network, distinct from the disabled `TC_SPD` speed prior. Pre-vision placement is after the pre-vision steps and before `vision`. Anchors lost in vision are missing for post-vision; counts in JSON include all scheduled candidates and statuses.

| Flight, placement | Off | Interpolated GT | CNN | Zero innovation | Reversed CNN |
|---|---:|---:|---:|---:|---:|
| Warehouse, pre-vision | 1.962 | 1.191 | 0.685 | 1.919 | 6.750 |
| Warehouse, post-vision, before A2 | 1.962 | 1.340 | 0.625 | 2.400 | 6.363 |
| Warehouse, after A2 | 1.962 | 1.314 | 0.929 | 1.823 | 2.505 |
| Room, post-vision, before A2 | 0.143 | 0.132 | 0.173 | 0.251 | 0.168 |
| Forest, post-vision, before A2 | 0.303 | 0.419 | 0.427 | see JSON |

In the before-A2 post-vision experiment, warehouse off had 196 eligible, oracle 197/197, CNN 196/196, zero 196/196 and sign 188/188 accepted. Room had 150 eligible with CNN 149 accepted; forest oracle and CNN had 198/198. Full event and status lists are in each `runs/<flight>-<placement>/result.json`. No forced fixed timestamps or fixed prior is claimed. The corresponding shadow work addresses matched-prior behavior.

| Before-A2 post-vision control, 8 seeds 741–748 | Warehouse median [min, max] m; # beating CNN | Room median [min, max] m; # beating CNN |
|---|---|---|
| GT + independent calibrated Gaussian | 0.962 [0.529, 1.301]; 2/8 | 0.176 [0.148, 0.211]; 4/8 |
| GT + correlated calibrated Gaussian | 1.158 [0.772, 1.760]; 0/8 | 0.190 [0.149, 0.300]; 3/8 |
| Random direction at current prediction, CNN-matched innovation magnitude | 2.132 [0.943, 2.571]; 0/8 | 0.197 [0.149, 0.224]; 2/8 |

After A2, warehouse 8-seed controls were: independent noisy oracle median 0.864 m [0.394, 1.101], 4/8 below CNN; correlated noisy oracle 0.930 [0.726, 1.375], 4/8 below; randomized direction 1.704 [0.905, 2.662], 1/8 below CNN.

Noisy oracles retain truth and are not information-free. For the random arm each candidate receives an independently sampled uniform direction, but its magnitude is the norm of the CNN innovation at that arm's current state; this norm can itself contain information. Zero innovation still contracts covariance. Reverse uses the negative CNN innovation. For the noisy oracle, zero-mean Gaussian covariance is the frozen CAL24 full residual covariance: [[0.00299923,0.00032279,-0.00013135],[0.00032279,0.00238715,-0.00023673],[-0.00013135,-0.00023673,0.00177487]] m². Correlation is scalar stationary AR(1), calibrated rho=0.548216 over adjacent nonoverlapping K5 pairs (5,712 CAL24 pairs); the per-frame coefficient is rho^(1/5), so five-frame separation gives rho, and longer actual gaps decay further. It is a simplified temporal model, not full measured autocorrelation. The actual filter factor remains isotropic 0.0064 m² across arms.

The cached-prediction WASM replay is a host-side measurement-injection experiment. It does not charge CNN inference or prove production feasibility. For warehouse CNN the evaluator reports 1,200 completed frames, p99 3.204 million and maximum 3.603 million WASM fuel/frame, using an evaluator step allowance of 20 billion; this is not an end-to-end production fuel measurement. No hidden data or submissions were used.

Reproduce from repo root, using at most two concurrent single-thread jobs (the source is rebuilt per arm and results are written incrementally):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 3600 /data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/k5_causal_cycle/fusion/replay.py --flight s3v3va-wa-9300313
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 3600 /data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/k5_causal_cycle/fusion/replay.py --flight s3v3va-ro-9300030
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 900 /data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/k5_causal_cycle/fusion/replay.py --placement pre --seeds ''
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 3600 /data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/k5_causal_cycle/fusion/replay.py --placement post_a2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 900 /data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/k5_causal_cycle/fusion/replay.py --flight s3v3va-fo-9300485 --seeds ''
```

These are closed-loop diagnostics, not a population estimate. The observed warehouse improvement exceeds the tested random-direction controls but not all noisy truth-containing oracles, and does not generalize to these room and forest examples. Matched-timestamp/fixed-history rollouts, after-A2 stochastic comparisons beyond warehouse, cheap-motion source injection and broad flight screening remain necessary; no deployment conclusion follows.
