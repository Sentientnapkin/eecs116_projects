# paradigm_diag shared brief (2026-12-01)
Rules: token-light (detached resumable scripts, one long until-loop ≥10 min, read summaries only, short replies). TMPDIR=/tmp,
HF_HOME=HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf, DataLoader num_workers=0 (_safe_workers), never raw/test/ or
confirm_manifest.json, no submissions, no git commits. CPU ≤8 eval workers (wait while load >170); GPUs: only 3,5,6,7 (never 0,1,2,4).
Every probe appends ONE row to research/paradigm_diag/leaderboard.json (use a file lock or write leaderboard_<agent>.json and merge):
{name, stage, sensor_rmse (m/s or px, overall/R/F/W), corr_vs_A2, scaling [(flights, rmse)], projected_ate, closed_loop_val90_ate (3-run mean,
R/F/W), peak_fuel, notes}.
Baseline: snace_vsc ("Final Project"/classical_vio/snace_vsc/solution.c) val90 (82 flights) 0.5334 m (R 0.280 F 0.700 W 0.552), A2 off 0.567,
local peak 4.03M. Efficient variants: research/final_accum/best/snace_vsc_fc{,2}.c (bit-exact kernel fuel cuts). Build/eval recipes:
research/final_accum/ (mk2.py, run_all*.sh), research/adaptive_trust/ (switch pattern), research/snace_residual_motion/ (val90 pool,
closed_loop_val90.py, instrumentation, health_v3 shards, dataset tools for viobench-stage3).
SCORE (exact, live baselines): research/final_accum/score_live.py gain(peak, ate_server); server ≈ local val90 × 0.733. Accuracy dominates:
0.340 m @ 5.9M = 2.23 (best so far), 0.30 @ 6M = 2.70.
PRIOR EVIDENCE — do not redo, cite and only fill gaps on snace_vsc/val90:
- gen3/research/i3/REPORT.md: oracle harness on an older baseline (120 flights): true velocity every 0.5 s → 0.655→0.216; needs σ≤0.2 m/s,
  latency ≤2 frames (8 frames kills the gain); rate curve at σ 0.1; depth/gravity/rel-translation curves; perfect correspondences only
  −0.05 m; yaw over-confident (rms 0.079 vs σ 0.035). Reuse its injection code (research/i3/tools, OR=1 switch pattern).
- gen3/research/i6/REPORT.md: input ablations — IMU-only velocity net 1.06 m/s vs 0.35 with images; gyro derotation essential.
- gen3/research/n1, n2, n3: IMU + small net INS without vision: 4–4.7 m. Team "low fuel mlp" (gyro+MLP) 8.4–12 m on server.
- gen3/agents/netv2/NOTES.md + gen3/agents/smallnet/NOTES.md: data-scaling curves for the velocity nets (90→9.7k flights:
  0.38→0.296 m/s big net; small A2 0.350→0.328); bigger nets lose in-filter due to latency.
- research/forensics/REPORT.md: error = horizontal random walk, scale 0.998, magnitude predictable / sign not; A2 unbiased.
- research/startup_room, research/adaptive_trust: startup fixes and NIS-based noise inflation give nothing.
- snace_vsc already self-calibrates pixel noise (σ=max(0.6 px, residual)), measured KLT noise 0.3–0.45 px.
