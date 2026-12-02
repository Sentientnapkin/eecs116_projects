P0B forest oracles (diagnostic only). Base = fc2_trackage_g7 (r2_trackage/builds/ta_g7_m3_r0/src/solution.c -> base_g7.c; OR=0 build sha 092c404d = original).
1. pool: 13 worst forest of val749 (p0_forensics/selected.json) + 30 val90 forest (39 unique flights) symlinked in pool/ (pool_ids.json). No test split.
2. GT side table (poses, vel, LS biases): venv-teacher python ../paradigm_diag/stage1/gen_tab.py $PWD/data $PWD/pool
3. harness: python3 mk_p0b.py base_g7.c src_or.c  (or_block3.c: OR_BG_ON/OR_BG sigma, OR_BA_ON/OR_BA, OR_ORI 1 full/2 yaw/3 tilt + OR_ORI_S, OR_PRUNE 1 depth>OR_PRUNE_D / 2 baseline/depth<OR_PRUNE_R)
4. bash queue.sh (builds via mk3.py, evals via gen3/evalpool.py, 8 workers, res/NAME.json); python summ.py -> table. stale_invalid/ = first run where flags were not applied (discarded).
