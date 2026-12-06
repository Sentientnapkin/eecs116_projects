# d4_e2e: end-to-end learned VIO (no MSCKF), falsification run. Venv: venv-teacher. GPU 7. No wasm built.
1. `python val_gt.py` -> val_gt.npz (GT poses at anchors, val90 82 flights, phases 0/2)
2. `python pack.py` -> train1000.npz (1000 flights, seed 0 shuffle of gen3/agents/net/cache/train, nested first-250 = train250_ids.txt), val90.npz (frames 2x2-avg to 64x48)
   leak_check train1000_ids.txt --exclude eecs116_vio/stage3/ids_excl_nb_twin.txt -> "1000 flights, 0 twin flights clean"
3. `python fetch_gt.py 8` -> gt/<id>.npz (GT poses of the 1000 train flights; HF TRAIN split only)
4. `run_all.sh` -> `e2e.py --name n250 --flights 250 --iters 8000`, `--name n1000 --flights 1000 --iters 8000` (seed 0); logs n250.log n1000.log;
   val90 results d4_n250/d4_n1000 in gen3/evals; per-flight d4_e2e/*_val90_all.json. Score: `python wscore.py d4_n250 d4_n1000`.
Caveat: asset-disjointness of train vs val90 only by split (train_meta has no asset ids); val90 was never used for selection (last checkpoint).
Initial attitude = GT (optimistic). Attitude = 200 Hz gyro integral (cache Rcum) + net bias residual; yaw drifts.
