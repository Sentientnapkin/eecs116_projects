# Probe B run log
Env: venv-teacher python, CUDA_VISIBLE_DEVICES=5, OMP_NUM_THREADS=3. Data: gen3/agents/net/cache (train 9,682 / val 749), nested random subsets (seed 0, twin ids excluded, leak_check clean) in lists/train{100,500,2000}.txt.
1. subsets: shuffled train_meta ids minus eecs116_vio/stage3/ids_excl_nb_twin.txt, random.Random(0); leak_check.py on each: 0 twins.
2. ./run_all.sh  (lvb.py: A2 8,16,24,32 pre=lo with/without IMU branch, offsets -2..3, 40/80/120 ep) -> runs/n{100,500,2000}
3. ./run_causal.sh (--offs=-4,-3,-2,-1,0,1 --only_imu 1) -> runs/c{500,2000}
No wasm built (gate not met).
