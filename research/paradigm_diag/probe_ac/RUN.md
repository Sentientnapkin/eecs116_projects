# probe_ac reproduction (GPU 7, venv-teacher python)
python roster.py                      # roster.json: train384 (v3 roster), train1500 (384 + 1116 balanced extras), val90; asset-disjoint from val90/protected
python extract.py val90 4; python extract.py train1500 8   # HTTP range-reads imu0 + groundtruth csv only (no images); data/{val90,train1500}/*.npz
python att.py val90; python att.py train1500               # causal Mahony tilt filter (filter-attitude stand-in)
./run_grid.sh; ./run_extra.sh                              # Probe A grid (W100/200 x n384/1500, seeds, W400); corr.py per tag
python train.py --W 200 --nfl 1500 --width 64 --tag A_W200_n1500_w64 ...; python corr.py A_W200_n1500_w64
fuel/measure_fuel.py (lerobot python)                      # res/fuel.json
./run_C.sh   (head H_W200_o384 on the 1116 flights not in train384; C.py: ESKF rollout fine-tune on train384, eval val90) ; ./run_small.sh
