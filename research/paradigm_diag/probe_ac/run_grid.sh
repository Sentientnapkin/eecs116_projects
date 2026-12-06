#!/bin/bash
# Probe A grid on GPU 7 (sequential): window x flights, seed 0
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_ac
export CUDA_VISIBLE_DEVICES=7
for n in 384 1500; do for W in 100 200; do
  [ -f res/A_W${W}_n${n}_s0.json ] || $PY train.py --W $W --nfl $n --seed 0 --mse_steps 12000 --nll_steps 8000 > logs/A_W${W}_n${n}_s0.log 2>&1
done; done
echo GRIDDONE > logs/grid.done
