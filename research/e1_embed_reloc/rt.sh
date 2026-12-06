cd /data/backups/rganapa/Sebastian/eecs116_projects/research/e1_embed_reloc
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf
CUDA_VISIBLE_DEVICES=0 /data/backups/rganapa/Sebastian/venv-teacher/bin/python train_g.py 64 v0 6000 > logs/train_v0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 /data/backups/rganapa/Sebastian/venv-teacher/bin/python train_g.py 32 v0d32 6000 > logs/train_v0d32.log 2>&1 &
wait
