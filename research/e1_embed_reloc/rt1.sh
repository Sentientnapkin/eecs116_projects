cd /data/backups/rganapa/Sebastian/eecs116_projects/research/e1_embed_reloc
export TMPDIR=/tmp; PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
POSD=0.3 POSA=15 NEGD=0.7 NEGC=0.87 CUDA_VISIBLE_DEVICES=0 $PY train_g.py 64 v1 8000 > logs/train_v1.log 2>&1
CUDA_VISIBLE_DEVICES=2 $PY bench_e1.py g_v1.pt 64 v1 > logs/bench_v1.log 2>&1
