cd /data/backups/rganapa/Sebastian/eecs116_projects/research/e1_embed_reloc
export TMPDIR=/tmp
CUDA_VISIBLE_DEVICES=2 /data/backups/rganapa/Sebastian/venv-teacher/bin/python bench_e1.py g_$1.pt $2 $1 > logs/bench_$1.log 2>&1
