cd /data/backups/rganapa/Sebastian/eecs116_projects/research/l2_direct_reloc
/data/backups/rganapa/Sebastian/venv-teacher/bin/python bench.py raw x b_acc_f > logs/c1.log 2>&1
SPARSE=1 /data/backups/rganapa/Sebastian/venv-teacher/bin/python bench.py raw x b_accsp_f > logs/c2.log 2>&1
INIT=gt10 /data/backups/rganapa/Sebastian/venv-teacher/bin/python bench.py raw x b_acc_g > logs/c3.log 2>&1
INIT=gt10 SPARSE=1 /data/backups/rganapa/Sebastian/venv-teacher/bin/python bench.py raw x b_accsp_g > logs/c4.log 2>&1
SPARSE=1 /data/backups/rganapa/Sebastian/venv-teacher/bin/python bench.py learned enc_Lnear.pt b_Laccsp_f > logs/c5.log 2>&1
touch res/runb.done
