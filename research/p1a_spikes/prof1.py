import sys,os
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/r12/tools')
import prof
os.makedirs(sys.argv[2],exist_ok=True)
print(prof.run((os.path.realpath(sys.argv[1]),sys.argv[2],sys.argv[3])),flush=True)
