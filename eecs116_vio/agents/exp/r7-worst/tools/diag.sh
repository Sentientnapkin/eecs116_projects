source ~/.venv/bin/activate; cd /tmp
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst
python -I $H/tools/diag.py $H/diag_r5kc.json 2 ~/data/agents/r5v_tw ~/data/agents/r5v_h52 ~/data/agents/r5v_hard > $H/diag.log 2>&1
tail -2 $H/diag.log
