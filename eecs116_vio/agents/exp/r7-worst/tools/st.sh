source ~/.venv/bin/activate; cd /tmp
for n in "$@"; do python -I /mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst/tools/st.py $(ls ~/data/agents/r5v_*/$n.npz | head -1) 2 2.6; done
