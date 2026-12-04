source ~/.venv/bin/activate
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r9-realprobe2
V=/mnt/c/Users/alexa/AppData/Local/Temp/claude/24df673cbfed4a36/33e00014-21a3-4165-bac7-59261be3637b/scratchpad/ver
WS=ws_r9_ver bash $H/build.sh release 2>&1 | tail -4
D=~/data/vertest
python $V/mk.py $D
for n in v_683_lag12 v_2400_lag12; do mkdir -p ~/verout/$n; cd ~/verout/$n; /usr/bin/time -f "wall %e" -o wall.txt viobench evaluate ~/ws_r9_ver/r9_release.wasm $D/$n.zip 2>&1 | tail -4; cat wall.txt; done
ls ~/verout/*/*/
