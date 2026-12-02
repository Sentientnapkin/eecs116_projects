# P2E audit (negative; no candidate wasm)
base = r2_trackage/builds/ta_g7_m3_r0 (src copied to base.c). base_aud.c = base + AUD_GRID=1 (stderr G/F lines only; no behaviour change).
python3 mk2.py aud "<base flags.txt> AUD_STATS=1 AUD_GRID=1" base_aud.c   # sha 5650c1f0
./run_aud.sh   # evalpool on p0_forensics/pool (60 flights = P0 worst30+median30, none in twin120)
/data/backups/rganapa/Sebastian/venv-teacher/bin/python audit.py   # -> audit.json, table
