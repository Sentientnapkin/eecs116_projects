export OMP_NUM_THREADS=1
for cfg in "TRIM=12" "TRIM=18" "TRIM=26" "TRIM=18 KILL0=1" "TRIM=12 KILL0=1"; do
 tag=or2_$(echo $cfg|tr ' =' '__'); /data/backups/rganapa/Sebastian/venv-teacher/bin/python dso.py s3v3va-fo-9300451 $tag 300 ORACLE=1 $cfg >/dev/null &
done; wait; touch done/orc
