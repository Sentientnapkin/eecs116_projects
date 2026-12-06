#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
F="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6"
: > logs/G_cfg.txt
for b in "hA|CW_MODE=2 CW_W=50 CW_L=25" "hB|CW_MODE=1 CW_W=25 CW_L=30" "hD|DETECT_MIN_SCORE=100"; do
 n=${b%%|*}; d=${b#*|}
 echo "${n}p|$d CW_PRIO=1" >> logs/G_cfg.txt
 echo "${n}i13|$d CW_INFL_ON=1 CW_INFL=1.3" >> logs/G_cfg.txt
 echo "${n}i16|$d CW_INFL_ON=1 CW_INFL=1.6" >> logs/G_cfg.txt
 echo "${n}pi13|$d CW_PRIO=1 CW_INFL_ON=1 CW_INFL=1.3" >> logs/G_cfg.txt
done
cat logs/G_cfg.txt | xargs -P 8 -I{} bash -c 'c="{}"; bash bld.sh ${c%%|*} srcs/cw.c "'"$F"' ${c#*|}" > logs/bG_${c%%|*}.log 2>&1'
cut -d'|' -f1 logs/G_cfg.txt > logs/G_names.txt
touch logs/G_builds.done
bash runF.sh v3_72 $(cat logs/G_names.txt)
bash runF.sh val749 cw1w25l30 cw2w50l25 cw2w100l25 cw1w100l25 gd55 gd46 gb46 cst1w100l25 cst1w100l30 cst2w100l25 cst2w100l30 cst1w50l25
touch logs/G.done
