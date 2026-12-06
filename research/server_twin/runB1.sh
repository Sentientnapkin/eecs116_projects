#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
R=/data/backups/rganapa/Sebastian/eecs116_projects/research
F="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1"
V1="VVP_DEFER=1 VVP_DEFER2=1"
cfg=("vd0|srcs/tav.c|$F VVP_DEFER=0 GOV_B=4.0e6 TA_MODE=0"
"a13|srcs/tav.c|$F $V1 GOV_B=4.0e6 TA_MODE=4 TA_A0=1.3"
"a16|srcs/tav.c|$F $V1 GOV_B=4.0e6 TA_MODE=4 TA_A0=1.6"
"a20|srcs/tav.c|$F $V1 GOV_B=4.0e6 TA_MODE=4 TA_A0=2.0"
"gb36|srcs/tav.c|$F $V1 GOV_B=3.6e6 TA_MODE=0"
"gb32|srcs/tav.c|$F $V1 GOV_B=3.2e6 TA_MODE=0"
"rc100|srcs/tav.c|$F $V1 GOV_B=4.0e6 TA_MODE=0 P1A_ROWCAP=100"
"rc70|srcs/tav.c|$F $V1 GOV_B=4.0e6 TA_MODE=0 P1A_ROWCAP=70")
printf '%s\n' "${cfg[@]}" | xargs -P 8 -I{} bash -c 'c="{}"; n=${c%%|*}; r=${c#*|}; src=${r%%|*}; d=${r#*|}; bash bld.sh $n $src "$d" > logs/bB_$n.log 2>&1'
touch logs/B1.done
