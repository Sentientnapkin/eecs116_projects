#!/bin/bash
# run_orb.sh FLIGHT MODE(loop|noloop)
C=/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling
. $C/ext/env.sh
D=$C/data/$1; TAG=${3:-}; O=$C/out/orb_$2$TAG/$1; mkdir -p $O
[ -f $O/DONE ] && exit 0
[ -f $D/orb.yaml ] || /data/backups/rganapa/Sebastian/venv-cv412/bin/python $C/scripts/mkyaml.py $D > $D/orb.yaml
YAML=$D/orb.yaml; [ "$TAG" = hi ] && { YAML=$D/orb_hi.yaml; sed 's/nFeatures: 1500/nFeatures: 3000/;s/iniThFAST: 20/iniThFAST: 12/;s/minThFAST: 7/minThFAST: 4/' $D/orb.yaml > $YAML; }
[ $2 = noloop ] && export C0_NOLOOP=1
cd $O && timeout 7200 $C/ext/orbslam3/build_c0/mono_inertial_c0 $C/ext/orbslam3/Vocabulary/ORBvoc.txt $YAML $D $O/run 0 > $O/log.txt 2>&1
[ -f $O/run_final.txt ] && echo ok > $O/DONE
