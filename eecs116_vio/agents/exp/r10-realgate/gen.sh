#!/bin/bash
# gen.sh OUTDIR SEED [--stress] : the 24 proxy episodes of mkeps3.py, 3 processes (run under agents/heavy.sh)
source ~/.venv/bin/activate; cd ~
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r10-realgate
names=$(python -c "import sys; sys.argv=['x']; sys.path.insert(0,'$H'); import mkeps3; print(' '.join(mkeps3.plan_stress($2) if '$3' else mkeps3.plan($2)))")
i=0; for n in $names; do L[$((i%3))]="${L[$((i%3))]},$n"; i=$((i+1)); done
for k in 0 1 2; do mkdir -p $1/p$k; python $H/mkeps3.py $1/p$k --seed $2 $3 --only ${L[$k]#,} & done; wait
mv $1/p*/*.zip $1/; for k in 0 1 2; do mv $1/p$k/truth.json $1/truth_p$k.json; rmdir $1/p$k; done
ls $1/*.zip | wc -l
