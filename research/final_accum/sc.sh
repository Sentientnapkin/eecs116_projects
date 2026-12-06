#!/bin/bash
# sc.sh pool names... : summary + live score (peak*0.95, ATE*0.391/0.5334)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
P=$1; shift
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B - "$P" "$@" <<'PY'
import sys; sys.argv=sys.argv; sys.path.insert(0,'.')
import sumry, score_live as s
pool=sys.argv[1]
for n in sys.argv[2:]:
    R,pk,mf=sumry.load(n,pool); a=[r['ate'] for r in R.values()]; m=sum(a)/len(a)
    print(f"{n:10s} n{len(a)} ate {m:.4f} peak {pk:.3f} meanfuel {mf:.2f} score {s.gain(pk*0.95e6, m*0.391/0.5334):.2f}")
PY
