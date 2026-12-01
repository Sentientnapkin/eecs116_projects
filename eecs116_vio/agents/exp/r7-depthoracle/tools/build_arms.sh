#!/bin/bash
# build_arms.sh : reference (ODEP=0) + oracle arms, each followed by viobench check
set -e
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-depthoracle
source ~/.venv/bin/activate
b() { echo "== $1: $2"; bash $H/mk.sh $H/$1.wasm "$2"; viobench check $H/$1.wasm | tail -1; }
for a in "$@"; do
  case $a in
    ref)        b ref "" ;;
    iid10)      b iid10 "-DODEP=1 -DODEP_SD=0.10 -DODEP_IID=0.10" ;;
    iid20)      b iid20 "-DODEP=1 -DODEP_SD=0.20 -DODEP_IID=0.20" ;;
    shared20)   b shared20 "-DODEP=1 -DODEP_SD=0.20 -DODEP_IID=0.05 -DODEP_SH=0.20" ;;
    perframe15) b perframe15 "-DODEP=1 -DODEP_SD=0.18 -DODEP_IID=0.10 -DODEP_PF=0.15" ;;
    shared20cal)   b shared20cal "-DODEP=1 -DODEP_SD=0.20 -DODEP_IID=0.05 -DODEP_SH=0.20 -DODEP_CAL=1" ;;
    perframe15cal) b perframe15cal "-DODEP=1 -DODEP_SD=0.18 -DODEP_IID=0.10 -DODEP_PF=0.15 -DODEP_CAL=1" ;;
    rel10)      b rel10 "-DODEP=1 -DODEP_REL=1 -DODEP_SD=0.10 -DODEP_IID=0.10 -DODEP_PF=0.5 -DODEP_VB=0.25 -DODEP_DGATE=0.3" ;;
    relcnn)     b relcnn "-DODEP=1 -DODEP_REL=1 -DODEP_SD=0.20 -DODEP_SCN=1 -DODEP_OUTP=0.10 -DODEP_OUTK=5 -DODEP_PF=0.5 -DODEP_SH=0.17 -DODEP_VB=0.2789 -DODEP_DGATE=0.6" ;;
    relcnn_s5)  b relcnn_s5 "-DODEP=1 -DODEP_REL=1 -DODEP_SD=0.20 -DODEP_SCN=1 -DODEP_OUTP=0.10 -DODEP_OUTK=5 -DODEP_PF=0.5 -DODEP_SH=0.17 -DODEP_VB=0.2789 -DODEP_DGATE=0.6 -DODEP_EVERY=5" ;;
    relcnn_wa)  b relcnn_wa "-DODEP=1 -DODEP_REL=1 -DODEP_SD=0.20 -DODEP_SCN=1 -DODEP_OUTP=0.10 -DODEP_OUTK=5 -DODEP_PF=0.5 -DODEP_SH=0.17 -DODEP_VB=0.2789 -DODEP_DGATE=0.6 -DODEP_WAONLY=1" ;;
    rel10_n2)   b rel10_n2 "-DODEP=1 -DODEP_REL=1 -DODEP_SD=0.10 -DODEP_IID=0.10 -DODEP_PF=0.5 -DODEP_VB=0.25 -DODEP_DGATE=0.3 -DODEP_NMIN=2" ;;
    relcnn_n2)  b relcnn_n2 "-DODEP=1 -DODEP_REL=1 -DODEP_SD=0.20 -DODEP_SCN=1 -DODEP_OUTP=0.10 -DODEP_OUTK=5 -DODEP_PF=0.5 -DODEP_SH=0.17 -DODEP_VB=0.2789 -DODEP_DGATE=0.6 -DODEP_NMIN=2" ;;
  esac
done
