#!/bin/bash
# Run 9 past submissions on the 24 real_rig hybrid episodes (3 at a time); reports in ~/r14cal/<tag>/
source ~/.venv/bin/activate
E=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio
declare -A W=(
 [base]=$E/agents/exp/r10-realgate/hf/fc2_ta0_g38d100.wasm [s1b149]=$E/agents/exp/r12-dispatch/v_s1b149.wasm
 [r10]=$E/submissions/r10_realgate.wasm [g5]=$E/agents/exp/r12-dispatch/v_g5.wasm [tg7]=$E/agents/exp/r12-dispatch/v_tg7.wasm
 [fsp10]=$E/agents/exp/r12-dispatch/v_fsp10.wasm [govb56]=$E/agents/exp/r12-dispatch/v_govb56.wasm
 [vsc]=$E/submissions/r4_vscexact.wasm [r1]=$E/agents/exp/r1-fuelexact/r1-fuelexact.wasm)
EPS=$(ls ~/data/hybrid_v2/real_rig/*.zip)
run() { mkdir -p ~/r14cal/$1 && cd ~/r14cal/$1 && [ -f done ] || { viobench evaluate ${W[$1]} $EPS > log.txt 2>&1 && touch done; }; echo "$1: $(tail -1 log.txt)"; }
export -f run; export EPS
for t in "${!W[@]}"; do echo $t; done | xargs -P 3 -I{} bash -c "$(declare -p W); $(declare -f run); run {}"
