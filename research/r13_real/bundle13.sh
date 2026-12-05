#!/bin/bash
# bundle13.sh SPEC TAB.h OUT.wasm [DISPATCH_DEFS]
set -e
export TMPDIR=/data/backups/rganapa/Sebastian/tmp
ROOT=/data/backups/rganapa/Sebastian/eecs116_projects
T=/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/bin
NAT=/data/backups/rganapa/Sebastian/baselines/viobench-e173f4a/viobench/solution/runtime/native
VABI=$ROOT/eecs116_vio/agents/exp/r12-dispatch/bundle/vabi.h
FPINC=$ROOT/eecs116_vio/agents/exp/r11-fingerprint
DISP=$ROOT/research/r13_real/dispatch13.c

SPEC=$1; TABH=$(realpath "$2"); OUT=$(realpath -m "$3"); DD="$4"
mkdir -p "$(dirname "$OUT")"
B=$(mktemp -d "$TMPDIR/r13b.XXXXXX")
objs=""
while IFS='|' read -r k src fl; do
  [ -z "$k" ] && continue
  case "$k" in \#*) continue;; esac
  DF=""; SH=""; prev=""
  for t in $fl; do
    if [ "$prev" = "-mllvm" ]; then SH="$SH -mllvm $t"; prev=""; continue; fi
    if [ "$t" = "-mllvm" ]; then prev=-mllvm; continue; fi
    case "$t" in -*) DF="$DF $t";; *) DF="$DF -D$t";; esac
  done
  R="-Dinit=v${k}_init -Dstep=v${k}_step -Dalloc=v${k}_alloc -Dabi_version=v${k}_abi_version -Dframe_width=v${k}_frame_width"
  "$T/clang" --target=wasm32-wasip1 -I"$NAT" -O3 -DNDEBUG -O2 -msimd128 -O3 $DF $SH -include "$VABI" $R -c "$src" -o "$B/v$k.o" 2> "$B/v$k.log" || { tail -n 30 "$B/v$k.log"; rm -rf "$B"; exit 1; }
  objs="$objs $B/v$k.o"
done < <(tr -d '\r' < "$SPEC")
mkdir -p "$B/inc"
cp "$TABH" "$B/inc/tab.h"
"$T/clang" --target=wasm32-wasip1 -I"$NAT" -I"$B/inc" -I"$FPINC" -O3 -DNDEBUG -O2 -msimd128 -O3 $DD -c "$DISP" -o "$B/d.o"
"$T/clang" --target=wasm32-wasip1 -O3 -DNDEBUG -mexec-model=reactor -Wl,--initial-memory=${MEM:-67108864} -Wl,--strip-debug "$B/d.o" $objs -o "$OUT" -lm
rm -rf "$B"
sha256sum "$OUT" | cut -c1-16
ls -l "$OUT" | awk '{print $5}'
