#!/bin/bash
# bundle.sh SPEC TAB.h OUT.wasm [DISPATCH_DEFS] : SPEC lines "k|source.c|flags" (flags in mk.py convention: NAME=v -> -DNAME=v,
# -mllvm pairs, -D/-O tokens as is). Each variant is compiled exactly as the viobench CMake recipe compiles it
# (-O3 -DNDEBUG -O2 -msimd128 -O3 <defs> <-mllvm>), plus -include vabi.h (no exports) and -D renames of its ABI functions to
# vK_*; then dispatch.c and all objects are linked with the recipe's reactor link line.
set -e
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r12-dispatch
WS=$HOME/ws_r12; T=$WS/build/toolchain/wasi-sdk/bin; NAT=$WS/runtime/native
SPEC=$1; TABH=$(realpath $2); OUT=$(realpath -m $3); DD="$4"
B=$(mktemp -d /tmp/r12b.XXXX); objs=""
while IFS='|' read -r k src fl; do
  [ -z "$k" ] && continue; case "$k" in \#*) continue;; esac
  DF=""; SH=""; prev=""
  for t in $fl; do
    if [ "$prev" = "-mllvm" ]; then SH="$SH -mllvm $t"; prev=""; continue; fi
    if [ "$t" = "-mllvm" ]; then prev=-mllvm; continue; fi
    case "$t" in -*) DF="$DF $t";; *) DF="$DF -D$t";; esac
  done
  R="-Dinit=v${k}_init -Dstep=v${k}_step -Dalloc=v${k}_alloc -Dabi_version=v${k}_abi_version -Dframe_width=v${k}_frame_width"
  $T/clang --target=wasm32-wasip1 -I$NAT -O3 -DNDEBUG -O2 -msimd128 -O3 $DF $SH -include $H/bundle/vabi.h $R -c $src -o $B/v$k.o 2> $B/v$k.log || { tail $B/v$k.log; exit 1; }
  objs="$objs $B/v$k.o"
done < <(tr -d '\r' < $SPEC)
mkdir -p $B/inc; cp $TABH $B/inc/tab.h
$T/clang --target=wasm32-wasip1 -I$NAT -I$B/inc -I$H/../r11-fingerprint ${EXTRA_I} -O3 -DNDEBUG -O2 -msimd128 -O3 $DD -c ${DISPATCH:-$H/bundle/dispatch.c} -o $B/d.o
$T/clang --target=wasm32-wasip1 -O3 -DNDEBUG -mexec-model=reactor -Wl,--initial-memory=${MEM:-67108864} -Wl,--strip-debug $B/d.o $objs -o $OUT -lm
rm -rf $B
sha256sum $OUT | cut -c1-16; ls -l $OUT | awk '{print $5}'
