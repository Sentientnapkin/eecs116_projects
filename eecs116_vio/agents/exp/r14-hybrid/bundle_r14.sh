#!/bin/bash
# bundle_r14.sh TAB_R14.h OUT.wasm [DISPATCH_DEFS]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R12_DIR="$(cd "$SCRIPT_DIR/../r12-dispatch" && pwd)"
R11_DIR="$(cd "$SCRIPT_DIR/../r11-fingerprint" && pwd)"
SEB="${SEB_ROOT:-/data/backups/rganapa/Sebastian}"
CLANG="$SEB/tmp/viobench-toolchain/wasi-sdk/bin/clang"
SYSROOT="$SEB/tmp/viobench-toolchain/wasi-sdk/share/wasi-sysroot"
NAT="$SEB/baselines/viobench-e173f4a/viobench/solution/runtime/native"
SPEC="${SPEC:-$SCRIPT_DIR/spec_r14.txt}"
OBJ_DIR="${OBJ_DIR:-$SEB/tmp/r14_objs}"
TABH="$(realpath "$1")"
OUT="$(realpath -m "$2")"
DD="${3:-}"

mkdir -p "$OBJ_DIR"
objs=""
while IFS='|' read -r k src fl; do
  [ -z "$k" ] && continue
  case "$k" in \#*) continue;; esac
  obj="$OBJ_DIR/v${k}.o"
  # Reuse precompiled 0..6 Track-3 objects if flags match
  if [ "$k" -le 6 ] && [ -f "$SEB/tmp/r13g_t3_objs/v${k}.o" ] && [ ! -f "$obj" ]; then
    cp -p "$SEB/tmp/r13g_t3_objs/v${k}.o" "$obj"
  fi
  if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
    DF=""; SH=""; prev=""
    for t in $fl; do
      if [ "$prev" = "-mllvm" ]; then SH="$SH -mllvm $t"; prev=""; continue; fi
      if [ "$t" = "-mllvm" ]; then prev=-mllvm; continue; fi
      case "$t" in -*) DF="$DF $t";; *) DF="$DF -D$t";; esac
    done
    R="-Dinit=v${k}_init -Dstep=v${k}_step -Dalloc=v${k}_alloc -Dabi_version=v${k}_abi_version -Dframe_width=v${k}_frame_width"
    "$CLANG" --target=wasm32-wasip1 --sysroot="$SYSROOT" -I"$NAT" -O3 -DNDEBUG -O2 -msimd128 -O3 $DF $SH \
      -include "$R12_DIR/bundle/vabi.h" $R -c "$src" -o "$obj"
  fi
  objs="$objs $obj"
done < <(tr -d '\r' < "$SPEC")

TMPB="$(mktemp -d "$SEB/tmp/r14b.XXXX")"
trap 'rm -rf "$TMPB"' EXIT
cp "$TABH" "$TMPB/tab_r14.h"
"$CLANG" --target=wasm32-wasip1 --sysroot="$SYSROOT" -I"$NAT" -I"$TMPB" -I"$R11_DIR" -O3 -DNDEBUG -O2 -msimd128 -O3 $DD \
  -c "$SCRIPT_DIR/dispatch_r14.c" -o "$TMPB/d.o"
"$CLANG" --target=wasm32-wasip1 --sysroot="$SYSROOT" -O3 -DNDEBUG -mexec-model=reactor \
  -Wl,--initial-memory="${MEM:-67108864}" -Wl,--strip-debug "$TMPB/d.o" $objs -o "$OUT" -lm
sha256sum "$OUT" | cut -c1-16
ls -l "$OUT" | awk '{print "bytes:", $5}'
