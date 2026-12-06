#!/usr/bin/env bash
# Sequential bounded runs on a shared locked slot. Use a frozen, audited manifest.
set -euo pipefail
if (( $# < 2 )); then echo "usage: $0 MANIFEST OUTPUT_DIR [EPOCHS]" >&2; exit 2; fi
manifest=$(realpath "$1")
out=$(realpath -m "$2")
epochs=${3:-5}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
python_bin=${PILOT_PYTHON:-/home/rganapa/miniforge3/envs/vjepa2/bin/python}
for kind in mlp mixture filter_adaptation; do
  target="$out/$kind"
  resume=()
  if [[ -f "$target/checkpoint.pt" ]]; then resume=(--resume); fi
  bash "$root/gpu_slot.sh" 3 0 -- "$python_bin" "$root/learning/train.py" \
    --manifest "$manifest" --model-file "$here/models.py" --kind "$kind" \
    --out "$target" --epochs "$epochs" --sequence-length 80 --batch-size 8 \
    --workers 0 --device cuda "${resume[@]}"
done
