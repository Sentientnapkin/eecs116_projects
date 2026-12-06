#!/usr/bin/env bash
# Admit pilot training on a shared GPU only with sufficient measured VRAM headroom.
set -euo pipefail
if (( $# < 4 )) || [[ "$3" != -- ]]; then
  echo "Usage: bash gpu_slot.sh GPU SLOT -- command [args...]" >&2
  exit 2
fi
gpu=$1
slot=$2
if [[ ! "$gpu" =~ ^[0-7]$ ]] || [[ "$slot" != 0 && "$slot" != 1 ]]; then
  echo "Pilot pool uses GPU 0–7 and slot 0 or 1" >&2
  exit 2
fi
shift 3
# Serialize our admissions per GPU so two pilots cannot both count the same headroom.
lock="/tmp/snace-residual-motion-$(id -u)-gpu${gpu}.lock"
exec 9>"$lock"
flock -w 900 9
cap_mib=${PILOT_GPU_CAP_MIB:-66560}
reserve_mib=${PILOT_GPU_RESERVE_MIB:-8192}
deadline=$((SECONDS + 900))
while :; do
  mem=$(nvidia-smi -i "$gpu" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
  IFS=',' read -r used total <<< "$mem"
  if (( used + reserve_mib <= cap_mib && used + reserve_mib <= total )); then
    printf 'GPU %s: %s MiB used, %s MiB pilot headroom, %s MiB cap\n' "$gpu" "$used" "$reserve_mib" "$cap_mib" >&2
    break
  fi
  if (( SECONDS >= deadline )); then
    echo "GPU $gpu did not have the configured headroom within 900 seconds" >&2
    exit 3
  fi
  sleep 15
done
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "$@"
