#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
result_dir=${RESULT_DIR:-"$repo_dir/results/tamper"}
jobs=${BUILD_JOBS:-2}
mkdir -p "$result_dir"
make -C "$repo_dir" -j"$jobs"

run_reject() {
  local name=$1
  shift
  local log="$result_dir/$name.log"
  set +e
  env "$@" "$repo_dir/build/verilora-zk-training" 1 64 >"$log" 2>&1
  local rc=$?
  set -e
  if [[ $rc -ne 2 ]] || ! grep -q 'VERILORA_ZK_TRAINING_REJECT' "$log"; then
    echo "tamper test failed: $name (rc=$rc)" >&2
    exit 1
  fi
  echo "$name: rejected"
}

run_reject full-output VERILORA_FULL_TAMPER=1
run_reject rms-forward VERILORA_NONLINEAR_TAMPER=rms-forward
run_reject silu-hadamard VERILORA_NONLINEAR_TAMPER=silu-hadamard
run_reject update VERILORA_UPDATE_TAMPER=1
run_reject gradient-a-commitment VERILORA_COMMITMENT_TAMPER=gradient-a
run_reject weight-a-next-commitment VERILORA_COMMITMENT_TAMPER=weight-a-next

echo "all tamper cases rejected; logs: $result_dir"
