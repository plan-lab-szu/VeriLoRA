#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
result_dir=${RESULT_DIR:-"$repo_dir/results/tamper"}
jobs=${BUILD_JOBS:-2}
mkdir -p "$result_dir"
make -C "$repo_dir" -j"$jobs"

honest_log="$result_dir/honest-control.log"
if [[ "${SKIP_HONEST_CONTROL:-0}" != "1" ]]; then
  set +e
  "$repo_dir/build/verilora-zk-training" 1 64 >"$honest_log" 2>&1
  honest_rc=$?
  set -e
  honest_accept_count=$(grep -Ec '^VERILORA_ZK_TRAINING_ACCEPT ' "$honest_log" || true)
  honest_reject_count=$(grep -Ec '^VERILORA_ZK_TRAINING_REJECT ' "$honest_log" || true)
  honest_line=$(grep -Em1 '^VERILORA_ZK_TRAINING_ACCEPT ' "$honest_log" || true)
  honest_digest_tokens=$(printf '%s\n' "$honest_line" | tr ' ' '\n' | grep -E '^transcript_digest=' || true)
  honest_digest_count=$(printf '%s\n' "$honest_digest_tokens" | grep -Ec '^transcript_digest=' || true)
  honest_digest=$(printf '%s\n' "$honest_digest_tokens" | grep -E '^transcript_digest=0x[0-9a-f]{64}$' || true)
  if [[ $honest_rc -ne 0 ]] || [[ $honest_accept_count -ne 1 ]] || \
     [[ $honest_reject_count -ne 0 ]] || [[ $honest_digest_count -ne 1 ]] || \
     [[ -z "$honest_digest" ]]; then
    echo "honest control failed (rc=$honest_rc, accept=$honest_accept_count, reject=$honest_reject_count, digest_count=$honest_digest_count, digest=$honest_digest)" >&2
    cat "$honest_log" >&2
    exit 1
  fi
  echo "honest-control: accepted ($honest_digest)"
else
  rm -f "$honest_log"
fi

run_reject() {
  local name=$1
  local expected=$2
  shift 2
  local log="$result_dir/$name.log"
  set +e
  env "$@" "$repo_dir/build/verilora-zk-training" 1 64 >"$log" 2>&1
  local rc=$?
  set -e
  local accept_count reject_count
  accept_count=$(grep -Ec '^VERILORA_ZK_TRAINING_ACCEPT ' "$log" || true)
  reject_count=$(grep -Ec '^VERILORA_ZK_TRAINING_REJECT ' "$log" || true)
  if [[ $rc -ne 2 ]] || [[ $accept_count -ne 0 ]] || [[ $reject_count -ne 1 ]] || \
     ! grep -Eq "^VERILORA_ZK_TRAINING_REJECT (${expected})$" "$log"; then
    echo "tamper test failed: $name (rc=$rc, accept=$accept_count, reject=$reject_count, expected=$expected)" >&2
    cat "$log" >&2
    exit 1
  fi
  echo "$name: rejected ($(grep -Em1 '^VERILORA_ZK_TRAINING_REJECT ' "$log"))"
}

run_reject full-output 'tampered-output mismatch' VERILORA_FULL_TAMPER=1
run_reject rms-forward 'rms1/output mismatch' VERILORA_NONLINEAR_TAMPER=rms-forward
run_reject silu-hadamard 'silu-hadamard: multi_hadamard_sumchecks: claim != p\(0\) \+ p\(1\)|silu-hadamard/terminal mismatch' VERILORA_NONLINEAR_TAMPER=silu-hadamard
run_reject update 'A-update mismatch' VERILORA_UPDATE_TAMPER=1
run_reject gradient-a-commitment 'dA-opening: multilinear opening rejected' VERILORA_COMMITMENT_TAMPER=gradient-a
run_reject weight-a-next-commitment 'A-next-opening: multilinear opening rejected' VERILORA_COMMITMENT_TAMPER=weight-a-next

echo "all tamper cases rejected; logs: $result_dir"
