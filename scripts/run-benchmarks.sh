#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
result_dir=${RESULT_DIR:-"$repo_dir/results/benchmark"}
jobs=${BUILD_JOBS:-2}
mkdir -p "$result_dir"

make -C "$repo_dir" -j"$jobs"

for batch in 1 2; do
  log="$result_dir/b${batch}-s64.log"
  "$repo_dir/build/verilora-zk-training" "$batch" 64 | tee "$log"
  grep -q 'VERILORA_ZK_TRAINING_ACCEPT' "$log"
done

echo "benchmark runs accepted; logs: $result_dir"
