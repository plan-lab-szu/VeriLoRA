#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"

required=(
  README.md
  LICENSE
  Makefile
  docs/ZK_TRAINING_SCOPE.md
  src/verilora-zk-training.cu
  src/zk-relations.cu
  src/zk-relations.cuh
  src/zkfc.cu
  src/tlookup.cu
  src/rescaling.cu
  src/commitment.cu
  src/multilinear-opening.cu
  scripts/run-benchmarks.sh
  scripts/run-tamper-tests.sh
)

for path in "${required[@]}"; do
  [[ -f "$path" ]] || { echo "missing release file: $path" >&2; exit 1; }
done

for forbidden in \
  src/t19-prime-cdf-table.cuh \
  src/zkghost-proof.cu \
  src/zkghost-proof.cuh \
  scripts/generate-test-noise.py; do
  [[ ! -e "$forbidden" ]] || {
    echo "excluded component is present: $forbidden" >&2
    exit 1
  }
done

bash -n scripts/*.sh
make -n >/dev/null

if rg -n -i \
  --glob '!check-release.sh' \
  '(VERILORA_GHOST|VERILORA_NOISE|VERILORA_T19|inverse-cdf|box.muller|clip_target|noise_sampler|dp_against_verifier|task[-_ ]?d|\bt5\b|vericert|zkghost)' \
  src Makefile scripts; then
  echo "excluded privacy-training implementation or legacy name found" >&2
  exit 1
fi

if find . -type f \( -name '*.zip' -o -name '*.docx' -o -name '*.pdf' \
  -o -name '.DS_Store' \) -print -quit | grep -q .; then
  echo "forbidden packaged or metadata file found" >&2
  exit 1
fi

if rg -n -I -i --hidden --glob '!.git/**' \
  --glob '!check-release.sh' \
  '(/Users/[^/[:space:]]+/|/home/[^/[:space:]]+/|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})' \
  .; then
  echo "identity-bearing path or email found" >&2
  exit 1
fi

echo "release checks passed"
