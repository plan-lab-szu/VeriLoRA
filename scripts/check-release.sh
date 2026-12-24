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

privacy_pattern='(VERILORA_GHOST|VERILORA_NOISE|VERILORA_T19|inverse-cdf|box.muller|clip_target|noise_sampler|dp_against_verifier|task[-_ ]?d|\bt5\b|vericert|zkghost)'
if command -v rg >/dev/null 2>&1; then
  privacy_matches=$(rg -n -i --glob '!check-release.sh' "$privacy_pattern" \
    src Makefile scripts || true)
else
  privacy_matches=$(grep -RniIE --exclude=check-release.sh \
    "$privacy_pattern" src Makefile scripts || true)
fi
if [[ -n "$privacy_matches" ]]; then
  printf '%s\n' "$privacy_matches"
  echo "excluded privacy-training implementation or legacy name found" >&2
  exit 1
fi

if find . -type f \( -name '*.zip' -o -name '*.docx' -o -name '*.pdf' \
  -o -name '.DS_Store' \) -print -quit | grep -q .; then
  echo "forbidden packaged or metadata file found" >&2
  exit 1
fi

identity_pattern='(/Users/[^/[:space:]]+/|/home/[^/[:space:]]+/|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})'
if command -v rg >/dev/null 2>&1; then
  identity_matches=$(rg -n -I -i --hidden --glob '!.git/**' \
    --glob '!check-release.sh' "$identity_pattern" . || true)
else
  identity_matches=$(grep -RniIE --exclude=check-release.sh \
    --exclude-dir=.git --exclude-dir=_local --exclude-dir=build \
    --exclude-dir=results "$identity_pattern" . || true)
fi
if [[ -n "$identity_matches" ]]; then
  printf '%s\n' "$identity_matches"
  echo "identity-bearing path or email found" >&2
  exit 1
fi

echo "release checks passed"
