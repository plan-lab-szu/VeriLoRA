# Benchmark Data Archive (`benchmarks/`)

This directory archives the lightweight structured JSON measurement outputs referenced in [docs/ZK_ARGUMENT.md](../docs/ZK_ARGUMENT.md) and [README.md](../README.md).

> **Note on large binary artifacts**: Model weights, `VLUBASE` archives (51–126 MiB), and `VLUPRF` binary proofs (up to 5.72 GiB) are intentionally excluded from git per repository hygiene rules (`AGENTS.md` Hard Rule 7) and can be regenerated deterministically using the scripts in `scripts/`.

## Directory Map

- `s2/`: Full 24-layer `Sheared-LLaMA-1.3B` `VLUNIT v1.1` dual-run determinism timing JSONs (`sheared13b_24l_timing1.json`, `sheared13b_24l_timing2.json`).
- `s3/`: 24-layer offline `VLUBASE` timing (`c_base_sheared13b_24l_timing.json`) and 2-layer real-weight `VLUNIT v1.2` unit-proof timing (`s3_real2l_honest_timing.json`).
- `s4/`: Full 32-layer real-weight `LLaMA-2-7B` `VLUNIT v1.3` complete-ZK timing breakdowns (`llama2_7b_32l_s64.timing.json`, `llama2_7b_32l_s512.timing.json`), 1-layer probes (`llama2_7b_1l_s64.timing.json`, `llama2_7b_1l_s512.timing.json`), 2-shard `VLUBASE` before/after optimization A/B (`c_base_llama2_7b_v13_before_opt.timing.json`, `c_base_llama2_7b_v13_after_opt.timing.json`), and 2-layer real-weight `v1.3` unit-proof timing (`s4_v13_real2l_honest.timing.json`).
