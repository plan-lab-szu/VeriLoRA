#!/usr/bin/env python3
"""Export a Hugging Face LLaMA checkpoint to the Q16 weight directory read by
verilora-prove-unit and verilora-commit-base (--weight-dir).

Every tensor is written in checkpoint layout as raw little-endian int32, with
value llround(x * 2^16). LoRA A (R, D) and B (D, R) act on the V projection:

  embed_tokens.weight-int.bin, model.norm.weight-int.bin, lm_head.weight-int.bin
  layer-<l>-<module>.weight-int.bin, layer-<l>-lora_a-int.bin, layer-<l>-lora_b-int.bin

A checkpoint has no LoRA matrices, so deterministic non-zero demo matrices are
written. To prove your own LoRA state, overwrite the lora_a/lora_b files.

Needs NumPy and PyTorch; safetensors for .safetensors checkpoints; transformers
only with --text-file.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

Q = 65536.0
LORA_SEED = 20261211  # same demo LoRA as scripts/s2-real-weight-scan.py
LAYER_TENSORS = (
    "input_layernorm", "post_attention_layernorm",
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",
)


def to_q16(x: np.ndarray, name: str) -> np.ndarray:
    """C llround(x * 2^16), half away from zero, range-checked to int32."""
    y = x * Q
    if not np.isfinite(y).all():
        raise SystemExit(f"error: {name} contains non-finite values")
    y = np.where(y >= 0.0, np.floor(y + 0.5), np.ceil(y - 0.5))
    if np.abs(y).max() >= 2.0 ** 31:
        raise SystemExit(f"error: {name} does not fit in Q16 int32")
    return y.astype("<i4")


def check_config(c: dict) -> None:
    """Reject models whose computation differs from the proved circuit."""
    heads, dim = c["num_attention_heads"], c["hidden_size"]
    rope = c.get("rope_parameters") or {}
    scaling = c.get("rope_scaling") or {}
    rope_type = scaling.get("rope_type", scaling.get("type", rope.get("rope_type", "default")))
    problems = []

    def need(ok: bool, text: str) -> None:
        if not ok:
            problems.append(text)

    need(c.get("model_type") == "llama", f"model_type is {c.get('model_type')}, need llama")
    need(c.get("num_key_value_heads", heads) == heads, "grouped-query attention is not supported")
    need(dim % heads == 0 and c.get("head_dim", dim // heads) == dim // heads,
         "head_dim * num_attention_heads must equal hidden_size")
    need(c.get("hidden_act", "silu") == "silu", "hidden_act must be silu")
    need(abs(c.get("rms_norm_eps", 1e-6) - 1e-5) < 1e-12, "rms_norm_eps must be 1e-5")
    need(float(c.get("rope_theta", rope.get("rope_theta", 10000.0))) == 10000.0,
         "rope_theta must be 10000")
    need(rope_type == "default", "RoPE scaling is not supported")
    need(not c.get("attention_bias") and not c.get("mlp_bias"), "bias terms are not supported")
    need(not c.get("tie_word_embeddings", False), "tied word embeddings are not supported")
    if problems:
        raise SystemExit("error: unsupported model: " + "; ".join(problems))


class Checkpoint:
    """Reads one tensor at a time from single-file or sharded checkpoints."""

    def __init__(self, model_dir: Path):
        self.dir = model_dir
        for single, safe in (("model.safetensors", True), ("pytorch_model.bin", False)):
            index = model_dir / (single + ".index.json")
            if index.is_file():
                self.map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                self.files = sorted(set(self.map.values()))
            elif (model_dir / single).is_file():
                self.map, self.files = None, [single]
            else:
                continue
            self.safe = safe
            break
        else:
            raise SystemExit(f"error: no safetensors or pytorch_model checkpoint in {model_dir}")
        missing = [f for f in self.files if not (model_dir / f).is_file()]
        if missing:
            raise SystemExit("error: missing checkpoint shards: " + ", ".join(missing))
        self.open_name, self.open_file = None, None

    def get(self, key: str) -> torch.Tensor:
        name = self.files[0] if self.map is None else self.map.get(key)
        if name is None:
            raise SystemExit(f"error: tensor {key} not found in checkpoint index")
        if name != self.open_name:
            path = str(self.dir / name)
            if self.safe:
                from safetensors import safe_open
                self.open_file = safe_open(path, framework="pt", device="cpu")
            else:
                self.open_file = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            self.open_name = name
        try:
            return self.open_file.get_tensor(key) if self.safe else self.open_file[key]
        except Exception as e:
            raise SystemExit(f"error: cannot read tensor {key} from {name}: {e}")

    def digest(self) -> str:
        """SHA-256 of a single file; for shards, SHA-256 of the lines
        '<sha256>  <file name>\\n' in file-name order (sha256sum format)."""
        sums = []
        for name in self.files:
            h = hashlib.sha256()
            with open(self.dir / name, "rb") as f:
                for block in iter(lambda: f.read(1 << 24), b""):
                    h.update(block)
            sums.append((h.hexdigest(), name))
        if len(sums) == 1:
            return sums[0][0]
        return hashlib.sha256("".join(f"{s}  {n}\n" for s, n in sums).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True, help="Hugging Face model directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="new or empty output directory")
    ap.add_argument("--num-layers", type=int, help="export only the first N layers (quick trials)")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--text-file", type=Path,
                    help="also write tokens.txt and targets.txt from this UTF-8 text")
    ap.add_argument("--seq-len", type=int, default=64, help="sequence length for --text-file")
    args = ap.parse_args()

    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    check_config(cfg)
    dim, ffn, vocab = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    heads, total = cfg["num_attention_heads"], cfg["num_hidden_layers"]
    layers = total if args.num_layers is None else args.num_layers
    if not 1 <= layers <= total:
        raise SystemExit(f"error: --num-layers must be in [1, {total}]")
    if args.lora_rank < 1 or args.seq_len < 1:
        raise SystemExit("error: --lora-rank and --seq-len must be positive")
    ckpt = Checkpoint(args.model_dir)
    out = args.out_dir
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"error: {out} exists and is not an empty directory")

    tokens = None
    if args.text_file is not None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(args.model_dir))
        tokens = tok.encode(args.text_file.read_text(encoding="utf-8"))
        if len(tokens) < args.seq_len + 1:
            raise SystemExit(f"error: text has {len(tokens)} tokens, need {args.seq_len + 1}")
    out.mkdir(parents=True, exist_ok=True)

    def export(key: str, name: str, shape: tuple) -> None:
        t = ckpt.get(key)
        if tuple(t.shape) != shape:
            raise SystemExit(f"error: {key} has shape {tuple(t.shape)}, expected {shape}")
        to_q16(t.to(torch.float64).numpy(), key).tofile(out / name)

    export("model.embed_tokens.weight", "embed_tokens.weight-int.bin", (vocab, dim))
    shapes = {"input_layernorm": (dim,), "post_attention_layernorm": (dim,),
              "mlp.up_proj": (ffn, dim), "mlp.gate_proj": (ffn, dim), "mlp.down_proj": (dim, ffn)}
    rng = np.random.default_rng(LORA_SEED)
    for l in range(layers):
        for m in LAYER_TENSORS:
            export(f"model.layers.{l}.{m}.weight", f"layer-{l}-{m}.weight-int.bin",
                   shapes.get(m, (dim, dim)))
        a = rng.normal(0.0, 0.02, size=(args.lora_rank, dim))
        b = rng.normal(0.0, 0.01, size=(dim, args.lora_rank))
        to_q16(a, "lora_a").tofile(out / f"layer-{l}-lora_a-int.bin")
        to_q16(b, "lora_b").tofile(out / f"layer-{l}-lora_b-int.bin")
        print(f"layer {l + 1}/{layers} exported", flush=True)
    export("model.norm.weight", "model.norm.weight-int.bin", (dim,))
    export("lm_head.weight", "lm_head.weight-int.bin", (vocab, dim))

    flags = [f"--num-layers {layers} --batch-size 1 --seq-len {args.seq_len}",
             f"--hidden-dim {dim} --ffn-dim {ffn} --num-heads {heads} --head-dim {dim // heads}",
             f"--lora-rank {args.lora_rank} --vocab-size {vocab}",
             f"--weight-dir {out}", f"--model-digest {ckpt.digest()}"]
    if tokens is not None:
        s = args.seq_len
        (out / "tokens.txt").write_text(",".join(map(str, tokens[:s])) + "\n")
        (out / "targets.txt").write_text(",".join(map(str, tokens[1:s + 1])) + "\n")
        flags.append(f"--tokens-file {out / 'tokens.txt'} --targets-file {out / 'targets.txt'}")
    print("Q16_EXPORT_DONE verilora-prove-unit flags:")
    print(" \\\n".join("  " + f for f in flags))


if __name__ == "__main__":
    main()
