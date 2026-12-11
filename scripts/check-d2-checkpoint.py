#!/usr/bin/env python3
"""Check a local D2 finalist against its public checkpoint metadata, without CUDA."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


CANDIDATES = {
    "sheared-1.3b": {
        "layers": 24, "hidden": 2048, "intermediate": 5504, "heads": 16, "vocab": 32000,
        "eps": 1e-5,
        "sha256": "46bb5014c44a4273f86e9c5f6166c29719ad4ec1bcd935575d9c696dc2505673",
    },
    "openllama-3b-v2": {
        "layers": 26, "hidden": 3200, "intermediate": 8640, "heads": 32, "vocab": 32000,
        "eps": 1e-6,
        "sha256": "32268cfa47263b8abef86c9238e3ec7d64faabde504413b8e0a4d56002d76ec0",
    },
}


def check_config(directory, candidate):
    config = json.loads((directory / "config.json").read_text())
    expected = {
        "model_type": "llama", "hidden_act": "silu", "num_hidden_layers": candidate["layers"],
        "hidden_size": candidate["hidden"], "intermediate_size": candidate["intermediate"],
        "num_attention_heads": candidate["heads"], "vocab_size": candidate["vocab"],
        "rms_norm_eps": candidate["eps"], "tie_word_embeddings": False, "rope_scaling": None,
    }
    for name, value in expected.items():
        actual = config.get(name)
        if actual != value:
            raise ValueError(f"config {name}: expected {value!r}, got {actual!r}")
    if config.get("num_key_value_heads", config["num_attention_heads"]) != candidate["heads"]:
        raise ValueError("config does not specify MHA")
    for name in ("attention_bias", "mlp_bias"):
        if config.get(name, False) is not False:
            raise ValueError(f"config {name} must be false")
    if config.get("rope_theta", 10000.0) != 10000.0:
        raise ValueError("config rope_theta differs from 10000")


def tensor_shapes(candidate):
    hidden, intermediate, vocab = (
        candidate["hidden"], candidate["intermediate"], candidate["vocab"],
    )
    shapes = {
        "model.embed_tokens.weight": (vocab, hidden),
        "lm_head.weight": (vocab, hidden),
        "model.norm.weight": (hidden,),
    }
    for layer in range(candidate["layers"]):
        prefix = f"model.layers.{layer}."
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[f"{prefix}self_attn.{name}.weight"] = (hidden, hidden)
        shapes[prefix + "input_layernorm.weight"] = (hidden,)
        shapes[prefix + "post_attention_layernorm.weight"] = (hidden,)
        shapes[prefix + "mlp.gate_proj.weight"] = (intermediate, hidden)
        shapes[prefix + "mlp.up_proj.weight"] = (intermediate, hidden)
        shapes[prefix + "mlp.down_proj.weight"] = (hidden, intermediate)
    return shapes


def check_state(state, candidate):
    shapes = tensor_shapes(candidate)
    dtypes = Counter()
    for name, expected in shapes.items():
        if name not in state:
            raise ValueError(f"missing tensor {name}")
        tensor = state[name]
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name}: expected shape {expected}, got {tuple(tensor.shape)}")
        if not tensor.is_floating_point():
            raise ValueError(f"{name}: expected floating-point weights, got {tensor.dtype}")
        dtypes[str(tensor.dtype)] += 1
    return len(shapes), sorted(state.keys() - shapes.keys()), dtypes


def check_checkpoint(directory, candidate):
    weight_path = directory / "pytorch_model.bin"
    digest = hashlib.sha256()
    with weight_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != candidate["sha256"]:
        raise ValueError(f"checkpoint SHA-256 mismatch: got {digest.hexdigest()}")

    import torch

    state = torch.load(weight_path, map_location="meta", weights_only=True, mmap=True)
    return check_state(state, candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=CANDIDATES)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    candidate = CANDIDATES[args.candidate]
    try:
        check_config(args.directory, candidate)
        if args.config_only:
            print(f"D2_CONFIG_MATCH candidate={args.candidate} checkpoint=unchecked")
            return 0
        count, extras, dtypes = check_checkpoint(args.directory, candidate)
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, ImportError) as error:
        print(f"D2_PREFLIGHT_ERROR {error}", file=sys.stderr)
        return 1
    print(f"D2_CHECKPOINT_MATCH candidate={args.candidate} expected_tensors={count} auxiliary_keys={len(extras)}")
    print("dtypes:", json.dumps(dtypes, sort_keys=True))
    if extras:
        print("auxiliary_keys:", ", ".join(extras))
    return 0


if __name__ == "__main__":
    sys.exit(main())
