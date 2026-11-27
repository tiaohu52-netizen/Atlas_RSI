"""Freeze a three-material batch and measure Stanford Alias with ordinary Transformers."""

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch


REPOSITORY = "stanford-crfm/alias-gpt2-small-x21"
WEIGHTS = {
    "e91dd5416831cc236383ee13700711bdcbcde49d": "6a7c93454815fa669c57b94e621927da28f7e4cf7cf275ba560f38fbf9b8ef68",
    "0921c02e86d2ccf0e974060f67904594fc5beb76": "6077fe697573cd42c76e1ee245922cb54d67b4b89a2bd945f1a7d3682cd0c2fc",
}
MATERIALS = ("story", "manual", "code")
DOCUMENTS_PER_MATERIAL = 4
LENGTH = 16


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def freeze(model, panels):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    documents, ids, corpora = [], [], {}
    for material in MATERIALS:
        path = panels / f"{material}.jsonl"
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()][:DOCUMENTS_PER_MATERIAL]
        if len(rows) != DOCUMENTS_PER_MATERIAL:
            raise ValueError(f"{material} requires four archived documents")
        corpora[material] = {"file": path.name, "sha256": sha256(raw).hexdigest()}
        for row in rows:
            tokens = tokenizer(row["text"], add_special_tokens=False, truncation=True, max_length=LENGTH)["input_ids"]
            if len(tokens) != LENGTH:
                raise ValueError(f"{row['document']} is shorter than the frozen BPE prefix length")
            ids.append(tokens)
            documents.append({"id": row["document"], "source": row["source"], "material": material,
                              "text_sha256": sha256(row["text"].encode()).hexdigest()})
    if len({row["id"] for row in documents}) != len(documents):
        raise ValueError("the material panel requires distinct document IDs")
    return {"input_ids": ids, "documents": documents, "corpora": corpora,
            "tokenizer": {"class": type(tokenizer).__name__, "vocab_sha256": digest(model / "vocab.json"),
                          "merges_sha256": digest(model / "merges.txt")},
            "design": "first four archived documents per material, first 16 BPE tokens, no padding"}


def execution_context(model, lock):
    return {"model": str(model), "device": "cpu",
            "frame": {"kwargs": {"input_ids": {"$tensor": {"dtype": "int64", "values": lock["input_ids"]}},
                                 "use_cache": False}}}


def reference(model, lock, arrays_path, precision):
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from transformers import GPT2LMHeadModel, __version__ as transformers_version

    execution_dtype = getattr(torch, precision)
    weights = model / "pytorch_model.bin"
    if (checkpoint_sha := digest(weights)) != WEIGHTS[model.name]:
        raise ValueError("checkpoint does not match Stanford's published LFS SHA-256")
    stored = torch.load(weights, map_location="meta", weights_only=True)
    stored_dtypes = dict(Counter(str(tensor.dtype) for tensor in stored.values()))
    legacy_scalars = {key for key, tensor in stored.items() if key.endswith(".attn.masked_bias") and tensor.ndim == 0}
    del stored
    start = perf_counter()
    checkpoint, loading = GPT2LMHeadModel.from_pretrained(
        model, attn_implementation="sdpa", dtype=execution_dtype, local_files_only=True, output_loading_info=True,
    )
    load_seconds = perf_counter() - start
    unexpected = set(loading.get("unexpected_keys", ()))
    legacy_keys = {f"transformer.h.{layer}.attn.masked_bias" for layer in range(checkpoint.config.n_layer)}
    if unexpected - (legacy_keys & legacy_scalars) or any(value for key, value in loading.items() if key != "unexpected_keys"):
        raise ValueError(f"checkpoint loading differs from the declared GPT-2 class: {loading}")
    checkpoint.eval()
    if checkpoint.config._attn_implementation != "sdpa" or any(p.dtype != execution_dtype for p in checkpoint.parameters()):
        raise ValueError("the independent checkpoint must apply CPU SDPA in the observed precision")
    qkv, projected_inputs = {}, {}

    def record_qkv(index):
        def hook(module, args, output):
            qkv[index] = output.detach().numpy().copy()
        return hook

    def record_projected_input(index):
        def hook(module, args):
            projected_inputs[index] = args[0].detach().numpy().copy()
        return hook

    start = perf_counter()
    with ExitStack() as stack:
        for i, layer in enumerate(checkpoint.transformer.h):
            stack.callback(layer.attn.c_attn.register_forward_hook(record_qkv(i)).remove)
            stack.callback(layer.attn.c_proj.register_forward_pre_hook(record_projected_input(i)).remove)
        counter = stack.enter_context(patch.object(functional, "scaled_dot_product_attention", wraps=functional.scaled_dot_product_attention))
        with torch.inference_mode():
            logits = checkpoint(input_ids=torch.tensor(lock["input_ids"]), use_cache=False).logits
        kernel_calls = counter.call_count
    forward_seconds = perf_counter() - start
    layer_count, heads = checkpoint.config.n_layer, checkpoint.config.n_head
    if kernel_calls != layer_count or len(qkv) != layer_count or len(projected_inputs) != layer_count:
        raise ValueError("expected a real SDPA invocation in every GPT-2 layer")
    head_width = checkpoint.config.n_embd // heads
    rows, tokens = len(lock["input_ids"]), len(lock["input_ids"][0])
    keys = np.arange(tokens)
    causal = keys[None, :] <= keys[:, None]
    arrays, errors, scales, limits = {}, [], [], []
    for layer in range(layer_count):
        q, k, v = (t.reshape(rows, tokens, heads, head_width).transpose(0, 2, 1, 3)
                   for t in np.split(qkv[layer], 3, axis=-1))
        scale = head_width ** -0.5 if checkpoint.config.scale_attn_weights else 1.0
        if checkpoint.config.scale_attn_by_inverse_layer_idx:
            scale /= layer + 1
        scores = (q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2)) * scale
        masked = np.where(causal, scores, -np.inf)
        unnormalized = np.exp(masked - masked.max(axis=-1, keepdims=True))
        probabilities = unnormalized / unnormalized.sum(axis=-1, keepdims=True)
        expected = probabilities @ v.astype(np.float64)
        actual = projected_inputs[layer].reshape(rows, tokens, heads, head_width).transpose(0, 2, 1, 3)
        errors.append(float(np.max(np.abs(expected - actual))))
        limits.append(max(1e-4, torch.finfo(execution_dtype).eps * max(1.0, float(np.max(np.abs(actual)))) * 2))
        scales.append(scale)
        arrays.update({f"{name}_{layer}": data for name, data in (("q", q), ("k", k), ("v", v), ("context", actual))})
    if any(error > limit for error, limit in zip(errors, limits, strict=True)):
        raise ValueError(f"independent NumPy attention differs from real SDPA context: {errors}")
    np.savez_compressed(arrays_path, **arrays)
    return {"source": f"https://huggingface.co/{REPOSITORY}/tree/{model.name}", "revision": model.name,
            "weight_sha256": checkpoint_sha, "weight_bytes": weights.stat().st_size, "stored_tensor_dtypes": stored_dtypes,
            "ignored_legacy_scalar_mask_buffers": sorted(unexpected),
            "execution": {"device": "cpu", "precision": str(logits.dtype), "class": type(checkpoint).__name__,
                          "torch": str(torch.__version__), "transformers": transformers_version,
                          "numpy": np.__version__, "sdpa_calls": kernel_calls, "root_forwards": 1, "generated_tokens": 0,
                          "logit_shape": list(logits.shape), "load_seconds": load_seconds, "forward_seconds": forward_seconds},
            "attention": {"layer_shape": [rows, heads, tokens, head_width], "max_abs_by_layer": errors,
                          "max_abs": max(errors), "absolute_rounding_limits": limits, "scales": scales,
                          "numpy_arrays_sha256": digest(arrays_path)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("panels", type=Path)
    parser.add_argument("--dtype", choices=("float16", "float32"), required=True, help="Precision observed in the Atlas source step")
    args = parser.parse_args()
    model, output = args.model.resolve(), args.output.resolve()
    lock = freeze(model, args.panels.resolve())
    output.mkdir(parents=True, exist_ok=True)
    if (output / "reference.json").exists():
        raise FileExistsError(output / "reference.json")
    for name, expected in (("panel-lock.json", lock), ("atlas-context.json", execution_context(model, lock))):
        path = output / name
        if path.exists() and json.loads(path.read_bytes()) != expected:
            raise ValueError(f"existing frozen inputs changed: {path}")
        if not path.exists():
            save(path, expected)
    report = reference(model, lock, output / "reference-arrays.npz", args.dtype)
    save(output / "reference.json", report)
    print(json.dumps({"max_abs": report["attention"]["max_abs"], "execution": report["execution"]}))


if __name__ == "__main__":
    main()
