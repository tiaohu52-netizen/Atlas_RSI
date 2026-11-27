"""Model-declared GGUF role mapping: names stay with their own role."""

from __future__ import annotations

from atlas_runtime.weights import WeightSource, resolve_structure, structure_to_declaration


def test_role_tensors_are_grouped_per_role_and_layer():
    source = WeightSource(
        origin="toy.gguf",
        meta={"general.architecture": "toy", "toy.block_count": 2},
        tensors={
            "blk.0.attn_norm.weight": (0, [8]),
            "blk.0.post_attention_norm.weight": (0, [8]),
            "blk.0.attn_qkv.weight": (12, [8, 8]),
            "blk.0.ffn_down.weight": (12, [16, 8]),
            "blk.1.attn_norm.weight": (0, [8]),
            "blk.1.ffn_down.weight": (12, [16, 8]),
            "token_embd.weight": (0, [32, 8]),
        },
        kind="gguf",
    )
    structure = resolve_structure(source)
    declaration = structure_to_declaration(structure)
    roles = declaration["role_tensors"]

    assert roles["layer0.norm-like"] == [
        "blk.0.attn_norm.weight",
        "blk.0.post_attention_norm.weight",
    ]
    assert roles["layer1.norm-like"] == ["blk.1.attn_norm.weight"]
    assert "blk.1.attn_norm.weight" not in roles["layer0.norm-like"]
    assert "blk.0.ffn_down.weight" in roles["layer0.mlp-like"]
    assert declaration["class"] == "weights:toy"
    assert declaration["n_layers"] == 2
