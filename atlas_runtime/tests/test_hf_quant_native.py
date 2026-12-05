"""tests/test_hf_quant_native.py -- HF 4-bit（bitsandbytes nf4/fp4）权重的**原生解码**

为什么测这个：HF 的 4-bit 检查点里装的是块量化后的数字，**数学上完全可解** ——
解它不需要 bitsandbytes，也不需要 accelerate。以前这条路被一个可选依赖挡死，
Atlas 把第三方 ImportError 原样当自己的状态交出去。

**本文件钉住两条可独立核对的契约：**

  * **容器键名**与本机 transformers 5.25.0 声明的 Bnb4BitHfQuantizer.serialized_names
    **逐条一致**（这是**独立参照**：第三方库自己声明的容器契约）；
  * **解码结果是自洽的**（往返一致、落在码本 × 块标量的格点上）。
"""
from __future__ import annotations

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime import hf_quant                                 # noqa: E402
from atlas_runtime.adapters.base import IngestRefusal               # noqa: E402


def _codebook(quant_type="nf4"):
    return hf_quant.codebook_for(quant_type)


def _pack(values, code, blocksize):
    """稠密值 ⇒ (packed uint8, absmax float32)：按块取 absmax、落到最近码点。"""
    import torch

    lut = torch.tensor(list(code), dtype=torch.float32)
    flat = values.reshape(-1).to(torch.float32)
    usable = (flat.numel() // int(blocksize)) * int(blocksize)
    head = flat[:usable].reshape(-1, int(blocksize))
    absmax = head.abs().amax(dim=1)
    scaled = head / absmax[:, None]
    index = torch.argmin((scaled[:, :, None] - lut[None, None, :]).abs(), dim=2).reshape(-1)
    high = index[0::2].to(torch.int64)
    low = index[1::2].to(torch.int64)
    packed = ((high << 4) | low).to(torch.uint8)
    return packed, absmax


# ---------------------------------------------------------------- 布局表
def test_layout_table_states_its_provenance():
    layout = hf_quant.layout()
    assert layout.get("source"), "布局表必须写明出处"
    for section in ("container", "quant_types", "packing", "orientation"):
        assert section in layout
        assert layout[section].get("verification"), "每条布局事实都要写明验证状态"
    for name, entry in layout["quant_types"].items():
        if name == "verification":
            continue
        assert entry.get("verification"), "每个量化类型都要写明验证状态"


def test_unverified_conventions_are_labelled_as_such():
    packing = hf_quant.packing()
    note = str(packing.get("verification") or "")
    assert "未比对" in note or "unverified" in note.lower()
    assert packing.get("nibble_order")
    assert packing.get("blocksize")


# ---------------------------------------------------------------- 独立参照
def test_container_keys_match_the_installed_transformers_contract():
    """容器键名与本机 transformers 自己声明的一致（**独立参照**）。"""
    transformers = pytest.importorskip("transformers")
    declared = getattr(transformers.quantizers.quantizer_bnb_4bit.Bnb4BitHfQuantizer,
                       "serialized_names", None)
    if declared is None:                     # pragma: no cover - 老版本没有这个声明
        pytest.skip("本机 transformers 没有声明 bnb 4-bit 的容器键名")
    names = set(declared["weight"])
    container = hf_quant._section("container")
    base = set()
    for item in names:
        label = str(item)
        if "quant_state" in label:
            continue
        base.add(label[len("weight."):] if label.startswith("weight.") else label)
    mine = {"weight", container["absmax_key"], container["nested_absmax_key"],
            container["nested_quant_map_key"], container["quant_map_key"]}
    assert base == mine
    suffixes = {str(item).split("__")[-1] for item in names if "quant_state" in str(item)}
    assert suffixes == {str(item).split("__")[-1]
                        for item in container["quant_state_suffixes"]}


# ---------------------------------------------------------------- 解码
@pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
def test_decode_is_self_consistent_on_a_synthetic_block(quant_type):
    import torch

    code = _codebook(quant_type)
    blocksize = int(hf_quant.packing()["blocksize"])
    generator = torch.Generator().manual_seed(20261204)
    values = torch.randn(blocksize * 3, generator=generator) * 3.0
    packed, absmax = _pack(values, code, blocksize)
    decoded = hf_quant.dequantize_tensor(packed, absmax, code=code,
                                         blocksize=blocksize,
                                         shape=tuple(values.shape))
    assert decoded.shape == values.shape
    # 落在「码本 × 块标量」的格点上（精确，不是近似）
    scales = absmax.repeat_interleave(blocksize)[:values.numel()]
    ratios = (decoded.reshape(-1) / scales).tolist()
    lut = [float(item) for item in code]
    for ratio in ratios:
        assert min(abs(ratio - point) for point in lut) < 1e-6
    # 往返误差落在 NF4 量化误差内（不是「与参考实现一致」——本机没有参考实现）
    error = (decoded - values).abs().max()
    assert float(error) < float(values.abs().max())


def test_detect_4bit_reads_the_artifact_config():
    doc = {"quantization_config": {"quant_method": "bitsandbytes", "bits": 4,
                                   "quant_type": "nf4", "double_quant": True}}
    found = hf_quant.detect_4bit(doc)
    assert found is not None
    assert found["bits"] == 4
    assert found["quant_type"] == "nf4"
    assert hf_quant.detect_4bit({"quantization_config": {"quant_method": "bitsandbytes",
                                                        "bits": 8}}) is None
    assert hf_quant.detect_4bit({"quantization_config": {"quant_method": "gptq",
                                                          "bits": 4}}) is None
    assert hf_quant.detect_4bit({}) is None


def test_fp4_codebook_is_registered_and_normalised():
    """fp4 码本登记在布局表里：16 个值，按位模式序，最大绝对值归一化到 1。"""
    code = hf_quant.codebook_for("fp4")
    assert len(code) == 16
    assert max(abs(value) for value in code) == 1.0
    # 低 8 个是幅值，后 8 个逐个取相反数（符号位）。
    assert code[:8] == [-value for value in code[8:]]


def test_refusal_names_the_missing_decoder_capability_not_a_vendor_package():
    """缺的是「hf-4bit 口径的解码后端」，不是某一个厂商包的安装状态。"""
    refusal = pytest.raises(IngestRefusal, hf_quant.codebook_for, "af4").value
    edges = [edge.to_dict() for edge in refusal.edges]
    assert edges, "拒绝必须带具名缺口"
    assert all("bitsandbytes" not in edge["edge"] for edge in edges), edges
    assert edges[0]["edge"] == "backend:hf-4bit-decode", edges
    assert edges[0]["reaches"] == "hf-4bit", edges
    # 后端名由调用方/协商决定：声明了谁，这条边就指向谁。
    named = hf_quant.UnsupportedQuantization("协商到一个具名后端", backend="acme-4bit")
    assert [edge.to_dict()["edge"] for edge in named.edges] == ["backend:acme-4bit"]


# ---------------------------------------------------------------- 端到端（合成工件）
def _write_bnb_checkpoint(folder, model, quant_type="nf4"):
    """把一个模型按 bnb 4-bit 的**容器布局**写进 folder（合成的，不是真实工件）。"""
    import torch
    from safetensors.torch import save_file

    code = _codebook(quant_type)
    blocksize = int(hf_quant.packing()["blocksize"])
    tensors = {}
    seen = set()
    for name, tensor in model.state_dict().items():
        pointer = tensor.untyped_storage().data_ptr()
        if pointer in seen:
            continue                            # 共享存储只写一份（tied weights）
        seen.add(pointer)
        if tensor.dim() == 2 and int(tensor.numel()) % int(blocksize) == 0:
            packed, absmax = _pack(tensor.detach(), code, blocksize)
            tensors[name] = packed
            tensors[name + ".absmax"] = absmax.to(torch.float32)
            state = {"blocksize": blocksize, "quant_type": quant_type,
                     "shape": [int(v) for v in tensor.shape], "code": list(code)}
            blob = json.dumps({"quant_state": state}).encode("utf-8")
            tensors[name + ".weight.quant_state.bitsandbytes__" + quant_type] = \
                torch.tensor(list(blob), dtype=torch.uint8)
        else:
            tensors[name] = tensor.detach().clone()
    save_file(tensors, str(folder / "model.safetensors"))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "bitsandbytes", "bits": 4,
                                     "quant_type": quant_type, "double_quant": False}
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


@pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
def test_native_4bit_load_decodes_the_weights_without_bitsandbytes(tmp_path, quant_type):
    """合成 4-bit 工件 ⇒ Atlas 原生解码装载（**不装 bitsandbytes / accelerate**）。"""
    import torch
    import transformers
    from atlas_runtime.adapters.hf_generic import HFGenericAdapter

    config = transformers.LlamaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=1,
                                      num_attention_heads=4, num_key_value_heads=2,
                                      intermediate_size=64)
    model = transformers.AutoModelForCausalLM.from_config(config)
    folder = tmp_path / "bnb"
    folder.mkdir()
    model.save_pretrained(str(folder))
    _write_bnb_checkpoint(folder, model, quant_type)

    loaded = HFGenericAdapter().load(str(folder), device="cpu")
    original = dict(model.state_dict())
    checked = 0
    for name, tensor in loaded.model.state_dict().items():
        if name not in original:
            continue
        if tensor.dim() != 2 or int(tensor.numel()) % 64 != 0:
            assert torch.allclose(tensor, original[name]), name
            continue
        error = (tensor - original[name]).abs().max()
        assert float(error) < 1.0, name
        checked += 1
    assert checked, "至少要解码出一个二维权重"
    assert loaded.manifest.get("weight_hash")


# ---------------------------------------------------------------- 独立数值参照
def test_codebooks_match_the_installed_bitsandbytes():
    """码本与本机 bitsandbytes 自己声明的表逐值一致（**独立参照**）。"""
    bnb_functional = pytest.importorskip("bitsandbytes.functional")
    for name in ("nf4", "fp4"):
        reference = bnb_functional.get_4bit_type(name, device="cpu")
        assert [float(value) for value in reference.tolist()] == _codebook(name), name


def test_decode_matches_the_installed_bitsandbytes_dequantizer():
    """bnb 自己量化 + 自己反量化 ⇒ Atlas 解码逐位相同。"""
    torch = pytest.importorskip("torch")
    bnb_functional = pytest.importorskip("bitsandbytes.functional")
    packing = hf_quant.packing()
    blocksize = int(packing["blocksize"])
    for name in ("nf4", "fp4"):
        generator = torch.Generator().manual_seed(20261205)
        values = torch.randn(blocksize * 3, generator=generator, dtype=torch.float32) * 3.0
        packed, state = bnb_functional.quantize_4bit(
            values, blocksize=blocksize, quant_type=name, compress_statistics=False)
        reference = bnb_functional.dequantize_4bit(packed, state).reshape(-1).to(torch.float32)
        mine = hf_quant.dequantize_tensor(
            packed, state.absmax, code=_codebook(name),
            blocksize=int(state.blocksize), shape=tuple(state.shape),
            nibble_order=str(packing["nibble_order"]),
            block_order=str(packing["block_order"])).reshape(-1).to(torch.float32)
        assert torch.equal(mine, reference), name


def test_packing_block_sizes_match_the_installed_bitsandbytes():
    """打包块长与本机 bitsandbytes 自己用的块长一致（**独立参照**）。"""
    torch = pytest.importorskip("torch")
    bnb_functional = pytest.importorskip("bitsandbytes.functional")
    packing = hf_quant.packing()
    generator = torch.Generator().manual_seed(20261205)
    values = torch.randn(1024, generator=generator, dtype=torch.float32)
    _, plain = bnb_functional.quantize_4bit(values, quant_type="nf4")
    assert int(plain.blocksize) == int(packing["blocksize"])
    _, nested = bnb_functional.quantize_4bit(values, quant_type="nf4",
                                            compress_statistics=True)
    assert int(nested.state2.blocksize) == int(packing["nested_blocksize"])


def test_artifact_quant_map_takes_priority_over_the_layout_table(tmp_path):
    """工件自带的 quant_map 伴随张量优先于布局表兜底。

    真实 bitsandbytes 工件把码本写成 <base>.quant_map 张量，quant_state 的 JSON 里
    没有 code 键；把这条路径钉住，Atlas 就不会静默改用布局表的兜底码本。
    """
    import json as _json

    import torch
    from safetensors.torch import save_file

    blocksize = int(hf_quant.packing()["blocksize"])
    base = "layer.weight"
    packed = torch.full((blocksize // 2, 1), 0x77, dtype=torch.uint8)
    absmax = torch.tensor([1.0], dtype=torch.float32)
    # 布局表里 nf4 的第 7 个码点是 0.0；工件声明 0.25，只有真读了 quant_map 才解得出来。
    declared = [float(value) for value in _codebook("nf4")]
    declared[7] = 0.25
    quant_map = torch.tensor(declared, dtype=torch.float32)
    state = {"blocksize": blocksize, "quant_type": "nf4", "shape": [blocksize]}
    blob = _json.dumps({"quant_state": state}).encode("utf-8")
    save_file({
        base: packed,
        base + ".absmax": absmax,
        base + ".quant_map": quant_map,
        base + ".weight.quant_state.bitsandbytes__nf4": torch.tensor(list(blob), dtype=torch.uint8),
    }, str(tmp_path / "model.safetensors"))

    decoded = hf_quant.decode_checkpoint(str(tmp_path), {"quant_type": "nf4"})
    dense = decoded["tensors"][base].reshape(-1)
    assert float(dense[0]) == 0.25, dense[:4].tolist()
    assert decoded["meta"]["decoded"] == [base]


def test_a_malformed_quant_map_is_refused_with_a_named_gap(tmp_path):
    """工件声明的码本不是 16 个值：报具名缺口，不猜，也不静默改用布局表兜底。"""
    import json as _json

    import torch
    from safetensors.torch import save_file

    blocksize = int(hf_quant.packing()["blocksize"])
    base = "layer.weight"
    packed = torch.full((blocksize // 2, 1), 0x77, dtype=torch.uint8)
    absmax = torch.tensor([1.0], dtype=torch.float32)
    declared = [float(value) for value in _codebook("nf4")] + [0.0]
    state = {"blocksize": blocksize, "quant_type": "nf4", "shape": [blocksize]}
    blob = _json.dumps({"quant_state": state}).encode("utf-8")
    save_file({
        base: packed,
        base + ".absmax": absmax,
        base + ".quant_map": torch.tensor(declared, dtype=torch.float32),
        base + ".weight.quant_state.bitsandbytes__nf4": torch.tensor(list(blob), dtype=torch.uint8),
    }, str(tmp_path / "model.safetensors"))

    with pytest.raises(IngestRefusal) as caught:
        hf_quant.decode_checkpoint(str(tmp_path), {"quant_type": "nf4"})
    refusal = caught.value
    assert refusal.status == "needs_backend"
    assert refusal.edges
    assert "16" in str(refusal)


def _write_real_bnb_artifact(folder, bnb_functional, torch, *, quant_type,
                             compress_statistics, drop_nested_offset=False):
    """按 bitsandbytes 自己的序列化（as_dict(packed=True)）写一个工件。"""
    from safetensors.torch import save_file

    packing = hf_quant.packing()
    generator = torch.Generator().manual_seed(20261205)
    values = torch.randn(int(packing["blocksize"]) * 8, generator=generator,
                         dtype=torch.float32) * 3.0
    packed, state = bnb_functional.quantize_4bit(
        values, blocksize=int(packing["blocksize"]), quant_type=quant_type,
        compress_statistics=compress_statistics)
    reference = bnb_functional.dequantize_4bit(packed, state).reshape(-1).to(torch.float32)

    base = "layer.weight"
    tensors = {base: packed}
    for key, value in state.as_dict(packed=True).items():
        if drop_nested_offset and str(key).startswith("quant_state"):
            doc = json.loads(bytes(bytearray(int(v) for v in value.reshape(-1).tolist()))
                             .decode("utf-8"))
            doc.pop("nested_offset", None)
            value = torch.tensor(list(json.dumps(doc).encode("utf-8")), dtype=torch.uint8)
        tensors[base + "." + key] = value
    save_file(tensors, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "bitsandbytes", "bits": 4,
                                "quant_type": quant_type,
                                "double_quant": bool(compress_statistics)},
    }), encoding="utf-8")
    return base, reference


@pytest.mark.parametrize("quant_type,compress_statistics",
                         [("nf4", True), ("nf4", False), ("fp4", True), ("fp4", False)])
def test_a_real_bitsandbytes_checkpoint_decodes_bit_exactly(tmp_path, quant_type,
                                                            compress_statistics):
    """bnb 自己序列化的工件 ⇒ Atlas 逐位解出与 bnb 反量化相同的张量。"""
    torch = pytest.importorskip("torch")
    bnb_functional = pytest.importorskip("bitsandbytes.functional")
    base, reference = _write_real_bnb_artifact(
        tmp_path, bnb_functional, torch, quant_type=quant_type,
        compress_statistics=compress_statistics)
    decoded = hf_quant.decode_checkpoint(
        str(tmp_path), {"quant_type": quant_type,
                        "double_quant": bool(compress_statistics)})
    dense = decoded["tensors"][base].reshape(-1).to(torch.float32)
    assert torch.equal(dense, reference), (quant_type, compress_statistics)
    assert decoded["meta"]["decoded"] == [base]


def test_a_nested_artifact_without_an_offset_is_refused_with_a_named_gap(tmp_path):
    """双重量化缺 nested_offset：报具名缺口，不把缺失的偏移量折成 0。"""
    torch = pytest.importorskip("torch")
    bnb_functional = pytest.importorskip("bitsandbytes.functional")
    _write_real_bnb_artifact(tmp_path, bnb_functional, torch, quant_type="nf4",
                             compress_statistics=True, drop_nested_offset=True)
    with pytest.raises(IngestRefusal) as caught:
        hf_quant.decode_checkpoint(str(tmp_path), {"quant_type": "nf4",
                                                   "double_quant": True})
    refusal = caught.value
    assert refusal.status == "needs_backend"
    assert refusal.edges
    assert "nested_offset" in str(refusal)
