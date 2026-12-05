"""GGUF 码本量化解码（含 k-values 与 trit 布局）。"""

from __future__ import annotations
from typing import Any, Dict, List, Mapping, Optional, Sequence
from .gguf_quant_layout import _blocks, _grid_rows, _numpy, _scale_rule, _seg_fp16, _seg_u16, _seg_u8, _segment, _table_bytes, _table_values
from .gguf_quant_types import UnsupportedQuantFormat

def _codebook_facts(entry: Mapping[str, Any]) -> Dict[str, Any]:
    facts = entry.get("codebook")
    if not isinstance(facts, Mapping):
        raise UnsupportedQuantFormat(
            "码本型条目缺 codebook 子表（码本表名/块结构）",
            ggml_type=entry.get("ggml_type"),
            missing=["codebook"])
    return dict(facts)

def _mask_bytes(facts: Mapping[str, Any]):
    return _table_bytes(str(facts["mask_table"]))

def _cb_aux_word_split(entry: Mapping[str, Any], raw: bytes):
    """码本索引在码字节里，符号与块内缩放从同一个 32 位字里切出来。"""
    np = _numpy()
    facts = _codebook_facts(entry)
    scale = _seg_fp16(entry, blk := _blocks(entry, raw), "scale")[:, 0]
    grid = _grid_rows(facts)
    signs = _table_bytes(str(facts["signs_table"]))
    mask = _mask_bytes(facts)
    codes = _seg_u8(entry, blk, "codes")
    rule = facts["scale_rule"]
    values = int(facts["grid_values_per_entry"])
    words = np.frombuffer(np.ascontiguousarray(codes).tobytes(),
                          dtype="<u4").reshape(blk.shape[0], -1)
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    for chunk in range(8):
        word = words[:, 2 * chunk + 1]
        step = _scale_rule(rule, scale, (word >> 28).astype(np.float32))
        for group in range(4):
            base = chunk * 32 + group * 8
            rows = grid[codes[:, chunk * 8 + group]]
            sign_bits = signs[(word >> (7 * group)) & 127]
            for index in range(values):
                value = step * rows[:, index].astype(np.float32)
                out[:, base + index] = np.where((sign_bits & int(mask[index])) != 0, -value, value)
    return out.reshape(-1)

def _cb_word_bit_split(entry: Mapping[str, Any], raw: bytes):
    """码本索引与符号来自同一个 16 位字（低 9 位 / 高 7 位）。"""
    np = _numpy()
    facts = _codebook_facts(entry)
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    grid = _grid_rows(facts)
    signs = _table_bytes(str(facts["signs_table"]))
    mask = _mask_bytes(facts)
    codes = _seg_u8(entry, blk, "codes")
    scales = _seg_u8(entry, blk, "scales")
    rule = facts["scale_rule"]
    values = int(facts["grid_values_per_entry"])
    index_bits = int(facts["grid_index"]["bits"])
    sign_shift = int(facts["sign_index"]["shift"])
    words = np.frombuffer(np.ascontiguousarray(codes).tobytes(),
                          dtype="<u2").reshape(blk.shape[0], -1)
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    for chunk in range(8):
        packed = scales[:, chunk]
        low_nibble = (packed & 0x0F).astype(np.float32)
        high_nibble = (packed >> 4).astype(np.float32)
        for group in range(4):
            base = chunk * 32 + group * 8
            word = words[:, chunk * 4 + group]
            rows = grid[word & ((1 << index_bits) - 1)]
            sign_bits = signs[word >> sign_shift]
            step = _scale_rule(rule, scale, low_nibble if group < 2 else high_nibble)
            for index in range(values):
                value = step * rows[:, index].astype(np.float32)
                out[:, base + index] = np.where((sign_bits & int(mask[index])) != 0, -value, value)
    return out.reshape(-1)

def _cb_byte_high_split(entry: Mapping[str, Any], raw: bytes):
    """码本低位在码字节里，高位在单独一段里，符号是整字节掩码。"""
    np = _numpy()
    facts = _codebook_facts(entry)
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    grid = _grid_rows(facts)
    mask = _mask_bytes(facts)
    codes = _seg_u8(entry, blk, "codes")
    signs = _seg_u8(entry, blk, "signs")
    high = _seg_u8(entry, blk, "high_bits")
    scales = _seg_u8(entry, blk, "scales")
    rule = facts["scale_rule"]
    values = int(facts["grid_values_per_entry"])
    index_facts = facts["grid_index"]
    shift_base = int(index_facts["high_shift_base"])
    shift_step = int(index_facts["high_shift_step"])
    high_mask = ((1 << int(index_facts["high_bits"])) - 1) << shift_base
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    for chunk in range(8):
        packed = scales[:, chunk]
        low_nibble = (packed & 0x0F).astype(np.float32)
        high_nibble = (packed >> 4).astype(np.float32)
        for group in range(4):
            base = chunk * 32 + group * 8
            plane = high[:, chunk].astype(np.int32)
            index = codes[:, chunk * 4 + group].astype(np.int32) | (
                (plane << (shift_base + shift_step * group)) & high_mask)
            rows = grid[index]
            sign_bits = signs[:, chunk * 4 + group]
            step = _scale_rule(rule, scale, low_nibble if group < 2 else high_nibble)
            for position in range(values):
                value = step * rows[:, position].astype(np.float32)
                out[:, base + position] = np.where((sign_bits & int(mask[position])) != 0,
                                                   -value, value)
    return out.reshape(-1)

def _cb_byte_pair_aux(entry: Mapping[str, Any], raw: bytes):
    """每组两个码本索引（前半/后半元素），符号与缩放来自辅助字。"""
    np = _numpy()
    facts = _codebook_facts(entry)
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    grid = _grid_rows(facts)
    signs = _table_bytes(str(facts["signs_table"]))
    mask = _mask_bytes(facts)
    codes = _seg_u8(entry, blk, "codes")
    aux = _seg_u8(entry, blk, "code_aux")
    rule = facts["scale_rule"]
    values = int(facts["grid_values_per_entry"])
    aux_words = np.frombuffer(np.ascontiguousarray(aux).tobytes(),
                              dtype="<u4").reshape(blk.shape[0], -1)
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    for chunk in range(8):
        word = aux_words[:, chunk]
        step = _scale_rule(rule, scale, (word >> 28).astype(np.float32))
        for group in range(4):
            base = chunk * 32 + group * 8
            sign_bits = signs[(word >> (7 * group)) & 127]
            for half in range(2):
                rows = grid[codes[:, chunk * 8 + 2 * group + half]]
                for position in range(values):
                    value = step * rows[:, position].astype(np.float32)
                    target = base + position + half * values
                    mask_bit = int(mask[position + half * values])
                    out[:, target] = np.where((sign_bits & mask_bit) != 0, -value, value)
    return out.reshape(-1)

def _cb_byte_pair_scales(entry: Mapping[str, Any], raw: bytes):
    """每组两个码本索引 + 1 个高位；符号与缩放各自成段（高位平面末字节会越过分段边界）。"""
    np = _numpy()
    facts = _codebook_facts(entry)
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    grid = _grid_rows(facts)
    mask = _mask_bytes(facts)
    codes = _seg_u8(entry, blk, "codes")
    high_seg = _segment(entry, "high_bits")
    signs = _seg_u8(entry, blk, "signs")
    scales = _seg_u8(entry, blk, "scales")
    rule = facts["scale_rule"]
    values = int(facts["grid_values_per_entry"])
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    high_base = int(high_seg["offset"])
    plane_facts = facts.get("high_bit_plane") or {}
    stride = int(plane_facts.get("pair_stride", 2))
    grid1_base = int(plane_facts.get("grid1_shift_base", 8))
    grid2_base = int(plane_facts.get("grid2_shift_base", 7))
    group_step = int(plane_facts.get("group_shift_step", 2))
    bit_position = int(plane_facts.get("bit_position", 8))
    bit_mask = 1 << bit_position
    for pair in range(4):
        packed = scales[:, pair]
        first = _scale_rule(rule, scale, (packed & 0x0F).astype(np.float32))
        second = _scale_rule(rule, scale, (packed >> 4).astype(np.float32))
        # 同一组内两个码本索引共用同一个高位平面字节
        plane_first = blk[:, high_base + stride * pair].astype(np.int32)
        plane_second = blk[:, high_base + stride * pair + 1].astype(np.int32)
        for group in range(4):
            for half, step, plane in ((0, first, plane_first), (1, second, plane_second)):
                left = codes[:, pair * 16 + half * 8 + 2 * group].astype(np.int32)
                right = codes[:, pair * 16 + half * 8 + 2 * group + 1].astype(np.int32)
                left |= (plane << (grid1_base - group_step * group)) & bit_mask
                right |= (plane << (grid2_base - group_step * group)) & bit_mask
                rows_left = grid[left]
                rows_right = grid[right]
                sign_bits = signs[:, pair * 8 + half * 4 + group]
                base = pair * 64 + half * 32 + group * 8
                for position in range(values):
                    value = step * rows_left[:, position].astype(np.float32)
                    out[:, base + position] = np.where(
                        (sign_bits & int(mask[position])) != 0, -value, value)
                    value = step * rows_right[:, position].astype(np.float32)
                    out[:, base + position + values] = np.where(
                        (sign_bits & int(mask[position + values])) != 0, -value, value)
    return out.reshape(-1)

def _cb_kvalues_block_scale(entry: Mapping[str, Any], raw: bytes):
    """码查非线性格点表，块内一个缩放。"""
    np = _numpy()
    facts = _codebook_facts(entry)
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    table = _table_values(str(facts["kvalues_table"]), "i1")
    codes = _seg_u8(entry, blk, "codes")
    out = np.empty((blk.shape[0], 32), dtype=np.float32)
    out[:, 0:16] = scale[:, None] * table[(codes & 0x0F).astype(np.int8)].astype(np.float32)
    out[:, 16:32] = scale[:, None] * table[(codes >> 4).astype(np.int8)].astype(np.float32)
    return out.reshape(-1)

def _cb_kvalues_group_scale(entry: Mapping[str, Any], raw: bytes):
    """码查非线性格点表，每 32 元素一个 6bit 缩放。"""
    np = _numpy()
    facts = _codebook_facts(entry)
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    table = _table_values(str(facts["kvalues_table"]), "i1")
    codes = _seg_u8(entry, blk, "codes")
    group_facts = facts["group_scale"]
    low = _seg_u8(entry, blk, str(group_facts["low_segment"]))
    high = _seg_u16(entry, blk, str(group_facts["high_segment"]))[:, 0]
    out = np.empty((blk.shape[0], 256), dtype=np.float32)
    for group in range(8):
        packed = ((low[:, group // 2] >> (int(group_facts["low_shift_step"]) * (group % 2))) & 0x0F)
        packed |= ((high >> (int(group_facts["high_shift_step"]) * group)) & 3) << 4
        step = scale * (packed.astype(np.float32) - np.float32(int(group_facts["offset"])))
        chunk = codes[:, group * 16:group * 16 + 16]
        base = group * 32
        out[:, base:base + 16] = step[:, None] * table[(chunk & 0x0F).astype(np.int8)].astype(np.float32)
        out[:, base + 16:base + 32] = step[:, None] * table[(chunk >> 4).astype(np.int8)].astype(np.float32)
    return out.reshape(-1)

def _grid_rows_signed(facts: Mapping[str, Any]):
    """码本表 => (条目数, 每条字节) 的 int8 视图（格点值是有符号整数）。"""
    np = _numpy()
    entry_bytes = int(facts["grid_entry_bytes"])
    table = _table_bytes(str(facts["grid_table"]))
    if len(table) % entry_bytes:
        raise UnsupportedQuantFormat(
            "码本表长度 %d 不是每条 %d 字节的整数倍" % (len(table), entry_bytes),
            missing=["codebook.grid_table"])
    return table.reshape(-1, entry_bytes).view(np.int8)

def _cb_iq1s_grid(entry: Mapping[str, Any], raw: bytes):
    """1bit 格点码本：每 32 个元素一组，组内 4 个格点索引 + 组缩放 + 增量符号。"""
    np = _numpy()
    facts = _codebook_facts(entry)
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    codes = _seg_u8(entry, blk, "codes")
    high = _seg_u16(entry, blk, "high_bits")
    rows = _grid_rows_signed(facts)
    group_elements = int(facts["group_elements"])
    group_count = int(facts["group_count"])
    entries = int(facts["entries_per_group"])
    values = int(facts["grid_values_per_entry"])
    index_facts = facts["index_high"]
    index_shift_base = int(index_facts["shift_base"])
    index_shift_step = int(index_facts["shift_step"])
    index_mask = (1 << int(index_facts["bits"])) - 1
    group_scale_facts = facts["group_scale"]
    group_scale_shift = int(group_scale_facts["shift"])
    group_scale_mask = (1 << int(group_scale_facts["bits"])) - 1
    delta = np.float32(facts["delta"])
    sign_shift = int(facts["delta_sign_shift"])
    out = np.empty((blk.shape[0], group_count * group_elements), dtype=np.float32)
    for group in range(group_count):
        word = high[:, group].astype(np.uint32)
        step = (scale * (np.float32(2.0) * ((word >> group_scale_shift) & group_scale_mask).astype(np.float32)
                         + np.float32(1.0))).astype(np.float32)
        local = np.where((word >> sign_shift) & 1, -delta, delta).astype(np.float32)
        for entry in range(entries):
            shift = index_shift_base + index_shift_step * entry
            index = codes[:, group * entries + entry].astype(np.int32) | (
                ((word >> shift) & index_mask).astype(np.int32) << 8)
            grid = rows[index]
            base = group * group_elements + entry * values
            for position in range(values):
                out[:, base + position] = (step * (grid[:, position].astype(np.float32) + local)).astype(np.float32)
    return out.reshape(-1)

def _cb_iq1m_grid(entry: Mapping[str, Any], raw: bytes):
    """1bit 格点码本（块内 fp16 缩放 + 每组 3bit 缩放 + 增量符号）。"""
    np = _numpy()
    facts = _codebook_facts(entry)
    blk = _blocks(entry, raw)
    codes = _seg_u8(entry, blk, "codes")
    high = _seg_u8(entry, blk, "high_bits")
    scales = _seg_u8(entry, blk, "scales")
    rows = _grid_rows_signed(facts)
    group_elements = int(facts["group_elements"])
    group_count = int(facts["group_count"])
    entries = int(facts["entries_per_group"])
    values = int(facts["grid_values_per_entry"])
    scale_facts = facts["block_scale"]
    scale_words = np.frombuffer(np.ascontiguousarray(scales).tobytes(),
                                dtype="<u2").reshape(blk.shape[0], -1)
    packed = np.zeros(blk.shape[0], dtype=np.uint16)
    for word_index in range(int(scale_facts["word_count"])):
        shift = np.uint16(int(scale_facts["shifts"][word_index]))
        mask = np.uint16(int(scale_facts["masks"][word_index]))
        packed |= ((scale_words[:, word_index] >> shift) & mask).astype(np.uint16)
    delta = np.float32(facts["delta"])
    d = packed.view(np.float16).astype(np.float32)
    group_facts = facts["group_scale"]
    word_divisor = int(group_facts["word_divisor"])
    shift_base = int(group_facts["shift_base"])
    shift_step = int(group_facts["shift_step"])
    first_shift = int(group_facts["first_shift"])
    second_shift = int(group_facts["second_shift"])
    group_mask = (1 << int(group_facts["bits"])) - 1
    index_facts = facts["index_high"]
    index_divisor = int(index_facts["word_divisor"])
    index_base = int(index_facts["shift_base"])
    index_step = int(index_facts["shift_step"])
    index_mask = int(index_facts["mask"])
    sign_shifts = [int(bit) for bit in facts["delta_sign_shift"]]
    first_entries = int(facts["first_scale_entries"])
    out = np.empty((blk.shape[0], group_count * group_elements), dtype=np.float32)
    for group in range(group_count):
        word_index = group // word_divisor
        group_shift = shift_base + shift_step * (group % word_divisor)
        first = (d * (np.float32(2.0) * ((scale_words[:, word_index] >> (group_shift + first_shift)) & group_mask).astype(np.float32)
                      + np.float32(1.0))).astype(np.float32)
        second = (d * (np.float32(2.0) * ((scale_words[:, word_index] >> (group_shift + second_shift)) & group_mask).astype(np.float32)
                       + np.float32(1.0))).astype(np.float32)
        for entry in range(entries):
            word = high[:, group * (entries // index_divisor) + entry // index_divisor].astype(np.int32)
            shift = index_base - index_step * (entry % index_divisor)
            index = codes[:, group * entries + entry].astype(np.int32) | ((word << shift) & index_mask)
            grid = rows[index]
            step = first if entry < first_entries else second
            local = np.where((word >> sign_shifts[entry]) & 1, -delta, delta).astype(np.float32)
            base = group * group_elements + entry * values
            for position in range(values):
                out[:, base + position] = (step * (grid[:, position].astype(np.float32) + local)).astype(np.float32)
    return out.reshape(-1)

_CODEBOOK_DECODERS = {
    "aux_word_split": _cb_aux_word_split,
    "word_bit_split": _cb_word_bit_split,
    "byte_high_split": _cb_byte_high_split,
    "byte_pair_aux": _cb_byte_pair_aux,
    "byte_pair_scales": _cb_byte_pair_scales,
    "kvalues_block_scale": _cb_kvalues_block_scale,
    "kvalues_group_scale": _cb_kvalues_group_scale,
    "iq1s_grid": _cb_iq1s_grid,
    "iq1m_grid": _cb_iq1m_grid,
}

def _decode_codebook(entry: Mapping[str, Any], raw: bytes):
    variant = str(entry.get("codebook_variant") or "")
    decoder = _CODEBOOK_DECODERS.get(variant)
    if decoder is None:
        raise UnsupportedQuantFormat(
            "码本变体 %r 没有对应解码器" % variant, ggml_type=entry.get("ggml_type"),
            missing=["decoder:codebook.%s" % variant])
    return decoder(entry, raw)

def _trit_pieces(packed, powers, count: int):
    """每字节 count 个 3 进制位：高位在前，解出 -1/0/1。"""
    np = _numpy()
    out = []
    for index in range(count):
        step = (packed.astype(np.uint16) * powers[index]) & 0xFF
        trit = ((step.astype(np.uint32) * 3) >> 8).astype(np.int16) - 1
        out.append(trit)
    return out

def _decode_trit(entry: Mapping[str, Any], raw: bytes):
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    facts = entry.get("trit") or {}
    codes = _seg_u8(entry, blk, "codes")
    high = _seg_u8(entry, blk, "high_codes")
    per_byte = int(facts.get("trits_per_byte", 0))
    if per_byte <= 0:
        raise UnsupportedQuantFormat(
            "三值型条目缺 trit.trits_per_byte", ggml_type=entry.get("ggml_type"),
            missing=["trit.trits_per_byte"])
    powers = [3 ** index for index in range(per_byte)]
    pieces = []
    position = 0
    width = codes.shape[1]
    for stage in facts.get("stage_bytes", []):
        size = int(stage)
        while position + size <= width:
            chunk = codes[:, position:position + size]
            for trit in _trit_pieces(chunk, powers, per_byte):
                pieces.append(trit)
            position += size
    high_per_byte = facts.get("high_trits_per_byte")
    if high_per_byte is None:
        raise UnsupportedQuantFormat(
            "三值型条目缺 trit.high_trits_per_byte", ggml_type=entry.get("ggml_type"),
            missing=["trit.high_trits_per_byte"])
    for trit in _trit_pieces(high, powers, int(high_per_byte)):
        pieces.append(trit)
    values = np.concatenate(pieces, axis=1).astype(np.float32)
    return (values * scale[:, None]).reshape(-1)

def _decode_trit_two_bit(entry: Mapping[str, Any], raw: bytes):
    np = _numpy()
    blk = _blocks(entry, raw)
    scale = _seg_fp16(entry, blk, "scale")[:, 0]
    facts = entry.get("trit") or {}
    codes = _seg_u8(entry, blk, "codes")
    bits = int(facts.get("code_bits", 0))
    per_chunk = int(facts.get("codes_per_chunk", 0))
    if bits <= 0 or per_chunk <= 0:
        raise UnsupportedQuantFormat(
            "三值 2bit 型条目缺 trit.code_bits / codes_per_chunk",
            ggml_type=entry.get("ggml_type"),
            missing=["trit.code_bits", "trit.codes_per_chunk"])
    pieces = []
    for start in range(0, codes.shape[1], per_chunk):
        chunk = codes[:, start:start + per_chunk]
        for shift in range(8 // bits):
            code = ((chunk >> (shift * bits)) & ((1 << bits) - 1)).astype(np.int16) - 1
            pieces.append(code)
    values = np.concatenate(pieces, axis=1).astype(np.float32)
    return (values * scale[:, None]).reshape(-1)
