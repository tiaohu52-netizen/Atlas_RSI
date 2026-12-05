#!/usr/bin/env python3
"""Create a fresh LoRA GGUF initialization from an explicit Atlas-approved plan."""
from __future__ import annotations
import argparse
import hashlib
import json
import struct
from pathlib import Path
import numpy as np
import gguf

SUFFIXES = (
    'attn_qkv.weight', 'attn_gate.weight', 'ssm_out.weight',
    'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight',
    'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight',
)


def _sha256(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_shapes(path: Path):
    shapes = {}
    with path.open('rb') as handle:
        if handle.read(4) != b'GGUF':
            raise ValueError('not a GGUF file')
        _version, n_tensors, n_kv = struct.unpack('<IQQ', handle.read(20))
        def read_string():
            length, = struct.unpack('<Q', handle.read(8))
            return handle.read(length).decode('utf-8', errors='replace')
        def skip(value_type):
            formats = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 10: '<Q', 11: '<q', 12: '<d'}
            if value_type in formats:
                handle.read(struct.calcsize(formats[value_type])); return
            if value_type == 7:
                handle.read(1); return
            if value_type == 8:
                read_string(); return
            if value_type == 9:
                element_type, = struct.unpack('<I', handle.read(4))
                count, = struct.unpack('<Q', handle.read(8))
                for _ in range(count): skip(element_type)
                return
            raise ValueError(f'unsupported GGUF metadata type {value_type}')
        for _ in range(n_kv):
            read_string(); value_type, = struct.unpack('<I', handle.read(4)); skip(value_type)
        for _ in range(n_tensors):
            name = read_string()
            n_dims, = struct.unpack('<I', handle.read(4))
            dims = struct.unpack('<' + 'Q' * n_dims, handle.read(8 * n_dims))
            handle.read(4 + 8)
            shapes[name] = tuple(int(value) for value in dims)
    return shapes


def main():
    parser = argparse.ArgumentParser(prog='prism_lora_init')
    parser.add_argument('--model', required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--alpha', type=float, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.start < 0 or args.count <= 0 or args.rank <= 0 or args.alpha <= 0:
        parser.error('start/count/rank/alpha must be positive')
    model = Path(args.model)
    if not model.is_file():
        parser.error('model does not exist')
    shapes = read_shapes(model)
    rng = np.random.default_rng(args.seed)
    writer = gguf.GGUFWriter(args.out, arch='qwen35')
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string('adapter.type', 'lora')
    writer.add_float32('adapter.lora.alpha', float(args.alpha))
    writer.add_uint32('adapter.lora.rank', args.rank)
    modules = []
    for layer in range(args.start, args.start + args.count):
        for suffix in SUFFIXES:
            name = f'blk.{layer}.{suffix}'
            if name not in shapes:
                continue
            ne_in, ne_out = shapes[name][0], shapes[name][1]
            a = rng.normal(0.0, 0.02, size=(args.rank, ne_in)).astype(np.float32)
            b = np.zeros((ne_out, args.rank), dtype=np.float32)
            writer.add_tensor(name + '.lora_a', a)
            writer.add_tensor(name + '.lora_b', b)
            modules.append({'base': name, 'rank': args.rank, 'in': ne_in, 'out': ne_out,
                            'a_sha256': hashlib.sha256(a.tobytes()).hexdigest()})
    if not modules:
        parser.error('no matching LoRA target tensors were found')
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    meta = {
        'schema': 'atlas.bonsai.lora_seed/1',
        'adapter': str(Path(args.out).resolve()),
        'adapter_sha256': _sha256(Path(args.out)),
        'base_model': str(model.resolve()),
        'base_model_sha256': _sha256(model),
        'source_block': {'start': args.start, 'count': args.count},
        'rank': args.rank,
        'alpha': args.alpha,
        'seed': args.seed,
        'init': {'a': 'normal(0,0.02)', 'b': 'zero'},
        'modules': modules,
    }
    Path(args.out + '.meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'adapter': args.out, 'modules': len(modules), 'base_model_sha256': meta['base_model_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
