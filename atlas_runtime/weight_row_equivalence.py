"""Find exactly equal rows and zero bit patterns in indexed checkpoint matrices without a model forward."""

import hashlib
import json
import mmap
import struct
from collections import defaultdict
from pathlib import Path

from .adapters import registry
from .contract.generated import schema_id
from .cooperative_lineage import digest
from .weights import read_safetensors_index


def scan_matrix(data, start, size, rows, width):
    step = size // rows
    if not width or step * rows != size or step % width:
        raise ValueError("stored matrix does not expose whole fixed-width scalar rows")
    known = {}
    duplicates = []
    zero = []
    zero_bytes = bytes(step)
    zero_hash = hashlib.sha256(zero_bytes).digest()
    body = hashlib.sha256()
    for i in range(rows):
        at = start + i * step
        row = memoryview(data)[at : at + step]
        if len(row) != step:
            raise ValueError("truncated safetensors matrix row")
        body.update(row)
        key = hashlib.sha256(row).digest()
        if key == zero_hash and row == zero_bytes:
            zero.append(i)
        elif key not in known:
            known[key] = i
        else:
            candidates = known[key]
            pool = candidates if isinstance(candidates, list) else (candidates,)
            previous = next(
                (
                    j
                    for j in pool
                    if row == memoryview(data)[start + j * step : start + (j + 1) * step]
                ),
                None,
            )
            if previous is not None:
                duplicates.append([i, previous])
            else:
                known[key] = [*pool, i]
    return dict(
        shape=[rows, width],
        storage_bytes=size,
        row_bytes=step,
        payload_sha256=body.hexdigest(),
        equal_nonzero_rows=duplicates,
        positive_zero_bit_rows=zero,
        shareable_values=(len(duplicates) + len(zero)) * width,
        shareable_payload_bytes=(len(duplicates) + len(zero)) * step,
    )


def measure(raw, protocol, emit=None):
    src = Path(registry.declared_location("hf", raw["model"])).resolve(strict=True)
    index_file = src / protocol["index_file"]
    index = json.loads(index_file.read_bytes())["weight_map"]
    by_file = defaultdict(set)
    for name, shard in index.items():
        by_file[shard].add(name)
    results = {}
    headers = {}
    omitted = 0
    for shard, names in sorted(by_file.items()):
        p = (src / shard).resolve(strict=True)
        if src not in p.parents:
            raise ValueError("indexed shard outside the checkpoint directory")
        entries = read_safetensors_index(p)
        with p.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            header_len = struct.unpack_from("<Q", data)[0]
            offset = 8 + header_len
            headers[shard] = hashlib.sha256(data[:offset]).hexdigest()
            for name in sorted(names):
                ent = entries[name]
                shape = ent["shape"]
                if len(shape) != 2 or not all(shape):
                    omitted += 1
                    continue
                begin, end = ent["data_offsets"]
                if not 0 <= begin <= end <= len(data) - offset:
                    raise ValueError("invalid tensor bounds in " + shard)
                results[name] = dict(
                    file=shard,
                    dtype=ent["dtype"],
                    **scan_matrix(data, offset + begin, end - begin, *shape),
                )
            if emit:
                emit(
                    len(results),
                    dict(measured=len(results), shard=shard, source_units=len(results)),
                )
    total = lambda field: sum(r[field] for r in results.values())
    storage_id = digest(
        {n: [r["dtype"], r["shape"], r["payload_sha256"]] for n, r in results.items()}
    )
    return dict(
        schema=schema_id("loop_efficiency"),
        action="weight_rows",
        model=raw["model"],
        baseline=dict(
            expected_resident_weights=raw.get("weight_digest"),
            program_id=raw.get("program_id"),
            serialized_matrices=storage_id,
        ),
        protocol=protocol,
        evidence=dict(tensors=results, header_sha256=headers, other_indexed_tensors=omitted),
        selection=dict(
            shareable_values=total("shareable_values"),
            shareable_payload_bytes=total("shareable_payload_bytes"),
            actual_parameters_removed=0,
        ),
        resources=dict(
            windows=len(results),
            matrices=len(results),
            indexed_tensor_count=len(index),
            matrix_rows=sum(r["shape"][0] for r in results.values()),
            matrix_storage_bytes=total("storage_bytes"),
            decoder_forwards=0,
            output_head_calls=0,
            emitted_tokens=0,
            root_forwards=0,
        ),
        provenance=dict(
            index_sha256=hashlib.sha256(index_file.read_bytes()).hexdigest(),
            identity="All indexed nonempty rank-two tensor payloads. SHA-256 nominates rows; full source bytes validate each equality. Values count within-matrix sharing and explicit zero rows.",
        ),
    )
