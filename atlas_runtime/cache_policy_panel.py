"""Canonical prefix and continuation identities for cache studies and offline reassessment."""
import hashlib
import json
from pathlib import Path

from .cooperative_lineage import digest


def _token_rows(values):
    if not isinstance(values, list) or not values:
        raise ValueError("a prefix or suffix needs nonempty token IDs")
    rows = values if isinstance(values[0], list) else [values]
    if any(not isinstance(row, list) or not row or any(type(t) is not int for t in row) for row in rows):
        raise ValueError("each sequence must contain integer token IDs")
    return rows


def read_panel(panel):
    if isinstance(panel, dict) and "path" in panel:
        content = Path(panel["path"]).read_bytes()
        if "sha256" in panel and hashlib.sha256(content).hexdigest() != panel["sha256"]:
            raise ValueError("panel content differs from its requested digest")
        panel = json.loads(content)
    if not isinstance(panel, list) or not panel:
        raise ValueError("a panel needs at least one prefix with its continuations")
    prefixes, pairs, names, normalized = set(), set(), set(), []
    for row in panel:
        batch = _token_rows(row["prefix"])
        suffixes = {}
        for query in row["queries"]:
            key = query["id"]
            if key in suffixes or not isinstance(query["source"], str) or not query["source"]:
                raise ValueError("suffix observations need distinct IDs and named sources")
            suffixes[key] = _token_rows(query["tokens"])
            if len(suffixes[key]) != len(batch):
                raise ValueError("supply a suffix for each observed prefix in the batch")
        if not suffixes:
            raise ValueError("the prefix has no suffix observations")
        for i, tokens in enumerate(batch):
            prefix = digest(tokens)
            name = row["id"] if len(batch) == 1 else f"{row['id']}[{i}]"
            if prefix in prefixes or name in names:
                raise ValueError("combine queries for the same prefix under one distinct prefix ID")
            prefixes.add(prefix)
            names.add(name)
            queries = [dict(q, tokens=suffixes[q["id"]][i]) for q in row["queries"]]
            pairs.update(digest([tokens, q["tokens"]]) for q in queries)
            normalized.append(dict(row, id=name, prefix=tokens, queries=queries))
    return normalized, sorted(prefixes), sorted(pairs)
