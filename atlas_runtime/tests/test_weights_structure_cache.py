#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adversarial coverage for the weights.structure result cache (PY-5).

Why this exists
---------------
Commit 5013ba6 added an in-process cache to `structure_via_cli()` so repeated
`resolve_structure()` calls on identical index facts do not re-spawn the
`atlas component invoke` process. That commit changed only
`atlas_runtime/weights.py` -- it added no test of its own. The two pre-existing
tests in `test_weights_families.py` monkeypatch `subprocess.run`, so they never
exercise the real cache path.

A cache is exactly where a silent wrong-answer bug lives: if the key collides,
or the cached value is handed out by reference and a caller mutates it, every
later caller gets a wrong structure and nothing fails loudly.

These tests pin the properties that make the cache safe. Note the deliberate
design choices -- an earlier version of this file passed vacuously:

  * the collision probes use the SAME origin and differ only in a consumed
    field, because a key that is degenerate in a way that still separates
    different origins would not be caught otherwise;
  * the pollution probe mutates the HIT-path result, because the miss path
    already returns a deep copy and is therefore immune by construction.

  C1  same origin, different tensors -> different structures
  C2  same origin, different metadata  -> different structures
  C3  identical facts -> identical result, and the repeat call does NOT spawn
  C4  a caller mutating the HIT-path result cannot pollute the cache
  C5  interleaved calls stay correct (the cache does not smear state)

Zero model, CPU, sub-second. synthetic-only.
"""
from __future__ import annotations

import copy
import json
import os
import sys

import pytest

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

from atlas_runtime import weights
from atlas_runtime.weights import WeightSource, resolve_structure

META = {"general.architecture": "probe"}

# All sources share ONE origin on purpose: any key that degenerates to origin
# alone will collide them, which is what C1/C2 must catch.
ORIGIN = "synthetic://cache-probe"

SRC_A = WeightSource(origin=ORIGIN, kind="gguf", meta=dict(META), tensors={
    "blk.0.attn_q.weight": (0, [4, 4], 0),
    "blk.0.attn_k.weight": (0, [4, 4], 0),
    "blk.0.ffn_down.weight": (0, [8, 4], 0),
    "token_embd.weight": (0, [16, 4], 0),
})
# Same origin, different tensor shapes.
SRC_B = WeightSource(origin=ORIGIN, kind="gguf", meta=dict(META), tensors={
    "blk.0.attn_q.weight": (0, [6, 6], 0),
    "blk.0.attn_k.weight": (0, [6, 6], 0),
    "blk.0.ffn_down.weight": (0, [12, 6], 0),
    "token_embd.weight": (0, [24, 6], 0),
})
# Same origin, different metadata only.
SRC_C = WeightSource(origin=ORIGIN, kind="gguf",
                     meta={"general.architecture": "other"}, tensors=dict(SRC_A.tensors))


@pytest.fixture(autouse=True)
def _clear_cache():
    """Each test starts from an empty cache so spawn counts are meaningful."""
    weights._STRUCTURE_CACHE.clear()
    yield
    weights._STRUCTURE_CACHE.clear()


class _Counter:
    """Counts subprocess.run invocations while passing through to the real one."""

    def __init__(self, monkeypatch):
        self.n = 0
        real = weights.subprocess.run

        def wrapper(args, **kwargs):
            self.n += 1
            return real(args, **kwargs)

        monkeypatch.setattr(weights.subprocess, "run", wrapper)


def test_same_origin_different_tensors_do_not_collide(monkeypatch):
    """C1: the key must separate tensor facts, not just origin."""
    counter = _Counter(monkeypatch)
    a = resolve_structure(SRC_A)
    b = resolve_structure(SRC_B)
    assert counter.n == 2, "two distinct sources should each spawn once"
    assert a != b, (
        "same-origin sources with different tensors produced an identical "
        "structure -- the cache key ignores tensor facts (collision)"
    )


def test_same_origin_different_metadata_do_not_collide(monkeypatch):
    """C2: the key must separate metadata, not just origin."""
    counter = _Counter(monkeypatch)
    a = resolve_structure(SRC_A)
    c = resolve_structure(SRC_C)
    assert counter.n == 2, "two distinct sources should each spawn once"
    assert a != c, (
        "same-origin sources differing only in metadata produced an identical "
        "structure -- the cache key ignores metadata (collision)"
    )


def test_identical_facts_hit_the_cache(monkeypatch):
    """C3: a repeat call must not re-spawn and must return the same answer."""
    counter = _Counter(monkeypatch)
    first = resolve_structure(SRC_A)
    n_after_first = counter.n
    second = resolve_structure(SRC_A)
    assert counter.n == n_after_first, "repeat call re-spawned the process (cache miss)"
    assert first == second, "cache returned a different structure on the second call"


def test_mutating_the_hit_result_cannot_pollute_the_cache(monkeypatch):
    """C4: the object handed back on a cache HIT must be a private copy.

    The miss path already returns a deep copy, so mutating a first-call result
    is immune by construction. The exposed surface is the HIT path: if that
    returns the stored object by reference, a caller mutating it corrupts every
    later caller.
    """
    _Counter(monkeypatch)
    resolve_structure(SRC_A)                 # miss: populates the cache
    hit = resolve_structure(SRC_A)           # hit: this is the exposed object
    pristine = copy.deepcopy(hit)

    hit["n_params"] = -1
    if hit.get("layers"):
        hit["layers"][0]["index"] = 999
        for block in hit["layers"][0]["blocks"].values():
            block["role"] = "corrupted"
            if block.get("tensors"):
                block["tensors"].append("injected.weight")

    after = resolve_structure(SRC_A)
    assert after == pristine, (
        "mutating a cache-HIT result leaked into the cache; the stored value is "
        "handed out by reference"
    )


def test_cache_is_bounded_and_evicts_oldest(monkeypatch):
    """A stream of distinct indices cannot grow the module cache without bound."""
    _Counter(monkeypatch)
    for index in range(weights._STRUCTURE_CACHE_MAXSIZE + 1):
        src = WeightSource(
            origin=ORIGIN,
            kind="gguf",
            meta={"general.architecture": "probe", "probe.index": index},
            tensors=SRC_A.tensors,
        )
        resolve_structure(src)
    assert len(weights._STRUCTURE_CACHE) == weights._STRUCTURE_CACHE_MAXSIZE
    assert all(json.loads(key)["metadata"]["probe.index"] != 0
               for key in weights._STRUCTURE_CACHE)


def test_interleaved_calls_stay_correct(monkeypatch):
    """C5: A, C, A, C must each return that source's own structure."""
    _Counter(monkeypatch)
    a1 = resolve_structure(SRC_A)
    c1 = resolve_structure(SRC_C)
    a2 = resolve_structure(SRC_A)
    c2 = resolve_structure(SRC_C)
    assert a1 == a2, "A changed between calls"
    assert c1 == c2, "C changed between calls"
    assert a1 != c1, "A and C collapsed to the same structure"


def test_evicted_entry_recomputes_correctly(monkeypatch):
    """An entry pushed out by eviction must still resolve correctly on re-request.

    The cache is a performance device and must be transparent: eviction may cost a
    re-spawn, but it must never change the answer. C1-C5 above use only two or
    three sources, which never exceeds maxsize, so eviction never happens there --
    this test is the only one that exercises the evict-then-re-request path.
    """
    counter = _Counter(monkeypatch)
    maxsize = weights._STRUCTURE_CACHE_MAXSIZE

    first = resolve_structure(SRC_A)
    n_after_first = counter.n

    # Fill the cache past maxsize with distinct indices, evicting SRC_A.
    for index in range(maxsize):
        src = WeightSource(
            origin=ORIGIN, kind="gguf",
            meta={"general.architecture": "probe", "probe.evict": index},
            tensors=SRC_A.tensors,
        )
        resolve_structure(src)
    assert len(weights._STRUCTURE_CACHE) <= maxsize

    # SRC_A was evicted, so this must re-spawn and still be correct.
    again = resolve_structure(SRC_A)
    assert counter.n > n_after_first, (
        "evicted entry was still served from cache -- eviction did not happen"
    )
    assert again == first, (
        "an evicted-then-recomputed entry returned a different structure; "
        "eviction is not transparent"
    )


def test_lru_refreshes_recency_on_hit(monkeypatch):
    """A hit must refresh recency, so a hot entry survives a full cycle of new ones.

    Without move_to_end on hit this degenerates to FIFO: SRC_A would be evicted
    even though it was just used. That is still bounded and still correct, but it
    is not LRU -- this test pins the intended policy.
    """
    _Counter(monkeypatch)
    maxsize = weights._STRUCTURE_CACHE_MAXSIZE

    resolve_structure(SRC_A)                      # insert A
    for index in range(maxsize - 1):              # fill to exactly maxsize
        src = WeightSource(
            origin=ORIGIN, kind="gguf",
            meta={"general.architecture": "probe", "probe.fill": index},
            tensors=SRC_A.tensors,
        )
        resolve_structure(src)
    resolve_structure(SRC_A)                      # hit A -> refresh recency

    src = WeightSource(                           # one more, must evict the oldest
        origin=ORIGIN, kind="gguf",
        meta={"general.architecture": "probe", "probe.overflow": 1},
        tensors=SRC_A.tensors,
    )
    resolve_structure(src)

    a_key = None
    for key in weights._STRUCTURE_CACHE:
        if json.loads(key)["metadata"].get("probe.fill") is None \
                and json.loads(key)["metadata"].get("probe.evict") is None \
                and json.loads(key)["metadata"].get("probe.overflow") is None:
            a_key = key
    assert a_key is not None, (
        "SRC_A was evicted despite being the most recently used -- "
        "hit does not refresh recency (FIFO, not LRU)"
    )
