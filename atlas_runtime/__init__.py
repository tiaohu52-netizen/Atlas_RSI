"""Python integration surface for Atlas.

Python is not a parallel Atlas runtime. It participates in exactly two roles:

* the ``python/atlas_worker.py`` execution backend, invoked by the Rust ``atlas``
  binary over NDJSON to acquire L1 observations and return execution receipts;
* IR production helpers, which create ``atlas.computation/2`` documents for the
  Rust formula and computation engines to validate and evaluate.

Derived calculations, judgments, decisions, training control and report wording
belong to Rust Atlas or to external consumers, not this package. Heavy model
libraries are imported by the operation that needs them, never at package import.
"""
__all__ = [
    "adapters",
    "contract",
    "declaration",
    "intervention",
    "ir_eval",
    "measure",
    "nodes",
    "probes",
    "slots",
]
__version__ = "0.1.0"
