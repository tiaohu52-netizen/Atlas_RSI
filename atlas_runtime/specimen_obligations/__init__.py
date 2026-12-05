"""Machine obligations for the specimen-side scientific claims.

The package drives shipped specimen code paths and emits one obligation ledger.  Each
obligation names the claim it carries, the machine-readable readings the path produced,
the expectation it is judged against (derived from the declaration, or recomputed from
the declaration the path itself passed in), the declared tolerance and its source, the
comparison rule, and the command that reproduces the certificate.

    python -c "from atlas_runtime.specimen_obligations import emit; emit()"
"""

from __future__ import annotations

import json
from pathlib import Path

from .dl_theory_shape import g3_1_double_descent_shape
from .hybrid_effects import CLAIMS as HYBRID_CLAIMS
from .ledger import ledger
from .placebo_null import CLAIMS as PLACEBO_CLAIMS
from .position_effect import position_translation_effect
from .readout_effect import quantized_readout_sign_symmetry

COMMAND = 'python -c "from atlas_runtime.specimen_obligations import emit; emit()"'

ALL_CLAIMS = (tuple(PLACEBO_CLAIMS) + (position_translation_effect,)
              + (quantized_readout_sign_symmetry,) + tuple(HYBRID_CLAIMS)
              + (g3_1_double_descent_shape,))

REGISTRY = {claim.__name__: claim for claim in ALL_CLAIMS}


def run(name):
    """Run one obligation by its function name."""
    if name not in REGISTRY:
        raise KeyError("unknown obligation %r; known: %s" % (name, sorted(REGISTRY)))
    return REGISTRY[name]()


def run_all():
    """Run every obligation and return the rows."""
    return [claim() for claim in ALL_CLAIMS]


def emit(name=None, path=None):
    """Print the ledger (or one obligation's row) and optionally write it to a file."""
    rows = [run(name)] if name else run_all()
    report = ledger(rows, COMMAND)
    text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, default=str)
    if path:
        Path(path).write_text(text + "\n", encoding="utf-8")
    print(text)
    return report
