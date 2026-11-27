"""Paper reproduction benchmarks with linked positive, violated-assumption, and placebo cases.

``spec`` builds analytic truth and scores estimator reports across recovery, rejection,
and false-positive checks. ``engine`` supplies the generalized ridge
operator family over request-supplied designs. Submodules stay lazy so the specification
is usable as pure Python without optional numeric packages.
"""