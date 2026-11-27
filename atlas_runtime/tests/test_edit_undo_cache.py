"""Edit/undo/cache-replay mismatch study — exact witnesses on the one-parameter specimen."""
from fractions import Fraction

from atlas_runtime.specimens.edit_undo_cache import OneParameterModel, shortest_mismatch, trace_two_calls


def make():
    return OneParameterModel(theta=Fraction(2), residue=Fraction(0))


X1, X2, THETA_PRIME = Fraction(5), Fraction(7), Fraction(3)


def test_edit_mismatches_baseline_at_second_response():
    baseline = trace_two_calls(make, "baseline", X1, X2, THETA_PRIME)
    edited = trace_two_calls(make, "edit", X1, X2, THETA_PRIME)
    m = shortest_mismatch(baseline, edited)
    assert m["length"] == 2 and m["witness_position"] == 1
    # exact witness: responses identical at position 1, diverge at position 2
    assert baseline["responses"][0] == edited["responses"][0]


def test_undo_gap_is_exact_residue_contamination():
    """Undo restores the weight but not edit residue — the mismatch witness is the
    exact rational 1/100 residue shift in the second response."""
    baseline = trace_two_calls(make, "baseline", X1, X2, THETA_PRIME)
    undone = trace_two_calls(make, "undo", X1, X2, THETA_PRIME)
    assert baseline["theta_final"] == undone["theta_final"]  # weight IS restored
    m = shortest_mismatch(baseline, undone)
    assert m["length"] == 2
    # exact gap magnitude: the residue contamination, no more no less
    gap = undone["responses"][1] - baseline["responses"][1]
    assert gap == Fraction(1, 100), gap


def test_checkpoint_restore_is_gapless():
    """Replication through the second mechanism: full checkpoint restore leaves NO gap —
    proving the undo gap is mechanism-dependent, not intrinsic to editing."""
    baseline = trace_two_calls(make, "baseline", X1, X2, THETA_PRIME)
    restored = trace_two_calls(make, "checkpoint_restore", X1, X2, THETA_PRIME)
    assert shortest_mismatch(baseline, restored) is None


def test_cache_replay_staleness_witness():
    """Replay mismatch: identical repeated input gets the stale first response."""
    edited = trace_two_calls(make, "edit", X1, X1, THETA_PRIME)  # x2 == x1
    replayed = trace_two_calls(make, "cache_replay", X1, X1, THETA_PRIME)
    m = shortest_mismatch(edited, replayed)
    assert m["length"] == 2
    # replay answer is exactly the first response — staleness witness
    assert replayed["responses"][1] == replayed["responses"][0]
    assert edited["responses"][1] != replayed["responses"][1]


def test_cache_replay_exact_when_input_differs():
    """Negative control: replay keyed by input recomputes for new inputs — no gap."""
    edited = trace_two_calls(make, "edit", X1, X2, THETA_PRIME)
    replayed = trace_two_calls(make, "cache_replay", X1, X2, THETA_PRIME)
    assert shortest_mismatch(edited, replayed) is None
