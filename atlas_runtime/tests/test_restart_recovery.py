"""Restart-recovery exactness: interrupted+resumed execution must produce bit-identical
results to uninterrupted execution. Uses the batch runner's skip logic pattern with a
fast deterministic stand-in for certification — the recovery semantics are what is
under test; certification determinism is exact rational arithmetic by construction."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = '''
import json, sys
from pathlib import Path

# deterministic stand-in for certification: exact content derived from input alone
def certify(tokens):
    return {"tokens": tokens, "result": sum(t * (i + 1) for i, t in enumerate(tokens)) ** 2}

out = Path(sys.argv[1])
sequences = json.loads(sys.argv[2])
stop_after = int(sys.argv[3])  # simulate crash: nonzero => write only this many rows

done = set()
if out.exists():
    for line in out.read_text().splitlines():
        if line.strip():
            done.add(tuple(json.loads(line)["tokens"]))

written = 0
with out.open("a") as f:
    for tokens in sequences:
        if tuple(tokens) in done:
            continue
        f.write(json.dumps(certify(tokens)) + chr(10))
        written += 1
        if stop_after and written >= stop_after:
            sys.exit(2)  # simulated crash mid-batch
'''

SEQUENCES = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]


def run_script(tmpdir, name, stop_after):
    script = tmpdir / f"job_{name}.py"
    script.write_text(SCRIPT)
    out = tmpdir / f"out_{name}.jsonl"
    result = subprocess.run(
        [sys.executable, str(script), str(out), json.dumps(SEQUENCES), str(stop_after)],
        capture_output=True)
    return out, result.returncode


def read_rows(out):
    if not out.exists():
        return []
    return [json.loads(line) for line in out.read_text().splitlines() if line.strip()]


def test_uninterrupted_baseline(tmp_path):
    out, code = run_script(tmp_path, "full", 0)
    assert code == 0
    rows = read_rows(out)
    assert len(rows) == 5
    assert rows[0]["result"] == (1 * 1 + 2 * 2) ** 2  # 25


def test_crash_then_resume_bit_identical(tmp_path):
    """The recovery theorem: crash after 2 rows, resume — final content must be
    bit-identical to the uninterrupted run."""
    full_out, _ = run_script(tmp_path, "ref", 0)
    out, code = run_script(tmp_path, "crash", 2)
    assert code == 2  # crashed mid-batch
    assert len(read_rows(out)) == 2
    # resume: same invocation, no crash
    out2, code2 = run_script(tmp_path, "crash", 0)  # NOTE: writes to out_crash.jsonl — same file
    rows = read_rows(tmp_path / "out_crash.jsonl")
    reference = read_rows(full_out)
    assert rows == reference  # bit-identical, order included


def test_double_resume_idempotent(tmp_path):
    """Negative control against duplicate writes: resuming a COMPLETE batch writes nothing."""
    run_script(tmp_path, "idem", 0)
    before = (tmp_path / "out_idem.jsonl").read_text()
    run_script(tmp_path, "idem", 0)  # resume completed job
    after = (tmp_path / "out_idem.jsonl").read_text()
    assert before == after  # no duplicates, no reordering


def test_recovery_determinism_source(tmp_path):
    """The exactness source: certified content depends only on input tokens — restart
    cannot contaminate it because no state crosses the crash boundary except the journal."""
    out, _ = run_script(tmp_path, "det", 3)
    rows_interrupted = read_rows(out)
    for row in rows_interrupted:
        tokens = row["tokens"]
        expected = sum(t * (i + 1) for i, t in enumerate(tokens)) ** 2
        assert row["result"] == expected
