import sys
from pathlib import Path

from atlas_runtime.event_stream import publish, read_cursor, tail, write_cursor

ROOT = Path(__file__).resolve().parents[2]

WRITER = """
import sys, time
sys.path.insert(0, sys.argv[1])
from atlas_runtime.event_stream import publish
time.sleep(float(sys.argv[3]))
for index in range(int(sys.argv[4])):
    publish(sys.argv[2], {"index": int(sys.argv[5]) * 1000 + index, "writer": int(sys.argv[5])})
"""


def spawn_writer(path, delay, count, writer_id):
    import subprocess
    return subprocess.Popen([sys.executable, "-B", "-c", WRITER, str(ROOT), str(path),
                             str(delay), str(count), str(writer_id)])


def test_cross_process_tail_resumes_without_duplicates(tmp_path):
    stream = tmp_path / "events.ndjson"
    writer = spawn_writer(stream, 0.2, 3, 1)
    first = tail(stream, cursor=0, limit=2, timeout=10.0)
    writer.wait(timeout=15)
    assert [event["index"] for event in first["events"]] == [1000, 1001]
    rest = tail(stream, cursor=first["next_cursor"], limit=100, timeout=5.0)
    assert [event["index"] for event in rest["events"]] == [1002]
    empty = tail(stream, cursor=rest["next_cursor"], limit=100, timeout=0.0)
    assert empty["events"] == []
    assert empty["next_cursor"] == rest["next_cursor"]


def test_partial_record_waits_for_newline(tmp_path):
    stream = tmp_path / "events.ndjson"
    stream.write_bytes(b'{"index": 7}')
    partial = tail(stream, cursor=0, limit=10, timeout=0.0)
    assert partial["events"] == []
    assert partial["next_cursor"] == 0
    assert partial["pending_bytes"] == len(b'{"index": 7}')
    with stream.open("ab") as handle:
        handle.write(b"\n")
    complete = tail(stream, cursor=0, limit=10, timeout=0.0)
    assert complete["events"] == [{"index": 7}]
    assert complete["pending_bytes"] == 0


def test_concurrent_writers_are_all_delivered(tmp_path):
    stream = tmp_path / "events.ndjson"
    writers = [spawn_writer(stream, 0.0, 5, writer_id) for writer_id in (1, 2)]
    for writer in writers:
        writer.wait(timeout=15)
    result = tail(stream, cursor=0, limit=0, timeout=2.0)
    assert len(result["events"]) == 10
    assert len({(event["writer"], event["index"]) for event in result["events"]}) == 10


def test_cursor_file_roundtrip(tmp_path):
    cursor = tmp_path / "cursor.txt"
    assert read_cursor(cursor, default=11) == 11
    write_cursor(cursor, 42)
    assert read_cursor(cursor) == 42


def test_worker_subscribe_persists_cursor(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "worker_op_subscribe", ROOT / "python" / "worker_op_subscribe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    stream = tmp_path / "events.ndjson"
    cursor = tmp_path / "cursor.txt"
    for index in range(3):
        publish(stream, {"index": index})
    first = module.op_subscribe(None, {"path": str(stream), "cursor_path": str(cursor), "limit": 2})
    value = first[0]["done"]["output"]["value"]
    assert [event["index"] for event in value["events"]] == [0, 1]
    assert read_cursor(cursor) == value["next_cursor"]
    second = module.op_subscribe(None, {"path": str(stream), "cursor_path": str(cursor), "limit": 2})
    assert [event["index"] for event in second[0]["done"]["output"]["value"]["events"]] == [2]