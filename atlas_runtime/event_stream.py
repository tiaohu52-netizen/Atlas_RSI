from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path


@contextlib.contextmanager
def _exclusive(path):
    lock = Path(str(path) + ".lock")
    handle = lock.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def publish(path, event):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    with _exclusive(target):
        with target.open("a", encoding="utf-8", newline="") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def tail(path, cursor=0, limit=100, timeout=0.0, poll_interval=0.05):
    target = Path(path)
    offset = int(cursor)
    events = []
    limit = limit if limit and limit > 0 else None
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        if target.exists():
            with target.open("rb") as handle:
                handle.seek(offset)
                data = handle.read()
            start = 0
            while limit is None or len(events) < limit:
                index = data.find(b"\n", start)
                if index < 0:
                    break
                line = data[start:index]
                start = index + 1
                offset += len(line) + 1
                if line.strip():
                    events.append(json.loads(line.decode("utf-8")))
            if events or time.monotonic() >= deadline:
                break
        elif time.monotonic() >= deadline:
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(poll_interval)
    pending = target.stat().st_size - offset if target.exists() else 0
    return {"events": events, "next_cursor": offset, "pending_bytes": max(0, pending)}


def read_cursor(path, default=0):
    target = Path(path)
    if not target.exists():
        return default
    return int(target.read_text(encoding="utf-8").strip() or default)


def write_cursor(path, cursor):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(str(int(cursor)), encoding="utf-8")
    os.replace(temporary, target)