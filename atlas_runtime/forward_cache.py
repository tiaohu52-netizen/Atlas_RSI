"""Bounded, process-shared index of pure forward observations and their exact bytes."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

from atlas_runtime.contract.generated import schema_id
from .forward_cache_identity import forward_identity as forward_identity


_HEX = re.compile(r"[0-9a-f]{64}\Z")
_CACHE_VERSION = schema_id("forward_cache")
DEFAULT_MAX_BYTES = 64 * 1024 * 1024


def _wire(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def cache_key(execution_identity, framing, observation):
    """Bind the resolved execution and the requested observation semantics."""
    return _digest(_wire([_CACHE_VERSION, execution_identity, framing, observation]))


def _hex(digest):
    if isinstance(digest, str) and digest.startswith("sha256:") and _HEX.fullmatch(digest[7:]):
        return digest[7:]
    raise ValueError("expected a SHA-256 content digest")


def _object_path(root, digest):
    name = _hex(digest)
    return root / "objects" / name[:2] / name


def _atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_limited(path, size):
    with path.open("rb") as stream:
        return stream.read(size + 1)


def _put_object(root, digest, data):
    path = _object_path(root, digest)
    payload = memoryview(data)
    block = 1024 * 1024
    try:
        with path.open("rb") as stream:
            for offset in range(0, len(payload), block):
                if stream.read(block) != payload[offset:offset + block]:
                    break
            else:
                if not stream.read(1):
                    return
    except FileNotFoundError:
        pass
    _atomic_bytes(path, data)


def put_blob(root, data):
    """Publish exact bytes to the Rust atlas-store object layout."""
    digest = _digest(data)
    _put_object(Path(root), digest, data)
    return digest


@contextmanager
def _cache_lock(root):
    """A process-death-safe advisory lock on this cache's own directory."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            def lock():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

        deadline = time.monotonic() + 2
        while True:
            try:
                lock()
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError("forward cache is busy") from exc
                time.sleep(0.01)
        yield  # Closing this handle releases the OS lock, including on exception.


@dataclass(frozen=True)
class _Entry:
    path: Path
    record: dict
    byte_count: int
    created_ns: int

    @property
    def blobs(self):
        return self.record["blobs"]


class ForwardCache:
    """Keep the newest complete observations in a cache-owned atlas-store namespace.

    Keys map to checksummed JSON records that reference SHA-256 objects. A lookup
    copies verified bytes while holding the cache lock, so eviction can never
    invalidate a returned value. Durable output is published separately.
    """

    def __init__(self, root, *, max_bytes=DEFAULT_MAX_BYTES):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("forward cache max_bytes must be a nonnegative integer")
        self.root = Path(root).resolve() / "forward-cache-v1"
        self.max_bytes = max_bytes

    def _entry_path(self, key):
        return self.root / "entries" / (_hex(key) + ".json")

    def _read_entry(self, path):
        stat = path.stat()
        raw = _read_limited(path, min(stat.st_size, self.max_bytes))
        if len(raw) != stat.st_size or len(raw) > self.max_bytes:
            raise ValueError("forward cache entry size mismatch")
        envelope = json.loads(raw)
        record = envelope["record"]
        if (record["schema"] != _CACHE_VERSION or path != self._entry_path(record["key"])
                or envelope["checksum"] != _digest(_wire(record)) or "value" not in record):
            raise ValueError("forward cache entry identity mismatch")
        for digest, size in record["blobs"].items():
            _hex(digest)
            if type(size) is not int or size < 0:
                raise ValueError("invalid cached blob size")
        if stat.st_size + sum(record["blobs"].values()) > self.max_bytes:
            raise ValueError("forward cache entry exceeds budget")
        return _Entry(path, record, stat.st_size, stat.st_mtime_ns)

    def _read_blobs(self, entry):
        blobs = {}
        for digest, size in entry.blobs.items():
            raw = _read_limited(_object_path(self.root, digest), size)
            if len(raw) != size or _digest(raw) != digest:
                raise ValueError("cached blob differs from its content address")
            blobs[digest] = raw
        return blobs

    def lookup(self, key):
        """Return ``(value, {digest: bytes})``, or ``None`` for a cold execution."""
        path = self._entry_path(key)
        try:
            if not self.max_bytes or not path.is_file():
                return None
            with _cache_lock(self.root):
                entry = self._read_entry(path)
                if not entry.record.get("conflict"):
                    return entry.record["value"], self._read_blobs(entry)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            pass
        return None

    def inventory(self, keys):
        """Measure committed records and payloads from one locked cache snapshot."""
        if not self.max_bytes or not self.root.is_dir():
            return {}
        inventory = {}
        with _cache_lock(self.root):
            for key in sorted(set(keys)):
                try:
                    entry = self._read_entry(self._entry_path(key))
                    if entry.record.get("conflict"):
                        continue
                    self._read_blobs(entry)
                except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
                    continue
                inventory[key] = {"value": entry.record["value"], "index_bytes": entry.byte_count,
                                  "blobs": entry.blobs}
        return inventory

    def seed(self, target_root, selection, *, max_bytes):
        """Publish a new cache containing exactly a verified inventory subset."""
        target = ForwardCache(target_root, max_bytes=max_bytes)
        if target.root.exists():
            raise FileExistsError("cache selection requires a new cache namespace")
        target.root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.root.parent, prefix=".forward-selection-") as temp:
            staged = ForwardCache(temp, max_bytes=max_bytes)
            staged.root.mkdir()
            for key, expected in selection.items():
                item = self.lookup(key)
                if item is None or item[0] != expected["value"] or not staged.remember(key, *item):
                    raise ValueError("a selected cache record changed or no longer fits")
            if staged.inventory(selection) != selection:
                raise ValueError("selected cache differs from the verified measured inventory")
            if target.root.exists():
                raise FileExistsError("cache selection requires a new cache namespace")
            staged.root.rename(target.root)
        return str(target.root.parent)

    def _entries(self, current):
        entries = []
        for path in current.parent.iterdir():
            if path.name.startswith(".pending-"):
                path.unlink(missing_ok=True)
            elif path.suffix == ".json" and _HEX.fullmatch(path.stem) and path != current:
                try:
                    entry = self._read_entry(path)
                    if any(_object_path(self.root, digest).stat().st_size != size
                           for digest, size in entry.blobs.items()):
                        raise ValueError("cached blob size changed")
                    entries.append(entry)
                except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
                    path.unlink(missing_ok=True)
        return sorted(entries, key=lambda entry: (entry.created_ns, entry.path))

    def _reclaim(self, entries, needed):
        """Evict oldest records and keep each referenced object only once."""
        references = {digest: 1 for digest in needed.blobs}
        total = needed.byte_count + sum(needed.blobs.values())
        for entry in entries:
            total += entry.byte_count
            for digest, size in entry.blobs.items():
                if digest not in references:
                    total += size
                references[digest] = references.get(digest, 0) + 1

        for entry in entries:
            if total <= self.max_bytes:
                break
            entry.path.unlink(missing_ok=True)
            total -= entry.byte_count
            for digest, size in entry.blobs.items():
                references[digest] -= 1
                if references[digest] == 0:
                    del references[digest]
                    total -= size

        for shard in (self.root / "objects").glob("[0-9a-f][0-9a-f]"):
            if not shard.is_dir() or shard.resolve() != shard:
                continue
            for path in shard.iterdir():
                if path.name.startswith(".pending-") or (
                        _HEX.fullmatch(path.name) and path.name[:2] == shard.name
                        and "sha256:" + path.name not in references):
                    path.unlink(missing_ok=True)

    def _complete_record(self, path):
        try:
            entry = self._read_entry(path)
            self._read_blobs(entry)
            return entry.record
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return None

    def remember(self, key, value, blobs):
        """Atomically publish a complete observation, subject to the cache budget."""
        path = self._entry_path(key)
        if not self.max_bytes:
            return False
        sizes = {digest: len(raw) for digest, raw in blobs.items()}
        if sum(sizes.values()) > self.max_bytes:
            return False
        for digest, raw in blobs.items():
            if not isinstance(raw, bytes) or _digest(raw) != digest:
                raise ValueError("cached bytes do not match their content digest")
        record = {"schema": _CACHE_VERSION, "key": key, "value": value, "blobs": sizes}
        try:
            data = _wire({"record": record, "checksum": _digest(_wire(record))})
        except (TypeError, ValueError, RecursionError):
            return False
        if len(data) + sum(sizes.values()) > self.max_bytes:
            return False
        try:
            with _cache_lock(self.root):
                path.parent.mkdir(exist_ok=True)
                previous = self._complete_record(path)
                if previous is not None and previous.get("conflict"):
                    return False
                if previous is not None and _wire(previous) != _wire(record):
                    record.update(conflict=True, value=None, blobs={})
                    data = _wire({"record": record, "checksum": _digest(_wire(record))})
                    blobs = {}
                entries = self._entries(path)
                self._reclaim(entries, _Entry(path, record, len(data), 0))
                for digest, raw in blobs.items():
                    _put_object(self.root, digest, raw)
                _atomic_bytes(path, data)
        except OSError:
            return False
        return not record.get("conflict", False)
