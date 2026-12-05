#!/usr/bin/env python3
"""Report relative Markdown links whose target files are missing.

Scope and boundaries (kept deliberately narrow):

- Sources are ``*.md`` files under the repository root. The top-level
  directories in ``SKIP_DIRS`` are pruned; see the rationale next to that
  constant.
- Only inline Markdown links ``[text](target)`` are parsed. Reference-style
  links (``[text][ref]``), autolinks, bare URLs and HTML ``<a href=...>`` are
  not parsed. Images (``![alt](src)``) are skipped.
- Targets with an ``http://`` / ``https://`` / ``mailto:`` scheme, pure anchors
  (``#section``) and protocol-relative ``//host/path`` targets are ignored.
- Relative targets resolve against the directory of the Markdown file that
  contains them; targets starting with ``/`` resolve against the repository
  root.
- A trailing ``#fragment`` does not affect existence checking: only the file
  (or directory) must exist. The anchor itself is **not** validated here
  because no heading/id index is built.
- Links inside fenced code blocks (``` / ~~~) and inline code spans are
  ignored because Markdown renders them as code, not links. Indented (four
  space) code blocks are not special-cased.
- The script only reports; it never edits documentation.
- Portable mode (``--portable``) additionally scans every Markdown file for
  references to local artifact paths under ``work/``. Fenced command examples are exempt: a
  ``work/`` path *inside* a command shows where outputs go on the caller's
  machine. Prose references point at files that only exist in the author's
  local workspace — the canonical record for those is the development log.

Output shape (also written to ``integration/doc-links.json`` by default)::

    {"markdownFiles": N, "missing": [{"from": "...", "target": "..."}]}

``from`` is repository-relative and ``target`` is recorded exactly as written.
The snapshot is only regenerated in the default mode; ``--check`` is read-only.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas_runtime.py_discipline import declared
from atlas_runtime.tool_args import parse

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Top-level directories that are not authored documentation:
# - ".git": VCS metadata; may contain pack files and hook templates, not docs.
# - "target": Cargo build output (generated rustdoc static files churn per build).
# - "work": local experiment artifacts and superseded archival snapshots; they
#   are historical evidence, not the stable documentation set, and are often
#   pruned/moved between review rounds. Links *to* work/ from tracked docs are
#   still checked when they appear in a scanned source file.
SKIP_DIRS = declared('check_doc_links.SKIP_DIRS')

LINK_RE = re.compile(
    r"(?<!!)\[([^\]\n]*)\]\(\s*(<[^>\n]*>|[^)\s\n]+)"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"
)
FENCED_CODE_RE = re.compile(r"(?ms)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\r?\n.*?^[ \t]{0,3}\1[ \t]*\r?$")
INLINE_CODE_RE = re.compile(r"`+[^`\n]*`+")
EXTERNAL_PREFIXES = tuple(declared('check_doc_links.EXTERNAL_PREFIXES'))

#: 本地产物路径引用（work/<segment>…，含 ``../work/…`` 形态）。前一个字符若属于
#: 词成分（字母数字或下划线/连字符）则不是独立路径（如 ``network/``），不报。
LOCAL_ARTIFACT_RE = re.compile(r"(?<![A-Za-z0-9_-])work/[A-Za-z0-9_][A-Za-z0-9_./-]*")



def markdown_files(root: Path) -> list[Path]:
    """Return every Markdown file below ``root``, skipping ``SKIP_DIRS``."""
    root = Path(root).resolve()
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # 每一层都排除缓存/自动产物：嵌套的 atlas_runtime/.pytest_cache 也一样。
        dirnames[:] = sorted(name for name in dirnames if name not in SKIP_DIRS)
        for name in sorted(filenames):
            if name.endswith(".md"):
                found.append(Path(dirpath) / name)
    return found


def strip_code(text: str) -> str:
    """Remove fenced blocks and inline code spans before link extraction."""
    return INLINE_CODE_RE.sub("", FENCED_CODE_RE.sub("", text))


def extract_targets(text: str) -> list[str]:
    targets = []
    for match in LINK_RE.finditer(strip_code(text)):
        target = match.group(2)
        if target.startswith("<") and target.endswith(">"):
            target = target[1:-1]
        targets.append(target)
    return targets


def is_ignored(target: str) -> bool:
    lowered = target.lower()
    return (
        not target
        or target.startswith("#")
        or target.startswith("//")
        or lowered.startswith(EXTERNAL_PREFIXES)
    )


def resolve_target(root: Path, source: Path, target: str) -> Path | None:
    path = target.split("#", 1)[0]
    if not path:
        return None
    if path.startswith("/"):
        return root.joinpath(path.lstrip("/"))
    return source.parent.joinpath(path)


def ignored_paths(root: Path, paths: set[Path]) -> set[Path]:
    payload = b"".join(os.fsencode(path.as_posix()) + b"\0" for path in sorted(paths))
    if not payload:
        return set()
    result = subprocess.run(["git", "check-ignore", "-z", "--stdin"], cwd=root, input=payload, capture_output=True)
    if result.returncode not in (0, 1):
        raise ValueError(result.stderr.decode(errors="replace").strip())
    return {Path(os.fsdecode(path)) for path in result.stdout.split(b"\0") if path}


def check_links(root: Path, *, portable_only: bool = False) -> dict:
    """Return missing links. Portable mode reports links outside the Git checkout separately."""
    root = Path(root).resolve()
    files = markdown_files(root)
    missing: list[dict] = []
    local_resources: list[dict] = []
    local_artifacts: list[dict] = []
    links = []
    for source in files:
        text = source.read_text(encoding="utf-8", errors="replace")
        if portable_only:
            body = FENCED_CODE_RE.sub("", text)
            for match in LOCAL_ARTIFACT_RE.finditer(body):
                target = match.group(0)
                if target == "work/agent" or target.startswith("work/agent/"):
                    continue  # 文档化的默认任务根，不是本机产物引用
                local_artifacts.append({"from": source.relative_to(root).as_posix(),
                                        "target": target})
        for target in extract_targets(text):
            if is_ignored(target):
                continue
            candidate = resolve_target(root, source, target)
            if candidate is not None:
                links.append(({"from": source.relative_to(root).as_posix(), "target": target},
                              Path(os.path.abspath(candidate))))
    ignored = ignored_paths(root, {path.relative_to(root) for _, path in links
                                  if path != root and path.is_relative_to(root)}) if portable_only else set()
    for row, path in links:
        if portable_only and (not path.is_relative_to(root) or path.relative_to(root) in ignored):
            local_resources.append(row)
        elif not path.exists():
            missing.append(row)
    missing.sort(key=lambda item: (item["from"], item["target"]))
    local_artifacts.sort(key=lambda item: (item["from"], item["target"]))
    report = {"markdownFiles": len(files), "missing": missing}
    if portable_only:
        report["localResources"] = local_resources
        report["localArtifacts"] = local_artifacts
    return report


def write_report(report: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse("doc_links", sys.argv[1:] if argv is None else argv)

    portable = bool(getattr(args, "portable", False))
    report = check_links(ROOT, portable_only=portable)

    if not args.check:
        out = Path(args.out).expanduser()
        if not out.is_absolute():
            out = Path.cwd() / out
        write_report(report, out)

    local_resources = report.get("localResources", [])
    local_artifacts = report.get("localArtifacts", [])
    has_failures = bool(report["missing"] or (portable and (local_resources or local_artifacts)))

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.check:
        for item in report["missing"]:
            print(f"MISSING {item['from']} -> {item['target']}")
        for item in local_resources:
            print(f"NON_PORTABLE {item['from']} -> {item['target']}")
        for item in local_artifacts:
            print(f"LOCAL_ARTIFACT {item['from']} -> {item['target']}")
        print(
            f"{len(report['missing'])} missing, {len(local_resources)} non-portable link(s), "
            f"{len(local_artifacts)} local artifact reference(s) "
            f"in {report['markdownFiles']} markdown file(s)"
        )
    else:
        print(f"wrote {out}: {report['markdownFiles']} markdown files, {len(report['missing'])} missing links")

    return 1 if args.check and has_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
