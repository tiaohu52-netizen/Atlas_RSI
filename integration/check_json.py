"""Parse active JSON and JSONL files without modifying them."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
EXCLUDED = {".sources", ".git", "target", "_backups", "__pycache__", ".pytest_cache"}
files = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix in {".json", ".jsonl"}
         and not EXCLUDED.intersection(p.relative_to(ROOT).parts)]
errors = []
lines_checked = 0
for file in sorted(files):
    try:
        with file.open(encoding="utf-8-sig") as stream:
            if file.suffix == ".jsonl":
                for line_no, line in enumerate(stream, 1):
                    if line.strip():
                        try:
                            json.loads(line)
                        except json.JSONDecodeError as error:
                            errors.append({"file": str(file.relative_to(ROOT)), "line": line_no, "error": str(error)})
                        lines_checked += 1
            else:
                json.load(stream)
    except (ValueError, UnicodeError, OSError) as error:
        errors.append({"file": str(file.relative_to(ROOT)), "error": str(error)})

print(json.dumps({"files": len(files), "jsonl_lines": lines_checked, "errors": errors}, ensure_ascii=False, indent=2))
sys.exit(bool(errors))
