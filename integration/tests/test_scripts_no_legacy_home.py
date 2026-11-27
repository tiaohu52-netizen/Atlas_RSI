"""No legacy home/work roots in experiment scripts or tools.

The 2026-11-05 cleanup replaced the old absolute defaults with ATLAS_WORK /
atlas_runtime.paths / explicit environment variables. This gate keeps the
experiment scaffolding from silently reintroducing a dead account path.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGACY_PATTERNS = (
    (re.compile(r"/public/home/[^/\s\"']+/"), "公共集群 home"),
    (re.compile(r"(?<![A-Za-z0-9])/(?:home|Users)/[^/\s\"']+/"), "本机用户 home"),
    (re.compile(r"/root/(?:private_data|autodl-tmp)/"), "私有根目录"),
    (re.compile(r"work/atlas_2026\d+/"), "历史 work 根"),
)
DRIVE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?:Users|Atlas|工作台|models|experiments|root)[\\/]",
    re.IGNORECASE,
)


class ScriptsHaveNoLegacyHomeTest(unittest.TestCase):
    def test_scripts_and_tools_have_no_legacy_home_or_work_root(self) -> None:
        offenders: list[str] = []
        for base in (ROOT / "scripts", ROOT / "tools", ROOT / "external" / "executors",
                     ROOT / "integrations"):
            for path in sorted(base.rglob("*")):
                if not path.is_file() or path.suffix not in {".py", ".sh", ".sbatch", ".md"}:
                    continue
                if path == ROOT / "scripts" / "pr_review.py":
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                for pattern, label in LEGACY_PATTERNS:
                    for match in pattern.finditer(text):
                        offenders.append(f"{path.relative_to(ROOT)}：{label} {match.group(0)!r}")
                for match in DRIVE_PATTERN.finditer(text):
                    offenders.append(f"{path.relative_to(ROOT)}：盘符路径 {match.group(0)!r}")
        self.assertEqual(offenders, [], "脚本重新绑定本机路径：\n" + "\n".join(offenders))


if __name__ == "__main__":
    unittest.main()
