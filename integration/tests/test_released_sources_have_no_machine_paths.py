"""已发布源码里不许出现本机绝对路径、私有服务器路径或 work/ 依赖。

`test_scripts_no_legacy_home.py` 只扫 scripts/ 与 tools/；`python/`（worker 操作）、
`atlas_runtime/`、`crates/` 一直在闸外，bonsai worker 操作因此带着私有根目录、
写死的解释器路径和一台私有服务器上的书稿路径进了发行树。这个闸把范围补齐到整个
已发布源码树（含根级文档与清单）。模式即数据的三个文件（扫描器自身）显式排除。
"""
from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PATTERNS = (
    (re.compile(r"/public/home/[^/\s\"']+/"), "公共集群 home"),
    (re.compile(r"(?<![A-Za-z0-9])/(?:home|Users)/[^/\s\"']+/"), "本机用户 home"),
    (re.compile(r"/root/(?:private_data|autodl-tmp)/"), "私有根目录"),
    (re.compile(r"(?<![A-Za-z0-9])/root(?![A-Za-z0-9])"), "root 绝对路径"),
    (re.compile(r"work/atlas_2026\d+/"), "历史 work 根"),
    # work/ 下以连字符命名的实验现场（如 work/atlas-decoder-duel-…）与旧 work 根同级：
    # 它们同样只在原始研究机器上存在，不能进入发行树。
    (re.compile(r"(?<![A-Za-z0-9_.-])work/atlas-[\w.-]+"), "work 实验现场（连字符形态）"),
    (re.compile(
        r"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?:Users|Atlas|工作台|models|experiments|root)[\\/]",
        re.IGNORECASE,
    ), "盘符路径"),
)

#: 这些文件把上面的模式当数据写在里面（扫描器自身），不是路径依赖。
PATTERN_DATA_FILES = frozenset({
    "integration/tests/test_released_sources_have_no_machine_paths.py",
    "integration/tests/test_scripts_no_legacy_home.py",
    "scripts/pr_review.py",
})

SOURCE_DIRS = (
    "python", "atlas_runtime", "crates", "integration", "scripts", "tools",
    "docs", "schemas", "discipline", "external", "integrations",
)
ROOT_SUFFIXES = {".md", ".toml", ".json", ".lock"}
SOURCE_SUFFIXES = {
    ".py", ".rs", ".toml", ".json", ".md", ".sh", ".sbatch",
    ".yaml", ".yml", ".txt", ".js", ".css", ".html",
}
SKIP_DIRS = {
    ".git", "target", "__pycache__", ".venv", ".pytest_cache",
    ".atlas-bin", "node_modules",
}


def _released_files():
    for name in SOURCE_DIRS:
        base = ROOT / name
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for filename in sorted(filenames):
                path = Path(dirpath) / filename
                if path.suffix in SOURCE_SUFFIXES:
                    yield path
    for path in sorted(ROOT.iterdir()):
        if path.is_file() and path.suffix in ROOT_SUFFIXES:
            yield path


class ReleasedSourcesHaveNoMachinePathsTest(unittest.TestCase):
    def test_no_released_source_binds_a_machine_or_private_path(self) -> None:
        offenders: list[str] = []
        for path in _released_files():
            rel = path.relative_to(ROOT).as_posix()
            if rel in PATTERN_DATA_FILES:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern, label in PATTERNS:
                for match in pattern.finditer(text):
                    offenders.append(f"{rel}：{label} {match.group(0)!r}")
        self.assertEqual(
            offenders, [],
            "已发布源码重新绑定本机/私有路径：\n" + "\n".join(offenders),
        )


if __name__ == "__main__":
    unittest.main()
