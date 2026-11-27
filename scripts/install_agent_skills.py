"""Install the repository's agent skills into a skill directory."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=Path.home() / ".agents" / "skills",
                        help="Skill directory used by the agent client")
    parser.add_argument("--force", action="store_true", help="Replace an existing skill")
    args = parser.parse_args()
    source = ROOT / "integrations" / "skills"
    if not source.is_dir():
        print("找不到 integrations/skills；请从 Atlas 检出根目录运行", file=sys.stderr)
        return 1
    args.target.mkdir(parents=True, exist_ok=True)
    installed = []
    for skill in sorted(source.iterdir()):
        if not skill.is_dir() or not (skill / "SKILL.md").is_file():
            continue
        destination = args.target / skill.name
        if destination.exists() and not args.force:
            print(f"跳过已存在的 {destination}；需要更新时加 --force", file=sys.stderr)
            continue
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(skill, destination)
        installed.append(str(destination))
    print("\n".join(installed) if installed else "没有安装新技能")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())