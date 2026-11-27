#!/usr/bin/env bash
# tools/pin_deps.sh -- 把传递依赖钉到 **cargo 1.75 能编** 的版本
#
# 为什么要它：crates.io 的最新版普遍已经 edition2024，而远端只有 cargo/rustc 1.75
# （没有 rustup，装新工具链要下几百 MB，镜像只有 ~25 KB/s，不划算）。
# 做法是**钉版本**，不动工具链。
#
# 关键点：**降父 crate，不降子 crate**。
#   time-core 是 time 的子 crate，单降 time-core 会被 time 的版本约束挡住
#   （cargo 会报 "perhaps a crate was updated and forgotten to be re-vendored"）；
#   要降就降 time --precise 0.3.36，它会连带把 time-core 带到 0.1.2。
#
# 幂等：已钉好时 cargo update 会报 "not a valid version" 或直接成功，不影响结果。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

pin() {  # pin <crate> <version>
  if cargo update -p "$1" --precise "$2" 2>/tmp/pin_err.txt; then
    echo "[pin] $1 → $2 ✓"
  else
    echo "[pin] $1 → $2 跳过（$(tail -1 /tmp/pin_err.txt | cut -c1-110)）"
  fi
}

[ -f Cargo.lock ] || cargo generate-lockfile

# 已知可用组合（2026-10-21 在 cargo 1.75 上实测通过）
pin url 2.5.0            # url 2.5.3+ → idna 1.x → idna_adapter → edition2024
pin idna_adapter 1.2.1   # 1.2.2 要 edition2024
pin time 0.3.36          # 0.3.42+ 要 edition2024 / MSRV 1.81；连带 time-core 0.1.2
pin uuid 1.10.0          # 1.21+ 超 MSRV
pin powerfmt 0.2.0       # 0.2.1 要 rustc 1.79

echo "[pin] 当前锁文件里的关键版本："
grep -A1 -E '^name = "(url|idna|idna_adapter|time|time-core|uuid|powerfmt|jsonschema)"$' Cargo.lock \
  | grep -E '^(name|version)' | paste - - | sed 's/name = //; s/version = //' | tr -d '"'

echo "[pin] 完成；接着 cargo test --no-run 验证"
python3 -B scripts/build_atlas.py --run cargo test --no-run
