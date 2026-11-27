#!/usr/bin/env bash
# Atlas M1：跑完 5 模型 × 15 语料的 probe → profile → calibration → plan。
#
# 为什么用 bash 而不是 Python：除模型侧探针外，编排、调用 Rust CLI、文件命名
# 都属于非训练侧；这里只做进程调度与目录整理，不实现任何测量/统计。
# 探针本身由 atlas_runtime/commands/probe_prescribe.py 完成，Rust 侧负责
# 画像、五闸门、校准与处方。
set -euo pipefail

# 默认使用脚本所在的仓库。
ROOT="${ATLAS_ROOT:-$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"

# This script replays the named M1 study. Device libraries come from the caller's environment.
ATLAS_PYTHON="${ATLAS_PYTHON:-python3}"
ATLAS_BIN="${ATLAS_BIN:-$("$ATLAS_PYTHON" -c 'from atlas_runtime.paths import native_executable; print(native_executable())')}"
export ATLAS_PYTHON ATLAS_BIN

OUT="${OUT:-work/prescribe_m1}"
ANALYSIS="${ANALYSIS:-work/reliability_v1/analysis.json}"
JOBS="${JOBS:-3}"
DEVICE="${DEVICE:-${ATLAS_DEVICE:-auto}}"
# ATLAS_M1_PROBE_OPTIONS points to the JSON method parameters (rank, null_seeds,
# topk, train_chapters, holdout_chapters and seed) for a new probe run.
PROBE="${PROBE:-1}"
PROFILE="${PROFILE:-1}"
CALIBRATE="${CALIBRATE:-1}"
SCREEN="${SCREEN:-1}"
TARGET_RUNGS="${TARGET_RUNGS:-R0,R2,R5}"
MUST_NOT_DEGRADE="${MUST_NOT_DEGRADE:-R3,R4}"
REACHABILITY_FLOOR="${REACHABILITY_FLOOR:-1.0}"
# 探针预算：4 个梯度 batch 足够估计 rank-8 的均值方向；HVP 只取 2 个 batch，
# 因为双反向图的成本远高于一阶。R0/R1/R2/R5 的命中位与 baseline 不受影响。
SEQ_LEN="${SEQ_LEN:-128}"
GRAD_BATCHES="${GRAD_BATCHES:-4}"
HVP_BATCHES="${HVP_BATCHES:-2}"
BATCH="${BATCH:-2}"

MODELS=(distilgpt2 gpt2 gpt2-medium qwen2.5-0.5b qwen3.5-0.8b)
CORPORA=(
  chat_dolly code_mbpp commonsense_hellaswag en_general gsm8k
  instruction_alpaca legal_ecthr math_competition medical_medmcqa
  python_code science_sciq summarization_xsum tinystories
  translation_opus_en_zh zh_instruction
)

mkdir -p "$OUT"/{probes,streams,profiles,plans,logs}

# 本地权重根 / 语料根：不猜（旧默认值是已不存在的账户路径）。
#   paths.py 的 models_dir() 指的是 handover 的 ref/models，不是「按模型名分目录」的
#   本地权重根，所以这里要求显式给出这两个根；缺了就在用到时明确失败。
MODELS_ROOT="${ATLAS_MODELS_ROOT:-}"
CORPORA_ROOT="${ATLAS_CORPORA_ROOT:-}"

model_path() {
  : "${MODELS_ROOT:?请设置 ATLAS_MODELS_ROOT（本地 HF 权重根，其下有 distilgpt2/、gpt2/ 等）}"
  case "$1" in
    distilgpt2) echo "$MODELS_ROOT/distilgpt2" ;;
    gpt2) echo "$MODELS_ROOT/gpt2" ;;
    gpt2-medium) echo "$MODELS_ROOT/gpt2-medium" ;;
    qwen2.5-0.5b) echo "$MODELS_ROOT/qwen2.5-0.5b" ;;
    qwen3.5-0.8b) echo "$MODELS_ROOT/qwen3.5-0.8b-base" ;;
    *) echo "未知模型 $1" >&2; return 1 ;;
  esac
}

corpus_path() {
  : "${CORPORA_ROOT:?请设置 ATLAS_CORPORA_ROOT（语料根，含 corpus_*_chapters.json）}"
  case "$1" in
    zh_instruction) echo "$CORPORA_ROOT/corpus_zh_instruction_coig_chapters.json" ;;
    *) echo "$CORPORA_ROOT/corpus_$1_chapters.json" ;;
  esac
}

run_probe() {
  local m="$1" c="$2"
  local mp cp probe stream log
  mp="$(model_path "$m")"
  cp="$(corpus_path "$c")"
  probe="$OUT/probes/${m}__${c}.probe.json"
  stream="$OUT/streams/${m}__${c}.bin"
  log="$OUT/logs/${m}__${c}.probe.log"
  echo "[probe] $m × $c"
  local request
  request="$("$ATLAS_PYTHON" - "$mp" "$cp" "$c" "$probe" "$stream" <<'PY'
import json, os, sys
from pathlib import Path
model, corpus, name, output, stream = sys.argv[1:]
source = os.environ.get("ATLAS_M1_PROBE_OPTIONS")
options = json.loads(Path(source).read_text(encoding="utf8")) if source else {}
options.update(model="hf:" + model, corpus=corpus, corpus_id=name, out=output, stream_out=stream)
for key in ("seq_len", "grad_batches", "hvp_batches", "batch"):
    options.setdefault(key, int(os.environ[key.upper()]))
options.setdefault("device", os.environ["DEVICE"])
print(json.dumps({"op": "command", "command": "probe_prescribe", "args": options}))
PY
)"
  "$ATLAS_BIN" worker --request "$request" >"$log" 2>&1
}
export -f run_probe model_path corpus_path
export OUT DEVICE SEQ_LEN GRAD_BATCHES HVP_BATCHES BATCH
export MODELS_ROOT CORPORA_ROOT   # 子 shell（bash -c）里的 model_path/corpus_path 要用

if [ "$PROBE" = "1" ]; then
  printf '%s\n' "${MODELS[@]}" | while read -r m; do
    for c in "${CORPORA[@]}"; do
      printf '%s\t%s\n' "$m" "$c"
    done
  done | xargs -P "$JOBS" -n 2 bash -c 'run_probe "$1" "$2"' _
fi

if [ "$PROFILE" = "1" ]; then
  for m in "${MODELS[@]}"; do
    for c in "${CORPORA[@]}"; do
      "$ATLAS_BIN" prescribe profile \
        --probe "$OUT/probes/${m}__${c}.probe.json" \
        --stream "$OUT/streams/${m}__${c}.bin" \
        --out "$OUT/profiles/${m}__${c}.profile.json" \
        >/dev/null
    done
  done
fi

if [ "$CALIBRATE" = "1" ]; then
  "$ATLAS_BIN" prescribe calibrate \
    --analysis "$ANALYSIS" \
    --probe-dir "$OUT/probes" \
    --profile-dir "$OUT/profiles" \
    --out "$OUT/calibration.json" \
    --report "$OUT/calibration_report.json"
fi

if [ "$SCREEN" = "1" ]; then
  for m in "${MODELS[@]}"; do
    for c in "${CORPORA[@]}"; do
      "$ATLAS_BIN" prescribe screen \
        --probe "$OUT/probes/${m}__${c}.probe.json" \
        --profile "$OUT/profiles/${m}__${c}.profile.json" \
        --calibration "$OUT/calibration.json" \
        --target-rungs "$TARGET_RUNGS" \
        --must-not-degrade "$MUST_NOT_DEGRADE" \
        --reachability-floor "$REACHABILITY_FLOOR" \
        --out "$OUT/plans/${m}__${c}.plan.json" \
        >/dev/null
    done
  done
fi

echo "完成：$OUT"
