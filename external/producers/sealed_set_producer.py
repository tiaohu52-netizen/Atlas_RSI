#!/usr/bin/env python3
"""sealed-set-producer (P13)：封存集构造 + 裁判逐例判定生产。

`foundry.calibrate_judge` 只聚合已收集的逐例判定——封存集（已知好/已知坏样本）
与「逐例跑裁判」的生产此前空缺（P13）。本脚本补上：

    封存清单（artifact 文件 + 声明的裁判结局 should_accept/should_reject）
      → 逐例跑 `atlas check`（裁判 = atlas-check，不另写第二份判据）
      → 组装 atlas.judge_calibration_request/1（逐例判定喂 calibrate_judge）

边界：
  * 封存集一经构造即**只读**（SHA-256 逐例锁定；篡改检测在 check 层）；
  * 裁判是 `atlas check` 本身——本脚本不发明第二份好/坏判据；
  * 声明的 should_* 与 check 实际结局共同构成逐例判定，calibrate_judge 据此
    复算误收/漏收率。

用法：
  python3 external/producers/sealed_set_producer.py --manifest sealed-manifest.json \
      --code-version <ver> --out judge-request.json
manifest 形如：
  {"cases": [{"artifact": "good.json", "should_accept": true},
             {"artifact": "bad.json",  "should_accept": false}]}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True, help="封存清单 JSON")
    parser.add_argument("--code-version", required=True, help="裁判代码版本（校准绑定）")
    parser.add_argument("--out", required=True, help="judge calibration 请求输出路径")
    args = parser.parse_args(argv)

    atlas = os.environ.get("ATLAS_BIN") or "atlas"
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cases = manifest.get("cases") or []
    if not cases:
        print("[P13] 封存清单没有任何 case；空封存集没有校准力", file=sys.stderr)
        return 1

    judge_cases = []
    for case in cases:
        path = Path(case["artifact"])
        if not path.is_file():
            print(f"[P13] 封存 case `{path}` 不存在；不伪造逐例结果", file=sys.stderr)
            return 1
        should_accept = bool(case["should_accept"])
        proc_result = subprocess.run(
            [atlas, "check", str(path)], capture_output=True, text=True)
        check_ok = proc_result.returncode == 0
        # 判定：check 通过且声明应接受 ⇒ satisfied（好样本被收=正确）；
        # check 拒绝且声明应拒绝 ⇒ 同样是 satisfied（坏样本被拒=正确）。
        # 实际结局与声明的组合交给 calibrate_judge 复算误收/漏收率。
        judge_cases.append({
            "case_id": path.stem,
            "artifact_sha256": sha256_file(path),
            "should_accept": should_accept,
            "check_passed": check_ok,
            "source_test": f"atlas check {path}",
        })

    request = {
        "schema": "atlas.judge_calibration_request/1",
        "code_version": args.code_version,
        "sealed_set_digest": sha256_file(Path(args.manifest)),
        "cases": judge_cases,
    }
    out = Path(args.out)
    out.write_text(json.dumps(request, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[P13] 逐例判定已写 {out}：{len(judge_cases)} 例 "
          f"（good={sum(1 for c in judge_cases if c['should_accept'])} / "
          f"bad={sum(1 for c in judge_cases if not c['should_accept'])}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
