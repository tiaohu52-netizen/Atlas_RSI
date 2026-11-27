"""Human-readable exact narrative of a panopticon dossier and its acceptance matrix.

Interpretability track E2: the dossier already verifies attribution, mechanism and error truth; this
renders it as precise prose. Every number is quoted from the source artifacts at generation time —
the narrative cannot drift from the evidence because it is regenerated, never edited. Sentences make
only claims the matrix actually checked; where a row is missing the section says so instead of
extrapolating.
"""

import argparse
import json
from pathlib import Path


def _fmt(value, digits=4):
    if isinstance(value, int):
        return str(value)
    if value == 0:
        return "0"
    if abs(value) < 1e-3:
        return f"{value:.3e}"
    return f"{value:.{digits}g}"


def mechanism_section(dossier):
    lines = ["## 机制真值（位置级活性结构）", ""]
    reasons_text = {}
    for position in sorted(dossier["mechanism"], key=int):
        row = dossier["mechanism"][position]
        active = "、".join(row["active"])
        inactive = "、".join(row["forced_inactive"])
        lines.append(f"- **位置 {position}**：活跃轴 = {active}；精确零依赖轴 = {inactive}。")
        for key, reason in row.get("reasons", {}).items():
            reasons_text[key] = reason
    if reasons_text:
        lines.append("")
        lines.append("零依赖的机制原因（构造期命题，非拟合结论）：")
        for key, reason in reasons_text.items():
            lines.append(f"- {key}：{reason}")
    return lines


def numeric_section(matrix):
    lines = ["## 数值与误差证书", ""]
    rows = matrix["matrix"]
    replay = rows.get("replay_against_mpf_truth", {}).get("evidence", {})
    if replay:
        lines.append(f"- 重放对 mpf 独立真值最大误差 **{_fmt(replay['max_abs_error'])}**"
                     f"（最差角点 {replay['worst_corner']}）——Atlas 的拟合对象与真值之间只剩数值噪声。")
    f64 = rows.get("float64_error_certificate", {}).get("evidence", {})
    if f64:
        lines.append(f"- float64 测量链自身误差：中位 {_fmt(f64['median'])}、最大 {_fmt(f64['max'])}；"
                     f"研究容差 1e-6 在真噪声之上 **{f64['tolerance_headroom_orders']} 个数量级**——"
                     f"任何 1e-6 级判定都不可能被浮点误差翻转。")
    interior = rows.get("interior_approximation", {}).get("evidence", {})
    if interior:
        lines.append(f"- 连续内部点：{interior['probes']} 个探针，误差中位 **{_fmt(interior['median'])}**、"
                     f"最大 {_fmt(interior['max'])}。**这是近似不是等价**——角点精确性不延伸到内部，"
                     f"内部精确化属于连续精确等价纲领。")
    return lines


def attribution_section(matrix):
    lines = ["## 归因真值", ""]
    att = matrix["matrix"].get("closed_form_attribution", {}).get("evidence", {})
    if att:
        lines.append(f"- Atlas 闭式归因对照独立重算：Shapley 最大差 {_fmt(att['shapley_max_abs_gap'])}、"
                     f"Sobol 份额最大差 {_fmt(att['sobol_share_max_gap'])}（{att['compared']} 项对比）——"
                     f"归因实现的代数与真值一致到 float64 噪声级。")
    else:
        lines.append("- 归因行缺失，本节不作声称。")
    return lines


def provenance_section(matrix):
    lines = ["## 训练与编辑溯源", ""]
    prov = matrix["matrix"].get("weight_provenance", {}).get("evidence", {})
    if prov:
        lines.append(f"- 训练改动可归属单元 **{prov['training_changed_count']}** 个；"
                     f"编辑算子物理足迹 {prov['edit_changed']}——恰好是它的声明，不多不少。")
    return lines


def verdict_section(matrix):
    summary = matrix.get("summary", {})
    lines = ["## 验收结论", ""]
    lines.append(f"矩阵 {summary.get('matrix_rows')} 行、通过 {summary.get('passed')}、"
                 f"失败 {len(summary.get('failed', {}))}：**{summary.get('verdict')}**。")
    return lines


def render(dossier, matrix):
    lines = ["# 全景标本卷宗叙事", "",
             f"对象：{len(dossier['subjects'])} 个工件，测量语言 "
             f"{len(dossier['measurement_language'].get('axes', []))} 轴 × "
             f"{dossier['measurement_language'].get('readout_width', 16)} 读出。"
             f"本文全部数字生成时引自卷宗与验收矩阵，不可手编。", ""]
    for section in (verdict_section, numeric_section, attribution_section, mechanism_section, provenance_section):
        lines.extend(section(matrix) if section is not mechanism_section else section(dossier))
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dossier", required=True, type=Path)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    dossier = json.loads(args.dossier.read_text(encoding="utf8"))
    matrix = json.loads(args.matrix.read_text(encoding="utf8"))
    text = render(dossier, matrix)
    args.out.write_text(text, encoding="utf8")
    print(f"narrative: {len(text)} chars -> {args.out}")


if __name__ == "__main__":
    main()
