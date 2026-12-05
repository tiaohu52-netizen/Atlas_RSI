"""Rebuild the local Chinese fiction panel from an actual SFT run and two text sources."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


DATASET = Path("04_MASTER/v2_cleanb_20260920/sft_v2cleanb.jsonl")
MANIFEST = DATASET.with_name("subset_manifest.json")
RECEIPT = Path("训练实况/gemma4_sft_v2cleanb_DONE.json")
SOURCE_CLEAN = Path("01_source-clean")
CAD_TENSORS = Path("00_总控/sft27b_build/batch_cad_loss_v1/tensors")
TASK = "你是一位中文网文写作助手，根据用户提供的设定与文风要求续写小说正文，直接输出正文，不加任何解释。"
SPACE = re.compile(r"[\s\ufeff]+")
TITLE = re.compile(r"^第[0-9一二三四五六七八九十百千零两]+[章节回][^\n]*\n")
BOUNDARY = re.compile(r"[。！？；，：——]")

# Each pair gives the historical JSONL line and chapter_index. Only the first
# outline clause is considered, with any retained setting specified below.
PICKS = (
    ("train", "临安不夜侯", "临安不夜侯-完结.txt", ((320, 2), (326, 8), (330, 12))),
    ("train", "志怪书", "志怪书 作者：金色茉莉花.txt", ((900, 2), (906, 8), (912, 14))),
    ("train", "天人图谱", "天人图谱 作者：误道者.txt", ((744, 2), (747, 5), (756, 14))),
    ("train", "都重生了谁谈恋爱啊", "都重生了谁谈恋爱啊精校完结.txt", ((1535, 2), (1541, 8), (1547, 14))),
    ("train", "我有一个修仙世界", "我有一个修仙世界 作者：纯九莲宝灯.txt", ((964, 2), (967, 5), (973, 11))),
    ("train", "生活系游戏", "生活系游戏 作者：吨吨吨吨吨.txt", ((1298, 2), (1301, 5), (1307, 11))),
    ("dev", "冬日重现", "冬日重现_1044572097.txt", ((598, 2), (607, 11), (610, 14))),
    ("dev", "大美时代", "大美时代.txt", ((703, 2), (706, 5), (712, 11))),
    ("test", "人在东京，职业养马", "人在东京，职业养马.txt", ((1889, 11), (2257, 15), (334, 17))),
    ("test", "从破产川菜馆开始", "从破产川菜馆开始_1044818845.txt", ((366, 37), (369, 40), (372, 43))),
    ("test", "以神通之名", "以神通之名_1044896207.txt", ((1771, 5), (1774, 8), (1777, 11))),
)

SETTINGS = {
    320: "天申节为宋帝赵构诞辰",
    326: "杨沅穿越后游荡到青石巷，被宋家女儿鹿溪接济",
    703: "艺考制度要求考生通过素描和色彩表达两科考试，再参加高考",
    706: "中国画用线条勾外轮廓再填色，强调想象力和神韵",
    712: "刻印章需在方寸之间心中有谱且是镜像纹样",
    744: "禁止携带额外武器工具",
    747: "武毅大学堂复试沿惯例由一名高年级学员与考生对抗",
    756: "呼吸法只是最基础的功夫",
    964: "学校修炼室分三档对应高一至高三，高三为一阶上品",
    1301: "江家食谱里自有一套门道",
    1774: "生命补剂按纯度划分为不同阶次，属于管制战略消耗品",
}

# Author-text anchors for paired input swaps. Each is checked against the exact
# context, target, conditioned fields, and every other selected chapter in its book.
ANCHORS = {
    320: ("乌古论盈歌",),
    598: ("回溯",),
    607: ("白色",),
    610: ("头顶",),
    1889: ("赛马娘",),
    2257: ("小栗帽",),
    369: ("周卫国",),
    372: ("乖乖",),
    1774: ("老道士",),
    1777: ("卷宗", "报告"),
}

STYLE_LABEL = re.compile(r"^\[(?:框架|梗|语体|节奏|距离)\] [^\n]+$", re.MULTILINE)
SITE_FOOTER = re.compile(r"\s*喜欢生活系游戏：\(\)生活系游戏。\s*\Z")


def digest(value):
    return sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def compact(text):
    return SPACE.sub("", text)


def unique_start(text, phrase):
    start = text.find(phrase)
    if start < 0 or text.find(phrase, start + 1) != -1:
        raise ValueError("source window must occur exactly once")
    return start


def text_window(full, compact_full, needle, path, encoding, file_hash):
    """Locate the untouched decoded source range using a whitespace-only comparison."""
    plain = compact(needle)
    start = unique_start(compact_full, plain)
    # A 24-character prefix narrows the raw search to very few locations.
    head = re.compile(r"[\s\ufeff]*".join(map(re.escape, plain[:24])))
    for match in head.finditer(full):
        if len(compact(full[:match.start()])) != start:
            continue
        cursor = match.end()
        remaining = len(plain) - 24
        while remaining:
            if not full[cursor].isspace() and full[cursor] != "\ufeff":
                remaining -= 1
            cursor += 1
        result = full[match.start():cursor]
        if compact(result) != plain:
            raise ValueError("decoded source range does not reconstruct SFT text")
        return result, {
            "path": str(path.resolve()),
            "encoding": encoding,
            "file_sha256": file_hash,
            "char_start": match.start(),
            "char_end_exclusive": cursor,
            "lines_1based": [full.count("\n", 0, match.start()) + 1, full.count("\n", 0, cursor) + 1],
            "text_sha256": digest(result),
        }
    raise ValueError("could not recover decoded source coordinates")


def decode_file(path, encodings):
    value = path.read_bytes()
    for encoding in encodings:
        try:
            return value.decode(encoding), encoding, digest(value)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"could not decode {path}")


def panel_row(record, line, chapter, split, book, book_path, book_source, root):
    fields = record["student_input"]
    if record["book"] != book or record["chapter_index"] != chapter or record["version"] != "v2_full":
        raise ValueError(f"historical SFT row identity changed at line {line}")
    tensor_path = root / CAD_TENSORS / f"{record['sample_id']}.json"
    tensor = json.loads(tensor_path.read_bytes())
    if (len(tensor["char_to_step"]) != len(record["target_text"])
            or any(len(tensor[key]) != tensor["seq_len"]
                   for key in ("node_weights", "node_types", "action_gates"))):
        raise ValueError("historical CAD trainer would exclude the SFT row")
    target_path = root / SOURCE_CLEAN / book / record["source_file"]
    context_path = target_path.with_name(f"ch_{chapter - 1:04d}.txt")
    target_chapter, _, _ = decode_file(target_path, ("utf-8-sig",))
    context_chapter, _, _ = decode_file(context_path, ("utf-8-sig",))
    target = TITLE.sub("", record["target_text"].lstrip("\ufeff\r\n"), count=1)
    endings = [m.start() for m in re.finditer(r"\r?\n", target) if 320 <= m.start() <= 580]
    if not endings:
        raise ValueError("no early paragraph boundary in author target")
    target = target[:endings[0]].strip()
    if compact(target) not in compact(target_chapter)[:1000]:
        raise ValueError("SFT target excerpt disagrees with current chapter opening")

    raw_context = record["previous_ending"].strip()
    if not compact(context_chapter).endswith(compact(raw_context)):
        raise ValueError("SFT context disagrees with the previous chapter ending")
    context = SITE_FOOTER.sub("", raw_context) if book == "生活系游戏" else raw_context
    if len(compact(context)) < 80:
        raise ValueError("author context is too short")

    full, compact_full, encoding, file_hash = book_source
    raw_target, target_ref = text_window(full, compact_full, target, book_path, encoding, file_hash)
    raw_context, context_ref = text_window(full, compact_full, context, book_path, encoding, file_hash)
    distance = target_ref["char_start"] - context_ref["char_end_exclusive"]
    if not 0 <= distance <= 750:
        raise ValueError(f"previous chapter and target are not adjacent in original: {distance}")

    outline = BOUNDARY.split(fields["章纲"], maxsplit=1)[0]
    if not 4 <= len(outline) <= 84:
        raise ValueError("chapter opening cue is missing or unexpectedly long")
    setting = SETTINGS.get(line)
    if setting and setting not in fields["本章必要世界观设定"]:
        raise ValueError("selected setting no longer matches its original SFT field")
    style = "\n".join(STYLE_LABEL.findall(fields["文风要求"]))
    conditioned = [TASK, f"【章纲开端】\n{outline}"]
    if setting:
        conditioned.append(f"【本章必要世界观设定】\n{setting}")
    if style:
        conditioned.append(f"【文风要求】\n{style}")
    static_prompt = "\n\n".join(conditioned)
    prompt = f"{static_prompt}\n\n【上一章结尾】\n{raw_context}"
    raw_compact = compact(raw_target)
    prompt_compact = compact(prompt)
    if any(raw_compact[i:i + 20] in prompt_compact for i in range(len(raw_compact) - 19)):
        raise ValueError("prompt repeats a 20-character target window")

    return {
        "id": record["sample_id"], "split": split, "book": book, "chapter": chapter,
        "prompt": prompt, "context": raw_context, "target": raw_target,
        "anchors": [],
        "source": {
            "sft_path": str((root / DATASET).resolve()),
            "sft_line_1based": line,
            "sft_record_sha256": digest(json.dumps(record, ensure_ascii=False, sort_keys=True)),
            "sft_target_field_sha256": digest(record["target_text"]),
            "sft_context_field_sha256": digest(record["previous_ending"]),
            "sft_field_sha256": {key: digest(value) for key, value in fields.items() if isinstance(value, str)},
            "cleaned_target_chapter": str(target_path.resolve()),
            "cleaned_context_chapter": str(context_path.resolve()),
            "context": context_ref,
            "target": target_ref,
            "characters_between_original_context_and_target": distance,
            "outline": outline,
            "setting": setting,
            "style_labels": style.splitlines(),
            "dropped_sft_fields": ["前面的必要剧情", "当前世界状态", "当前角色状态", "余下章纲", "文风要求基调/锚点", "书档链接"],
            "context_dropped_website_footer": context != record["previous_ending"].strip(),
            "prompt_sha256": digest(prompt),
        },
    }


def build_panel(sft_root, books_root):
    dataset = sft_root / DATASET
    lines = dataset.read_bytes()
    manifest = json.loads((sft_root / MANIFEST).read_text(encoding="utf-8-sig"))
    dataset_hash = digest(lines)
    if dataset_hash != manifest["sha256"]:
        raise ValueError("SFT bytes disagree with the historical subset manifest")
    records = lines.decode("utf-8-sig").split("\n")
    rows = []
    for split, book, book_file, picks in PICKS:
        book_path = books_root / book_file
        original, encoding, book_hash = decode_file(book_path, ("utf-8-sig", "gb18030"))
        book_source = (original, compact(original), encoding, book_hash)
        selected = []
        for line, chapter in picks:
            try:
                selected.append(panel_row(json.loads(records[line - 1]), line, chapter, split, book,
                                          book_path, book_source, sft_root))
            except ValueError as exc:
                raise ValueError(f"{book} chapter {chapter}, SFT row {line}: {exc}") from exc
        for row in selected:
            own_context = compact(row["context"])
            own_target = compact(row["target"][:190])
            other_texts = [compact(other["prompt"] + other["target"]) for other in selected if other is not row]
            conditioned = compact(row["prompt"].split("【上一章结尾】", 1)[0])
            row["anchors"] = [a for a in ANCHORS.get(row["source"]["sft_line_1based"], ())
                              if a in own_context and a in own_target and a not in conditioned
                              and all(a not in other for other in other_texts)]
        rows.extend(selected)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate SFT sample in panel")
    if len({r["source"]["target"]["file_sha256"] for r in rows}) != len(PICKS):
        raise ValueError("source editions collide across book groups")
    return {
        "version": 1,
        "rows": rows,
        "counts": dict(Counter(r["split"] for r in rows)),
        "provenance": {
            "sft_sha256": dataset_hash,
            "sft_manifest": str((sft_root / MANIFEST).resolve()),
            "historical_run_receipt": str((sft_root / RECEIPT).resolve()),
            "historical_run_receipt_sha256": digest((sft_root / RECEIPT).read_bytes()),
            "test_scope": "Book-held-out in this panel. All selected rows come from historical training material.",
            "target_scope": "One continuous author-written opening excerpt from each source. No single correct continuation is assumed.",
            "condition_scope": "Author-written previous ending, chapter opening cue and vetted fields excerpted from retrospective SFT inputs.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-root", type=Path, required=True,
                        help="Historical SFT package root supplied by the caller")
    parser.add_argument("--books-root", type=Path, required=True,
                        help="Source-book root supplied by the caller")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] /
                        "work/creative-operator-balance-20261123/panel.json")
    args = parser.parse_args()
    panel = build_panel(args.sft_root, args.books_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(panel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"counts": panel["counts"], "sha256": digest(args.output.read_bytes())}))


if __name__ == "__main__":
    main()
