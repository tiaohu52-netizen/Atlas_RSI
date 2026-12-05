"""Build a new book-held-out Chinese fiction panel for repetition replication."""

import argparse
import json
from pathlib import Path

from creative_source_panel import DATASET, MANIFEST, RECEIPT, decode_file, digest, compact, panel_row


WORK = Path(__file__).resolve().parents[2] / "work/creative-operator-balance-20261123"
MAIN_PANEL_SHA256 = "643e69c767a551ad8ba879030b97f19cef57af79ea41079442b267bae865be5a"
CROSS_CHAPTER_BOOKS = frozenset((
    "全职高手", "神农道君", "山海提灯", "超神机械师", "诡秘之主", "牧神记", "道诡异仙", "谁让他修仙的", "翡翠之剑",
))
PICKS = (
    ("伊塔之柱", "伊塔之柱 作者：绯炎.txt", ((443, 2), (449, 8), (455, 15))),
    ("我抢了别人的重生门票", "我抢了别人的重生门票.txt", ((939, 5), (942, 8), (948, 14))),
    ("红楼好圣孙", "红楼好圣孙_[三]_1048971445.txt", ((1370, 31), (1379, 40), (2259, 43))),
)


def build_holdout(sft_root, books_root, main_panel):
    panel_bytes = main_panel.read_bytes()
    if digest(panel_bytes) != MAIN_PANEL_SHA256:
        raise ValueError("the original creative panel does not match the frozen fingerprint")
    old_rows = json.loads(panel_bytes)["rows"]
    excluded = {row["book"] for row in old_rows} | CROSS_CHAPTER_BOOKS
    old_source_hashes = {row["source"]["target"]["file_sha256"] for row in old_rows}

    dataset_bytes = (sft_root / DATASET).read_bytes()
    dataset_hash = digest(dataset_bytes)
    manifest = json.loads((sft_root / MANIFEST).read_text(encoding="utf-8-sig"))
    if dataset_hash != manifest["sha256"]:
        raise ValueError("SFT bytes disagree with the historical subset manifest")
    records = dataset_bytes.decode("utf-8-sig").split("\n")

    rows = []
    for book, file_name, picks in PICKS:
        path = books_root / file_name
        original, encoding, source_hash = decode_file(path, ("utf-8-sig", "gb18030"))
        if book in excluded or source_hash in old_source_hashes:
            raise ValueError(f"overlapping source book: {book}")
        excluded.add(book)
        old_source_hashes.add(source_hash)
        book_source = (original, compact(original), encoding, source_hash)
        for line, chapter in picks:
            try:
                rows.append(panel_row(json.loads(records[line - 1]), line, chapter, "test", book, path,
                                      book_source, sft_root))
            except ValueError as exc:
                raise ValueError(f"{book} chapter {chapter}, SFT row {line}: {exc}") from exc
    return {
        "version": 1,
        "rows": rows,
        "counts": {"test": len(rows)},
        "provenance": {
            "sft_sha256": dataset_hash,
            "sft_manifest": str((sft_root / MANIFEST).resolve()),
            "historical_run_receipt": str((sft_root / RECEIPT).resolve()),
            "historical_run_receipt_sha256": digest((sft_root / RECEIPT).read_bytes()),
            "original_panel_sha256": MAIN_PANEL_SHA256,
            "cross_chapter_books_excluded": sorted(CROSS_CHAPTER_BOOKS),
            "test_scope": "Replication on titles absent from this round's training, selection, first test and cross-chapter study. All rows come from historical training material.",
            "target_scope": "One continuous author-written opening excerpt from each source. No single correct continuation is assumed.",
            "condition_scope": "Author-written previous ending, chapter opening cue and generic style labels excerpted from retrospective SFT inputs.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-root", type=Path, required=True,
                        help="Historical SFT package root supplied by the caller")
    parser.add_argument("--books-root", type=Path, required=True,
                        help="Source-book root supplied by the caller")
    parser.add_argument("--main-panel", type=Path, default=WORK / "panel.json")
    parser.add_argument("--output", type=Path, default=WORK / "repetition_holdout.json")
    args = parser.parse_args()
    panel = build_holdout(args.sft_root, args.books_root, args.main_panel)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(panel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"counts": panel["counts"], "sha256": digest(args.output.read_bytes())}))


if __name__ == "__main__":
    main()
