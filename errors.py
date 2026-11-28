"""Task 5: the error analysis.

Classifies every wrong question of a results file by cause and writes the table to
ablation/errors_<name>.md.

    python errors.py                       # results.csv, the submitted pipeline
    python errors.py ablation/B0.csv       # one of the ablation variants
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys
from collections import Counter

FOLDER = pathlib.Path("public_test")
CAUSES = {
    "abstained-but-answerable": "the five chunks were replaced by []: a false abstention",
    "missed-the-evidence": "the evidence never reached the five chunks: a retrieval miss",
    "wrong-figure-from-right-chunk": "the right chunk was retrieved, the generator read the wrong "
                                     "value, column or company out of it",
    "answered-but-unanswerable": "chunks were returned for a question the corpus cannot answer",
}


def cause(row: dict, gold: dict) -> str | None:
    if row["correct"] == "True":
        return None
    answerable = bool(gold["evidence"])
    duplicate = row["retrieved"] not in ("", "[]")
    if answerable and not duplicate:
        return "abstained-but-answerable"
    if answerable and row["retrieval_hit"] != "True":
        return "missed-the-evidence"
    if answerable:
        return "wrong-figure-from-right-chunk"
    return "answered-but-unanswerable"


def main() -> None:
    target = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results.csv")
    truth = json.loads((FOLDER / "ground_truth.json").read_text(encoding="utf-8"))
    with open(target, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    misses = [(row, cause(row, truth[row["id"]])) for row in rows]
    misses = [(row, why) for row, why in misses if why]
    counts = Counter(why for _, why in misses)
    by_category: dict[str, Counter] = {}
    for row, why in misses:
        by_category.setdefault(row["category"], Counter())[why] += 1

    lines = [f"{target.name}: {len(misses)} of {len(rows)} questions are wrong.\n",
             "| Cause | Questions | By category |", "|---|---|---|"]
    for why, text in CAUSES.items():
        if not counts[why]:
            continue
        where = ", ".join(f"{category} {counter[why]}"
                          for category, counter in sorted(by_category.items()) if counter[why])
        lines.append(f"| {why} | {counts[why]} | {where} |")
    lines.append("")
    lines.append("| Question | Category | Cause | Retrieved | Answer | Expected |")
    lines.append("|---|---|---|---|---|---|")
    for row, why in misses:
        retrieved = (row["retrieved"] or "-").replace(";", ", ")
        lines.append(f"| {row['id']} | {row['category']} | {why} | {retrieved} | "
                     f"{row['answer'][:40]!r} | {row['expected']} |")
    table = "\n".join(lines)
    out = pathlib.Path("ablation") / f"errors_{target.stem}.md"
    out.write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()