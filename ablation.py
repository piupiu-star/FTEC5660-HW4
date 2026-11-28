"""Task 5: the ablation study.

Runs the submitted pipeline (hw4.py) once per configuration, changing exactly one component at a
time, on public_test, and writes the table of README.md ("Homework 4 solution") to
ablation/summary.md and ablation/summary.csv (one file per variant, e.g. ablation/B0.csv, keeps
every question of that configuration).

    python ablation.py                 # every configuration
    python ablation.py B0 V3           # only some of them
"""
from __future__ import annotations

import contextlib
import csv
import io
import pathlib
import re
import sys

import hw4

NAIVE = {"table_to_text": False, "context_header": False, "rich_tokens": False,
         "parse_filter": False, "per_company": False, "abstain": False}
TABLE = {**NAIVE, "table_to_text": True}
HEADER = {**TABLE, "context_header": True}
TOKENS = {**HEADER, "rich_tokens": True}
FILTER = {**TOKENS, "parse_filter": True}
PER_COMPANY = {**FILTER, "per_company": True}
FINAL = {**PER_COMPANY, "abstain": True}

VARIANTS = [
    ("B0", NAIVE, "Naive RAG of Tutorial 7, section 2: get_text(), RecursiveCharacterTextSplitter, "
                  "BM25 top-5 over the whole corpus, no query parsing, never []"),
    ("V1", TABLE, "+ table_to_text: tables become one labelled line per value instead of a stream of numbers"),
    ("V2", HEADER, "+ contextual chunk header: company, fiscal year, doc type and section on every chunk"),
    ("V3", TOKENS, "+ richer tokeniser: thousands separators, plural stemming, cash/borrowings synonyms"),
    ("V4", FILTER, "+ metadata filtering with parse_query (company, fiscal year, doc type)"),
    ("V5", PER_COMPANY, "+ per-company retrieval for comparisons (two chunks per company)"),
    ("V6", FINAL, "+ abstention: unknown company, uncovered year and an LLM answerability check"),
]

PATTERNS = {
    "t11": r"Task 1\.1 table_to_text: ([\d.]+)%",
    "t12": r"Task 1\.2 chunk_document: ([\d.]+)% of the documents pass",
    "t21": r"Task 2\.1 valid, non-empty retrieval on answerable questions: ([\d.]+)%",
    "t22": r"Task 2\.2 parse_query fields right: ([\d.]+)%",
    "t23": r"Task 2\.3 retrieval recall@5 on answerable questions: ([\d.]+)%",
    "kept": r"Task 3\s+answerable questions with chunks: ([\d.]+)%",
    "rejected": r"unanswerable questions with \[\]?: ([\d.]+)%",
    "t4": r"Task 4\s+answer accuracy: ([\d.]+)%",
    "total": r"Total\s+([\d.]+) /",
    "seconds": r"Time: ([\d.]+)s",
}


def run(name: str, features: dict) -> dict:
    hw4.FEATURES.update(features)
    hw4._COMPANIES.clear()
    hw4._ORGS.clear()
    output = f"ablation/{name}.csv"
    argv, sys.argv = sys.argv, ["hw4.py", "--data-folder", "public_test", "--output", output]
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            hw4.main()
    finally:
        sys.argv = argv
    text = buffer.getvalue()
    row = {"variant": name}
    for key, pattern in PATTERNS.items():
        match = re.search(pattern, text)
        row[key] = float(match.group(1)) if match else float("nan")
    print(f"{name}: " + " ".join(f"{k}={row[k]:.1f}" for k in ("t23", "kept", "rejected", "t4", "total")))
    return row


def main() -> None:
    pathlib.Path("ablation").mkdir(exist_ok=True)
    wanted = [arg for arg in sys.argv[1:] if not arg.startswith("-")]
    rows = [run(name, features) for name, features, _ in VARIANTS if not wanted or name in wanted]

    with open("ablation/summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    changed = {name: text for name, _, text in VARIANTS}
    lines = [
        "| Variant | Change relative to the row above | 1.1 | 1.2 | 2.1 | 2.2 | recall@5 | kept | rejected | Task 4 | Total |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant']} | {changed[row['variant']]} | {row['t11']:.0f}% | {row['t12']:.0f}% | "
            f"{row['t21']:.0f}% | {row['t22']:.0f}% | {row['t23']:.1f}% | {row['kept']:.1f}% | "
            f"{row['rejected']:.1f}% | {row['t4']:.1f}% | {row['total']:.2f}/75 |")
    table = "\n".join(lines)
    pathlib.Path("ablation/summary.md").write_text(table + "\n", encoding="utf-8")
    fill_readme(table)
    print()
    print(table)


def fill_readme(table: str) -> None:
    """Keep the table in README.md identical to the numbers of the last run."""
    readme = pathlib.Path("README.md")
    if not readme.exists():
        return
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- ablation:start -->", "<!-- ablation:end -->"
    if start in text and end in text:
        before, rest = text.split(start, 1)
        after = rest.split(end, 1)[1]
        readme.write_text(f"{before}{start}\n\n{table}\n\n{end}{after}", encoding="utf-8")


if __name__ == "__main__":
    main()