"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

from collections import Counter, defaultdict

from bs4 import BeautifulSoup, NavigableString
from rank_bm25 import BM25Okapi

# Task 5 ablates these one at a time; the defaults are the submitted pipeline.
FEATURES = {
    "table_to_text": True,   # B0 reads the document with the plain get_text()
    "context_header": True,  # a metadata + section header on every chunk
    "rich_tokens": True,     # numbers/plurals tokenised for BM25 (B0: lower-cased whitespace)
    "parse_filter": True,    # metadata filtering from parse_query
    "per_company": True,     # retrieve for each company of a comparison separately
    "abstain": True,         # the abstention rules of Task 3
}

STOPWORDS = set("""
a an the and or of for in on at to from by with as is are was were be been being this that these
those it its their there here what which who whom whose how much many did do does about into over
under between more most less least company companies also any all both each other others same we
our you your i s t not no than then such so as if when where while per us
""".split())

SUFFIX_WORDS = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co", "class", "sa", "nv"}

# A broker's or an auditor's name ends with one of these; a company's does not.
ORG_SUFFIX = {"securities", "capital", "research", "llp", "advisory", "advisors", "associates",
              "consulting", "consultancy", "brokers", "brokerage"}

# Words that are never a company although they are capitalised in a question.
NON_COMPANY = set("""
middle east west north south europe africa asia pacific americas america latin central eastern
western northern southern united states kingdom emea greater
chief executive officer officers financial director directors chairman chair board audit auditor
annual report reports quarter fourth first second third full year fiscal fiscal year results review
revenue revenues income cash assets liabilities equity employees borrowing borrowings inventories
january february march april may june july august september october november december rating target
price forecast estimate estimates share repurchase programme program usd millions percent
""".split())

# Head nouns that make a capitalised phrase look like a company name (unknown companies).
COMPANY_HEAD = set("""
systems cargo microdevices mining resorts technologies technology industries group holdings partners
services networks labs laboratories logistics media motors retail foods pharma software energy hotels
freight semiconductors payments robotics bank insurance airlines airways chemicals healthcare devices
solutions digital ventures enterprises manufacturing resources utilities telecom telecommunications
air airwaves shipping containers steel textiles beverages dairy apparel pharmacy diagnostics
""".split())

QUERY_SYNONYMS = {
    "headcount": ("employee", "employees", "staff"),
    "employee": ("headcount", "staff"),
    "borrowing": ("debt", "borrowings"),
    "debt": ("borrowing", "borrowings"),
    "receivable": ("receivables", "trade"),
}

# The company list and the broker/auditor list found by chunk_document (parse_query may use them).
_COMPANIES: dict[str, str] = {}
_ORGS: set[str] = set()


def _clean(text: object) -> str:
    return " ".join(str(text or "").split())


def _cell_text(cell) -> str:
    return _clean(cell.get_text(" ", strip=True))


def _grid(table) -> list[list[str]]:
    """The table as a matrix of strings, with colspan and rowspan expanded."""
    rows: list[list[str]] = []
    filled: dict[tuple[int, int], str] = {}
    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        r = len(rows)
        row: list[str] = []
        c = 0
        for cell in cells:
            while (r, c) in filled:
                row.append(filled[(r, c)])
                c += 1
            text = _cell_text(cell)
            colspan = max(1, int(cell.get("colspan") or 1))
            rowspan = max(1, int(cell.get("rowspan") or 1))
            for dr in range(rowspan):
                for dc in range(colspan):
                    filled[(r + dr, c + dc)] = text if (dr, dc) == (0, 0) else ""
            row.append(text)
            c += colspan
        while (r, c) in filled:
            row.append(filled[(r, c)])
            c += 1
        rows.append(row)
    width = max((len(row) for row in rows), default=0)
    return [row + [""] * (width - len(row)) for row in rows]


def _row_lines(label: str, pieces: list[str]) -> list[str]:
    """One line per table row; a very wide row is split, repeating its row label."""
    lines: list[str] = []
    current: list[str] = []
    for piece in pieces:
        draft = f"{label} | " + " | ".join(current + [piece])
        if current and len(draft) > MAX_LINE_CHARS:
            lines.append(f"{label} | " + " | ".join(current))
            current = [piece]
        else:
            current.append(piece)
    if current:
        lines.append(f"{label} | " + " | ".join(current))
    return [line[:MAX_LINE_CHARS] for line in lines]


def _table_parts(table) -> tuple[str, list[str]]:
    """(caption, one line per data row) for one <table> element."""
    caption = _cell_text(table.find("caption")) if table.find("caption") else ""
    grid = _grid(table)
    if not grid:
        return caption, []
    thead = table.find("thead")
    header_rows = min(max(1, len(thead.find_all("tr")) if thead else 1), len(grid))
    header = []
    for j in range(len(grid[0])):
        names = [grid[r][j] for r in range(header_rows) if grid[r][j]]
        header.append(" ".join(dict.fromkeys(names)))
    lines: list[str] = []
    for r in range(header_rows, len(grid)):
        row = grid[r]
        label = row[0]
        if not label:
            continue
        pieces = []
        for j in range(1, len(row)):
            if not row[j]:
                continue
            column = header[j] if j < len(header) else ""
            pieces.append(f"{column}: {row[j]}" if column else row[j])
        if pieces:
            lines.extend(_row_lines(label, pieces))
    return caption, lines


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    ### YOUR CODE HERE
    try:
        soup = BeautifulSoup(str(table_html), "lxml")
        table = soup.find("table")
        if table is None:
            return ""
        caption, lines = _table_parts(table)
        return "\n".join(([caption] if caption else []) + lines)
    except Exception:
        return ""


# ----------------------------------------------------------------------------- document helpers

def _header_line(meta: dict, section: str) -> str:
    """The contextual header of a chunk: what the chunk is about, in words a query can match."""
    parts = [f"Company: {meta.get('company', '')}",
             f"Fiscal year: {meta.get('fiscal_year', '')}",
             f"Document: {meta.get('doc_type', '')}"]
    if section:
        parts.append(f"Section: {section}")
    return " | ".join(parts)


def _front_text(soup, limit: int = 8) -> str:
    """The first block elements: company, title, date and the cover details."""
    body = soup.body or soup
    parts: list[str] = []
    for element in body.find_all(["div", "h1", "h2", "p", "ul", "ol"]):
        if element.name == "div" and not ({"cover", "broker"} & set(element.get("class") or [])):
            continue
        text = _clean(element.get_text(" "))
        if text:
            parts.append(text)
        if len(parts) >= limit:
            break
    return " | ".join(parts)


def _company_name(soup) -> str:
    """The company of the document: the <h1> without the ticker and the legal form."""
    heading = soup.find("h1")
    name = _clean(heading.get_text(" ")) if heading else ""
    name = re.sub(r"\s*\([^)]*\)\s*$", "", name)          # "Example Retail Inc. (EXRT)"
    name = re.sub(r"\s*[|\u2013\u2014]\s*.*$", "", name)
    return name.strip(" .,;")


def _doc_type(soup, front: str) -> str:
    low = front.lower()
    if soup.select_one("table.rr_summary") or soup.select_one("table.rr_peers") or soup.select_one("div.broker"):
        return "research_report"
    if soup.select_one("p.speaker") or "earnings conference call" in low:
        return "earnings_call"
    if soup.select_one("div.cover") and "annual report" in low:
        return "annual_report"
    if "earnings call" in low or "conference call" in low:
        return "earnings_call"
    if "equity research" in low or "results review" in low or "target price" in low:
        return "research_report"
    return "annual_report"


def _fiscal_year(front: str) -> int:
    """The fiscal year of the document, from its first lines."""
    for pattern in (r"annual report\s*(\d{4})", r"full[- ]year\s*(\d{4})", r"FY\s*(\d{4})",
                    r"year ended\s*(?:\d{1,2}\s+\w+|\w+\s+\d{1,2},?)\s*(\d{4})"):
        match = re.search(pattern, front, re.I)
        if match:
            return int(match.group(1))
    match = re.search(r"\b(20\d\d)\b", front)
    return int(match.group(1)) if match else 0


def _harvest_orgs(soup) -> None:
    """Remember the brokers and audit firms that are not companies under review (Task 2.2)."""
    for div in soup.select("div.broker"):
        first = _clean(div.get_text(" ")).split("|")[0]
        if first:
            _ORGS.add(company_key(first))
    for item in soup.find_all("li"):
        text = _clean(item.get_text(" "))
        if " - " in text:
            _ORGS.add(company_key(text.split(" - ", 1)[1]))
    for element in soup.find_all(["p", "li"]):
        match = re.search(r"(?:audited by|auditor (?:is|was))\s+([A-Z][^.,;]{2,60})", _clean(element.get_text(" ")))
        if match:
            _ORGS.add(company_key(match.group(1)))


def _blocks(soup) -> list[tuple[str, str, object]]:
    """The document as a flat list of (kind, section, payload) in reading order."""
    body = soup.body or soup
    for tag in body.find_all(["nav", "style", "script", "footer"]):
        tag.decompose()
    blocks: list[tuple[str, str, object]] = []
    state = {"part": "", "section": "Cover"}

    def visit(node) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                continue
            name = child.name
            if name in ("nav", "style", "script", "footer", "head"):
                continue
            if name in ("h1", "h2", "h3", "h4"):
                title = _clean(child.get_text(" "))
                if name == "h1":
                    state["part"], state["section"] = "", "Cover"
                elif name == "h2":
                    state["part"], state["section"] = title, title
                elif state["part"]:
                    state["section"] = f"{state['part']} \u2014 {title}"
                else:
                    state["section"] = title
                blocks.append(("heading", state["section"], title))
                continue
            if name == "table":
                blocks.append(("table", state["section"], child))
                continue
            if child.find(["table", "p", "ul", "ol", "div", "h1", "h2", "h3", "h4"], recursive=True):
                visit(child)
                continue
            text = _clean(child.get_text(" "))
            if text:
                blocks.append(("text", state["section"], text))

    visit(body)
    return blocks


def _split_long(text: str, room: int) -> list[str]:
    """Split a paragraph that is longer than the room a chunk has left."""
    if len(text) <= room:
        return [text]
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?;:])\s+", text):
        if current and len(current) + len(sentence) + 1 > room:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    pieces: list[str] = []
    for part in parts:
        while len(part) > room:
            cut = part.rfind(" ", 0, room)
            cut = cut if cut > 0 else room
            pieces.append(part[:cut])
            part = part[cut:].strip()
        if part:
            pieces.append(part)
    return pieces


def _make_chunk(meta: dict, section: str, header: str, paragraphs: list[str]) -> Document:
    content = (header + "\n" if header else "") + "\n".join(paragraphs)
    return Document(page_content=content[:MAX_CHUNK_CHARS], metadata={**meta, "section": section})


def _table_chunks(meta: dict, section: str, caption: str, lines: list[str]) -> list[Document]:
    header = _header_line(meta, section) if FEATURES["context_header"] else ""
    room = MAX_CHUNK_CHARS - (len(header) + 1 if header else 0)
    chunks: list[Document] = []
    current = [caption] if caption else []
    for line in lines:
        if current and len("\n".join(current + [line])) > room:
            chunks.append(_make_chunk(meta, section, header, current))
            current = ([caption] if caption else []) + [line]
        else:
            current.append(line)
    if current:
        chunks.append(_make_chunk(meta, section, header, current))
    return chunks


def _document_chunks(meta: dict, blocks: list[tuple[str, str, object]]) -> list[Document]:
    chunks: list[Document] = []
    buffer: list[str] = []
    buffer_section = ""

    def room_for(section: str) -> int:
        return MAX_CHUNK_CHARS - (len(_header_line(meta, section)) + 1 if FEATURES["context_header"] else 0)

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        header = _header_line(meta, buffer_section) if FEATURES["context_header"] else ""
        chunks.append(_make_chunk(meta, buffer_section, header, buffer))
        buffer = []

    for kind, section, payload in blocks:
        if kind == "table":
            flush()
            caption, lines = _table_parts(payload)
            chunks.extend(_table_chunks(meta, section, caption, lines))
            buffer_section = section
            continue
        if kind == "heading":
            flush()
            buffer_section = section
            continue
        if section != buffer_section:
            flush()
            buffer_section = section
        room = room_for(buffer_section)
        for piece in _split_long(str(payload), max(200, room)):
            if buffer and len("\n".join(buffer)) + len(piece) + 1 > room:
                flush()
            buffer.append(piece)
    flush()
    return chunks


def _naive_chunks(meta: dict, soup) -> list[Document]:
    """B0 of Task 5: the plain get_text() of the document, split by RecursiveCharacterTextSplitter."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    body = soup.body or soup
    for tag in body.find_all(["nav", "style", "script", "footer"]):
        tag.decompose()
    splitter = RecursiveCharacterTextSplitter(chunk_size=MAX_CHUNK_CHARS - 100, chunk_overlap=100)
    return [Document(page_content=piece, metadata=dict(meta))
            for piece in splitter.split_text(_clean(body.get_text(" "))) if piece.strip()]


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    ### YOUR CODE HERE
    soup = BeautifulSoup(html, "lxml")
    front = _front_text(soup)
    company = _company_name(soup)
    meta = {"source": file_name, "company": company, "fiscal_year": _fiscal_year(front),
            "doc_type": _doc_type(soup, front)}
    if company:
        _COMPANIES.setdefault(company_key(company), company)
    _harvest_orgs(soup)
    if not FEATURES["table_to_text"]:
        return _naive_chunks(meta, soup)
    try:
        return _document_chunks(meta, _blocks(soup))
    except Exception:                     # one odd document must not cost the whole task
        return _naive_chunks(meta, soup)


# ----------------------------------------------------------------------------- query helpers

# Words that are never a company although they are capitalised in a question.
_GEO_WORDS = {"middle", "east", "west", "north", "south", "europe", "africa", "asia", "pacific",
              "americas", "latin", "central", "united", "states", "kingdom", "emea"}

_EARNINGS_HINTS = ((r"\bearnings call\b", 3), (r"\bconference call\b", 3), (r"\bq4\b", 2),
                   (r"\bfourth[- ]quarter\b", 2), (r"\bguidance\b", 2), (r"\bmanag\w* (?:guide|guided|guidance|expect)\w*\b", 3),
                   (r"\bshare repurchase\b", 2), (r"\brepurchase (?:programme|program)\b", 2),
                   (r"\bannounc\w+\b", 1))

_RESEARCH_HINTS = ((r"\btarget price\b", 3), (r"\bprice target\b", 3), (r"\bresults review\b", 3),
                   (r"\binvestment rating\b", 3), (r"\brating\b", 2), (r"\bforecast\w*\b", 2),
                   (r"\bestimate[sd]?\b", 2), (r"\bequity research\b", 3), (r"\bbroker\w*\b", 2),
                   (r"\banalyst\w*\b", 2), (r"\bpeer\b", 2))


def _name_runs(question: str) -> list[list[str]]:
    """Runs of consecutive capitalised words: the candidates for a proper name."""
    words = re.findall(r"[A-Za-z][A-Za-z&.\-']*|\d[\d,.]*", question)
    runs: list[list[str]] = []
    current: list[str] = []
    for word in words:
        core = word.strip(".,;:'\"()")
        if core[:1].isalpha() and core[:1].isupper():
            current.append(core)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def _looks_like_company(run: list[str]) -> bool:
    """A capitalised run that is not a known company, a broker or a place."""
    if len(run) < 2:
        return False
    if any(any(ch.isdigit() for ch in token) for token in run):
        return False
    lowered = [token.lower().strip(".") for token in run]
    if company_key(" ".join(run)) in _ORGS:
        return False
    if any(token in ORG_SUFFIX for token in lowered):
        return False
    if any(token in _GEO_WORDS for token in lowered):
        return False
    if all(token in NON_COMPANY or token in SUFFIX_WORDS for token in lowered):
        return False
    first_tokens = {key.split()[0] for key in _COMPANIES if key.split()}
    return lowered[0] in first_tokens or lowered[-1] in COMPANY_HEAD


def _find_companies(question: str) -> list[str]:
    """Every company the question asks about, including companies that are not in the corpus."""
    question = re.sub(r"[\u2019']s\b", "", question)
    found: dict[str, str] = {}
    for run in _name_runs(question):
        index = 0
        while index < len(run):
            matched = None
            for end in range(len(run), index, -1):
                key = company_key(" ".join(run[index:end]))
                if key in _COMPANIES:
                    matched = (key, end)
                    break
            if matched:
                found.setdefault(matched[0], _COMPANIES[matched[0]])
                index = matched[1]
                continue
            rest = run[index:]
            if _looks_like_company(rest):
                name = " ".join(rest)
                found.setdefault(company_key(name), name)
            break
    return list(found.values())


def _query_year(question: str) -> int | None:
    for pattern in (r"\bFY\s*'?(\d{4})", r"\b(?:31\s+december|december\s+31,?)\s+(\d{4})\b", r"\b(20\d\d)\b"):
        match = re.search(pattern, question, re.I)
        if match:
            return int(match.group(1))
    return None


def _query_doc_type(question: str) -> str:
    scores = {"earnings_call": 0, "research_report": 0}
    for pattern, weight in _EARNINGS_HINTS:
        if re.search(pattern, question, re.I):
            scores["earnings_call"] += weight
    for pattern, weight in _RESEARCH_HINTS:
        if re.search(pattern, question, re.I):
            scores["research_report"] += weight
    if scores["earnings_call"] > scores["research_report"]:
        return "earnings_call"
    if scores["research_report"] > 0:
        return "research_report"
    return "annual_report"


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    ### YOUR CODE HERE
    question = _clean(question)
    return {"companies": _find_companies(question),
            "fiscal_year": _query_year(question),
            "doc_type": _query_doc_type(question)}


# ----------------------------------------------------------------------------- index and retrieval

IGNORED_TERMS = {"usd", "million", "millions", "billion", "billions", "percent", "percentage", "dollar", "dollars"}


def _stem(word: str) -> str:
    if len(word) <= 4 or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _tokenize(text: str) -> list[str]:
    text = str(text).lower().replace("\u2019", "'").replace("\u2212", "-")
    tokens: list[str] = []
    for raw in re.findall(r"[a-z]+|\d[\d,]*(?:\.\d+)?", text):
        if raw in STOPWORDS:
            continue
        plain = raw.replace(",", "")
        tokens.append(plain)
        if plain != raw:
            tokens.append(raw)          # keep "1,574.7" next to "1574.7"
        stem = _stem(plain)
        if stem != plain:
            tokens.append(stem)
    return tokens


def _index_tokens(chunk: Document) -> list[str]:
    if not FEATURES["rich_tokens"]:
        return chunk.page_content.lower().split()
    meta = chunk.metadata or {}
    header = _header_line(meta, meta.get("section", ""))
    return _tokenize(chunk.page_content) + _tokenize(header) * 2


def _query_tokens(question: str) -> list[str]:
    if not FEATURES["rich_tokens"]:
        return question.lower().split()
    tokens = _tokenize(question)
    expanded = list(tokens)
    for token in tokens:
        for synonym in QUERY_SYNONYMS.get(token, ()):
            expanded.extend(_tokenize(synonym))
    return expanded


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    ### YOUR CODE HERE
    corpus = [_index_tokens(chunk) or ["_"] for chunk in chunks]
    bm25 = BM25Okapi(corpus) if corpus else None
    frequencies: Counter = Counter()
    for tokens in corpus:
        frequencies.update(set(tokens))
    years: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    for chunk in chunks:
        meta = chunk.metadata or {}
        years[company_key(meta.get("company", ""))][meta.get("doc_type", "")].add(int(meta.get("fiscal_year") or 0))
    return {"chunks": chunks, "bm25": bm25, "df": frequencies, "years": years, "n": len(chunks)}


def _allowed_documents(index: dict, companies: list[str], parsed: dict) -> dict | None:
    """Which (doc_type, fiscal_year) documents may answer, per company. None: the corpus cannot."""
    wanted_year = parsed.get("fiscal_year")
    wanted_type = parsed.get("doc_type")
    allowed: dict[str, set] = {}
    for key in companies:
        years = index["years"][key]
        types = [wanted_type] if wanted_type in years else list(years)
        pairs: set = set()
        for doc_type in types:
            available = years[doc_type]
            if wanted_year is None or doc_type != "annual_report":
                pairs |= {(doc_type, year) for year in available}
            elif wanted_year in available:
                pairs.add((doc_type, wanted_year))
            elif wanted_year + 1 in available:
                pairs.add((doc_type, wanted_year + 1))   # the prior-year column of that report
        if not pairs:
            if FEATURES["abstain"]:
                return None
            pairs = {(doc_type, year) for doc_type in years for year in years[doc_type]}
        if pairs:
            allowed[key] = pairs
    return allowed


def _suspicious_terms(index: dict, question: str, companies: list[str]) -> list[str]:
    """Question words that the corpus never uses: a sign that a figure is not disclosed."""
    excluded: set[str] = set()
    for name in companies:
        excluded |= set(_tokenize(name))
    suspicious = []
    for token in _tokenize(question):
        if token in excluded or token in IGNORED_TERMS or token.isdigit() or len(token) < 4:
            continue
        if index["df"].get(token, 0) == 0:
            suspicious.append(token)
    return suspicious


def _llm_answerable(question: str, parsed: dict, picked: list[Document]) -> bool | None:
    """Ask the LLM whether the retrieved passages really hold the answer (Task 3)."""
    passages = []
    for i, chunk in enumerate(picked, 1):
        passages.append(f"[{i}] {format_context([chunk])[:900]}")
    prompt = (
        "You check a search result for a question about company reports.\n\n"
        f"Question: {question}\n"
        f"Company asked about: {', '.join(parsed['companies']) or 'not named'}"
        f" | Fiscal year asked about: {parsed['fiscal_year']}\n\n"
        "Passages:\n" + "\n\n".join(passages) + "\n\n"
        "Does at least one passage state the answer this question asks for, for that company and fiscal year?"
        " The answer may be worded differently from the question."
        " Answer YES or NO only."
    )
    try:
        reply = str(make_llm(max_tokens=4).invoke(prompt).content).strip().lower()
    except Exception:
        return None
    if reply.startswith("no"):
        return False
    if reply.startswith("yes"):
        return True
    return None


def _answerable(index: dict, question: str, parsed: dict, picked: list[Document]) -> bool:
    """Task 3: does the corpus answer this question, or is the figure simply not disclosed?"""
    if not picked:
        return False
    if not _suspicious_terms(index, question, parsed["companies"]):
        return True
    verdict = _llm_answerable(question, parsed, picked)
    return True if verdict is None else verdict


def _plain_top(index: dict, question: str) -> list[Document]:
    """Last resort when the filter cannot run: the plain BM25 ranking, still capped."""
    scores = index["bm25"].get_scores(_query_tokens(question) or ["_"])
    ranked = sorted(zip(index["chunks"], scores), key=lambda item: item[1], reverse=True)
    return [chunk for chunk, _ in ranked[:MAX_RETRIEVED]]


def _retrieve(index: dict, question: str) -> list[Document]:
    """The filtered retrieval; retrieve() wraps this so a failure cannot cost a question."""
    parsed = parse_query(question)
    keys: list[str] = []
    for name in parsed["companies"]:
        key = company_key(name)
        if key and key not in keys:
            keys.append(key)
    known = [key for key in keys if key in index["years"]]
    unknown = [key for key in keys if key not in index["years"]]
    if FEATURES["abstain"] and (unknown or (keys and not known)):
        return []
    if not known:
        known = list(index["years"])

    rows = list(zip(index["chunks"], index["bm25"].get_scores(_query_tokens(question) or ["_"])))
    if FEATURES["parse_filter"]:
        allowed = _allowed_documents(index, known, parsed)
        if allowed is None:
            return []
        rows = [(chunk, score) for chunk, score in rows
                if company_key(chunk.metadata.get("company", "")) in allowed
                and (chunk.metadata.get("doc_type"), int(chunk.metadata.get("fiscal_year") or 0))
                in allowed[company_key(chunk.metadata.get("company", ""))]]
    rows.sort(key=lambda item: item[1], reverse=True)

    picked: list[Document] = []
    if FEATURES["per_company"] and FEATURES["parse_filter"] and len(known) > 1:
        taken: Counter = Counter()
        for chunk, _ in rows:
            key = company_key(chunk.metadata.get("company", ""))
            if taken[key] >= 2:
                continue
            taken[key] += 1
            picked.append(chunk)
            if len(picked) >= MAX_RETRIEVED:
                break
        for chunk, _ in rows:
            if len(picked) >= MAX_RETRIEVED:
                break
            if chunk not in picked:
                picked.append(chunk)
    else:
        picked = [chunk for chunk, _ in rows[:MAX_RETRIEVED]]

    if not picked:
        return []
    if FEATURES["abstain"] and not _answerable(index, question, parsed, picked):
        return []
    return picked[:MAX_RETRIEVED]


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    ### YOUR CODE HERE
    if not index or not index.get("bm25") or not index.get("chunks"):
        return []
    try:
        return _retrieve(index, question)
    except Exception:                     # one odd question must not lose the whole run
        return _plain_top(index, question)


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Example Robotics Inc.' -> 'example robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
