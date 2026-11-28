# FTEC5660 Homework 4 — the retrieval half of a RAG assistant over company reports

The generator is fixed; everything that decides **what the generator sees** is in `hw4.py`
(`table_to_text`, `chunk_document`, `parse_query`, `build_index`, `retrieve`).

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env          # never committed, see .gitignore
#   PowerShell: "DEEPSEEK_API_KEY=your_key_here" | Out-File -Encoding ascii .env
python hw4.py --data-folder public_test               # writes results.csv
python ablation.py                                    # Task 5, writes ablation/summary.{csv,md}
python errors.py                                      # Task 5, writes ablation/errors_results.md
```

### What is in this repository

| Path | What it is |
|---|---|
| `hw4.py` | The submission: `table_to_text`, `chunk_document`, `parse_query`, `build_index`, `retrieve` and their helpers. Everything below `# Provided code below` is the starter code, unchanged. |
| `results.csv` | The output of one full run: question, retrieved sources, answer, correct. |
| `ablation.py` | Task 5: runs B0→V6, one component per row, and rewrites the table under *Ablation study*. |
| `errors.py` | Task 5: sorts the wrong answers of any results file into the four causes under *Error analysis*. |
| `ablation/` | The per-variant results (`B0.csv` … `V6.csv`), `summary.csv`/`summary.md`, and the error reports. |
| `public_test/` | Starter data, unchanged. |

---

# Homework 4 solution

## Pipeline

```mermaid
flowchart TD
    A[HTML document] --> B[BeautifulSoup]
    B --> C{block}
    C -->|table| D["table_to_text:<br/>caption line + one line per value,<br/>'row label | column: value'"]
    C -->|heading / paragraph / list| E[section title tracked from h1-h3]
    D --> F
    E --> F["chunk builder: ≤1500 characters,<br/>one chunk per table, prose grouped by section"]
    F --> G["chunk = contextual header + text<br/>Company: X | Fiscal year: Y | Document: type | Section: title<br/>metadata: source, company, fiscal_year, doc_type, section"]
    G --> H[("BM25 index<br/>(header tokens ×2 + body tokens)" )]
    Q[question] --> P["parse_query<br/>companies · fiscal_year · doc_type"]
    P --> S["metadata filter<br/>company + doc_type + fiscal year<br/>(FY2023 → the FY2024 report's prior-year column)"]
    H --> S
    S --> R["BM25 ranking<br/>2 chunks per company for a comparison"]
    R --> T{"abstention<br/>unknown company? · year not covered? · LLM says the passages do not state it?"}
    T -->|answerable| U["≤5 chunks → fixed generator"]
    T -->|cannot answer| V["[] → NOT FOUND"]
```

**How it works, and why.** *Parsing*: BeautifulSoup walks the body as a flat list of blocks
(`h1`–`h3`, paragraphs, lists, tables), remembering the current section (h2 and h3 titles), so every
piece of text knows where it sits; `<nav>`/`<style>`/`<script>` are dropped. Tables never go through
`get_text()`: `table_to_text` expands `colspan`/`rowspan` into a grid, takes the `<thead>` row as the
column headers, and prints one line per data row as `label | column: value | column: value`, with the
`<caption>` (which carries the unit) on its own first line — so `Revenue | 31 December 2025: 2,710.4 |
31 December 2024: 2,629.1` keeps the value attached to both its row and its column, and a wide row is
split into several lines that each repeat the row label (no line over 400 characters).

*Chunking and metadata*: prose is grouped by section, tables are one chunk each (a table is never
mixed with prose or with another table), everything is cut at 1,500 characters on paragraph
boundaries. Every chunk starts with a contextual header (`Company: … | Fiscal year: … | Document: … |
Section: …`); `company`, `fiscal_year` and `doc_type` are read from the first lines of the document
(the `<h1>` without its ticker, `Annual Report 2025` / `Full Year 2025` / `FY2025`, and the presence
of `div.broker`, `table.rr_summary` or `p.speaker`), never from the file name. The header is repeated
in the BM25 text with double weight, so a chunk about the receivables note matches "receivables" even
when the word only appears in its section title.

*Index and retrieval*: one `BM25Okapi` over all chunks, with a tokeniser that keeps `2,710.4` both as
`2710.4` and as `2,710.4`, strips plurals, and expands a few finance synonyms. `parse_query` finds
the companies (longest known name first, so `Northgate Robotics` is not cut to `Northgate`, plus
capitalised runs that look like a company but are not in the corpus), the fiscal year the question
names, and the document type by keyword weights. Retrieval then filters on metadata before ranking:
the company, the document type, and a fiscal year that is mapped to the report that actually holds it
(FY2023 lives in the FY2024 report's prior-year column; a research report's FY2026E lives in the
FY2025 note). For a comparison the top chunks are taken per company (two each, five in total), because
five chunks of one company cannot answer a comparison.

*Abstention*: three rules, cheapest first. (1) A company the corpus does not have — an unknown
capitalised name, or a name that merely looks like a known one — returns `[]`. (2) A fiscal year no
document covers returns `[]`. (3) For a figure that may simply not be disclosed (lobbying expenses, a
churn rate, revenue from the largest single customer), the question is screened lexically: if it
contains a word the whole corpus never uses, the LLM is asked whether the retrieved passages actually
state the answer, and only a YES keeps the chunks. Without the check the retriever would answer
"Halcyon Air Cargo's revenue" with Halcyon Freight's income statement, and "lobbying expenses" with
total operating expenses.

## Results (public test, 60 questions)

```
$ python hw4.py --data-folder public_test
Task 1.1 table_to_text: 100.0% of the table cells kept with their labels
Task 1.2 chunk_document: 100.0% of the documents pass
Task 2.1 valid, non-empty retrieval on answerable questions: 100.0%
Task 2.2 parse_query fields right: 100.0%
Task 2.3 retrieval recall@5 on answerable questions: 100.0%
Task 3   answerable questions with chunks: 100.0% | unanswerable questions with []: 100.0%
Task 4   answer accuracy: 100.0%
Time: 12.0s (index 0.5s, retrieval 8.6s)   cost: $0.011 (17 judge calls + 46 generator calls)
```

8.00 + 7.00 + 5.00 + 10.00 + 15.00 + 10.00 + 20.00 = **75.00 / 75**. The whole run costs about one cent
and twelve seconds, so every number below was re-measured cheaply rather than guessed.

## Ablation study (public test, 60 questions)

<!-- ablation:start -->

| Variant | Change relative to the row above | 1.1 | 1.2 | 2.1 | 2.2 | recall@5 | kept | rejected | Task 4 | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | Naive RAG of Tutorial 7, section 2: get_text(), RecursiveCharacterTextSplitter, BM25 top-5 over the whole corpus, no query parsing, never [] | 100% | 100% | 100% | 100% | 30.4% | 100.0% | 0.0% | 43.3% | 38.67/75 |
| V1 | + table_to_text: tables become one labelled line per value instead of a stream of numbers | 100% | 100% | 100% | 100% | 19.6% | 100.0% | 0.0% | 38.3% | 37.67/75 |
| V2 | + contextual chunk header: company, fiscal year, doc type and section on every chunk | 100% | 100% | 100% | 100% | 76.1% | 100.0% | 0.0% | 81.7% | 56.12/75 |
| V3 | + richer tokeniser: thousands separators, plural stemming, cash/borrowings synonyms | 100% | 100% | 100% | 100% | 95.7% | 100.0% | 0.0% | 91.7% | 63.33/75 |
| V4 | + metadata filtering with parse_query (company, fiscal year, doc type) | 100% | 100% | 100% | 100% | 97.8% | 100.0% | 0.0% | 96.7% | 64.33/75 |
| V5 | + per-company retrieval for comparisons (two chunks per company) | 100% | 100% | 100% | 100% | 100.0% | 100.0% | 0.0% | 96.7% | 64.33/75 |
| V6 | + abstention: unknown company, uncovered year and an LLM answerability check | 100% | 100% | 100% | 100% | 100.0% | 100.0% | 100.0% | 100.0% | 75.00/75 |

<!-- ablation:end -->

<!-- analysis:start -->
Two columns do not move, and that is not an accident. `table_to_text` (1.1) and `parse_query` (2.2) are
scored by calling the function directly, so they are correct in every row or in none; only the way the
rest of the pipeline uses them changes. Task 1.2 stays at 100% because the probes of the naive chunker
survive too. Every point that moves in this table comes from retrieval and from the answer.

**V1 makes retrieval worse, and that is the most useful row.** Recall falls from 30.4% to 19.6%. The
corpus grows from 239 chunks to 855 (mean length 1,267 → 488 characters) and the new chunks are short,
almost entirely digits, and near-identical across ten companies, so a numeric chunk from the wrong
company now wins slots that the prose chunk used to hold. Attribution of a table is only worth something
once the retriever knows whose table it is reading — which is exactly what V2 adds: with the company, the
fiscal year, the document type and the section indexed on every chunk, recall jumps 19.6% → 76.1%, the
largest single step in the table (+18.45 points of total). A figure without an owner is noise; the same
figure with an owner is an answer.

V3 closes two lexical gaps: `1,574.7` never matched `1574.7`, and `receivable`/`borrowings`/
`headcount` never matched `receivables`/`borrowing`/`employees`. That alone is 76.1% → 95.7%, because
the metric names in these questions and the row labels in these tables are not written the same way.
V4 then removes the remaining cross-company and cross-year distractors by filtering on metadata before
ranking, and it is the only component that can answer "FY2023" from the FY2024 report's comparative
column or "FY2026E" from the FY2025 note — the answers are not in the document the year suggests.

**V4 → V5 is where recall and accuracy stop agreeing.** Per-company retrieval pushes recall from 97.8% to
100% (q013, a comparison of Brightwater Energy and Orchid Bay Hotels, previously received five chunks
from one company) but the answer accuracy does not move, because the two questions still wrong at V5 are
not retrieval failures at all. Recall@5 asks whether the evidence is in the five chunks; accuracy asks
whether the answer is right. Components that fix retrieval cannot fix the two errors that are left.

V5 → V6 is worth 10.67 points for one rule and no new information: rejecting is the only thing the last
component does. Across the whole table the two components that add no knowledge to the corpus at all —
the metadata filter (V4) and abstention (V6) — are worth 11.67 points between them, more than the table
converter and the tokeniser combined. The lesson I take from this: in a retrieval system the scarce
resource is not text, it is the right to ignore most of it.
<!-- analysis:end -->

## Error analysis

<!-- errors:start -->
The submitted pipeline gets all 60 public questions right, so there is nothing left to classify there:

```
$ python errors.py
results.csv: 0 of 60 questions are wrong.
```

An error analysis of an empty set is not an analysis, so the two states where errors actually remain are
classified instead — V5, the last variant before abstention, and B0, the naive baseline. Reproduce with
`python errors.py ablation/V5.csv` and `python errors.py ablation/B0.csv`; the full tables are in
`ablation/errors_V5.md` and `ablation/errors_B0.md`.

| Cause | B0 (naive) | V5 (everything but abstention) |
|---|---|---|
| missed the evidence (wrong company, or the right company's wrong year) | 32 | 0 |
| the right document reached the prompt, the answer did not | 1 | 0 |
| answered a question that is not answerable | 1 | 2 |
| **wrong in total** | **34 / 60** | **2 / 60** |

**B0, 32 × missed the evidence.** The five chunks come from five different companies — q052 retrieves
`doc_005`, `doc_026`, `doc_027`, `doc_032`, `doc_039` and the answer is in none of them — because
`get_text()` strips the ownership off every number. The comparison q013 is the cleanest case: its five
chunks are `doc_019`, `doc_037`, `doc_033`, `doc_022`, `doc_021`, four companies plus the earnings call of
one of the two it asked about, and the top chunk reads

```
Operating income 514.1 566.7 651.5 724.8 Operating margin (%) 22.8 23.3 23.7 23.6 Net income 369.1 ...
```

four consecutive years of *some* company's operating income, with no company name and no column header
attached — a chunk that is equally true of ten companies and therefore answers none of them. Table
questions (18) and comparisons (11) dominate the 32, as they should. This is the failure mode the chunk
header and the metadata filter exist to remove, and they remove all 32.

**B0, 1 × the right document reached the prompt and the answer did not.** q042 asks who Brightwater
Energy's CFO was at the end of FY2024 (William Petrov, who retired after ten years). B0 returns
`doc_032` (Brightwater Energy, the right report), `doc_038` (Northgate Robotics), `doc_016` (Halcyon
Freight), `doc_031` (Corvane Pharma) and `doc_034` — the *earnings call of Brightwater Software*, a
different company whose CFO is Rachel Maddox. The generator answered `NOT_FOUND`. Retrieval had done its
job at document level and still failed at answer level: one chunk of five held the answer, four held other
companies' officers, and the model would not pick a name out of that. Evidence in the top 5 is necessary,
not sufficient — which is why the final chunker gives the officer table a chunk of its own with the company
and the fiscal year in the header, instead of leaving the name inside 1,267 characters of mixed governance
prose.

**V5, 2 × answered the unanswerable.** Both are companies that do not exist in the corpus, and both are
one word away from one that does — q001 asks about *Northgate Robotic Systems* (the corpus has Northgate
Robotics and Northgate Payments) and q044 about *Orchid Bay Resorts* (the corpus has Orchid Bay Hotels).
The retriever found pages that genuinely say "Northgate" or "Orchid Bay", and the generator, given five
plausible passages, will not refuse a well-formed number: it answered `241.6` and `231.3` from the
neighbouring company's income statement. A one-word edit of a real name is harder than a name the corpus
has never seen, because lexical retrieval cannot tell the difference — "Northgate Robotics" is in the
index and "Northgate Robotic Systems" is a substring of nothing.

These two are why the abstention rule compares the parsed company against the corpus rather than trusting
the hit, and why the answerability check exists as a backstop for the figure questions that are simply
not disclosed (lobbying expenses, churn rate, revenue from the largest single customer).

**What I expect to break on the private set.** Not retrieval: the public recall is 100% and the residual
risk has moved elsewhere. First, the abstention check is a precision/recall trade-off and I have only 14
unanswerable questions to calibrate it on — a false rejection costs a point in Task 3 *and* a question in
Task 4, so the rule must stay conservative, and it is: it only fires on a figure question containing a
word the entire corpus never uses, and it keeps the chunks whenever the judge is unavailable. Second, the
fiscal-year mapping assumes FY(N) lives in the FY(N+1) report's comparative column, which is true of all
ten public companies; a company that restates or omits comparatives would silently get the wrong year's
figure. Third, the company-name heuristics are tuned on ten names — a private company whose name contains
no suffix and no company head word (Systems, Cargo, Resorts, Mining, Microdevices …) would be read as an
ordinary capitalised phrase and retrieved as if it existed.

<!-- errors:end -->

---

# Reflection (Task 6)

Ten years from now, if agents do the writing, the coding and the research, the interesting question
will not be whether I can still do those things faster. It will be whether anyone can tell what I
decided, and why. Most of what follows comes from one experience this term: in this homework the
model that writes the answers was fixed and given to me, and the grade depended only on what I chose
to put in front of it. That turned out to be the most honest description of knowledge work I have
seen.

**What kind of person would you want to be in that world?**
Someone whose judgement is worth asking for. Not the fastest producer of artifacts — the person who
can look at a model, a term sheet or a memo that an agent produced in four seconds and say *this is
wrong, and this is why*, and be right often enough that people keep asking. I would like to be
someone who takes responsibility for the output: if I sign it, I have read it. And someone who stays
curious about the boring middle of things — how a cash-flow waterfall actually reconciles, why a
borrower behaves the way they do, what the clause on page 87 really means. Agents are very good at
the polished surface of knowledge and rather bad at the seams. I want to be a person who lives at
the seams.

**Which of your current ambitions would still matter?**
The ones about understanding survive almost unchanged: to be able to price a structure I have never
seen before; to explain a rule so clearly that a non-specialist can act on it; to build something — a
model, a product, a course, a small institution — that keeps working when I am not in the room. The
ones that would stop mattering are the ones that are really about credentials and speed: being the
person who produces the deck by Friday, or who holds the certificate. If an agent can produce the
artifact, the artifact was never the point; it was a proxy for "this person can be trusted with the
problem". I would rather keep the trust and lose the proxy.

**What would you want to be known for beyond your productivity and professional achievements?**
For being straight with people when it costs me something: telling a classmate their model is broken
before the deadline, telling a supervisor that a number in the report is not reproducible, saying "I
do not know" in a room where everyone expects me to. And for how I treat people who cannot help my
career — the ones who ask the basic questions. That is the part of a person that no agent can carry
for you, because it exists only in the record of how you behaved when it was inconvenient.

**What are you willing to struggle for, even when an AI agent could make the struggle unnecessary?**
Learning things the slow way at least once. I intend to keep reading primary documents — a full
annual report, a prospectus, a paper — end to end, and to keep building models by hand before asking
an agent to build them, because the hand-built version is how I develop the intuition that lets me
catch the agent's mistake. I want to keep writing my own first drafts, and to keep doing mathematics
on paper. I am also willing to keep struggling with languages: an agent can translate a sentence, but
it cannot give me the second mind that comes from thinking in another language. And I am willing to
keep struggling with people — teaching, arguing, apologising. Those are the struggles that change who
I am, which is exactly why they cannot be outsourced.

**What skills, qualities, or experiences would still make you valuable?**
Taste about what matters: choosing the right question when there are twelve plausible ones.
Verification: designing a test that would fail if the answer were wrong. Domain grounding: knowing
that a one-point change in a prepayment assumption can matter more than a twenty per cent change
somewhere else, and knowing which numbers in a deck are decoration. Judgement under genuine
uncertainty, where the data does not settle it and someone has to choose and be accountable. And the
relational skills — negotiating, persuading, mentoring — which are not a soft supplement to the
technical work but the thing that decides whether the technical work is used well. There is also a
kind of experience an agent cannot have: having been wrong in public, and having had to fix it.

**If your value is no longer determined primarily by what you can do, how will you define who you
are?**
By what I pay attention to, what I refuse to do, and whom I show up for. Attention is the one resource
that does not scale with compute: spending a day on the receivables note because something in it
smells wrong is a statement about what I value. Refusal is identity too — I will not ship a number I
cannot defend, and I will not let a plausible paragraph stand in for an argument. And relationships:
being a colleague people can rely on, a friend who remembers, a teacher who still remembers what it
was like not to understand. If "what I can do" stops being scarce, then "what I notice and what I
stand for" becomes the definition.

**What should you start doing differently tomorrow?**
Three things. First, keep a decision log for every piece of work where I use an agent: what I asked,
what I accepted, what I changed and why — and keep the failed attempts, because the error analysis of
this homework taught me more than its successes did. Second, ask of every deliverable: *could I
defend this line by line if someone asked?* If not, it is not ready. Third, give the first hour of the
day to the part only I can do — the question, the structure, the reading — and hand the assembly work
to the agent afterwards. And stop treating "I could have done this faster with an agent" as a reason
not to understand something.

The uncomfortable possibility is that in ten years the honest answer to "what do you do?" is a list
of things an agent also does, only slower. The better answer is a description of what I am for: which
questions I take seriously, which standards I hold, and who can rely on me.