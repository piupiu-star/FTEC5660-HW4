| Variant | Change relative to the row above | 1.1 | 1.2 | 2.1 | 2.2 | recall@5 | kept | rejected | Task 4 | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | Naive RAG of Tutorial 7, section 2: get_text(), RecursiveCharacterTextSplitter, BM25 top-5 over the whole corpus, no query parsing, never [] | 100% | 100% | 100% | 100% | 30.4% | 100.0% | 0.0% | 43.3% | 38.67/75 |
| V1 | + table_to_text: tables become one labelled line per value instead of a stream of numbers | 100% | 100% | 100% | 100% | 19.6% | 100.0% | 0.0% | 38.3% | 37.67/75 |
| V2 | + contextual chunk header: company, fiscal year, doc type and section on every chunk | 100% | 100% | 100% | 100% | 76.1% | 100.0% | 0.0% | 81.7% | 56.12/75 |
| V3 | + richer tokeniser: thousands separators, plural stemming, cash/borrowings synonyms | 100% | 100% | 100% | 100% | 95.7% | 100.0% | 0.0% | 91.7% | 63.33/75 |
| V4 | + metadata filtering with parse_query (company, fiscal year, doc type) | 100% | 100% | 100% | 100% | 97.8% | 100.0% | 0.0% | 96.7% | 64.33/75 |
| V5 | + per-company retrieval for comparisons (two chunks per company) | 100% | 100% | 100% | 100% | 100.0% | 100.0% | 0.0% | 96.7% | 64.33/75 |
| V6 | + abstention: unknown company, uncovered year and an LLM answerability check | 100% | 100% | 100% | 100% | 100.0% | 100.0% | 100.0% | 100.0% | 75.00/75 |
