# Retrieval evaluation (issue #38)

`scripts/evaluate_retrieval.py`, run 2026-12-04 on the 6 longest Coarse Discourse
threads (40 comments each). Metrics: `summary.json`. Questions, labels and
spot-check sheets (with comment text) stay in `data/local/retrieval_eval/`.

## Search: which comments answer a question?

Claude wrote 5 reader questions per thread and, in a separate call, labelled
which comments answer each (about 5.4 per question). Two runs, 30 new
questions each:

| Method | Recall@10, run 1 | Recall@10, run 2 | MRR, run 2 |
|---|---|---|---|
| Keywords (BM25) | 0.66 | 0.56 | 0.71 |
| Embeddings (bge-small) | 0.72 | **0.75** | **0.83** |
| Hybrid (rank fusion) | **0.74** | 0.71 | 0.77 |

Embeddings and hybrid are tied within the noise of 30 questions; keywords alone
are clearly worse. Hybrid stays the default because exact terms (product names,
error messages) matter in the target sources and keywords catch them.

Claim queries (each claim should retrieve the comments it cites) score
0.93–0.98 Recall@10 for every method: a lenient check, since a claim
paraphrases what it cites.

## Claim support: more evidence for each claim

Synthesis sees only each theme's top 10 comments. `RetrievalStage` retrieves 10
more candidates per claim from the whole thread, and one Claude call per thread
confirms those that make or support the claim, with exact quotes.

| | Value |
|---|---|
| Claims | 65 |
| Candidates retrieved | 650 |
| Citations added (quote-checked) | 11, on 10 claims |
| Distinct people per claim | 1.29 → 1.43 |
| Agreement with a separate judge call | precision 0.64 (7 of 11), recall 0.54 (7 of 13) |

- **Few additions, and that is plausible here.** In 40-comment threads,
  synthesis's shortlist already covers most comments; the separate judge also
  found only 13 supporting comments among the 650 candidates. The stage should
  matter more on long threads, which #40 will test.
- **The 4 additions the judge rejected are borderline** (e.g. "2D topdown
  survival game, probably better than you would expect" for "an excellent but
  dated survival game"), not wrong comments. Both sides of the comparison are
  Claude, and the counts are small; `spot_check_added_citations.csv` is for a
  person to check.
- **Rejected approach:** listing comments by embedding similarity alone (above
  the least similar cited comment) kept 88 comments, of which the judge found 8
  supporting the claim. Comments on the same topic look similar even when they
  argue something else, so similarity only proposes candidates.

Cost of the whole evaluation: about $1.23 (pipeline, question writing,
labelling and judging). The verification call itself is one call per thread.
