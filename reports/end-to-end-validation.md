# End-to-end validation (issue #40)

`analyze(thread)` was run with all five frozen components and both Claude stages on 20 real
threads: 10 Hacker News stories (the target-like source, 142–383 comments) and 10 Reddit
threads from Coarse Discourse (25–41 comments). Thread IDs are frozen in
[`validation/threads.json`](validation/threads.json); numbers in
[`validation/summary.json`](validation/summary.json). Reports themselves stay in
`data/local/validation/` because they quote comments.

Hacker News is a validation source, not the project's chosen target dataset (still TBD):
it has long, deep threads and product discussion, and it differs from the Reddit data every
model was trained on.

```
uv run --extra embeddings python scripts/validate_pipeline.py      # needs ANTHROPIC_API_KEY or `ant auth login`
uv run --extra embeddings python -m discussion_intelligence 'https://news.ycombinator.com/item?id=46541892'
```

## Summary

| | Hacker News (10) | Reddit (10) |
|---|---|---|
| Comments per thread (mean) | 226 | 33 |
| Time / API cost per thread | 81 s / $0.26 | 46 s / $0.09 |
| Themes / claims / citations per thread | 4.6 / 22.7 / 63.6 | 2.0 / 9.3 / 24.7 |
| Citations added by retrieval | 152 | 36 |
| Clustered comments synthesis read | 27% | 67% |
| Citation failures / skipped stages / skipped themes | 0 / 0 / 0 | 0 / 0 / 0 |
| Health band low / medium / high | 7 / 0 / 3 | 5 / 2 / 3 |

Total cost: $3.45 at Opus 5.5 list prices.

- **Every report is grounded.** All 320 claims and 883 citations pass `check_grounding`:
  each quote appears word for word in the comment it cites, and speaker counts match the
  thread.
- **Retrieval matters on long threads.** Synthesis reads the top 10 comments per theme,
  only 27% of a long thread's clustered comments; claim support then added 152 verified
  citations on Hacker News, against 36 on the shorter Reddit threads.
- **Discourse labels look plausible off Reddit.** Show HN threads are dominated by
  appreciation and elaboration; the Bose end-of-life thread has the most disagreement (64
  of 383 comments). Not checked against human labels on Hacker News.

## Component results

| Component | Choice | Held-out result | Where |
|---|---|---|---|
| Discourse acts | DistilBERT with parent comment | macro F1 0.577, accuracy 0.738 (Coarse Discourse test) | [parent-context](parent-context/README.md) |
| Comment quality | TF-IDF + ridge, rubric scores | Spearman vs 60 reviewed replies: 0.23–0.41; beats the median only on constructiveness | [quality report](quality-labeling-report.md) |
| Conversation health | Logistic regression, derailment risk | ROC AUC 0.669 (CGA-CMV test); derailed share 33% / 52% / 67% by band | [derailment model](derailment-model/summary.json) |
| Clustering | KMeans per thread, k by silhouette, ≥ 1 theme per 50 comments | see errors below | [components](pipeline-components.md) |
| Retrieval | BM25 + embeddings (rank fusion) | Recall@10 0.71–0.75 on 60 questions | [retrieval](retrieval/README.md) |
| Claim support | retrieve 10, Claude verifies with quotes | precision 0.64, recall 0.54 vs a separate Claude judge | [retrieval](retrieval/README.md) |
| Synthesis | Claude, one call per theme | 0 citation failures in 20 threads | this report |

## Error analysis

### 1. The health band is not reliable on long threads

The derailment model learned from r/changemyview conversations with a median of 6
comments. On the 383-comment Bose thread it returns risk 0.99 (high);
`scripts/explain_health.py` shows why:

| Input | Value | SDs from training average | Effect on log-odds |
|---|---|---|---|
| Most direct replies to one comment | 85 | +270 | −20.0 |
| Number of comments | 383 | +114 | +11.4 |
| Number of people | 292 | +238 | +10.5 |

Three huge terms of opposite sign nearly cancel, and the remainder decides the band. Scoring
only the thread's first N comments:

| First N comments | 6 | 20 | 50 | 100 | 200 | 383 |
|---|---|---|---|---|---|---|
| Risk | 0.14 | 0.12 | 0.12 | 0.53 | 0.61 | 0.99 |

All 10 Hacker News threads are outside the training range, so their bands (7 low, 3 high)
are extrapolations, including the low ones. Kept in the report on purpose for the demo.
Fixes, in order of effort: decline to score threads far outside the training range; add a
second training source (CGA-Wikipedia); or measure civility per comment with the rubric
labeller instead of forecasting.

### 2. Long threads get near-duplicate themes

The floor of one theme per 50 comments fixed the opposite problem (silhouette alone chose
2 themes for 5 of 6 long threads, so synthesis read 20 of ~300 comments), but KMeans
splits one debate into two clusters by wording or stance. Theme labels written by
synthesis:

- Bose: "Should Bose Get Credit?" and "Should Bose be praised for backtracking"
- Gemini: "Gemini training and privacy policies" and "Gemini privacy and training opt-out"
- EU trademark: "Whether to walk away from litigation" and "Letting go versus fighting back"
- Open-source laptop: "Privilege, opportunity, and schooling" and "Elite schooling and access"

Fix: merge themes whose centroids or labels are close before synthesis, or let one
synthesis call see all themes and merge duplicates.

### 3. Medium threads still get 2 themes

Threads of 142–145 comments have only ~90 comments of 15+ words, below the 100 where the
floor starts, so silhouette picks 2 themes. Lowering the floor's threshold or counting all
comments would give them 2–3.

### 4. Synthesis sees a quarter of a long thread

Even with 5–8 themes, the top-10 shortlist per theme covers 27% of a long thread's
clustered comments. Retrieval recovers supporting comments for existing claims, but a
claim made only outside the shortlist is never written. A larger shortlist trades cost
for coverage.

## Limitations

- **No human review of report quality yet.** The citation check proves quotes are real, not
  that claims mean what the quotes say, are the strongest points, or that themes are
  useful. Review sheets for 10 reports are ready in `data/local/validation/`.
- **Claude judges Claude.** Claim-support precision and recall come from a second Claude
  call, not people.
- **Training data is Reddit only.** The discourse, comment-quality and health models were
  trained on Reddit; their Hacker News outputs are untested against labels.
- **Discourse labels were added after the run.** The checkpoint was missing during the
  run, so the stage was run afterwards on the same threads with the same frozen checkpoint
  and the theme counts updated. It does not affect clustering, synthesis or retrieval.
- **Coarse Discourse has no timestamps**, so the health model's timing inputs fall back to
  training averages on the Reddit threads.
- **20 threads, one run.** Claude's output varies between runs; the counts above are from a
  single run.
