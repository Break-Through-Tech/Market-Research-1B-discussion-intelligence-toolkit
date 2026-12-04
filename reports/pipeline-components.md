# Pipeline components (issue #36)

**Status:** all five components chosen (2026-12-04). Two model files still need uploading to the shared folder.
The machine-readable version, with file hashes, is `reports/pipeline-components.json`.
All metrics are on held-out test data unless marked otherwise.

| Component | Choice | Key result | Status |
|---|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` | Best quality for its cost (#17) | Chosen |
| Discourse acts | DistilBERT with parent context (#21, #24) | Macro F1 0.577, accuracy 0.738 | Chosen; reproduced |
| Conversation health | `DerailmentRiskModel` (#41) | ROC AUC 0.669; 33 / 52 / 67% derailed by band | Chosen (MVP) |
| Comment quality | TF-IDF scorer shortlists, synthesis LLM picks | Scorer Spearman 0.37–0.66 vs LLM labels | Chosen |
| Clustering | KMeans, k=15, whole report, comments of 15+ words | 13–15 of 15 themes nameable | Chosen |

## Embeddings
`BAAI/bge-small-en-v1.5`, pinned to Hugging Face revision `5c38ec7c`.
In the comparison (notebook 06) it matched mpnet on discourse macro F1 (0.311) at about a third of the CPU time (12 vs 35 s per 1,000 comments), and truncated the fewest comments.
mpnet scored higher on derailment (AUC 0.585 vs 0.567), but embeddings aren't used for derailment.
No file to share: it downloads by name; the pinned revision keeps it fixed.

## Discourse acts
DistilBERT fine-tuned on Coarse Discourse, reading each comment together with its parent (`reports/parent-context/`).

| Model | Test macro F1 | Accuracy |
|---|---|---|
| Comment only | 0.500 | 0.643 |
| **Parent context** | **0.577** | **0.738** |
| Gated context (#27, notebook 09) | 0.584 | 0.746 |

The gated model is 0.8 points better on macro F1, but it has two branches, takes about 1.6× as long to train (57 vs 36 min on a T4), and its gain hasn't been tested against the parent-context model with a pair bootstrap.
That isn't enough to justify the extra complexity for the MVP.

Frozen checkpoint: the team Drive folder `data/local/discourse_transformer/experiment_01/parent_context/best` (folder SHA-256 `0b7fbf78…`, about 255 MB).
`notebooks/11_discourse_checkpoint_colab.ipynb` verifies it. On 2026-12-04, with the current `main` code (`4a38e55`), it confirmed the settings, the 9 labels and the hashes, and reproduced the test metrics exactly (accuracy 0.7376, macro F1 0.5766).

## Conversation health
`DerailmentRiskModel`: logistic regression on structural features, their log1p copies and reply-civility summaries, trained on CGA-CMV (`reports/derailment-model/summary.json`).

- Test ROC AUC 0.669, paired accuracy 0.671.
- Bands are set at the validation tertiles (risk 0.416 and 0.593). On test, 33% of low, 52% of medium and 67% of high conversations derailed.
- Trained on r/changemyview only, so the report shows bands, not raw probabilities.
- Retrain with `python scripts/train_derailment_model.py`, which stops if results drift from notebook 10.

## Comment quality ("strongest claims per theme")
**Choice:** the TF-IDF scorer (#35) shortlists the top 20 comments in each theme; the synthesis LLM (#39) picks the strongest claims from that shortlist.

| Option | Accuracy | Cost and dependencies |
|---|---|---|
| TF-IDF scorer alone | Weak: cross-validated Spearman with the LLM labels 0.37 civility, 0.66 reasoning; no better than a constant guess on civility against the 60 human labels | Offline, about 2 MB |
| LLM rubric scores for every comment | Agrees with the human labels 97% on civility and 80% on reasoning | About $0.005 per comment; every comment needs an API call |
| **Scorer shortlist, then LLM (chosen)** | LLM judgment on the comments that reach the report | No extra calls: synthesis already reads each theme's comments |

Why: the report shows only a few comments per theme, so the scorer only has to discard clear non-candidates, which a weak ranker can do. The precise judgment comes from a call synthesis makes anyway.
Risk: a strong comment ranked below the cutoff never reaches the LLM. A generous cutoff (20) limits this; comparing shortlists against full LLM scoring on a few themes would measure it.

## Clustering
**Choice:** KMeans with k=15 across all comments in a report, using only comments of 15 or more words (notebook 07, #26). Themes with fewer than 10 comments are hidden.

| Option | Evidence | Fit for the report |
|---|---|---|
| **Report-wide KMeans (chosen)** | 13 of 15 themes nameable on Coarse Discourse, 15 of 15 on CMV | Themes span threads, which is what the per-theme sections need |
| Per-thread agglomerative, cosine distance 0.6 (#34's `ClusteringStage`) | Avoids corpus-level KMeans' poor silhouette (about 0.02) | The same topic in different threads becomes unrelated groups |

Why: the low silhouette reflects topics that naturally overlap; the themes were still nameable, which is what a report needs. Short comments carry no topic and form junk groups, so they don't define themes; they can still count toward a theme's totals afterwards.
**Change needed:** #34's `ClusteringStage` clusters per thread; it should cluster across the report instead.

## Sharing the frozen files
- **Location:** the team Drive folder, private to the team. The repo is public, and the `.joblib` files contain vocabularies built from Reddit text.
- **Files:** the discourse checkpoint (already on Drive), plus `derailment_risk.joblib` and `quality_scorer.joblib`, to upload next to it.
- **Loading:** check each file's SHA-256 against `pipeline-components.json` before loading. The `.joblib` files are pickles, which can run code when opened, and need scikit-learn 1.9.1.
