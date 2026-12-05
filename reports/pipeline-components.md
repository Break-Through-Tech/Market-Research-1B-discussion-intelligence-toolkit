# Pipeline components (issue #36)

**Status:** all five components chosen (2026-12-04; clustering revised the same day once it was clear a report covers one thread). Two model files still need uploading to the shared folder.
The machine-readable version, with file hashes, is `reports/pipeline-components.json`.
All metrics are on held-out test data unless marked otherwise.

| Component | Choice | Key result | Status |
|---|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` | Best quality for its cost (#17) | Chosen |
| Discourse acts | DistilBERT with parent context (#21, #24) | Macro F1 0.577, accuracy 0.738 | Chosen; reproduced |
| Conversation health | `DerailmentRiskModel` (#41) | ROC AUC 0.669; 33 / 52 / 67% derailed by band | Chosen (MVP) |
| Comment quality | TF-IDF scorer shortlists, synthesis LLM picks | Scorer Spearman 0.37–0.66 vs LLM labels | Chosen |
| Clustering | KMeans within the thread, k by silhouette, comments of 15+ words | 1–4 themes shown per long thread, covering 86%+ of comments | Chosen |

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
**Choice:** the TF-IDF scorer (#35) shortlists the top 10 comments in each theme (all of them if fewer); the synthesis LLM (#39) picks the strongest claims from that shortlist.

| Option | Accuracy | Cost and dependencies |
|---|---|---|
| TF-IDF scorer alone | Weak: cross-validated Spearman with the LLM labels 0.37 civility, 0.66 reasoning; no better than a constant guess on civility against the 60 human labels | Offline, about 2 MB |
| LLM rubric scores for every comment | Agrees with the human labels 97% on civility and 80% on reasoning | About $0.005 per comment; every comment needs an API call |
| **Scorer shortlist, then LLM (chosen)** | LLM judgment on the comments that reach the report | No extra calls: synthesis already reads each theme's comments |

Why: the report shows only a few comments per theme, so the scorer only has to discard clear non-candidates, which a weak ranker can do. The precise judgment comes from a call synthesis makes anyway.
Risk: a strong comment ranked below the cutoff never reaches the LLM. A generous cutoff (10, often the whole theme in one thread) limits this; comparing shortlists against full LLM scoring on a few themes would measure it.

## Clustering
**Choice:** KMeans within the thread, with the number of themes chosen per thread by cosine silhouette (`cluster_thread_kmeans` in `artifacts/clustering.py`): k from 2 to 8, at most one theme per 5 comments and at least one per 50. Only comments of 15 or more words are clustered; themes with fewer than 3 comments are hidden. Threads with fewer than 10 such comments get a single theme.

A report covers one thread (`analyze(thread)`), so themes are found within it. On the longest Coarse Discourse threads (29–41 comments of 15+ words):

| Option | Result |
|---|---|
| Agglomerative, cosine distance 0.6 (#34's `ClusteringStage`) | One theme holding 97–100% of comments in all 16 threads: bge-small rates comments in one thread as very similar |
| Agglomerative, cosine distance 0.2 | 1–5 themes, but they cover 28–87% of comments: typical distances within a thread range from 0.18 to 0.34, so no single cutoff fits all threads |
| **KMeans, k chosen by silhouette (chosen)** | 2–5 themes (silhouette 0.11–0.42); after hiding themes under 3 comments, 1–4 shown, covering at least 86% of comments |

**Long threads (added during #40):** on 6 Hacker News threads with 236–353 comments of 15+ words, silhouette was low for every k (0.06–0.19) and mostly fell as k grew, so it chose k = 2 on 5 of them. Synthesis reads the top 10 comments per theme, so 2 themes meant it saw 20 of ~300 comments. The floor of one theme per 50 comments gives these threads 5–8 themes; threads under 100 such comments, including every Coarse Discourse thread, are unchanged.

Short comments ("thanks", "this") carry no topic and form junk groups (notebook 07), so they don't define themes; they can still count toward a theme's totals afterwards.
**Not yet checked:** whether a person can name the per-thread themes, the test notebook 07 used. Worth a look on a few real target threads.
**Change needed:** #34's `ClusteringStage` should call `cluster_thread_kmeans` on comments of 15+ words.

## Sharing the frozen files
- **Location:** the team Drive folder, private to the team. The repo is public, and the `.joblib` files contain vocabularies built from Reddit text.
- **Files:** the discourse checkpoint (already on Drive), plus `derailment_risk.joblib` and `quality_scorer.joblib`, to upload next to it.
- **Loading:** check each file's SHA-256 against `pipeline-components.json` before loading. The `.joblib` files are pickles, which can run code when opened, and need scikit-learn 1.9.1. The loader does both checks and refuses a mismatch.
- **Where the pipeline looks:** `--models DIR` on the command line, else the `DISCUSSION_INTELLIGENCE_MODELS` environment variable, else `data/local/` (in a checkout) or `./data/local` (in an installed copy). The manifest ships inside the package, so installed copies check hashes too. `python scripts/check_packaging.py --models data/local` builds and installs the wheel in a fresh environment and runs it outside the repo.
- **Folder layout** (the folder passed to `--models`; names and nesting must match):

  ```
  <models folder>/
  ├── derailment_risk.joblib            # conversation health (1.4 MB)
  ├── quality_scorer.joblib             # comment quality (1.7 MB)
  └── discourse_transformer/
      └── parent_context/
          └── best/                     # discourse classifier (~255 MB)
              ├── config.json
              ├── discourse_settings.json
              ├── model.safetensors
              ├── tokenizer.json
              └── tokenizer_config.json
  ```

  On Drive the checkpoint sits under an extra `experiment_01/` level; copy `best/` itself into `discourse_transformer/parent_context/`. Add nothing inside `best/`: its hash covers exactly these five files. A missing file only drops its own stage; `discussion-intelligence --models <folder>` lists which stages are ready.
