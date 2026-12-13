# Discussion Intelligence Toolkit

An open-source Python toolkit for turning long asynchronous discussions into structured, evidence-linked insight reports.

---

## Team Members

| Name | GitHub Handle | Contribution |
| --- | --- | --- |
| Tiffany Calle | [@TiffanyCalle](https://github.com/TiffanyCalle) | Structural features; theme clustering; package structure and the `analyze(thread)` interface |
| Ravi Chahal | [@RavjeetChahal](https://github.com/RavjeetChahal) | Text features; embedding-model comparison and embedding cache |
| Thomas Di Maggio | [@tdmagg](https://github.com/tdmagg) | Discourse-act baseline; gated-context discourse classifier |
| Norah Haque | [@norahhaque](https://github.com/norahhaque) | Conversation-quality baseline; quality rubric, Claude labels and first comment scorer |
| Isaiah Mak | [@ShinyRayquay](https://github.com/ShinyRayquay) / [@IsaMak](https://github.com/IsaMak) | Dataset selection and download scripts; derailment-model experiments (Notebook 10) |
| Jay Timbol | [@jctimbol](https://github.com/jctimbol) | Environment setup and EDA; DistilBERT discourse classifier; derailment-risk model; component freeze and report schema; synthesis, retrieval, pipeline integration, end-to-end validation and packaging |
| Daniel Voyevoda | [@dvoyevoda](https://github.com/dvoyevoda) | Corpus standardization; parent-context review and paired analysis |

Contributions are taken from merged pull requests and assigned issues.

---

## Project Highlights

- Built an installable Python package and `discussion-intelligence` command that turns a Hacker News story or a standardized thread into a report with themes, claims and cited evidence, without retraining.
- **Reports are grounded.** On 20 real threads (10 Hacker News, 10 Reddit), all 320 claims and 883 citations pass the grounding check: every quote appears word for word in the comment it cites.
- **Retrieval matters on long threads.** Synthesis reads about a quarter of a long thread; claim support added 152 verified citations on Hacker News against 36 on short Reddit threads. Hybrid retrieval reaches Recall@10 of 0.71–0.75.
- **Context helps discourse labels.** Seeing the parent comment raised DistilBERT's macro F1 from 0.500 to 0.577 (TF-IDF baseline 0.373).
- Followed a modeling ladder (simple baselines first, more complexity only where evaluation showed the baseline was insufficient) and documented where the pipeline fails as well as where it works.

---

## Setup and Installation

### Clone, install and run

```bash
git clone https://github.com/Break-Through-Tech/Market-Research-1B-discussion-intelligence-toolkit.git
cd Market-Research-1B-discussion-intelligence-toolkit
uv sync
uv run discussion-intelligence                                   # what the pipeline can run here
uv run discussion-intelligence 'https://news.ycombinator.com/item?id=8863' --models <model folder>
```

The command writes `report.md` and `report.json` to `data/local/reports/<thread>/`. Without cloning:

```bash
uvx --from git+https://github.com/Break-Through-Tech/Market-Research-1B-discussion-intelligence-toolkit \
    discussion-intelligence <thread> --models <model folder>
```

### What you need

- **Thread:** a Hacker News story (URL or ID) or a JSON file holding one standardized `Conversation`.
- **Model files:** the discourse checkpoint and two `.joblib` files from the team Drive folder; layout in [`reports/pipeline-components.md`](reports/pipeline-components.md). Stages whose file is missing are left out.
- **Claude:** synthesis and retrieval need API access (`ant auth login`, or set `ANTHROPIC_API_KEY`); `--no-llm` leaves them out. About $0.09 per Reddit thread and $0.26 per long Hacker News thread.
- **Datasets:** full corpora and embedding caches stay out of Git; see [`data/README.md`](data/README.md) and [`data/STANDARDIZATION.md`](data/STANDARDIZATION.md).

### Other ways to run it

- **From Python:** `from discussion_intelligence import analyze, to_markdown; report = analyze(thread)`.
- **Demo:** [`notebooks/12_demo.ipynb`](notebooks/12_demo.ipynb) runs on Colab (CPU is enough).
- **Tests:** `uv run pytest`.

### Development workflow

- Use GitHub issues for tasks, questions, bugs, and experiment follow-ups, and branches for substantial changes.
- Use `uv add`, `uv remove`, `uv sync`, and `uv run`; `scripts/check_packaging.py` checks that the installed package works outside the repo.
- Keep notebooks runnable from top to bottom; move reusable code into modules.
- Record major design decisions in this README or a linked report.
- Do not commit raw data, model files, credentials, `.env` files, or generated reports (they quote comments).

### Repository map

| Path | Purpose |
| --- | --- |
| `src/discussion_intelligence/` | The package: `analyze()`, pipeline stages, report rendering, command line |
| `artifacts/` | Component modules (schema, connectors, models, retrieval, synthesis) used by the package |
| `notebooks/` | EDA, experiments, and the demo; see [Notebooks](#notebooks) |
| `reports/` | Evaluation write-ups and frozen component decisions (numbers only; no comment text) |
| `scripts/` | Training, evaluation, validation and packaging-check scripts |
| `tests/` | Automated tests (`uv run pytest`) |
| `data/` | Data documentation; corpora, model files and generated reports live in gitignored `data/local/` |
| `Challenge-Project-Overview.md` | Challenge brief, milestones and advisor expectations |
| `Getting-Started-for-Fellows.md` | Program orientation and initial repo guidance |
| `pyproject.toml` / `uv.lock` | Package metadata and the locked environment |

---

## Project Overview

This repository is both the team’s working project space and the final public portfolio artifact for Break Through Tech AI Studio Fall 2026. It holds the package, notebooks, experiments, evaluation results and documentation. The challenge is sponsored by an independent doctoral research project and uses discussion intelligence as a concrete market-research application.

Long Reddit, forum, Discord, GitHub, and community discussions contain product, research, and operational signal that is expensive to extract manually. The toolkit ingests a threaded conversation and produces a report showing:

- the main themes, each with a summary and its strongest claims
- the comments that support each claim, as exact quotes with links
- how many people make each point
- discourse-act labels such as question, answer, agreement, disagreement, humor, and elaboration
- comment-quality scores and a conversation-health band

### Milestones

| Month | Focus | Outcome |
| --- | --- | --- |
| September | Data understanding and baselines | Standardized schema and corpora, EDA, baselines, evaluation harness |
| October | Modeling | Parent-context discourse classifier, embedding choice, clustering experiments |
| November | Integration | Quality rubric and scorer, derailment model, frozen components, `analyze(thread)`, synthesis, retrieval, 20-thread validation |
| December | Polish and presentation | Installable package and command, demo notebook; presentation and walkthrough |

---

## Data Exploration

| Dataset | Size | Use | Notes |
| --- | ---: | --- | --- |
| Coarse Discourse | 9,483 conversations; 115,827 utterances | Discourse classification | Median 9 utterances; no timestamps; synthetic repairs excluded from text training |
| CGA-CMV | 6,842 conversations; 42,964 utterances | Civility and derailment | Median 6 utterances; official 4,106/1,368/1,368 split; matched pairs preserved |
| Claude rubric labels | 1,479 replies from CGA-CMV | Comment-quality training | Labels stay local; the rubric and 60 reviewed reference labels are in `reports/` |
| Hacker News | 10 stories, 142–383 comments | End-to-end validation | Fetched live from the public Algolia API; not a training set |

No single target-domain corpus was chosen; Hacker News stands in for long product discussions during validation. Both training corpora were standardized into one schema (`Conversation`, `Utterance`, `Speaker`) before exploration; see [`data/STANDARDIZATION.md`](data/STANDARDIZATION.md).

### Notebooks

| Notebook | What it covers |
| --- | --- |
| [01](notebooks/01_standardized_corpora_eda.ipynb) | EDA of the two standardized corpora |
| [02](notebooks/02_text_features.ipynb) | Text features |
| [03](notebooks/03_structural_features.ipynb) | Reply-tree and timing features |
| [04](notebooks/04_comment_labeling_baseline.ipynb) | Discourse-act baseline (TF-IDF) |
| [05](notebooks/05_conversation_quality_baseline.ipynb) | Civility and conversation-quality baseline |
| [06](notebooks/06_embedding_comparison.ipynb) | Embedding model comparison |
| [07](notebooks/07_clustering_experiments.ipynb) | Clustering experiments |
| [08](notebooks/08_discourse_transformer_colab.ipynb) | DistilBERT discourse training on Colab, with and without parent context |
| [09](notebooks/09_gated_context_discourse_classifier.ipynb) | Gated-context discourse classifier |
| [10](notebooks/10_conversation_quality_experiments.ipynb) | Improving the derailment model |
| [11](notebooks/11_discourse_checkpoint_colab.ipynb) | Locating and verifying the frozen discourse checkpoint |
| [12](notebooks/12_demo.ipynb) | **Demo:** thread to grounded report, and where it fails |

`00_starter.ipynb` is the program template.

---

## Model Development

### Architecture

```mermaid
flowchart TD
    A[Thread input] --> B[Connector: Hacker News, ConvoKit corpora, JSON]
    B --> C[Canonical schema: Conversation, Utterance, Speaker]
    C --> D[Embeddings: BGE-small]
    C --> E[Discourse classifier]
    C --> F[Comment-quality scorer]
    C --> G[Conversation health]
    D --> H[Clustering into themes]
    F --> I[LLM synthesis: summaries and claims per theme]
    H --> I
    I --> J[Retrieval: more supporting comments per claim, verified]
    E --> K[Report with cited evidence]
    G --> K
    J --> K
```

Training happens once on labeled corpora; `analyze(thread)` runs on new threads without retraining. Each stage is a small class with one `run(conversation)` method, so stages can be swapped or left out. Connectors keep source-specific parsing separate, so a new source (GitHub Discussions, Discord exports) needs only a connector. The chosen component for each stage, with its frozen model hash, is recorded in [`reports/pipeline-components.md`](reports/pipeline-components.md).

### Modeling ladder

The team followed a modeling ladder: simple baselines first, more complexity only where evaluation showed the baseline was insufficient.

- **Discourse acts:** TF-IDF (macro F1 0.373) → DistilBERT (0.500) → DistilBERT with the parent comment (0.577). The gated-context model scored 0.8 points higher but costs a two-branch model and 1.6× the training time, so parent context was chosen. Paired analysis: parent context fixes 1,849 test errors and introduces 868 ([report](reports/parent-context/README.md)).
- **Comment quality:** a four-dimension rubric (civility, relevance, reasoning, constructiveness), Claude labels checked against 60 reviewed replies (Opus agreement 0.80–0.97), and a TF-IDF scorer trained on 1,479 labels. A learning curve showed more labels would barely help this model ([report](reports/quality-labeling-report.md)).
- **Conversation health:** log-scaled structural features plus reply-score summaries raised the derailment baseline from AUC 0.656 to 0.669; gradient boosting and pairwise training did not help further ([Notebook 10](notebooks/10_conversation_quality_experiments.ipynb)).
- **Clustering:** corpus-level KMeans had silhouette ≈ 0.02; per-thread KMeans with k chosen by silhouette and a size-based minimum is used instead.
- **Retrieval and synthesis:** Claude writes each theme's summary and claims from its top comments, citing them by ID with exact quotes; retrieval then proposes more comments per claim and a second Claude call confirms them. Every quote is checked against its comment before it reaches the report.

---

## Results & Key Findings

| Component | Choice | Primary metrics | Held-out result | Details |
| --- | --- | --- | --- | --- |
| Discourse acts | DistilBERT with the parent comment | Macro F1, per-class F1, confusion matrix | Test macro F1 **0.577** (comment-only 0.500; TF-IDF baseline 0.373) | [parent-context report](reports/parent-context/README.md) |
| Comment quality | TF-IDF + ridge on Claude rubric labels | MAE and Spearman against reference ratings | Spearman **0.37–0.66** against Claude labels (cross-validated); 0.23–0.41 against 60 reviewed replies | [quality report](reports/quality-labeling-report.md) |
| Conversation health | Logistic regression, derailment risk | ROC AUC, matched-pair accuracy | Test ROC AUC **0.669**, paired accuracy 0.671 (October baseline AUC 0.656) | [derailment model](reports/derailment-model/summary.json) |
| Embeddings | BGE-small | Quality and cost across models | Best quality/cost tradeoff of the models compared | [Notebook 06](notebooks/06_embedding_comparison.ipynb) |
| Clustering | KMeans per thread, k by silhouette, at least 1 theme per 50 comments | Silhouette and theme review | 4.6 themes per long thread; near-duplicate themes remain on long threads | [component decisions](reports/pipeline-components.md) |
| Retrieval | BM25 + embeddings, rank fusion | Recall@k on thread questions | Recall@10 **0.71–0.75** on 60 Claude-written questions | [retrieval report](reports/retrieval/README.md) |
| Synthesis and claim support | Claude, quotes checked against the thread | Evidence-link accuracy, hallucination rate | **883 of 883** citations verified across 20 threads (0 citation failures); human review pending | [validation report](reports/end-to-end-validation.md) |

Results use different datasets and evaluation protocols and are not a shared leaderboard. Report quality has not yet been reviewed by people; see [Discussion and Reflection](#discussion-and-reflection).

### Key findings

- **Reports are grounded.** On 20 real threads (10 Hacker News, 10 Reddit), all 320 claims and 883 citations pass the grounding check: every quote appears word for word in the comment it cites.
- **Retrieval matters on long threads.** Synthesis reads about a quarter of a long thread; claim support added 152 verified citations on Hacker News against 36 on short Reddit threads.
- **Context helps discourse labels.** Seeing the parent comment raised macro F1 from 0.500 to 0.577.
- **The health model does not transfer to long threads.** Trained on conversations of about 6 comments, it extrapolates on threads of hundreds; the 383-comment Bose thread scores 0.99 for the whole thread but 0.12–0.14 on its first 6–50 comments. `scripts/explain_health.py` shows why for any thread.
- **Cheap text models are the weak link.** The TF-IDF comment scorer ranks reasoning reasonably (Spearman 0.66 against Claude labels) but civility poorly (0.37); Claude labels agree with reviewed labels far better.

---

## Discussion and Reflection

The pipeline reliably produces reports whose citations are real, and the modeling ladder kept complexity where it paid off (parent context for discourse acts, retrieval for long threads). Its limits:

- **No human review of report quality yet.** The citation check proves quotes are real, not that claims are the strongest points or that themes are useful. Review sheets for 10 reports are prepared.
- **Claude judges Claude** for claim-support precision and the retrieval questions.
- **Training data is Reddit only.** Discourse, quality and health models are untested against labels on other sources.
- **Long threads get near-duplicate themes**, and the health band is unreliable beyond the training size.

---

## Next Steps

- Have two people review the prepared reports for claim support, theme quality and missing points.
- Merge near-duplicate themes before synthesis on long threads.
- Replace or bound the health model on long threads: decline to score far outside the training range, train on a second source (CGA-Wikipedia), or measure civility per comment with the rubric.
- Choose a target-domain corpus and add connectors (GitHub Discussions, Discord exports).
- Move the `artifacts/` modules into the package.

---

## License

License decision pending advisor and program approval. Document the chosen license here before final publication.

---

## References

- Zhang, Culbertson and Paritosh (2017). *Characterizing Online Discussion Using Coarse Discourse Sequences.* ICWSM.
- Chang and Danescu-Niculescu-Mizil (2019). *Trouble on the Horizon: Forecasting the Derailment of Online Conversations as they Develop.* EMNLP.
- Chang et al. (2020). *ConvoKit: A Toolkit for the Analysis of Conversations.* SIGDIAL.
- Sanh et al. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* arXiv:1910.01108.
- Xiao et al. (2023). *C-Pack: Packaged Resources To Advance General Chinese Embedding* (BGE models). arXiv:2309.07597.
- Robertson and Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval.
- Cormack, Clarke and Buettcher (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR.

---

## Acknowledgements

Thanks to the Break Through Tech AI Studio program team, AI Studio Coach, Challenge Advisor, and contributors who supported the project.
