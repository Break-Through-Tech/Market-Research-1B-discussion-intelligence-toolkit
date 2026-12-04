# Task #5: Quality Rubric and LLM Labeling

**Goal:** finalize the comment-quality rubric, build a reference set of
labeled comments, have an LLM label more comments with the rubric, and measure
how well the LLM agrees with the reference labels.

**Results so far:**

- With the current rubric, Claude Opus 5.5 matches the 60 reference labels on
  civility 97% of the time (Cohen's kappa 0.93), reasoning 80% (0.71) and
  constructiveness 80% (0.64), and is never more than one point off.
- The 60 doubled as the set the rubric was refined on (section 8), so these
  numbers are optimistic.
- 1,479 replies were relabeled with the current rubric through the API for
  about $8 (section 6).
- The lightweight scorer (section 7) runs in seconds but beats always
  guessing the median score only on reasoning and constructiveness, and a
  learning curve shows more data helps it only slowly: the model, not the
  amount of data, is the bottleneck.
- Relevance has almost no variation and is recommended for dropping.

## 1. The rubric

Full rubric: [`quality-rubric.md`](quality-rubric.md). Each reply is scored 0,
1 or 2 on four dimensions:

| Dimension        | Question                             | Notes                                    |
| ---------------- | ------------------------------------ | ---------------------------------------- |
| Civility         | Is it respectful?                    | 0 = attacks a person in the conversation |
| Relevance        | Is it on topic?                      |                                          |
| Reasoning        | Does it support its claims?          | N/A when the reply makes no claim        |
| Constructiveness | Does it move the discussion forward? |                                          |

The scorer sees the comment that started the thread and the comment being
replied to. Nine edge-case rules cover sarcasm vs. personal attacks, swearing,
provocation, dismissal, moderator outcomes, insults at people outside the
conversation, questions, whether reasoning needs sources, and statements about
the conversation itself. Rules 1–5 came from a 10-reply pilot, rule 6 from the
60-reply review, and rules 7–9 from a consistency check of the reference
labels (section 2).

**Conversation-level quality** is the average of a conversation's reply scores
on each dimension (ignoring N/A). It is not labeled separately.

## 2. Reference labels

60 replies from the CGA-CMV training split, drafted by Claude Opus and
reviewed by a person (random seed 2026; the 10 pilot replies excluded):

- 20 replies moderators removed;
- 10 earlier replies from conversations that later derailed;
- 30 replies from conversations that stayed civil.

**Revisions (2026-12-03).** A consistency check found labels that broke the
rubric's own rules or scored similar replies differently. Thirteen rows of
`human_reviewed_60.csv` changed (old values are in git history):

| # | Change | Reason |
| --- | --- | --- |
| 37 | civility 2 → 1 | Insult at people outside the conversation (rule 6) |
| 30 | civility 1 → 2 | Swearing not aimed at anyone (rule 2) |
| 53 | relevance 1 → 2, reasoning 1 → N/A | Continues the thread's argument; only rhetorical questions (rule 7) |
| 3, 9, 14, 39 | reasoning 1 → 2 | Unsourced but clear reasons, like #45, #46, #55 (rule 8) |
| 32, 35 | reasoning → N/A | Only sarcastic or rhetorical questions (rule 7) |
| 43 | constructiveness 1 → 2 | Question raising a specific case against the parent, like #36 (rule 7) |
| 19, 42 | relevance 2 → 1; #19 also reasoning 0 → N/A, constructiveness 1 → 0 | Only about the exchange itself, like #18 and #33 (rule 9) |
| 20 | note only | Note predated rule 6 |

Worked example `deax47k` in the rubric changed from reasoning 0 to N/A under
rule 7.

**Sanity check against moderator removals.** If the rubric measures civility,
removed replies should score lower:

| Group                                                | Replies | Civility (reference) | Civility (Opus) |
| ---------------------------------------------------- | ------- | -------------------- | --------------- |
| Conversations that stayed civil                      | 30      | 1.83                 | 1.83            |
| Earlier replies in conversations that later derailed | 10      | 1.60                 | 1.60            |
| Replies moderators removed                           | 20      | 1.15                 | 1.15            |

The order matches, but 6 of the 20 removed replies scored civility 2:
moderator removals are a noisy signal, not a substitute for the rubric.

## 3. LLM labeler

Code: [`artifacts/quality_labeler.py`](../artifacts/quality_labeler.py) and
[`scripts/label_quality.py`](../scripts/label_quality.py) (tests:
`tests/test_quality_labeler.py`).

- The system prompt is a short instruction plus the full rubric file.
- Output is constrained to a JSON schema: a one-sentence rationale, then the
  four scores. Refusals, errors and invalid answers are recorded as unscored,
  never guessed.
- Two backends: the Claude Code CLI (`--backend claude-code`, uses a
  logged-in Claude account) or the Anthropic API (`--backend api`, plus the
  half-price Batches API via `submit` / `collect`). Effort is `low`
  throughout. The CLI adds its own ~2,300-token setup and a tool-call wrapper
  to every call, so the API is about a third of the cost ($0.33 vs. $1.01 for
  the 60 replies).
- Every label records `prompt_id` (a fingerprint of the full prompt, so any
  rubric edit changes it) and `labeled_at`. `label` warns before mixing
  prompts in one file. The current rubric's `prompt_id` is `59fc845f8b39`.

Reproduce (writes to `reports/quality-labels/eval-<model>-<effort>/`; add
`--reuse` to re-score saved labels without LLM calls):

```
python scripts/label_quality.py evaluate --model claude-opus-5-5
```

## 4. Agreement with the reference labels

**Exact** = share of the 60 with the same score. **Kappa** = Cohen's kappa
(1 = perfect, 0 = chance). All runs were within one point of the reference on
96–100% of replies for every dimension.

| Dimension        | Haiku 5.5, old rubric | Opus 5.5, old rubric | Opus 5.5, current rubric | Same, via API |
| ---------------- | --------------------- | -------------------- | ------------------------ | ------------- |
| Civility         | 0.90 / 0.80           | 0.97 / 0.93          | 0.97 / 0.93              | 0.95 / 0.90   |
| Relevance        | 0.93 / 0.46           | 0.93 / 0.63          | 0.97 / 0.78              | 0.95 / 0.70   |
| Reasoning        | 0.52 / 0.36           | 0.67 / 0.53          | 0.80 / 0.71              | 0.83 / 0.76   |
| Constructiveness | 0.78 / 0.63           | 0.85 / 0.74          | 0.80 / 0.64              | 0.80 / 0.63   |
| Price, 60 replies | $0.03                | $0.94                | $1.01                    | $0.33         |

"Old rubric" = before rules 7–9, which the labeling run (section 6) used. All
columns are scored against the revised reference labels. The current-rubric
run through the CLI is in `quality-labels/eval-claude-opus-5-5-low/`.
Earlier runs, and the API run, are kept out of the repo to keep it small.

- **Run-to-run variation:** a second Opus run on the old rubric agreed with
  the first on 92–98% of replies per dimension, so differences of a few
  points between columns are noise. The API and CLI runs on the current
  rubric gave the same score on 87–98%, so the backend doesn't change the
  labels beyond that noise.
- **Model choice:** Opus. It's clearly better on the two hard dimensions.
  Haiku is about 30× cheaper and nearly as good on civility.
- **Relevance kappa looks low but isn't alarming.** 56 of 60 reference labels
  are 2, and kappa punishes disagreement hard when one label dominates.

## 5. Where the LLM disagrees

Counts are for Opus with the current rubric. Re-running `evaluate --reuse`
writes each disagreement, with the reference note and the LLM's rationale,
to `disagreements.csv` (gitignored).

- **Civility (2 of 60).** #7 implies the other user is a bigot; the reference
  treats that as a personal attack and Opus scores it one point milder. #42, a
  polite exit, Opus scores 1 as "somewhat dismissive".
- **Relevance (2).** Opus marks side arguments as 1 where the reference gives 2.
- **Reasoning (12).** Mostly the 1-vs-2 line, in both directions: where "some
  support" ends and "clear reasons" begin is the most subjective call in the
  rubric. Two involve N/A, including #51, a reaction with no claim that Opus
  scores 0.
- **Constructiveness (12).** Opus scores higher in 9: it gives 2 to a
  counterpoint with one reason or example, where the reference wants more
  support.

**What the rubric changes fixed.** With the old rubric, 10 of Opus's 20
reasoning disagreements were questions or remarks about the exchange that it
scored 0 or 1 where the reference says N/A; Haiku did this even more. Rules 7
and 9 removed nearly all of them.

**Considered and not adopted: a rule that any supported counterpoint gets
constructiveness 2.** Applied to every reference label it would put 77% of
replies at 2 and make constructiveness nearly a copy of "reasoning is at
least 1". Separating the two would mean redefining constructiveness around
what a reply adds rather than how well it's supported; that should be tested
on fresh replies.

## 6. Labeling run

**Status: 1,479 of 5,089 replies** (the first 298 conversations of the
sample), labeled on 2026-12-04 with the current rubric (prompt
`59fc845f8b39`) through the API: no failures or refusals, about $7.66 at list
price, under 10 minutes. An earlier run of 1,582 replies through the CLI used
the old rubric and two plan usage windows; it is superseded and kept only
locally. Sending Reddit text to Claude for labeling was confirmed as allowed
on 2026-12-04.

- **Sample:** 1,000 whole conversations (whole, for conversation-level
  averages), drawn as matched civil/derailed pairs from all three splits,
  minus the 11 pairs that contain a reference reply. Those pairs share a
  thread, often the parent comment, with a reference reply. They're dropped
  after sampling so existing labels stay valid, leaving 989 conversations and
  5,089 replies.
- **Command:** `python scripts/label_quality.py label --conversations 300
  --backend api --out data/local/quality_labels/llm_labels-claude-opus-5-5-v1.2.csv`.
  The sample is nested, so re-running with `--conversations 1000` and the
  same `--out` continues it to the full sample (about $19 more).
- **Output:** that file (gitignored: IDs, split, derailed flag, scores,
  rationale, prompt version, date and token counts).
- **Relabeling after a rubric change:** `label --only <old file> --out
  <new file>` relabels exactly the replies in an older file into a new one.

| Dimension | 0 | 1 | 2 | N/A |
|---|---|---|---|---|
| Civility | 5% | 30% | 65% | |
| Relevance | 0% | 8% | 92% | |
| Reasoning | 11% | 45% | 31% | 13% |
| Constructiveness | 7% | 32% | 61% | |

Compared with the old-rubric run, reasoning N/A rose from 5% to 13% and
reasoning 0 fell from 18% to 11%: questions and remarks about the exchange
are now N/A (rules 7 and 9).

**Sanity check at scale:** replies in derailed conversations average civility
1.43 (n = 697) vs. 1.76 in civil ones (n = 782), and score 0 more than six
times as often (8.6% vs. 1.3%).

## 7. Lightweight scorer (first version)

The LLM is too slow and costly to score every comment the pipeline sees, so a
cheap model is trained on the LLM labels.

- **Code:** `artifacts/quality_scorer.py` (`QualityScorer`, `score_comments`),
  trained by `scripts/train_quality_scorer.py`, tested in
  `tests/test_quality_scorer.py`.
- **Model:** per dimension, ridge regression on TF-IDF word 1–2 grams of the
  reply plus five simple features (length, question marks, second-person
  words, similarity to the parent and the thread start). Outputs a 0–2 score
  per dimension, `reasoning_na_prob`, and `overall_score` (mean of civility,
  reasoning and constructiveness).
- **Training data:** the 1,479 current-rubric labels (section 6), none from
  a pair that contains a reference reply. Ridge strength (1.0) chosen by
  cross-validation grouped by CGA-CMV pair.
- **Saved model:** `data/local/quality_scorer.joblib` (gitignored).

**Results on the 60 reference replies** (MAE on the 0–2 scale, lower is
better; "median guess" = always guessing the median training label, the best
constant for MAE; reasoning excludes the 15 N/A references; Opus = current
rubric):

| Dimension | Scorer MAE | Scorer Spearman | Median-guess MAE | Opus MAE | Opus Spearman |
|---|---|---|---|---|---|
| Civility | 0.49 | 0.23 | **0.43** | 0.03 | 0.96 |
| Relevance | 0.14 | 0.31 | **0.07** | 0.03 | 0.80 |
| Reasoning | 0.53 | 0.34 | 0.53 | 0.22 | 0.70 |
| Constructiveness | 0.51 | 0.41 | 0.57 | 0.20 | 0.74 |

Bold = the median guess beats the scorer. Reasoning N/A was called correctly
for 87% of replies (Opus: 97%). These are about the same as the first
version trained on 1,251 old-rubric labels. Cross-validated against the LLM
labels, Spearman is 0.37 (civility), 0.66 (reasoning) and 0.52
(constructiveness): the scorer ranks replies somewhat but hasn't learned
much. Ridge regression predicts near the mean, so on skewed labels its MAE
can lose to the median even when it ranks well; Spearman matters more for
picking the strongest replies.

**Learning curve** (cross-validated Spearman against the LLM labels, training
on part of each fold's training pairs):

| Dimension | 25% (383 labels) | 50% | 75% | 100% (1,479) |
|---|---|---|---|---|
| Civility | 0.30 | 0.33 | 0.35 | 0.37 |
| Reasoning | 0.65 | 0.65 | 0.66 | 0.66 |
| Constructiveness | 0.48 | 0.51 | 0.52 | 0.52 |

Four times the data adds 0.07 on civility and almost nothing elsewhere; on
the 60 reference replies there is no clear trend. Labeling the rest of the
sample (3.4× more) would help this model only a little.

**Error analysis** (`quality-labels/scorer/scorer_errors.csv`; 26 of 60
replies are off by at least 0.75 on some dimension):

- **Pulled toward the middle.** Civility scores cluster around 1.3–1.9;
  clear personal attacks (reference 0) average 1.3.
- **Civility needs meaning, not words.** The missed attacks are implied
  ("implies the other user is a bigot"), not profanity.
- **Short concessions and questions** are under-scored on constructiveness,
  since short replies are usually low-effort in the training data.

**Tried and not kept:** sentence embeddings (all-MiniLM-L6-v2,
all-mpnet-base-v2) instead of TF-IDF were within about 0.03 MAE on every
dimension, not worth a 100–400 MB download.

**Relevance should be dropped or merged.** 94% of LLM labels and 56 of 60
reference labels are 2, too little variation to be useful on CGA-CMV. The
scorer still outputs it, but `overall_score` leaves it out.

**Next:** the learning curve points at the model, not the data. Try a
fine-tuned small transformer (the DistilBERT setup from #21), which also
benefits more from extra labels, and compare against the Task 6 civility
baseline.

## 8. Limitations and next steps

- **The 60 aren't a clean held-out set.** Claude drafted them before review,
  they were used to compare rubric versions, rules 7–9 were written from
  them, and several labels were corrected after an LLM run pointed at them
  (each against a written rule). Treat them as a development set; a fresh
  batch labeled blind by two people would give an agreement number to cite.
- **60 replies is small:** one reply is about 1.7 points of exact agreement.
- **Only CGA-CMV.** Other sources (Coarse Discourse, GitHub, Discord) may
  need rubric changes, especially relevance.
- **Effort was `low`.** Higher effort is untested.
- **For Task #6:** rubric scores averaged per conversation are a natural
  feature.
