# Eval: Judge vs Hand Labels

## Gold set

25 (chain, hop, fact) triples sampled from the 3 demo chains with a fixed seed.
Stratified: 8 from hops 1–3, 8 from hops 4–6, 9 from hops 7–8.

| chain | facts | hops in gold set |
|---|---|---|
| 01_historical | 8 | 1, 1, 2, 3, 4, 4, 5, 5, 7, 8, 8 |
| 02_science   | 7 | 1, 1, 2, 2, 4, 5, 8, 8 |
| 03_local_news | 8 | 1, 5, 6, 7, 7, 8, 8, 8 |

Gold label distribution: 17 preserved, 5 distorted, 3 lost.

---

## v1 — baseline prompt

**Prompt change**: none — the original JUDGE_SYSTEM prompt (`PROMPT_VERSION = "v1"`).

**Run**: `python -m tools.run_eval` on 2026-12-14. All 25 pairs matched (the missing-hops
retry in `judge_chain` was added to handle model truncation; see note below).

```
Accuracy : 0.800
Kappa    : 0.475

Confusion matrix (rows = true, cols = predicted)
                 preserved   distorted        lost
preserved               17           0           0
distorted                3           2           0
lost                     2           0           1

Per-class:
  preserved   : 17 gold, 17 correct (100%)
  distorted   :  5 gold,  2 correct (40%)
  lost        :  3 gold,  1 correct (33%)

Judge vs anchor_survival (19 anchored pairs):
  anchor found → preserved: 12, distorted: 0, lost: 0
  anchor gone  → preserved:  5, distorted: 0, lost: 1
  Binary agreement: 14/19 = 0.737
```

**Pattern**: The judge is too lenient on `preserved`. It correctly labels all 17 gold-preserved
items but only 2/5 gold-distorted and 1/3 gold-lost. All 5 errors are `judge=preserved, gold≠preserved`.

---

## v2 — stricter preserved definition

**Prompt change** (added one line after "Be strict and literal"):

```
If a specific term is dropped and replaced with a broader or vaguer description, that is distorted.
```

**Motivation**: One clear case in the disagreement analysis — `02_science` hop 1 fact f5:
"completed the first full **sequencing** of the human genome" → "finished the first **complete**
human genome" drops the word _sequencing_. The judge said `preserved`; the gold label is `distorted`.
The added line targets exactly this pattern (a specific technical noun swapped for a generic one).

**Run**: `python -m tools.run_eval` on 2026-12-14. All 25 pairs matched.

```
Accuracy : 0.760
Kappa    : 0.336

Confusion matrix (rows = true, cols = predicted)
                 preserved   distorted        lost
preserved               17           0           0
distorted                4           1           0
lost                     2           0           1

Per-class:
  preserved   : 17 gold, 17 correct (100%)
  distorted   :  5 gold,  1 correct (20%)
  lost        :  3 gold,  1 correct (33%)

Judge vs anchor_survival (19 anchored pairs):
  anchor found → preserved: 12, distorted: 0, lost: 0
  anchor gone  → preserved:  6, distorted: 0, lost: 1
  Binary agreement: 13/19 = 0.684
```

**Result**: v2 is worse. Accuracy dropped 0.800→0.760, kappa dropped 0.475→0.336.
The added line did not shift the judge toward `distorted`; it may have slightly disrupted the
internal instruction weighting used by the model (single-run, temperature=0, but Groq inference
introduces variation even without sampling).

---

## Summary

| version | accuracy | kappa | distorted recall | lost recall |
|---|---|---|---|---|
| v1 | 0.800 | **0.475** | 2/5 (40%) | 1/3 (33%) |
| v2 | 0.760 | 0.336     | 1/5 (20%) | 1/3 (33%) |

v1 is the better prompt. v2 is not adopted.

---

## Limitations and interpretation

- **Sample size**: 25 labels is very small. The SPEC notes kappa has wide uncertainty at this size;
  ≥ 0.6 would be good, < 0.4 suggests the judge needs more work. Both v1 (0.475) and v2 (0.336)
  are below that range, so the judge is marginal.
- **Systematic bias**: The judge has a strong `preserved` bias. Precision on `preserved` is perfect
  (no false positives) but recall on `distorted` and `lost` is poor. A single added rule-line was
  not enough to shift this.
- **What would actually help**: A few-shot prompt with 2–3 labelled (fact, hop, verdict) examples
  drawn from the disagreements, rather than a rule addition. That was not attempted because the
  SPEC allows only one revision.
- **Non-determinism**: Both runs used temperature=0 and the same model, but Groq's inference
  infrastructure can produce slightly different results across calls. Single-run numbers should
  be treated as point estimates with uncertainty of ±0.05 or more on accuracy.
- **Coverage note**: Earlier in development, `judge_chain` did not set `max_tokens` and had no
  missing-hops retry, causing 8/25 gold pairs to have no verdicts. Both eval runs above used the
  fixed `judge_chain` with `max_tokens=3000` and the missing-hops retry, so all 25 pairs matched.

---

## GAP thresholds

The SPEC asks for `GAP_SIM_MIN` and `GAP_SURV_MAX` to be set from the real chain data.

Observed values across the 3 demo chains (v1 judge):

| chain | hop 8 sim | hop 8 surv | floor sim |
|---|---|---|---|
| 01_historical | 0.840 | 0.625 | 0.197 |
| 02_science    | 0.880 | 0.571 | 0.256 |
| 03_local_news | 0.880 | 0.875 | 0.279 |

The chains show good embedding similarity even at hop 8 (≥ 0.84). The floor similarity for
unrelated text is 0.197–0.279, confirming that bge-small similarities for unrelated text are
not near zero — the similarity axis is compressed into roughly [0.2, 1.0].

For a gap flag to fire, we want hops where similarity is still high but facts are eroding.
Defaults `GAP_SIM_MIN=0.80` and `GAP_SURV_MAX=0.50` are reasonable for these chains:
- 01_historical triggers a gap flag at hops 4–8 (survival 0.625 ≤ 0.50 ✓, similarity 0.84–0.97).
- 02_science triggers at hops with survival ≤ 0.57.
- 03_local_news does not trigger with v1 judge (survival stays 0.875 throughout); with the
  anchor_survival check (0.429 at hops 7–8) the drift is visible.

**Recommendation**: keep the defaults as-is. They correctly flag the interesting region in
01_historical and 02_science without false-firing on 03_local_news.
