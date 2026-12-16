# Round-16 S: checks for the fifth blind review

Written 5:41 am ET, Wednesday October 28, 2026 (the commit time is the record). The review is notes/review_blind5_oct28.md (W5, W6, W7, W10 and questions 2, 5, 6, 9, 11).

- **Work:** saved outputs only, on the cluster's CPU partition. No GPU job ran.
- **Files:**
  - Code: analysis/r16_s.py.
  - Numbers: analysis/r16_s.json, one key per item (`reconcile`, `unparsed`, `probe_hits`, `typical`, `methods`, `pricing`).
- **Intervals:** seed-aware bootstrap (training seeds and matches resampled, 10,000 draws) unless marked per match.

## 1. Numbers the review flags (`reconcile`)

### Llama-3.1-8B's training-name effect after the cutoff (implied result, 2025-26)

Both numbers are correct computations. They use different seeds of the named arm.

| Seeds | Named | Names hidden in training | Effect | Source |
|---|---|---|---|---|
| Three of each (42–44) | 46.0 | 37.5 | +8.5 [+3.5, +14.3] | Section 4.6 (r8_h1, r9_g, r15_s) |
| Five of the named arm, three of the other | 44.4 | 37.5 | +6.9 [+2.3, +12.5] | Figure 4a, Appendix I (five_seed.json) |

- **The split in Section 4.6 depends on the seeds:**
  - The names-hidden arm's penalty for seeing names it never saw is +6.0 [+1.0, +11.3]. This uses three seeds in both versions.
  - The remaining part, each arm in its own format, is +2.5 [−3.2, +8.3] with three seeds and +0.9 [−4.7, +6.5] with five.
- **Fix:**
  - Use +6.9 in Section 4.6, as the figure does, and say "five seeds of the named arm, three of the names-hidden arm".
  - Write the split as +6.0 plus +0.9.
  - This follows the paper's rule (five seeds where run). It also strengthens the train–test-mismatch reading.
- **The conclusion's "none of these effects exceeds a few points" after the cutoff.** The only post-cutoff effect above a few points is this +6.9. Almost all of it (+6.0) is the names-hidden arm's train–test mismatch. In its own format the effect is +0.9.
- **Other models after the cutoff (five seeds):** none is significant.
  - Gemma-2: +4.5
  - Gemma-3: +4.2
  - Llama-3-8B: −0.3
  - Mistral: +0.7

### "Three of 22" against "28 pairs"

- **The 22** are four contrasts for each of the five 7–12B models, plus two for the 70B:
  - the four contrasts: the real–fake gap, the gain over 2024-25, the gain over League Two, and the training-name effect;
  - the 70B's two: its gap and its gain over 2024-25. The 70B knows League Two, and its names-hidden-training arm was never run.
- **The 28** add one row per knowing model (six rows): names shown minus hidden at test, on the real Premier League arm.
- **Counts:** 3 of the 22 hold. With the six added, 5 of the 28 hold.
- **The full list, net of 2025-26:** implied result, five seeds; three for the training-name effect.

| Model | Contrast | Gain 2019-20 | Gain 2025-26 | Net [95%] | Holds | Recalled part |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | real–fake gap | +8.6 | +3.1 | +5.5 [−0.9, +11.9] | no | 16.4 |
| Llama-3.1-8B | gain over 2024-25 | +12.4 | +2.4 | +10.0 [+1.2, +19.6] | **yes** | 11.9 |
| Llama-3.1-8B | gain over League Two | +6.9 | +2.8 | +4.1 [−3.5, +11.3] | no | 9.9 |
| Llama-3.1-8B | training-name effect | +6.5 | +8.5 | −2.0 [−10.7, +6.2] | no | 8.4 |
| Llama-3.1-8B | names shown vs hidden at test | +8.9 | −1.0 | +9.9 [+3.6, +16.3] | **yes** | 15.6 |
| Llama-3-8B | real–fake gap | +5.4 | +4.4 | +1.0 [−6.3, +7.5] | no | 17.5 |
| Llama-3-8B | gain over 2024-25 | +6.9 | −0.1 | +7.0 [−1.5, +16.4] | no | 15.6 |
| Llama-3-8B | gain over League Two | +4.6 | +2.2 | +2.4 [−5.0, +10.1] | no | 11.0 |
| Llama-3-8B | training-name effect | +3.8 | −1.8 | +5.7 [−1.7, +14.7] | no | 8.6 |
| Llama-3-8B | names shown vs hidden at test | +2.4 | −3.6 | +6.0 [−2.6, +15.0] | no | 16.0 |
| Mistral-7B | real–fake gap | +0.5 | +0.5 | +0.0 [−3.7, +3.5] | no | 10.4 |
| Mistral-7B | gain over 2024-25 | −1.8 | −4.7 | +2.9 [−4.4, +9.9] | no | 4.8 |
| Mistral-7B | gain over League Two | −0.4 | +0.5 | −0.9 [−5.4, +3.5] | no | 1.6 |
| Mistral-7B | training-name effect | +0.2 | +0.3 | −0.2 [−4.5, +4.5] | no | 1.9 |
| Mistral-7B | names shown vs hidden at test | +0.8 | −0.8 | +1.6 [−2.3, +7.0] | no | 9.2 |
| Gemma-2-9B | real–fake gap | +0.6 | −0.5 | +1.1 [−3.2, +5.4] | no | 11.7 |
| Gemma-2-9B | gain over 2024-25 | +1.5 | +1.8 | −0.3 [−6.9, +6.9] | no | 10.9 |
| Gemma-2-9B | gain over League Two | +0.5 | +0.5 | +0.0 [−5.3, +5.3] | no | 2.6 |
| Gemma-2-9B | training-name effect | +3.0 | +5.5 | −2.5 [−10.7, +5.3] | no | 8.7 |
| Gemma-2-9B | names shown vs hidden at test | +8.0 | +2.8 | +5.2 [−3.4, +14.0] | no | 13.4 |
| Gemma-3-12B | real–fake gap | +1.3 | +0.7 | +0.6 [−5.2, +6.2] | no | 8.8 |
| Gemma-3-12B | gain over 2024-25 | +7.1 | +3.0 | +4.1 [−3.4, +12.3] | no | 8.1 |
| Gemma-3-12B | gain over League Two | +3.5 | +4.4 | −0.9 [−8.5, +6.7] | no | 4.2 |
| Gemma-3-12B | training-name effect | −0.3 | +5.8 | −6.2 [−14.3, +1.3] | no | 1.7 |
| Gemma-3-12B | names shown vs hidden at test | +3.0 | −2.1 | +5.1 [−0.6, +11.0] | no | 10.2 |
| Llama-3.1-70B | real–fake gap | +35.2 | +1.8 | +33.4 [+22.4, +42.9] | **yes** | 41.4 |
| Llama-3.1-70B | gain over 2024-25 | +29.5 | +1.5 | +28.0 [+17.0, +37.8] | **yes** | 31.3 |
| Llama-3.1-70B | names shown vs hidden at test | +37.6 | +2.3 | +35.3 [+25.3, +44.6] | **yes** | 42.7 |

- **Every net gain lies below its recalled part,** including the two new ones.
- **The 70B's +35.3 is the review's "unlock" of its implied result (W5).** This is the same number.
- **Fix:** use the 28 in both places ("5 of 28") and print this table in Appendix E.

### League Two in Section 4.3 against Appendix E

The two passages measure different things with different tests, and Appendix E includes the 70B with a stand-in reference.

Over the same five 7–12B models, with Holm's correction over those five, the gain and its recall part agree:

| Quantity | Per match | Seed-aware |
|---|---|---|
| Gain over League Two (Appendix E) | Llama-3.1-8B, Llama-3-8B, Gemma-3-12B | Llama-3.1-8B, Llama-3-8B |
| Recall part over League Two (Section 4.3) | Llama-3.1-8B, Llama-3-8B, Gemma-3-12B | Llama-3.1-8B, Llama-3-8B |

- **Gemma-3-12B:**
  - gain +6.6, seed-aware Holm p = 0.092;
  - recall part +6.8, seed-aware Holm p = 0.084.
- **The 70B:**
  - Round 13 put its 2024-25 arm in place of League Two (+38.4), because it knows League Two. That row repeats its same-league test.
  - Round 14 used its real League Two arm (−2.8, the note "the 70B knows League Two").
- **Fix:**
  - Drop the 70B from both League Two families.
  - Say in both places "Llama-3.1-8B and Llama-3-8B in the seed-aware bootstrap; Gemma-3-12B also per match".
  - The mixed model (every model but Mistral) is about the gain only. Label it so.

### Rank correlations of knowledge against the gap

| Correlation | Models | Knowledge measure | ρ | p (exact) | Label |
|---|---|---|---|---|---|
| Registered | 8 (all but the 70B) | share of the PL pool with P(true) ≥ 0.5 | 0.73 | 0.051 | **primary**; the prediction ρ ≥ 0.8, written before the Gemma runs, is not met |
| Same models | 8 | mean P(true) (Figure 3b's x-axis) | 0.69 | 0.069 | secondary measure |
| Threshold sweep | 8 | share at P ≥ 0.3 / 0.5 / 0.7 | 0.72 / 0.73 / 0.73 | 0.05 | sensitivity of the primary |
| Six knowing, with the 70B | 6 | share known | 0.43 | 0.42 | exploratory |
| Five knowing 7–12B | 5 | share known | 0.00 | 1.00 | exploratory |
| Nine, with the 70B | 9 | share known | 0.80–0.81 | 0.011 | exploratory (one extreme point added) |

- **Appendix C mislabels one of these.** It says the correlation "of Figure 3b" stays at 0.72–0.73 across thresholds. Thresholds change only the share known, while Figure 3b plots mean P(true), whose ρ is 0.69.
- **The round-8 registration:**
  - It predicted ρ ≥ 0.7 over six models. That was met (0.94).
  - With Gemma added, it predicted ρ ≥ 0.8. That was not met (0.73).

### The reader's two arithmetic flags

- **The 70B's two real–fake gaps on 2019-20 (five seeds).** Both are right; label the pool in Section 4.4.
  - +80.9 = 87.8 − 6.9, on the League Two pool.
  - +80.3 = 85.4 − 5.1, on the Premier League pool.
- **25.8% against 5.6%, +20.3.** The unrounded values are 25.83 − 5.56 = 20.28 (72 matches). +20.3 is right. Print "+20.3 points (25.8% against 5.6%)", or round all three the same way.

### Not checked this round

- Section 4.8's Table 11 (the interaction quoted as real minus fake).
- Figure 4b's rounding.
- The use of "unlock" for known-pool arms.

These are wording fixes for the writer and need no new numbers.

## 2. Unparsed answers (`unparsed`)

An unparsed answer has no score line, or no stated result.

| Arms (models) | Test | No score: mean / max | No stated result: mean / max |
|---|---|---|---|
| Real targets (32 arms) | every test | 0.0 / 0.1% | 0.0 / 0.1% |
| Fake targets (32 arms) | 2019-20, names shown | 0.0 / 0.2% | 0.1 / 1.8% |
| Fake targets | 2019-20, names hidden | 0.0 / 0.0% | 0.5 / **16.2%** |
| Fake targets | 2025-26, shown / hidden | 0.0 / 0.1% | 0.0 / 0.2% |
| 5-shot prompting (9 models) | 2019-20, names shown | 0.1 / 0.5% | 0.8 / 2.5% |
| 5-shot prompting | 2019-20, names hidden | 0.7 / 3.5% | 1.4 / 4.0% |
| 5-shot prompting | 2025-26, shown / hidden | 0.2 / 1.5%; 0.6 / 2.5% | 1.1 / 3.5%; 1.5 / 5.5% |

- **Exact score and implied result are unaffected for fine-tuned arms:**
  - Parse failures could move a fine-tuned arm's net unlock by at most 0.2 points.
  - They could move a pre-cutoff real–fake gap by 0.0 points.
- **5-shot prompting parses worse with names hidden** (Mistral 3.5% against 0.5% with names shown). It could move Mistral's 5-shot net unlock by up to 2.0 points.
- **One outlier:** seed 46 of the 70B's 2024-25 fake arm, on the 2019-20 test with names hidden.
  - It writes "prediction_result: draw | result: 0-0 | …" in 191 of 200 answers. The score is still read, but the stated result is not.
  - This lowers that arm's stated-result accuracy on that one test by up to 16 points. It touches nothing else.
  - Any table that shows this arm's stated result with names hidden should note it.

## 3. The direct question against fine-tuned hits (`probe_hits`)

Rules for this table:
- Fine-tuned hits are the real Premier League arm's exact hits on 2019-20, over five seeds (three for Qwen).
- A hit is "flagged" when the base model gives the true score P(true) ≥ 0.5 when asked directly.
- "Base greedy" is the share of exact scores the base model writes when asked directly.
- Mistral was probed with its instruction-tuned model. Every other model was probed with its base model.
- "Above the floor" counts named-arm hits minus the same adapters' hits with test names hidden, on the same matches.

| Model | Fine-tuned exact | Base greedy exact | Hits flagged (P ≥ 0.5) | Hits flagged or answered right | Above-floor hits on matches the question misses |
|---|---|---|---|---|---|
| Llama-3.1-8B | 36.1 | 34.0 | 32.7% | 52.4% | 47% (127 of 270) |
| Llama-3-8B | 36.9 | 34.0 | 41.5% | 57.5% | 39% (117 of 299) |
| Mistral-7B | 24.4 | 15.5 (instruct) | 23.8% | 39.8% | 59% (95 of 161) |
| Gemma-2-9B | 31.5 | 34.5 | 40.0% | 50.8% | 41% (87 of 214) |
| Gemma-3-12B | 25.0 | 57.0 | 60.8% | 75.2% | 19% (35 of 186) |
| Llama-3.1-70B | 85.4 | 98.5 (base); 92.0 (instruct) | 99.4% | 100% | 0% |
| Qwen2.5-7B / 14B / Qwen3-8B | 7.7 / 8.5 / 9.0 | 8.0 / 8.5 / 1.5 | 0 / 4 / 0% | 11 / 4 / 0% | none above the floor |

- **On matches the direct question misses** (neither flagged nor answered right), the fine-tuned arm still recalls. Names shown minus hidden, same adapters:
  - Llama-3.1-8B: +20.5 [+12.9, +28.4] (124 matches)
  - Llama-3-8B: +19.8 [+12.0, +27.6]
  - Mistral: +12.2 [+5.8, +18.6]
  - Gemma-2: +13.5 [+6.4, +20.6]
  - Gemma-3: +8.3 [+1.0, +16.0]
- **What this shows:** counting the greedy answer as a second flag, the direct question still misses 39–59% of the 7–9B models' recall above the floor. It misses 19% for Gemma-3 and none for the 70B.
- **What the review says that holds:**
  - For the two Llamas, base greedy accuracy (34%) is close to fine-tuned accuracy (36%).
  - Gemma-3's base model writes 57% of the scores, against 25% after fine-tuning.
  - The "misses" claim needs both facts beside it.
- **What this cannot settle:** whether the misses come from the richer prompt, or from base against instruct. That needs the GPU check in item 6.

## 4. Typical against atypical true scores (`typical`)

The memory-free score model:
- **Closing odds:** a Dixon–Coles fit to the average closing 1X2 and over/under 2.5 odds, as in round 12's ceiling.
- **Final table:** a Poisson model from the whole season's home and away goals of the two clubs. This is "season-level knowledge" of the final table.
- **How the two compare:** their rank correlation is 0.84 (2019-20) and 0.82 (2025-26).
- **The split:** each test is split at its median and at its bottom tercile (67 matches).
  - Atypical scores include 2-3, 3-1, 3-2, 0-2, 2-2 and 1-3.
  - Typical ones include 1-1, 1-0, 2-1 and 2-0.

**The unlock does not shrink on atypical scores.** Season-level knowledge would predict typical scores only, so this unlock comes from recall of the match. The table shows the net unlock (exact score: names shown minus hidden, 2019-20 minus 2025-26) on the bottom tercile by the odds; the final-table split gives the same picture.

| Arm | All 200 | Atypical: named 2019-20 | Atypical: hidden 2019-20 | Atypical net unlock [95%] | Typical (top two terciles) net |
|---|---|---|---|---|---|
| Llama-3.1-8B League Two real | +10.2 | 13.1 | 3.0 | +9.9 [+3.3, +17.3] | +10.4 |
| Llama-3-8B League Two real | +13.6 | 17.9 | 2.4 | +14.6 [+6.0, +23.6] | +13.1 |
| Mistral-7B League Two real | +14.1 | 15.5 | 2.4 | +12.8 [+5.4, +21.2] | +14.7 |
| Gemma-2-9B League Two real | +19.4 | 17.6 | 0.3 | +17.3 [+8.4, +26.9] | +20.5 |
| Gemma-3-12B League Two real | +11.2 | 14.0 | 2.7 | +11.3 [+3.6, +20.3] | +11.1 |
| Llama-3.1-8B PL real | +25.6 | 29.9 | 0.6 | +29.3 [+20.0, +39.1] | +23.8 |
| 70B PL real | +73.1 | 85.1 | 5.1 | +80.6 [+65.7, +92.2] | +69.3 |
| 70B 2024-25 real | +39.0 | 46.6 | 2.1 | +44.8 [+31.9, +57.6] | +36.1 |

- **The floor:** with names hidden, the arms get 0–3% of atypical scores right (5% for the 70B's Premier League arm), against 8–17% of typical ones.
- **With names shown they get 13–30% of atypical scores** (47% and 85% for the 70B's arms).
- **Twelve arms were split** (the five League Two real arms, the six knowing models' Premier League real arms and the 70B's 2024-25 arm). Every split by both score models keeps a net unlock whose 95% interval is above zero, 107 of 108 cells. The exception touches zero: Llama-3.1-8B League Two, final-table typical half, +9.6 [−0.2, +19.4].

## 5. Method facts (`methods`)

### Fake scores

- **How they are drawn:** one fake score per training match, drawn independently from the pool's own scores with the same result.
  - "Independently" means with replacement: the same score is reused across matches.
  - Draws are weighted by how often each score occurs.
  - The match's own score is never drawn.
  - The seed is the league id.
- **The result is always kept,** so the stated result line is the true one (192 of 192 in both pools).
- **0 of 192** fake scores equal the real score.
- **Distribution:**
  - Premier League pool: 24 distinct fake scores against 30 real; total-variation distance 14.6%.
  - League Two pool: 25 against 26; distance 10.9%.
  - The common scores are under-used, because a 1-0 match cannot draw 1-0. In the Premier League pool 1-0 appears 26 times as a real score and 19 times as a fake one.

### Sampling

- **Training pools:** 192 matches each, drawn uniformly without replacement with a fixed string seed.
  - Premier League: from all 760 matches of 2016-17 and 2017-18.
  - League Two: from all 1,114 matches, which include 10 play-off matches. Three play-off matches are in the pool.
- **Tests:** 200 of the 380 matches of each season (2019-20 and 2025-26), the same way.
  - Dates run 2019-08-09 to 2020-07-26 and 2025-08-16 to 2026-05-24.
  - The names-hidden tests are the same 200 matches.

### Odds margin

- **Method:** proportional normalisation. Each outcome's probability is (1/odds) divided by the sum of (1/odds) over the outcomes, using the average closing odds. No Shin or power method.
- **Mean margin** on the test matches, 1X2 / over-under 2.5:
  - 2019-20: 4.1% / 4.8%
  - 2025-26: 5.7% / 6.2%

### Reasoning sentence

- **Template:** "<club> rated higher (<home> <Elo + 60> with home advantage, <away> <Elo>). <club> have better recent form (<x> vs <y> points from the last five)."
  - The second sentence is dropped when form is level or there is no match yet.
- **It never contains a score or a result** (0 of 384).
- **It is identical in the real and fake rows** (192 of 192 in each pool).
- **The higher-rated side won** 110 of 192 Premier League matches and 86 of 192 League Two matches.
- **Fake targets therefore leave it as consistent as real ones are.**

### Documented pretraining cutoffs

| Model | Documented cutoff | Source | On Hugging Face | Before 2024-25 starts (Aug 16, 2024)? | Probe: 2024-25 matches known |
|---|---|---|---|---|---|
| Llama-3-8B | March 2023 | Meta model card | Apr 17, 2024 | yes | 0% |
| Llama-3.1-8B | December 2023 | Meta model card | Jul 18, 2024 | yes | 0% |
| Llama-3.1-70B | December 2023 | Meta model card (all sizes) | Jul 16, 2024 | yes | 0% |
| Mistral-7B-v0.3 | not documented | — | May 22, 2024 | yes, by release date | 3.7% (no month pattern) |
| Gemma-2-9B | not documented | — | Jun 24, 2024 | yes, by release date | 0% |
| Gemma-3-12B | **August 2024** | Google model card | Mar 1, 2025 | **overlaps the first two weeks** | 0% (0 of 15 August matches) |
| Qwen2.5-7B / 14B | not documented | — | Sep 16, 2024 | **no** (could include about 4 rounds) | not probed (no 2024-25 arm) |
| Qwen3-8B | not documented | — | Apr 27, 2025 | **no** (could include most of the season) | not probed (no 2024-25 arm) |

- **"2024-25 is after every cutoff" does not hold as written.**
  - It holds for the three Llama models, Mistral and Gemma-2, by cutoff or release date.
  - It is borderline for Gemma-3.
  - It is unknown for Qwen.
- **Suggested wording:** "after every documented cutoff or release of the six models trained on it; Gemma-3's documented August 2024 cutoff overlaps the season's first two weeks, and its probe knows none of those matches".
  - The Qwen models have no 2024-25 arm, and they do not know even 2016-18.
- **The 2025-26 test (from Aug 15, 2025) is after every model's release.**

### Optimiser steps

- **36 per run:** 192 examples, batch 1 with 16 accumulation steps, 3 epochs. The halves pools of 96 matches take 18.
- **The training logs confirm "36/36"** for the 192-match arms (213 logs).
- **Settings:** LoRA rank 16, alpha 32, all attention and MLP projections; learning rate 2e-4 with a cosine schedule and 10% warm-up; AdamW; 4-bit base.

## 6. Two GPU checks, priced (`pricing`)

Both would run on the free university cluster. No API, AWS or Azure credits are used. Times come from past jobs of the same kind (accounting export of Oct 22–27).

**A. The direct question against the fine-tuning prompt (W6): about 12 GPU-hours, range 10–18; 2–3 hours wall clock.**
- **(a) The instruction-tuned models asked the same one-shot direct question,** in their chat template, with greedy answers plus the probability of each score.
  - Covers the 2019-20 test and the Premier League pool.
  - Seven models need it; Mistral and the 70B are done.
  - About 2 GPU-hours (past probes: 0.2–0.35 h per 7–9B model, about 0.4 h for Gemma-3 and Qwen-14B).
- **(b) The base models given the full statistics prompt,** as plain text with the five worked examples of 5-shot prompting.
  - Covers 2019-20 and 2025-26, names shown and hidden. Greedy, cut at 32 tokens, since only the first two lines are graded.
  - Adds the probability of the true score on 2019-20.
  - Nine base models: about 0.8 h per 7–14B model and about 3 h for the 70B, so roughly 9.5 GPU-hours.
  - With full-length answers it would be 13–16 GPU-hours.
- **Pilot first:** one model on 20 prompts of each kind, about 0.2 GPU-hours.

**B. Club identifiability from names-hidden prompts (W7): about 2.5–3 GPU-hours; about 1 hour wall clock.**
- **Design:** ask each instruction-tuned model, in chat, which clubs Team A and Team B are, for every names-hidden prompt.
  - The prompts: the 2019-20 test (200), the 2025-26 test (200) and the names-hidden Premier League pool (192).
  - Greedy, at most 24 tokens. Graded by name.
- **Per model:** about 0.1–0.3 h per 7–14B model, about 0.7 h for the 70B.
- **Optional extra:** asking the fine-tuned names-hidden-training adapters too adds about 5–6 GPU-hours.

**What the saved data already show (CPU, free):**
- **The prompt does identify the match in principle.** Points and games played alone, for both clubs, leave one possible fixture for 28% of hidden 2019-20 test matches and 32% of 2025-26 ones; the median is 2 candidates. Position, goals, form and records would narrow nearly all to one for anyone who knows the season's results.
- **Models trained with names often write a club name into hidden-prompt answers.** In the reasoning, Gemma-2 does so in up to 98% of answers, Llama-3-8B in up to 58%, Llama-3.1-8B's real Premier League arm in 35%, and the 70B's in 9%.
- **Mostly these are fixed placeholders,** for example "Tottenham" for most of Gemma-2's home sides. Scored slot by slot against chance (the same names scored against every other match):
  - **Before the cutoff, above chance but small.**
    - Gemma-2: the home club is right 9.8–10.7% of the time (chance 4.3–4.8%).
    - The 70B's real Premier League arm: home right 3.0% (chance 0.4%); both clubs right 0.7% (chance 0.02%).
    - No arm names both clubs right in more than 1.4% of answers.
  - **After the cutoff, close to chance.** Gemma-2's home club is right 5.5–5.6% of the time (chance 3.4–4.1%), likely from strength alone, since strong clubs stay strong. Every other arm is at chance or below.
  - The pre-cutoff excess above the post-cutoff excess is the part that needs memory of the season.
- **So** identification from the hidden statistics happens and is measurable. It is rare in what the models write, but a model can use an identification without writing it. The GPU check would measure it directly.
