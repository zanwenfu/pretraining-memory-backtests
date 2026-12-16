# Round-14 S: analysis of saved outputs for the third blind review

Written 1:15 am ET, Wednesday October 28, 2026 (the commit time is the record). Analysis only: no GPU job. The CPU work ran on the cluster's CPU partition (one batch job and three short interactive runs). The review is notes/review_blind3_oct28.md.

- Code: analysis/r14_s.py and analysis/r14_s_glmer.R.
- Numbers: analysis/r14_s.json, one top-level key per item, named in each heading.
- Conventions:
  - Exact-score accuracy, Premier League 2019-20 (before the cutoff) or 2025-26 (after it).
  - Five seeds where they exist, else three.
  - Seed-aware 95% intervals: adapters and matches are resampled. A names shown-minus-hidden difference resamples each adapter's pair together.
  - "Unlock" = the same adapters' accuracy with test names shown minus hidden.

## 1. Format unlock, all nine models (`format_unlock`)

- **Odds ceiling:** the likeliest score under closing odds would be right 12.0–12.6% of the time (expected) and was right 13.5–14.0% (realised). The 14.0% is used below.
- **Unlock before minus after the cutoff, per arm** (95% seed-aware; after-cutoff unlock in brackets). Arms with no 2025-26 names-hidden test give the 2019-20 unlock only.

| Model | PL real | LT real | LT fake | Names-hidden-training real | Names-hidden-training fake | 2024-25 real | 2024-25 fake | PL fake | 5-shot |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | +25.6 [19.0, 32.4] (1.4) | +10.2 [4.3, 16.2] (2.3) | +10.2 (0.9) | +13.3 (1.8) | +12.8 (1.7) | +11.2 (0.5) | +7.7 (1.0) | −2.7 (1.8) | +8.0 [2.5, 13.5] (−2.0) |
| Llama-3-8B | +32.3 (−2.4) | +13.6 (0.3) | +10.6 (−0.3) | +19.2 (−0.3) | +16.0 (0.7) | 19: +5.6 | 19: +3.7 | −1.1 (0.0) | +3.5 (1.0) |
| Mistral-7B | +15.7 (0.4) | +14.1 (0.3) | +17.0 (−0.4) | +13.3 (1.0) | +9.0 (2.5) | 19: +7.7 | 19: +11.3 | +0.1 (−0.1) | +0.5 (−0.5) |
| Gemma-2-9B | +21.7 (−0.3) | +19.4 (−0.1) | +19.7 (0.3) | +6.8 (2.3) | +9.8 (2.7) | 19: +3.6 | 19: +6.5 | +0.6 (0.2) | −1.5 (1.0) |
| Gemma-3-12B | +18.2 (0.4) | +11.2 (0.6) | +10.0 (0.7) | +13.5 (0.3) | +16.2 (−1.5) | 19: +1.7 | 19: +5.1 | +4.2 (−1.2) | +11.5 (−2.0) |
| Llama-3.1-70B | +73.1 (−0.6) | +75.8 (−0.5) * | −0.5 (0.3) | – | – | +39.0 (−0.3) | +39.5 (0.6) | −3.1 (2.0) | +4.5 (−1.5) |
| Qwen2.5-7B | −2.5 (3.0) | −0.7 (0.7) | −0.3 (0.0) | −4.3 (4.5) | −1.8 (3.7) | – | – | −1.7 (1.5) | −0.5 (0.0) |
| Qwen2.5-14B | −3.3 (0.7) | −2.0 (1.3) | +1.0 (−0.8) | −2.8 (3.5) | −0.2 (1.5) | – | – | −3.7 (1.7) | +0.5 (−2.5) |
| Qwen3-8B | +1.2 (−1.0) | +0.3 (−1.0) | +1.3 (−0.2) | −3.0 (2.8) | −1.7 (1.0) | – | – | +1.0 (−0.3) | +3.5 (−4.5) |

\* The 70B knows League Two, so its League Two arm is a known pool.

- **The control is clean:** every fine-tuned arm's after-cutoff unlock lies between −2.4 and +4.5 (5-shot: −4.5 to +1.0).
- **Named 2019-20 accuracy of the non-PL arms.** For the five 7–12B knowing models, the League Two real and fake arms and the names-hidden-training real and fake arms score 16.2–27.9%. All 20 are above the 14.0% ceiling, and every one has a significant unlock that the after-cutoff test does not show.
  - 2024-25 arms: Llama-3.1-8B 18.8 and 16.0, Mistral 16.3 and 18.6. Gemma-3's fake arm sits at 14.0, and the other 2024-25 arms are below.
  - The 70B's 2024-25 arms score 47.0 and 45.4.
- **Overall:** of the 65 arms with both tests (nine of them 5-shot runs), 33 beat the ceiling. All 33 do so with an unlock significantly larger than after the cutoff.
- **No arm unlocks without knowledge.** The Qwen models unlock nothing on any arm. The known-fake (Premier League fake) arm unlocks nothing in any model.
- **5-shot prompting also unlocks recall:** Llama-3.1-8B +8.0, Gemma-3 +11.5 and the 70B +4.5 [0.5, 9.0], all with 95% intervals above 0. Llama-3-8B (+3.5), Mistral, Gemma-2 and the Qwen models show none.
- **Answer:** yes. Training in the answer format on any pool lifts pre-cutoff exact accuracy above the odds ceiling through recall: by +10 to +20 points at 7–12B (League Two real arm) and +39 for the 70B (2024-25 real arm). The known pool adds to that (item 2).
  - Fake targets on a known pool are the one arm with no unlock, because they contradict the memory.

## 2. Recall-specific known-pool gain (`recall_gain`)

(PL real − reference real) with test names shown, minus the same with names hidden. Seed-aware 95%; Holm over the six knowing models.

| Model | vs League Two | Holm (seed-aware / per-match) | vs 2024-25 | Holm (seed-aware / per-match) |
|---|---|---|---|---|
| Llama-3.1-8B | +14.5 [7.7, 21.4] | 0.0012 / 2e-5 | +16.3 [9.0, 23.6] | 0.0012 / 2e-7 |
| Llama-3-8B | +16.0 [10.4, 21.7] | 0.0012 / 2e-8 | +24.3 [17.8, 31.0] | 0.0012 / 2e-17 |
| Mistral-7B | +1.7 [−3.8, 7.5] | 1 / 0.78 | +8.4 [2.4, 14.6] | 0.0052 / 0.001 |
| Gemma-2-9B | +2.1 [−4.0, 8.4] | 1 / 0.78 | +17.8 [11.0, 25.0] | 0.0012 / 2e-8 |
| Gemma-3-12B | +6.8 [1.0, 12.5] | 0.11 / 0.006 | +16.9 [10.9, 23.0] | 0.0012 / 1e-9 |
| Llama-3.1-70B | −2.8 [−12.9, 5.7] * | 1 / 0.25 | +33.8 [20.8, 46.0] | 0.0012 / 2e-16 |

\* The 70B knows League Two.

- **The review's figures are reproduced exactly** (+14.5, +16.0, +1.7, +2.1, +6.8 and +16.3, +24.3, +8.4, +17.8, +16.9).
- **Against League Two:**
  - 2 of 6 hold seed-aware: the two Llama-3 models.
  - 3 of 6 hold per-match, Gemma-3 included.
  - For Mistral and Gemma-2 the recall-specific gain is about 2 points and not significant.
- **Against 2024-25:** all six hold.
- The names-hidden part is small everywhere (−4.1 to +4.6), so shown-only and difference-in-differences numbers barely differ.

## 3. Per-model decomposition for a figure (`decomposition`)

- **The identity, exact on the same 200 matches and seeds:** gap = known-pool gain + format unlock + floor.
  - Known-pool gain = PL real − reference real (names shown).
  - Format unlock = the reference real arm's names shown minus hidden.
  - Floor = the reference real arm with names hidden minus PL fake.
- **The review's split is equivalent:** gap = known-pool gain + reference real–fake gap + fake-score loss.
  - Fake-score loss = reference fake − PL fake.
  - It equals the reference fake arm's unlock, minus the PL fake arm's unlock, plus a names-hidden floor difference.
- Every identity checks to 0.0. Each part has a seed-aware interval in the JSON.

| Model | Gap | Reference | Known-pool gain | Format unlock | Floor | (review) Fake-score loss |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 29.3 | League Two | 15.6 | 12.5 | 1.2 | 12.5 |
| | | 2024-25 | 17.3 | 10.7 | 1.3 | 9.2 |
| Llama-3-8B | 31.3 | League Two | 16.9 | 13.9 | 0.5 | 11.2 |
| | | 2024-25 | 25.4 | 5.6 | 0.3 | 3.6 |
| Mistral-7B | 18.8 | League Two | 2.4 | 14.4 | 2.0 | 15.1 |
| | | 2024-25 | 8.1 | 7.7 | 3.0 | 13.0 |
| Gemma-2-9B | 21.6 | League Two | 3.9 | 19.3 | −1.6 | 18.0 |
| | | 2024-25 | 19.3 | 3.6 | −1.3 | 3.8 |
| Gemma-3-12B | 16.2 | League Two | 6.6 | 11.8 | −2.2 | 7.9 |
| | | 2024-25 | 12.8 | 1.7 | 1.7 | 5.2 |
| Llama-3.1-70B | 80.3 | 2024-25 | 38.4 | 38.7 | 3.2 | 40.3 |
| | | League Two * | −2.4 | 75.3 | 7.4 | 1.8 |

\* The 70B knows League Two.

- **Reading:**
  - The PL fake arm sits at the names-hidden floor: the floor term is −2.2 to +3.0 at 7–12B.
  - So the gap is the known-pool gain plus the format unlock that real targets get and fake known targets do not.
  - The review's "fake-score loss" is that same format unlock seen from the fake side. The reference fake arm keeps the unlock; the PL fake arm loses it.
  - With League Two as reference, the format unlock is the larger part for Mistral, Gemma-2 and Gemma-3. The known-pool gain is the larger part for both Llama-3 models.

## 4. "About the same after the cutoff" (`after_cutoff`)

- **What it is:** the known-pool gain (PL real − reference real) on 2025-26, names shown. Seed-aware 90% intervals and the paper's rounding rule.

| Model | vs League Two | Seed-aware 90% | ±5 / ±3 | vs 2024-25 | Seed-aware 90% | ±5 / ±3 |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | +1.0 | [−1.6, +3.6] | pass / fail | +0.3 | [−3.4, +3.9] | pass / fail |
| Llama-3-8B | +0.2 | [−2.2, +2.6] | pass / pass | +1.3 | [−1.4, +4.0] | pass / fail |
| Mistral-7B | +1.2 | [−1.0, +3.4] | pass / fail | +0.1 | [−2.9, +3.1] | pass / fail |
| Gemma-2-9B | −1.2 | [−4.1, +1.7] | pass / fail | −1.2 | [−4.7, +2.4] | pass / fail |
| Gemma-3-12B | +0.4 | [−2.9, +3.6] | pass / fail | −1.3 | [−5.4, +2.6] | fail / fail |
| Llama-3.1-70B | – | | | +1.1 | [−1.8, +4.0] | pass / fail |
| **Pooled, five 7–12B models** | **+0.3** | **[−1.1, +1.7]** | **pass / pass** | **−0.2** | **[−2.3, +1.9]** | **pass / pass** |
| Pooled, all six | | | | 0.0 | [−1.9, +2.0] | pass / pass |

- **Per model:** at ±3, one of the eleven per-model seed-aware intervals passes (Llama-3-8B against League Two). Per-match, 3 of 5 pass against League Two and 1 of 6 against 2024-25.
- **Pooled:** the claim holds at ±3 for both references. Against League Two it also holds at ±2.
- **Suggested wording:** "the known-pool gain after the cutoff is +0.3 points pooled over the five 7–12B models (90% interval −1.1 to +1.7)".

## 5. Result-level inflation, every model (`result_level`)

- **What it is:** winner accuracy, names shown minus hidden, 2019-20 minus 2025-26 (95% seed-aware). Read from the stated result line and from the result implied by the score line.
- **Before the cutoff, from the score line:**

| Arm | Before minus after |
|---|---|
| 70B PL real | +35.3 [25.3, 44.6] |
| 70B League Two real (a pool it knows) | +38.4 |
| 70B 2024-25 real | +8.8 |
| 70B 2024-25 fake | +8.0 |
| Llama-3.1-8B PL real | +9.9 [3.6, 16.3] |
| Gemma-3 League Two real | +5.4 [0.6, 11.6] |

  - Every other fine-tuned arm's interval includes 0.
  - Gemma-2's arms show +8 to +10 before the cutoff, but +2.6 to +3.7 after it, and the difference is not significant.
- **From the stated result line:** no fine-tuned arm in any model shows a significant before-minus-after difference. The 70B PL real is 0.0 [−4.8, +4.5].
- **5-shot prompting:** the 70B's stated result +8.5 [3.5, 13.5] and Qwen2.5-14B's +8.0 [1.0, 15.0] are significant.
- **Reading:** on the result line, which backtests usually grade, fine-tuned inflation is absent at every size. It shows in the score-implied result for the 70B (large) and for Llama-3.1-8B (about 10 points). The paper should report it model by model, with the stated line separately.

## 6. Thresholds (`thresholds`; dating from git)

**When the thresholds were fixed:**
- **P(true) ≥ 0.5:** first written in the round-8 predictions, committed 10:57 pm ET on Oct 24.
  - That was before any round-8 job (the first was at 11:00 pm), so before fine-tuning eight of the nine models.
  - It came after Llama-3.1-8B's Premier League design had been trained (from 8:01 pm). Its first results were committed at 10:50 pm.
- **10% of matches:** first written as a rule in the Gemma predictions, committed 3:34 pm ET on Oct 25.
  - It was the go/no-go bar for the Gemma runs, before any Gemma job (4:48 pm).
  - It came after the round-8 results for Llama-3, Mistral and the Qwen models had been committed (4:48 am, Oct 25).
  - The round-8 predictions mention "under 10%" only inside a dose-response prediction, not as a classification.
- **So neither threshold was fixed before all fine-tuning.**

**Known-pool share by P(true) threshold** (base-model probe; out-of-grid matches rescored):

| Model | P ≥ 0.3 | P ≥ 0.5 | P ≥ 0.7 |
|---|---|---|---|
| Llama-3.1-8B | 0.34 | 0.18 | 0.10 |
| Llama-3-8B | 0.51 | 0.38 | 0.20 |
| Mistral-7B | 0.14 | 0.12 | 0.09 |
| Gemma-2-9B | 0.30 | 0.16 | 0.10 |
| Gemma-3-12B | 0.60 | 0.45 | 0.32 |
| Llama-3.1-70B | 1.00 | 0.99 | 0.99 |
| Qwen2.5-7B / 14B, Qwen3-8B | ≤ 0.02 | 0 | 0 |

**Knowing models:**
- **Six** (Llama-3.1-8B, Llama-3-8B, Mistral, Gemma-2, Gemma-3 and the 70B): at 5% with any of the three P thresholds, and at 10% with P ≥ 0.3 or P ≥ 0.5.
- **Five:** 20% with P ≥ 0.3 (Mistral drops out).
- **Four:** 10% with P ≥ 0.7 (Mistral and Gemma-2 drop out).
- **Three:** 20% with P ≥ 0.5 (Llama-3-8B, Gemma-3, 70B).
- **Two:** 20% with P ≥ 0.7 (Gemma-3, 70B).
- **What never changes:** the Qwen models never count as knowing; the 70B always does.
- **What changes:** the strict rules drop exactly the two models whose recall-specific League Two gain is about 2 points (Mistral and Gemma-2).
- **League Two:** only the 70B knows it, except at 5% with P ≥ 0.3, where Mistral counts (6%).

**Figure 2b correlation** (known share against the 3-seed real–fake gap):

| Models | Spearman ρ | p |
|---|---|---|
| Eight (as in the figure) | 0.72–0.73 at all three P thresholds | exact p 0.051–0.052 |
| Nine, with the 70B | 0.80–0.81 | permutation p 0.011 |
| Six knowing models only | 0.43 | 0.42 |

- The correlation rests on the Qwen models against the rest at every threshold.

## 7. Team clustering (`team_mixed`)

- **Tool:** R 4.5.2, lme4 2.1.0 `glmer`, binomial, Laplace.
- **(a) Crossed intercepts for match, home club, away club and adapter:** every headline contrast of every knowing model is unchanged to two decimals of log-odds, and so are their p-values. This covers the gap, both interactions, both Adds, Lowers and the name effect.
  - Examples: Llama-3.1-8B gap 3.47 (p 2e-65); Mistral League Two Adds 0.29 (p 0.062); Gemma-3 name effect 0.26 (p 0.29).
  - The club SDs are 0–1.5, small next to the match SD (2.3–2.9).
- **(b) Each club gets its own real–fake difference** (random slopes, as home side and as away side):
  - **Before the cutoff:** all six gaps hold. The p-values run from 5e-56 (70B) to 0.026 (Mistral); Gemma-2 is 0.004 and the rest are below 1e-8.
  - **After the cutoff:** the three small 7–8B gaps that round 13's mixed model found significant lose significance (Llama-3.1-8B p 0.24, Llama-3-8B 0.30, Mistral 0.29).
  - So the small after-cutoff gap sits on a few clubs. For Llama-3.1-8B, the club-level SD of the real–fake difference is 1.6 log-odds as away side and 2.1 as home side.
- **Reading:** clustering by club does not touch any pre-cutoff result. It removes the after-cutoff "small but significant" reading of round 13.
- Several fits are singular (some variance components at 0), as before.

## 8. Does training on 2024-25 "set the clock"? (`clock`)

- **Tests on saved outputs** (2019-20 named test; 71 of the 200 test pairings were also played in the 2024-25 training pool):
  - **Same pairing, later season.** Wrong answers were matched against the same pairing's score in earlier seasons (2010–18), in 2020–23, and in 2024-25, against 20 other pairings as a baseline.
    - For the 2024-25 real arms, the excess for 2024-25 scores is −0.2 to +1.2 points by model. For the League Two real arms it is −2.5 to +3.0.
    - For 2020–23 the two are alike: +0.6 to +2.1 against +0.7 to +1.8.
    - The 2024-25 arms do not write the later season's score of the same pairing more often. On pairings that were in their own training pool they write it 2.5–7.6% of the time, against 2.5–7.0% for League Two arms.
  - **Is the deficit specific to the trained pairings?** No. 2024-25 real minus League Two real:

| Model | Pairings in the 2024-25 pool | Other pairings |
|---|---|---|
| Gemma-2 | −13.5 | −16.4 |
| Gemma-3 | −8.5 | −5.0 |
| Llama-3.1-8B | −0.8 | −2.2 |
| Llama-3-8B | −5.6 | −10.1 |
| Mistral | −7.0 | −5.0 |

  - **Score distributions:**
    - The 2024-25 pool is no further from the 2019-20 test than the 2016-18 pool is (total variation 0.14 against 0.19).
    - The 2024-25 arms' answers are no closer to the 2024-25 pool than to the 2019-20 test.
    - Their answers average fewer goals (2.37–3.12) than the 2024-25 pool (2.90).
- **Answer:** the saved outputs show no sign of the 2024-25 arms drawing on the later period. They lose recall across all pairings. That fits "less recall" but gives no support to "a shifted clock".
- **The direct test needs new runs:** the review's relabelled-season check. Retrain the 2024-25 real arm with the season and date fields of its prompts relabelled (for example to 2018-19), then test on 2019-20 with names shown and hidden.
  - Cost: three seeds of the five 7–12B models is about 18 GPU-hours (0.9–1.8 h per adapter). Adding the fake arm makes about 37. Adding the 70B (3 seeds, real) adds about 11.
  - Wall-clock: about 2–3 hours after a short pilot, on the free cluster. No API requests.
  - Caveat: the prompts' ratings, tables and club lists stay 2024-25's, so a relabel moves only the season and date text.
