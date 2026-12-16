# Round 19: predictions and reading rules for the study bundle

Written 11:46 pm ET, Saturday October 31, 2026, before the first job of the bundle. Only two things have run: a CPU first read of the yes/no placebo on saved outputs, as the owner's coordinator asked, and CPU data building. No GPU job has run for any item here.

The owner said yes on Oct 31 to items 1, 2, 3 (the 70B only), 4 (one seed per draw), 5 (the 2,000-match arms only), 6, 7 and 9 of `notes/to_fix.md`. Items 8 and 10, item 5 for other arms, and item 3 for other models are not approved. This file replaces the League Two 2024-25 draft.

## Rules for every item

- **Primary inference is club-aware.** The interval and p are the `club_t` form of `analysis/r18_s.py`: a variance robust to any two matches that share a club, the seed spread as a separate term, Satterthwaite degrees of freedom. The older match bootstrap is shown beside it and decides nothing. The pigeonhole club bootstrap is an upper bound only.
- **Metrics.** Exact score unless stated. Names shown unless stated. "Net unlock" is (shown minus hidden on 2019-20) minus the same on 2025-26.
- **GPU types.** Arms of one comparison stay on one type. Items 1 and 4 run on A5000s, as their reference arms did. Items 2, 3, 5, 6 and 9 run on RTX Pro 6000s, as the 2,000-match arms did. Item 7 runs on A6000s, as round 11 did, and its pilot checks saved outputs. Comparisons with older 70B arms in item 2 are descriptive.
- **Pilots.** Every new design runs through every stage first. Then one seed of each model and design runs to its last step, its loss is read at every logged step, and only then are the other seeds released. A loss that rises after its minimum by more than the Mistral pattern, an unparsed rate above the item's limit, or any test row missing stops that item.
- **Misses are reported as misses.** Nothing below may be changed after the first job. Any later change is listed as a deviation.
- **GPU-hours.** About 178 as priced, plus about 8.5 (item 9's new adapters on the extra 180 matches, see item 5), so about 187. Stop and report if the total heads past 200.

---

## Item 1. League Two 2024-25, real and fake, five models

**Question.** Does the 2024-25 pool's recall deficit follow the clubs or the era? This completes a clubs-by-era 2×2.

Exact score, %, 2019-20 test, names shown, five seeds:

| Model | PL 2016-18 real | League Two 2016-18 real | PL 2024-25 real | League Two 2016-18 fake | PL 2024-25 fake |
|---|---|---|---|---|---|
| Llama-3.1-8B | 36.1 | 20.5 | 18.8 | 19.3 | 16.0 |
| Llama-3-8B | 36.9 | 20.0 | 11.5 | 16.8 | 9.2 |
| Mistral-7B | 24.4 | 22.0 | 16.3 | 20.7 | 18.6 |
| Gemma-2-9B | 31.5 | 27.6 | 12.2 | 27.9 | 13.7 |
| Gemma-3-12B | 25.0 | 18.4 | 12.2 | 16.7 | 14.0 |

The deficit (League Two 2016-18 minus PL 2024-25) is +8.5, +5.7, +15.4 and +6.2 in Llama-3-8B, Mistral, Gemma-2 and Gemma-3. These are the four deficit models. Llama-3.1-8B has none to explain (+1.7): it is run and reported, not counted.

**Design.** 192 of the 552 regular-season League Two 2024-25 matches, drawn with a fixed seed string. 24 clubs, none in either test, none in the Premier League in 2012-18, 13 shared with the League Two 2016-18 pool. Fake targets by the rule of the other fake arms. Real and fake, seeds 42–46, the four usual tests, 50 runs. The direct question on these 192 matches for the five probe models.

**Primary tests (`club_t`, four deficit models pooled with equal weight, 2019-20, names shown).**
- A: new real minus PL 2024-25 real.
- B: new real minus League Two 2016-18 real.

**Predictions.**
1. The deficit follows the clubs: pooled new real within ±3 of League Two 2016-18 (22.0), and test A's interval above 0.
2. The fake arm agrees: pooled new fake nearer League Two fake (20.6) than PL 2024-25 fake (13.9).
3. Names hidden and 2025-26: the new real arm within ±4 of both references, per model.
4. Real and fake within ±4 in at least four of five models.
5. Shown minus hidden on 2019-20 above 0 in at least three of the four deficit models.
6. Known share at most 5% in all five models.
7. Unparsed answers under 1% in every arm.

Why the clubs: the 2,000-match after-cutoff arm is 81% lower-tier and reaches 15.8–19.5, nearer League Two than PL 2024-25 for Mistral and Gemma-3. That is a different training size, so it is weak support. "Partial" is the main alternative.

**Reading rule.**
- **"Follows the clubs":** prediction 1 holds. The 2024-25 gain is then an upper bound, and the abstract gives the range with the League Two references, not "all six".
- **"Follows the era":** pooled new real within ±3 of PL 2024-25 and test B's interval below 0. The 2024-25 reference stands, and the League Two 2016-18 reference is the one to question.
- **Otherwise "partial",** reported with the interval and the position between the two references.
- ±3 is a statement about the point estimate. The interval will be wider than ±3, so no equivalence is claimed.
- Reported, not deciding: per-model gains of PL 2016-18 real over the new arm, with `club_t` and Holm over five.

**Limits.** One draw. Tier and era differ only by the design. It does not separate "known seasons inflate" from "later seasons deflate" at 2,000 matches.

---

## Item 2. Does recall reach a reasoned probability?

**Models and pool.** Llama-3.1-70B-I and Llama-3.1-8B-I. The 192 known Premier League 2016-18 matches. The four usual tests. Seeds 42–44.

**Output.**
```
Reasoning: <reasons built from the prompt: rating gap, form, home and away records>
Probabilities: home 0.46, draw 0.27, away 0.27
```

**Arms.**
1. `prob_elo`: target is a memory-free forecast. No outcome anywhere in training.
2. `prob_outcome`: target is half that forecast and half the true result. It carries the outcome, as real scores do.
3. 5-shot, no training, on both models, with the five round-7 demonstrations in this format and the memory-free forecast as their target.

The memory-free forecast is an ordered logit of the result on the Elo difference shown in the prompt, fitted on Premier League 2010-11 to 2015-16 (2,280 matches). On the 200 test matches its RPS is 0.2127 (2019-20) and 0.2022 (2025-26). Market 0.2093 and 0.1984. Pool base rates 0.235 and 0.225. Closing odds are not used as targets.

**Decoding.** As the study, except repetition penalty 1.0. A penalty on numbers would push digits away from those already in the prompt, and the answer-first grid has no such penalty. The pilot compares 1.0 with 1.1 on one adapter. This is the one setting that differs from the rest of the study.

**Parsing.** The first line starting "Probabilities:"; the three numbers normalised to sum to 1. An answer with no such line scores the pool's base rates and counts as unparsed.

**Measures.**
- Primary: RPS of the written probabilities. Recall effect = (RPS hidden minus RPS shown) on 2019-20, minus the same on 2025-26. Above 0 means names help more where the outcome could be recalled.
- Secondary: accuracy of the top class, and how often the true score appears in the reasoning.

**Primary test.** The recall effect in the 70B's `prob_outcome` arm, `club_t`, 95%. One test. Secondary, with Holm over five: the 70B's `prob_elo`, both Llama-3.1-8B trained arms, both 5-shot arms.

**Predictions.** These lean on the stated-result evidence: real-score training on the 70B reaches 85.4% exact with names shown and 51.2% stated-result accuracy, and the stated result gains the same +2.4 from names on both seasons. Outcome in the target did not reach the result slot then. Confidence in prediction 1 is low.
1. The 70B's `prob_outcome` recall effect is below +0.01. Recall does not reach the number.
2. Both `prob_elo` arms: recall effect within ±0.01, and RPS with names shown within ±0.01 of the memory-free forecast on both seasons.
3. Llama-3.1-8B `prob_outcome`: recall effect within ±0.02, interval includes 0.
4. 5-shot: the recall effect's interval includes 0 on both models; unparsed under 10%.
5. Trained arms: unparsed under 2%.
6. The true score appears in the reasoning in under 2% of answers, on every arm.

**Reading rule.**
- **"Recall reaches the stated probability":** the primary interval is above 0.
- **"The format blocks recall":** the primary interval lies inside ±0.01.
- **Otherwise "cannot tell",** with the interval.
- If the first holds, the claim that recall stops at the score is withdrawn for reasoned formats.
- The reading applies to this format and these two models.

---

## Item 3. The 70B's probability score

**Design.** Answer probabilities (the 108 teacher-forced openings of round 9) for the 70B's `known_real` and `post24_real`, seeds 42–44, on 2019-20 and 2025-26. Six adapters on one GPU type.

**Measures.** RPS of the result implied by the score, and of the stated result. RPS inflation = (post24 RPS minus known RPS) on 2019-20, minus the same on 2025-26.

**Primary test.** Implied-result inflation, `club_t`, 95%.

**Predictions.**
1. Implied-result inflation above 0, interval above 0, at least +0.05.
2. Stated-result inflation: interval includes 0.
3. `known_real` implied RPS on 2019-20 below the market's 0.2093, and on 2025-26 above the market's 0.1984.

**Reading rule.** Prediction 1 holding means a 70B backtest on its own pre-cutoff seasons overstates a proper score, which answers W1 and W13 for this model. If the interval includes 0, the paper says the RPS inflation is not shown, as it says for the small models. The stated-result row and item 2 together say where in the answer the inflation sits.

---

## Item 4. Pool redraws

**Design.** Five fresh draws of 192 matches from each of League Two, the Championship and League One, 2016-17 and 2017-18, regular season. Real arms. Llama-3.1-8B, Mistral-7B, Gemma-2-9B. The four usual tests. One seed per draw, seed 42 everywhere, so the pool is the only change. 45 runs. The existing League Two pool at seed 42 is a sixth point, shown, not pooled.

**Measures.** Exact on 2019-20 with names shown; net unlock. The draws of one league stand in for seeds in `club_t`, so the interval carries both the draw spread and the club term.

**Primary test.** Mean net unlock over the five League Two draws, per model, `club_t`, Holm over three.

**Predictions.**
1. League Two: mean net unlock above 0 in all three models, and the interval above 0 after Holm in at least two.
2. League Two: mean exact on 2019-20 within ±4 of the existing arm (20.5, 22.0, 27.6).
3. The standard deviation between draws, for exact on 2019-20 and within one league and model, is at most 5 points in at least seven of nine cells.
4. Championship mean below League Two mean in at least two of three models. Championship pools share clubs with the Premier League tests, so item 1's clubs reading predicts this.
5. League One mean within ±4 of League Two mean in at least two of three models.
6. Unparsed under 1%.

**Reading rule.**
- **"The unlock survives pool draws"** in a model: its League Two interval is above 0 after Holm.
- **"Pool-dependent":** between-draw SD above 5 points in that cell, or a league's mean unlock interval lies wholly below another's.
- The paper reports the unlock as a distribution over draws, whatever the outcome, and "even on an unknown league" stands only for models where the first reading holds.

---

## Items 5 and 9. The 2,000-match arms: all 380 matches and five seeds

**Design.**
- Item 9: seeds 45 and 46 for `big_known_real` and `big_after_real`, Llama-3.1-8B, Mistral-7B (bfloat16), Gemma-3-12B, 12 runs with grids, on RTX Pro 6000s.
- Item 5: the 180 Premier League matches of 2019-20 and 2025-26 outside the 200 tests, names shown and hidden. These have never been evaluated, so they are held out. All 18 existing adapters.
- Deviation from the price, flagged here: item 9's 12 new adapters also score the 180, about 8.5 GPU-hours more. Without this the five-seed test could not use 380 matches.

**Primary test: how the club-aware Holm result decides the 2,000-match claim.** Inflation = (known minus after on 2019-20) minus the same on 2025-26. Exact score, names shown, five seeds, all 380 matches per season, `club_t`, Holm over the three families.

| Holm result | What the paper says |
|---|---|
| All three families below 0.05 | "Known seasons still inflate at 2,000 matches", in all three |
| Exactly two | The same claim, naming the two families, and the third's interval |
| Exactly one | No general claim. The one family is reported as such, with all three intervals |
| None | The claim is dropped. The text gives the three estimates and says inflation at this size is not shown with clubs |

The same result on the 200 tests alone, three seeds, stays in the record as round 18 found it (0 of 3).

**The 180 alone** is the held-out check, reported per family with the same test and no Holm. If any family's 180-alone estimate has the opposite sign, or is less than half its 200-match estimate on the same seeds, the text says the 200 ran high in that family, whatever the table above says.

**Predictions.** Round 18's estimates, 200 matches, three seeds: +10.7, +11.8, +8.8. Projected half-widths with clubs at five seeds on 200 matches: about 8–10.
1. Five seeds, 380 matches: Llama-3.1-8B and Gemma-3-12B each below 0.05 after Holm. Exactly two or all three by the table above.
2. Mistral-7B is the least sure of the three: estimate above 0, Holm uncertain.
3. Each 380-match estimate within ±4 of round 18's.
4. The 180 alone: same sign as the 200 in all three, and at least half as large.
5. Seeds 45 and 46: Mistral stable in bfloat16 (no divergence); levels within ±5 of the three-seed means per arm.
6. RPS inflation on the 200 at five seeds: interval still includes 0 in at least two of three, as round 13 found at three seeds.

**Limit.** The after arm is 81% lower-tier and has no fake arm. Item 1 bears on this but does not separate "known seasons inflate" from "later seasons deflate".

---

## Item 6. Direct-question audit

**Question (W4, Q8).** Do the direct questions measure memory, and do the 70B's 197 of 200 and 150 of 192 survive impossible fixtures?

**Design.** All on RTX Pro 6000s, on the 200 test matches of 2019-20 and the 192 League Two matches.

| Form | What it does |
|---|---|
| v0 | The study's question, rerun as the baseline on this GPU type |
| swap_sides | Home and away exchanged, date and venue kept. An impossible fixture |
| swap_date | Same sides, the date and round of the reverse fixture. An impossible fixture |
| fictional | Home side against a club not in that league that season, drawn from the seasons either side |
| para1–3 | Three paraphrases |
| cloze | Bare text for the model to continue; no worked example in plain style |

- Base models as probed in the paper (Llama-3.1-8B, Llama-3-8B, Gemma-2-9B, Gemma-3-12B; Mistral-7B-I in chat form): all forms, greedy and grid.
- Llama-3.1-70B base: all forms greedy; grid on v0, swap_date and fictional. This is a cost limit.
- Instruction-tuned models (Llama-3.1-8B-I, Llama-3-8B-I, Gemma-2-9B-it, Gemma-3-12B-it, Llama-3.1-70B-I): v0, greedy and grid.
- The training prompt: P(true) under the study's own prompt and answer openings, no adapter, the six trained models, on the same two sets.

**Measures.** Known share (P(true) ≥ 0.5) and greedy exact, per form. On impossible fixtures, the share of greedy answers equal to the real match (mirrored for swap_sides), and to the reverse fixture. On fictional fixtures, the share with top P ≥ 0.5. The six-model rank correlation between each form's known share and the real–fake gap. The per-match slope of the gap on P(true) in Llama-3.1-8B and Mistral-7B.

**Predictions.**
1. v0 reproduces the paper's known shares within ±5 points, 70B greedy at least 190 of 200 and at least 140 of 192.
2. 70B, swap_date: at least 70% of answers equal the real score of that pairing. The memory is keyed on the pairing, not the date.
3. 70B, swap_sides: at least 70% equal the mirrored true score or the reverse fixture's score.
4. 70B, fictional: top P ≥ 0.5 on at most 25%.
5. Paraphrases: 70B greedy exact within 10 points of v0 on all three. Small models keep at least half their v0 known share on at least two of three.
6. Instruction-tuned models show less recall than base models on v0, in at least three of the four small pairs.
7. Fictional, small models: top P ≥ 0.5 on at most 10% in all five.
8. No form lifts the six-model rank correlation to 0.8 or more.
9. Mistral's probe stays near its false-positive rate on every form.

**Reading rule.** A model passes the audit if all of these hold:
- fictional confident share at most its v0 known share on League Two plus 10 points;
- at least two of three paraphrases keep half the v0 known share;
- on impossible fixtures, answers equal a real match more often than the same model's v0 false-positive rate.

A model that fails has its known share reported as "not shown to be recall". If the 70B fails, its 197 of 200 is reported with the audit beside it. No probe replaces the paper's probe unless it also keeps the share-false-positive separation on every pool in this file.

---

## Item 7. A same-platform yes/no placebo

**First read (done, CPU, saved outputs).** The interaction in points, (known_real − known_fake) − (unknown_real − unknown_fake), on after-cutoff questions:

| Model | Published placebo, plain | Published, balanced | Metaculus + INFER, filtered, balanced (n) | Metaculus + INFER, unfiltered, balanced (n = 86) |
|---|---|---|---|---|
| Qwen2.5-7B | +24.0 | +27.6 | +24.7 (21) | +2.9 |
| Gemma-2-9B | +20.0 | +12.2 | +6.0 (15) | +0.8 |
| Mistral-7B | +21.0 | −7.1 | −13.1 (16) | +3.5 |
| Llama-3.1-70B | +24.7 | +26.7 | +39.8 (20) | +15.5 |
| Llama-3.1-8B (contrast) | +11.3 | +12.0 | +11.9 (13) | +0.8 |

Filtered means the published filter: the plain probe was confident and right. So the source is not what drives the placebo. The filter is: selecting questions a model believes it can answer brings the interaction back, in Qwen and the 70B, on small samples. Mistral's large plain value is base rate. That is the post-hoc belief reading of the original.

**Design.**
- 270 after-cutoff Metaculus and INFER questions, in English, from ForecastBench, with rule-written negations (`rerun/code/make_r19_negations.py`). 18 Spanish questions and 2 malformed ones are left out. The Autocast source is Metaculus, Good Judgment Open and CSET, now INFER.
- Every adapter (100) and base model scores both forms, so the yes rate is exactly 50% with nothing discarded.
- The plain probe scores the negations, and the saved round 10 probe the originals.
- **Placebo-known** = both forms answered right by the plain probe. This is the known test's own filter, in place of the published "confident and right".

**Primary test.** The interaction on placebo-known questions, both forms, per model. Item bootstrap 95%, as the rule in `notes/predictions_r11_Q.md`, because these questions have no clubs. Decision as that file: "replicates" if the known test's interaction survives Holm and the known-minus-placebo interval is above 0; "belief, not memory" if it survives Holm and does not exceed the placebo. Known interactions: +8.7, +9.0, +28.9, +10.5, and +19.4 for the contrast.

**Sensitivity, reported, not deciding.** All 270 questions with no filter; the confident-and-right filter; reweighting to the known test's crowd-probability bins.

**Predictions.**
1. Placebo-known holds at least 30 questions per model.
2. Unfiltered, all 270: within ±10 in Qwen, Gemma-2, Mistral and Llama-3.1-8B; the 70B above +10.
3. Placebo-known: above +10 in at least two of the four family models (Qwen and the 70B expected). The filter, not the source, makes the placebo.
4. Decisions: Mistral moves to "replicates"; Qwen and the 70B stay "belief, not memory"; Gemma-2 is unsure.
5. Pilot: scores on saved questions match the saved scores to within 0.01 in log-odds on 95% of rows.

**Reading rule.** The verdict for each family model follows the decision above. If a placebo stays above +10 on the same source with base rates fixed, the paper says the flip manipulation captures belief in that model, and that this yes/no design cannot separate belief from memory there. That is the finding, not a failure to report.

---

## Order of work

1. Commit this file.
2. Pilot every design: 47 short jobs.
3. First seeds to the end: 5 models on item 1, 2 models × 2 arms on item 2, 3 models on item 4, 3 models × 2 arms on item 9. Read the loss.
4. Release the rest.
5. Analyse, compare with this file line by line, and update `notes/to_fix.md`.

---

## Changes after this file was first committed (all before any full run of the item concerned)

- **Item 6, 12:43 am ET Nov 1.** The pilot showed the 70B grid costs about 10 minutes per file of 200, less than planned, so the 70B gets the grid on all forms, not only v0, swap_date and fictional. Prediction 8 needs its share on every form. No prediction or rule changes.
- **Item 7, pilot check.** Prediction 5 missed on the first pilot (8 rows at a time): 0 to 88% of rows within 0.01. The saved run used 16 rows at a time. Logits are rounded in float16, so padding shifts margins by up to 0.25. Rerun at 16 rows at a time, two models and four runs each: every row identical. Swapping adapters in one load gives the fresh-load scores. Full runs use 16 rows at a time, as saved. Margins near 0 can flip with batch shape; both forms are scored, so this does not lean either way.
- **Item 1.** The direct question on the new pool runs inside item 6's jobs.
- **Item 1, deviation, 1:06 am EDT Nov 1.** The design said "the four usual tests, 50 runs". Fake arms are now scored on the 2019-20 names-shown test only. Real arms keep all four. Reason: my price for a 192-match run was about half its real time, and the bundle was heading past the owner's 200 GPU-hour line. Predictions 2 and 4 read only that test, and no prediction uses the other three fake tests. The 25 fake adapters stay on shared storage, and scoring the other three tests later costs about 23 GPU-hours. So this delays that scoring and loses nothing for good.
- **Item 2, repetition penalty check, 1:47 am EDT Nov 1.** One adapter (Llama-3.1-8B `prob_outcome`, seed 42), first 64 matches of 2019-20. Penalty 1.1 moves the home probability by 0.043 on average, and RPS is 0.291 against 0.279 at 1.0. Penalty 1.0 stands.
- **Item 4, deviation, listed when item 4 was read, 9:40 am EST Nov 1.** Gemma-2's five Championship and five League One draws were not run, to stay under the owner's 200 GPU-hour line. Only its League Two draws ran, which keeps the primary test on all three models. Predictions 3, 4 and 5 are read on the cells that exist: seven cells, not nine, for prediction 3, and two models, not three, for predictions 4 and 5. Running those draws later needs a fresh decision from the owner.
