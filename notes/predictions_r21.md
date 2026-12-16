# Round 21: predictions, reading rules and job plan for the fake 2,000-match pools

Written 9:06 pm ET, Sunday November 1, 2026, before the first job of this round. Only CPU data building has run.

The owner said yes at about 8:55 pm ET on Nov 1 to this one item. Limit: about 27 GPU-hours, stop line 35. Hours used plus everything released stays under 35. Names-hidden tests on these arms, answer-probability grids and the other to-fix items are not approved. New standing rule from the owner: maximise parallelism and batching, lowest cost.

## Why

Round 19 found that known seasons still inflate exact recall at 2,000 training matches: +12.7, +9.4 and +12.8 at five seeds. The comparison is two pools with real scores. The pools differ in more than their dates: the after-cutoff pool is 81% lower-tier. A reviewer can say the gap comes from the pool, not from memory. Fake-score versions of both pools ask whether the gap needs the scores to be real.

## Design

- **Models:** Llama-3.1-8B-I, Gemma-3-12B-I, Mistral-7B-I, with the settings of their real 2,000-match arms (Mistral and Gemma-3 in bfloat16).
- **Pools:** the same 2,000 matches in the same order as round 13's two files. Prompts, result and reasoning are unchanged. Only the score line differs.
- **Fake scores:** a different score with the same result, drawn from the pool's own scores with that result: `fake_scores`, as every earlier fake arm. Seed 39 for the Premier League pool and 2024 for the 2024-25 pool, following the earlier pools' convention (league id, or season for 2024-25).
- **Seeds:** 42, 43, 44. 18 runs.
- **Tests:** all 380 matches of 2019-20 and of 2025-26, names shown: the 200 of round 7 and the 180 of round 19.
- **Training and evaluation:** `train_adapter.py` unchanged. Sampling at temperature 0.1, top-p 0.9, repetition penalty 1.1, 768 and 400 tokens, each test file starting from seed 42.
- **GPU:** RTX Pro 6000. Accounting shows every real 2,000-match job, in rounds 13 and 19, ran on that type.

## Checks done before this file (CPU, all passed)

- Every real row of both pools rebuilt record for record from the fixture tables before its fake was written.
- Fake against real, row by row: same prompts, same result, same reasoning, a different score in all 2,000 rows of both pools.
- The fake scores keep the pools' shape: total variation from the real score mix is 0.066 (known) and 0.088 (after-cutoff).

## Measures

Exact-score recall in points, names shown, all 380 matches per season. For an arm x, N(x) = x on 2019-20 minus x on 2025-26. KR, KF, AR, AF are known real, known fake, after-cutoff real, after-cutoff fake.

- **Primary, P** = (N(KR) − N(KF)) − (N(AR) − N(AF)). Real arms at seeds 42–44, so seeds match.
- **Known gap, G_K** = N(KR) − N(KF). **After gap, G_A** = N(AR) − N(AF). So P = G_K − G_A.
- **Real inflation, I_R** = N(KR) − N(AR), round 19's measure. **Fake inflation, I_F** = N(KF) − N(AF). So P = I_R − I_F.

Three-seed I_R on all 380, from the saved outputs: about +13.4, +9.6 and +12.4 for Llama-3.1-8B, Mistral and Gemma-3.

**Intervals.** `club_t` is primary, with Holm across the three models on P. The pigeonhole club bootstrap (10,000 draws) is the sensitivity. The match bootstrap is shown and decides nothing.

**Precision to expect.** I_R at three seeds has a standard error of about 3 points. If the fake arms add the same, P's is about 4.3, its 95% half-width about 9, and the smallest of three p-values must be under 0.0167, which needs P of about 11 or more.

## Reading rule, one model at a time

Applied in this order:

1. **"Needs real known-season scores":** P above 0 after Holm, and G_K's `club_t` interval above 0.
2. **"The after-cutoff arm drives it":** P above 0 after Holm, G_K's interval includes 0, and G_A's interval is below 0. Real after-cutoff scores would be depressing recall.
3. **"Pool difference":** P fails Holm, and I_F's interval is above 0. The gap survives fake scores, so the pool makes it. The claim falls for that model.
4. **"Cannot tell":** anything else, with all the intervals.

**What +9 to +13 becomes.** Under reading 1, the size quoted is the smaller of I_R and P, with its interval.

- No after gap and I_F at or below 0: I_R is the smaller, so +9 to +13 stands. P is shown beside it and is not quoted as a larger inflation. If P exceeds I_R, that means fake training cost recall on known seasons.
- A pool effect or an after gap that outweighs the known gap: P is the smaller, so the number falls to P. If G_A's interval is above 0, the text also says the after-cutoff pool gains from real scores, by G_A.

**Correction.** My to-fix line said an after gap "shrinks +9 to +13 by its size". That was loose. I_R compares two real arms, so an after gap does not enter it. It lowers the figure only through P, and the size is exactly P's or I_R's as above.

**Across models.** No averaging across models.

| Models at reading 1 | What we can write |
|---|---|
| 3 | Known seasons still inflate at 2,000 matches, in all three families, and the gap needs real scores |
| 2 | The same, for the two named. The third is reported with its own reading |
| 1 | No general claim. One family named |
| 0 | The claim is withdrawn at 2,000 matches. Any model at reading 3 is reported as a pool difference |

**Sensitivities.** None can change a reading. Each is reported beside it.

- Pigeonhole interval on P. If it includes 0 where `club_t` does not, the text says the result passes the primary interval only.
- Five-seed real arms against three-seed fake arms.
- P on the 200 and the 180 apart.

## The known limit of this design

At 192 matches, known fake sat **below** its own 2025-26 level, not above it: 6.8 against 9.8 for Llama-3.1-8B, 6.3 against 9.2 for Mistral, 7.5 against 8.2 for Gemma-3. Unknown fake matched unknown real: 21.2 against 21.7, 20.7 against 21.2, 18.8 against 19.3. Fake targets on matches the model knows push recall down.

If that holds here, G_K mixes a lift from real scores with a drop from fake ones, and this design cannot split them. I_F below 0 then shows that the pool alone does not make a gap when the scores are fake. It does not show that the pool plays no part when they are real, because the drop could hide a pool effect. The text will say that plainly. A reviewer's route back in stays open, and reading 1 does not claim otherwise.

## Predictions

| Quantity | Llama-3.1-8B | Mistral | Gemma-3 |
|---|---|---|---|
| KF, 2019-20 | 6–12 | 6–12 | 6–12 |
| AF, 2019-20 | 14–20 | 13–19 | 15–21 |
| N(KF) | −4 to +3 | −4 to +3 | −4 to +3 |
| N(AF) | +5 to +12 | +3 to +10 | +4 to +12 |
| G_K | +15 to +25 | +10 to +20 | +15 to +25 |
| G_A | −4 to +4 | −4 to +4 | −4 to +4 |
| I_F | −5 to −14 | −3 to −12 | −4 to −14 |
| P | +13 to +27 | +8 to +22 | +12 to +27 |

1. Fake training at 2,000 matches keeps the suppression seen at 192: KF within 3 points of its own 2025-26 level in all three (65%).
2. G_A's interval includes 0 in all three (70%).
3. Two or three models reach reading 1 (75%). All three (55%). Mistral is the likeliest to miss Holm.
4. No model reaches reading 3 (85%).
5. +9 to +13 stands unchanged, because I_R is the smaller in every model at reading 1 (65%).
6. P exceeds I_R in all three, which would be the suppression, not a larger inflation (65%).
7. The 2025-26 levels of all four arms sit within 4 points of each other for each model (75%).
8. Unparsed stays under 2% on every test of every run (85%). Mistral is the risk: its Championship draws dropped the score line in round 19.
9. Fake arms train stably, including Mistral in bfloat16 (90%).
10. Packing runs on one GPU does not lower GPU-hours per run by more than 10% with training unchanged (60%).
11. A batch of 8 does not reproduce the saved answers exactly, because the sampling draws fall differently (80%).
12. One model load with a fresh seed per file reproduces the saved answers exactly (85%).

## Job plan and pass conditions

All jobs on RTX Pro 6000s, side by side.

**Step 1, pilot, all at once.** All three families:

| Job | What | Estimate, GPU-h |
|---|---|---|
| One epoch, known fake, seed 42 | Stability check, 125 steps, 8 prompts per test | 0.8 |
| A few steps, after-cutoff fake, seed 42 | Every stage on the second pool | 0.2 |
| Shared-GPU test | One, two and three runs on one GPU: training 15 steps (Gemma-3 10), then evaluation, 16 prompts | 0.8 |
| One-load and batch test | Saved real adapter, 60 matches: one load at batch 1, then batch 8, against the saved answers | 0.25 |

About 2 GPU-hours, under 30 minutes.

**Rules from the pilot.**
- **One load:** used only if all 60 answers equal the saved ones for every family. Otherwise each file gets its own load, as the real arms did. One load saves about a minute per run.
- **Batch:** used for a family only if all 60 raw answers equal the saved ones. If they differ, batch 1 stays, because the comparison is against those outputs.
- **Packing:** used only if GPU-hours per run fall and seed 42's logged loss at every step equals the run alone. Otherwise one run per GPU. The test is capped at about 1 GPU-hour and 30 minutes.

**Step 2, first seed, at once.** Seed 42, all three families, both pools, six runs to the last step.

**Step 3, release of the other twelve.** Released at once, with no wait for the coordinator, if every condition holds:

1. The loss falls on all six first-seed runs.
2. No bad numbers: every logged loss, gradient norm and evaluation loss is finite.
3. Unparsed is under 2% on every test of every first-seed run.
4. Every stage produced its files: adapter, log, and all four test files with 200, 180, 200 and 180 answers.
5. Re-priced sum, GPU-hours used plus everything to be released, is under 35.

If any fails, hold, and tell the coordinator at once.

**If jobs wait more than about an hour,** tell the coordinator what is free. The GPU type is not changed without that.

**Price.** Measured on this type, per run with the four tests: Llama-3.1-8B 1.07 h, Mistral 1.10 h, Gemma-3 2.0 h. 18 runs: 25 GPU-hours. With the pilot: 27.

## Listed deviations from the real arms

- The four test files run at once on the run's GPU, one `eval_adapter.py` process each. The real arms ran them one after another. Added after the pilot, before any first-seed job: see the pilot's results below. It replaces the one-load plan.
- Each job asks for 8 CPUs and 64 GB, as the pilot's sharing test did. The real arms had 4 and 32. No effect on outputs.
- Time limits are 1 h 15 min, and 2 h for Gemma-3, so the jobs backfill sooner. No effect on outputs.
- Dropped from the real arms' jobs, so as to stay in scope: names-hidden tests and grids.

## Pilot results and what they changed (read 10:37 pm ET, Nov 1)

All twelve jobs completed, 1.77 GPU-hours, by 9:32 pm ET.

**Mistake.** My watcher never fired: when no job was left, its count command returned an error, which my fallback read as a failure, so it kept waiting. The pilot sat unread for about an hour. Nothing was lost but the time.

- **One load:** 60 of 60 answers equal the saved ones in all three families. Passed, and now not needed.
- **Batch of 8:** 55, 52 and 55 of 60 raw answers equal the saved ones, for Llama-3.1-8B, Mistral and Gemma-3. Failed. Batch 1 stays. It was about six times faster, but the rule is identity.
- **Evaluation sharing a GPU:** three at once took the same time as one: 41 and 42 seconds, 43 and 44, 77 and 79. All answers equal the run alone. Passed. This is a threefold saving with outputs unchanged, and the same process as the real arms, so it replaces the one-load plan.
- **Training sharing a GPU:** three at once cost 53%, 51% and 50% of the GPU time per run. But seed 42's loss differs from the run alone in the third decimal, for example 0.5825 and 0.5792 at step 10, and the weights differ. Failed the rule, so training stays at one run per GPU.
- **Open on that last point:** two packed runs of one seed also differ from each other, and no run alone was repeated, so the test cannot say whether packing causes the difference or a run alone varies too. A repeat alone runs beside the first seed, about 0.1 GPU-hours in all, with four evaluations at once.

**New price.** Per run: Llama-3.1-8B 0.65 h, Mistral 0.65 h, Gemma-3 1.25 h. 18 runs: 15.3 GPU-hours. With the pilot and the repeat: about 17.

## Dated change: the rule for sharing a GPU in training (coordinator's decision, written 10:40 pm ET, Nov 1)

Committed before the repeat of the run alone was read. The first-seed gate is unchanged. The stop line stays 35.

**Measure.** For a pair of seed-42 runs of one model, the difference is the absolute gap in logged loss at a step. Pooled over all logged steps of the three models, with equal weight per step:

- **D_alone:** the first run alone against the repeat alone.
- **D_shared:** the first run alone against the runs sharing a GPU, two at once and three at once together.

**Rule.**

- **D_alone at least D_shared:** sharing adds nothing beyond ordinary run-to-run noise. Pack the twelve remaining runs, up to three on a GPU.
- **Anything less, including an exact repeat:** stay at one run per GPU. The coordinator's wording leaves a gap between "at least as much" and "clearly less". I close it on the side of not packing, because that costs only GPU-hours.

The pooled form is my reading of the rule, chosen before seeing the repeat. With three steps per model, a test that needed all three models to pass one by one would refuse packing most of the time, even if sharing did nothing. Per-model values are reported beside it.

**First, in either branch:** four evaluations at once must give the same answers as the run alone on all 16 prompts in all three models. If they do not, the release runs three at once, then the fourth.

**If packing fires,** it is a listed deviation from the real arms: seeds 43 and 44 of the fake arms train sharing a GPU, while seed 42 and all real arms trained alone. The result is reported with seed 42 alone beside it.

## The rule's result and the restructure (read 11:39 pm ET, Nov 1)

**The repeat.** Mean gap in logged loss at the same step, seed 42. A run alone repeated differs in its weights too.

| Model | Alone against repeat | Alone against shared |
|---|---|---|
| Llama-3.1-8B | 0.0053 | 0.0042 |
| Mistral | 0.0020 | 0.0016 |
| Gemma-3 | 0.0052 | 0.0059 |
| **Pooled, equal weight per step** | **0.0040** | **0.0036** |

D_alone is at least D_shared, so the rule fires: sharing adds nothing beyond ordinary run-to-run noise. Gemma-3 alone points the other way, by a small margin. The rule was written on the pooled figure, so that does not change the branch.

**Four evaluations at once.** Passed: all answers equal the run alone, in all three models, on all 16 prompts.

**Restructure, on the coordinator's instruction, because the RTX Pro 6000s filled.** One first-seed run had finished, alone: Llama-3.1-8B on the known pool. The 17 runs left went into six packed jobs, submitted before the old pending jobs were cancelled, at 11:40 pm ET. Their priority (1103 against 1106) lost no place to any other user.

| Group | Runs |
|---|---|
| 1 | Mistral known 42, Mistral after 42, Llama-3.1-8B after 42 |
| 2 | Gemma-3 known 42, Gemma-3 after 42, Gemma-3 known 43 |
| 3 | Llama-3.1-8B known 43, after 43, known 44 |
| 4 | Mistral known 43, after 43, known 44 |
| 5 | Gemma-3 after 43, known 44, after 44 |
| 6 | Llama-3.1-8B after 44, Mistral after 44 |

**The gate stays.** The first seeds in groups 1 and 2 must pass the five conditions before any other seed counts. Later groups are scheduled ahead on the understanding that a failed gate cancels them.

**Listed deviations from the real arms, new.** All fake runs but one trained sharing a GPU. Real arms and Llama-3.1-8B's known seed 42 trained alone.
