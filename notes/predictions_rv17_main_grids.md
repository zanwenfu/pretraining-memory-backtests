# The main design's names-hidden score grids: an RPS unlock without the forecast line

**Approved.** The owner's word "yes" at about 5:08 am ET, Fri Nov 6, 2026, in reply to the coordinator's report asking to raise the GPU limit from 20 to 24 hours for this. Used so far 16.97. Free Duke cluster; no credits. Recorded before any job.

## Question
The forecast experiment (`notes/predictions_rv15_odds.md`) has an RPS unlock with a forecast line in the prompt: Llama-3.1-8B +2.45 [+0.89, +4.02], Gemma-2-9B +0.48 [-0.90, +1.87], Qwen2.5-7B +1.14 [-0.66, +2.95]. The main design has no score grids on names-hidden tests, so there is no RPS unlock to set beside these (blind review 16). Does recall reach the result's probabilities without the line, and does that separate models that know the seasons from one that does not?

## What is already seen
- The numbers above. The main design's names-shown RPS for Llama-3.1-8B (0.191, 0.211). Its exact-score unlocks for all three models.
- Not seen: any names-hidden grid of the main design, or any grid of its Gemma-2-9B and Qwen2.5-7B arms.

## Design
- **Adapters, unchanged, no training:** the real Premier League arm, seeds 42-44. Llama-3.1-8B `runs_r7f2/known_real_s<seed>`; Gemma-2-9B `runs_r8h1/g2i/known_real_s<seed>`; Qwen2.5-7B `runs_r8h1/q7i/known_real_s<seed>`.
- **Prompts:** `data/prompts_r7f2`, the four 200-match tests the stored answers used. Checked: identical to the analysis tree's, no forecast line, order the same with names shown and hidden, no names-hidden prompt names its own clubs.
- **Code:** `code/r9g_grid.py`, unchanged, with each model's earlier settings. Gemma-2-9B: MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16 ATTN=eager.
- **Card:** RTX Pro 6000 for all 32 new grids, the fastest card. Llama-3.1-8B's seeds 43-44 names-shown grids already exist on this card (`results_rv15/grid_usual_pro`), so they are reused. Its seed 42 gets all four here. Each adapter's four grids stay on one card.
- **Outputs:** `results_rv17/grid/<tag>/grid_known_real_s<seed>__<test>.json`. Existing files are reused, never overwritten.

## Measures, as in the forecast experiment
- **RPS unlock:** (RPS hidden - RPS shown) on 2019-20 minus the same on 2025-26, x 100, club-aware, seeds pooled.
- **Against the market:** the market's RPS minus the arm's, names shown, each season.
- **With the line against without:** this RPS unlock minus the forecast arm's, same seeds. Llama-3.1-8B's and Qwen2.5-7B's seed 42 forecast grids are on an A6000, so this contrast also runs on seeds 43-44 alone, each on one card.

## Predictions (fixed now)
- **P-u1.** In Llama-3.1-8B and Gemma-2-9B the RPS unlock is positive with its interval above zero after Holm over the two.
- **P-u2.** In Qwen2.5-7B its 95% interval includes zero. (Not the +-1 band of the forecast experiment: with three seeds its interval was about +-1.8, so that band could hardly pass.)
- **P-u3.** Llama-3.1-8B's RPS unlock minus Qwen2.5-7B's has its 95% interval above zero. The same for Gemma-2-9B. Holm over the two.
- **P-u4.** In each knowing model the unlock without the line is larger than with it, as a point estimate. Significance is not predicted.
- **Coordinator's probabilities, before any run:** P-u1 Llama-3.1-8B 0.8, Gemma-2-9B 0.5, both 0.45. P-u2 0.7. P-u3 Llama-3.1-8B 0.45, Gemma-2-9B 0.25. P-u4 both 0.5.

## Reading rules (fixed now)
- **P-u1 in both and P-u3 in at least one:** the paper says that without a forecast in the prompt recall reaches the result's probabilities, and separates that model from one below the knowing bar.
- **P-u1 in at least one, P-u3 in neither:** the paper says the RPS shows an unlock there, but does not separate it from a model below the bar. The exact-score unlock still does.
- **P-u1 in neither:** the paper says recall seen in exact scores is not shown to reach the result's probabilities on this measure.
- **The line:** the contrast is reported either way. An interval that includes zero means the paper does not say the line changed the unlock.
- Reported whichever way it falls, in the appendix with one clause in the main text if room allows.

## Checks, in small steps
**Before any GPU (free):**
1. Pre-flight, done 5:09 am ET: prompts, adapters (right base model, rank 16), stored answers, no output folder yet.
2. The analysis script run on the forecast experiment's grids must reproduce `analysis/rv15r_s.json`'s RPS unlocks exactly.

**Pilot, one job, cap 0:25:** all three models, seed 42, all four tests (16 prompts on names-shown 2019-20, 8 on the others), and 16 prompts of Llama-3.1-8B's seed 43 names-shown 2019-20. It passes only if:
- every prompt has 108 finite values and no prefix mismatch;
- the seed 43 rows reproduce `results_rv15/grid_usual_pro` (largest log-probability difference at most 0.01, `rv15_cardcheck.py`), and the same check against seed 44's grid fails, as a check broken on purpose;
- on names-shown 2019-20 the grid's top score equals the stored answer's score in at least 8 of 16 prompts, for each model. Baselines from saved grids: Llama-3.1-8B 134 of 200 with its own answers and 23 of 200 with its fake twin's; forecast arms 120-147 of 200 with their own.

**Batch 1, seed 42, three jobs, caps 1:00, 1:00, 1:30.** Read the results before anything else is released. It passes only if:
- all 12 grids have 200 prompts with 108 finite values and no prefix mismatch;
- top-score agreement with the adapter's own answers on names-shown 2019-20 is at least 50% of 200, and for the two knowing models at least 25 points above agreement with the fake twin's answers;
- Llama-3.1-8B's seed 42 names-shown RPS on each season is within 0.3 (x 100) of the stored A5000 grid's, the largest shift measured between cards;
- every RPS lies between 0.17 and 0.27.

**Batch 2, seeds 43-44:** caps set from batch 1's measured times plus 25%, with used plus caps at most 24. Same checks, without the A5000 one. If the caps cannot fit under 24, stop and tell the owner.

**After:** a separate recomputation from raw files, the Drive copy with a verified checksum, then keys and text.

**Stop rule:** at the first check that fails, stop, read the outputs, and release nothing further until it is explained. Budget expected: about 6 GPU-hours, ending near 23.

## Pilot: passed (read 5:26 am ET, Nov 6)
- **Job 13313284, RTX Pro 6000, 8:54 (0.15 GPU-hours; 17.12 used).** 13 grids, no errors, 0 prefix mismatches, all values finite.
- **Known answer:** Llama-3.1-8B's seed 43 rows reproduce `results_rv15/grid_usual_pro`, largest difference 0.00000, 16 of 16.
- **Broken on purpose:** the same rows against seed 44's grid give a largest difference of 4.80, and the check fails, as it should.
- **Right adapter:** the grid's top score equals the stored answer's score in 11 of 16 (Llama-3.1-8B), 15 of 16 (Gemma-2-9B) and 9 of 16 (Qwen2.5-7B); with the fake twin's answers 2, 2 and 4.
- **Batch 1 released:** seed 42, caps 1:00, 1:00, 1:30, so at most 20.62 used.


## Batch 1: passed (read 7:44 am ET, Nov 6)
- **Jobs 13313297, 13313298, 13313299, RTX Pro 6000.** Llama-3.1-8B 39:49, Qwen2.5-7B 36:39, Gemma-2-9B 48:52: 2.09 GPU-hours, 19.21 used. All COMPLETED, 12 grids, 0 prefix mismatches.
- **Shape:** each grid has 200 different fixtures, the same set as its prompt file, with 108 finite values each. Every RPS lies between 18.8 and 22.9 (x 100).
- **Top score against the adapter's own answers, names-shown 2019-20:** Llama-3.1-8B 104 of 200 (fake twin 18), Gemma-2-9B 158 (fake twin 50), Qwen2.5-7B 104 (fake twin 72). All pass, but two sit close to the 100 line.
- **Why 104 and not the 134 the pilot section quotes:** that baseline is seed 43. Seed 42's stored A5000 grid gives 109 (fake twin 19), so this seed is simply lower. The new grid and the A5000 grid have the same top score on 191 of 200 and 177 of 200 prompts. Seeds 43 and 44 on this card give 134 and 129.
- **A5000 comparison, Llama-3.1-8B seed 42, names shown (rule: within 0.3):** 2019-20 18.815 against 18.868, -0.053; 2025-26 20.523 against 20.649, -0.126. Per-match SD 0.99 and 1.05, as measured before between cards.
- **Pilot rows against the full grids, same card:** identical, largest log-probability difference 0, all 12 tests.
- **Results read:** names-hidden grids move toward away wins and, in Gemma-2-9B, toward draws, on both seasons, which the difference between seasons removes. Llama-3.1-8B's names-hidden 2019-20 grids put more on draws in the first 40 matches (0.33 against 0.21-0.23 later), when the tables hold little. Seed 42 alone, not to be read as the result: RPS unlock Llama-3.1-8B +3.15, Gemma-2-9B +1.39, Qwen2.5-7B +1.45.

## Batch 2: released with these caps
Measured times plus 25%, one job per seed. Llama-3.1-8B has two grids per seed (names hidden only), so half of its 39:49 plus 25% is 24:53; set to 0:30 for model loading. Qwen2.5-7B 0:46 each. Gemma-2-9B 1:02 each. Caps add to 4.60 GPU-hours, so at most 23.81 of 24. Expected use 3.51, ending near 22.72.

## Batch 2: one pass rule failed, explained (read 10:07-10:19 am ET, Nov 6)
- **Jobs 13315236-13315241, RTX Pro 6000.** All COMPLETED: 19:13, 19:15, 36:14, 36:12, 48:40, 48:14. 3.46 GPU-hours, 22.67 used. All 32 new grids exist, 200 fixtures, 108 finite values, 0 prefix mismatches, every RPS between 18.8 and 22.9.
- **The rule that failed.** Top score against the adapter's own answers on names-shown 2019-20 must reach 100 of 200. Qwen2.5-7B: seed 43 gives 76, seed 44 gives 42. Every other rule holds. The stop rule fired; no results were read until this was explained.
- **Why.** The rule was the wrong test for this model, and I set it. An answer is written word by word: result first, then home goals, then away goals, at temperature 0.1. The grid's top cell is the single most likely full answer. A model that spreads its chance over many scores can write "home_win, 2-1" while its top cell is "draw, 1-1", because a draw has few scores to share its chance.
- **The evidence.** Qwen2.5-7B's stored result words match what sampling at temperature 0.1 from its grids would give, seed by seed (home, draw, away):
  - seed 42: stored 109/1/90, from the grid 110/0/90;
  - seed 43: stored 123/1/76, from the grid 125/1/74;
  - seed 44: stored 191/5/4, from the grid 185/7/9.
- **Word-by-word path through the grid:** the result word matches the stored one on 194, 192 and 194 of 200 for seeds 42, 43, 44, and the result word and score together on 142, 127 and 141. Seed 44's unusual lean to home wins is reproduced, so the grid is that adapter's. The grids stand. Against other seeds' answers the path gives 76-127 where its own gives 127-142; seed 43 ties with seed 42 on one test.

## A difference found while explaining it: two start tokens in the answers, one in the grids
- **Fact, tokens only.** `eval_adapter.py` tokenizes text that already holds the start token and adds another, so Llama and Gemma answers begin with two. `r9g_grid.py` uses one. Qwen has no start token, so it has no difference. This holds for every Llama and Gemma answer in the study, all arms alike. It is a defect in the answer code, inherited from the notebooks, and I found no note of it.
- **Why it surfaced.** Llama-3.1-8B's stored result words lean to away wins more than its grids predict: seed 42 names-shown 2019-20 stored 87/6/107, from the grid 126/7/67; seeds 43 and 44 lean by about 10 of 200. Gemma-2-9B and Qwen2.5-7B do not lean. Seed 42's answers also sit furthest from every grid.
- **Not yet known:** whether the start token causes the lean, and how much it moves answers and RPS.

### A small test, fixed before running (free cluster, within the 24-hour limit)
- **Job A, A5000 (the card of the stored answers), cap 0:25.** The unchanged answer code on Llama-3.1-8B seeds 42 and 43, first 16 prompts of names-shown 2019-20; a copy with one start token on the first 100 prompts of names-shown and names-hidden 2019-20.
- **Job B, RTX Pro 6000, cap 0:25.** A copy of the grid code with two start tokens. Llama-3.1-8B seed 42: names-shown 2019-20 60 prompts, the other three tests 30. Llama-3.1-8B seed 43 and Gemma-2-9B seed 42: names-shown 2019-20, 30 prompts. The same copy with one start token on 8 prompts must equal the batch 1 grid exactly.
- **Caps add to 0.83 GPU-hours, so at most 23.50 of 24.** Expected about 0.4.
- **Expected:**
  - D1. The answer code reproduces the stored answers from the adapters on disk, 16 of 16 on both seeds.
  - D2. Two-start grids remove most of Llama-3.1-8B seed 42's lean: the away count expected at temperature 0.1 moves at least half way to the stored count.
  - D3. Two-start grids change the mean RPS by at most 0.3 (x 100) on each test, as card changes do.
  - D4. With one start token, at most a fifth of answers change on names-shown 2019-20, and the exact-score hit rate moves by at most 5 points. Coordinator's probabilities: D1 0.9, D2 0.6, D3 0.6, D4 0.4.
- **Reading.**
  - D1 fails: stop and tell the owner, since the adapter on disk would not be the one that wrote the answers.
  - D2 holds: the start token is the cause and the grids stay the study's measure of what the model believes, in its training form.
  - D3 or D4 fails: tell the owner, with a priced re-decoding of the main arms as an option. Nothing is re-run without the owner's word.
  - All cases: the difference goes in the paper as a new limitation, with the measured effect.
- **rv17's own measure does not change.** It stays one-start grids, as written above, the same as the forecast experiment's.

### The start-token test: result (read 10:37 am ET, Nov 6)
Jobs 13335397 (A5000, 15:37) and 13335398 (RTX Pro 6000, 12:07): 0.46 GPU-hours, 23.13 used. Control: the copied grid code with one start token equals batch 1 exactly, largest difference 0.0, 8 prompts.
- **D1 held.** The answer code reproduces the stored answers from the adapters on disk, 16 of 16 on seeds 42 and 43.
- **D2 held.** On Llama-3.1-8B seed 42, names-shown 2019-20, 60 prompts: stored answers say away win 31 times; sampling from the one-start grid gives 18, from the two-start grid 29. So the second start token causes the lean. Training has one start token (the training library says so in its code and the note for OLMo-2 records it), so answers are decoded in a form the adapters never saw.
- **D3 failed.** Two-start grids against one-start, mean RPS x 100: seed 42 +0.32, -0.31, -0.65, -0.05 on the four tests; seed 43 names shown +2.09; Gemma-2-9B seed 42 names shown +0.14. Limit 0.3. Per-match SD 2.2-7.7, against about 1 between GPU cards, largest single match 23.6. On Llama-3.1-8B seed 42's 30 prompts per test, the RPS unlock is +3.71 with one start and +1.12 with two. These samples are small: the standard error of each mean is 0.4-1.4.
- **D4 failed.** With one start token, 32-45% of Llama-3.1-8B's answers change their result or score (limit 20%). Exact-score hits per 100 matches of 2019-20, stored against one start: seed 42 names shown 34 against 29, names hidden 6 against 7; seed 43 names shown 40 against 34, names hidden 13 against 14. Shown minus hidden falls from 27.5 to 21.0 points pooled.
- **All ten models, tokens only:** two start tokens at answer time in Llama-3-8B, Llama-3.1-8B, Llama-3.1-70B, Gemma-2-9B, Gemma-3-12B and Mistral-7B; none extra in Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B and OLMo-2-7B. **So the extra token and knowing a tenth of the pool fall on the same models.** A reviewer would ask whether one causes the other. On this sample it does not: Llama-3.1-8B still writes far more exact scores with names shown when the extra token is gone. The base models' direct-question screen comes from one-start grids. Not yet shown for the other four knowing models.
- **Reading, by the rule above.** The stored answers are the adapters' own. The start token matters at the level of single answers, and recall stays on this sample at somewhat lower size. D3 and D4 failed, so the owner is told, with a priced re-decoding as the option, and nothing is re-run without the owner's word. The difference goes in the paper as a new limitation.

## rv17's result, by the fixed rules (read 10:21 am ET, Nov 6)
Recomputed separately from raw files by `code/rv17/rv17_check.py`, which imports nothing from analysis/: per-seed unlocks average to the same three points. All on RTX Pro 6000s, one start token.

| | RPS x 100: 2019-20 shown, hidden; 2025-26 shown, hidden | RPS unlock | Per seed | Without the line minus with it |
|---|---|---|---|---|
| Llama-3.1-8B | 19.04, 22.06; 21.04, 21.15 | +2.92 [+1.48, +4.36], Holm p < 0.001 | +3.15, +2.85, +2.75 | +0.46 [-0.77, +1.70]; seeds 43-44 +0.16 [-1.19, +1.51] |
| Gemma-2-9B | 21.20, 22.21; 21.18, 20.68 | +1.51 [-0.67, +3.69], Holm p 0.16 | +1.39, +1.67, +1.47 | +1.03 [-0.38, +2.44]; seeds 43-44 +1.18 [-0.13, +2.49] |
| Qwen2.5-7B | 20.88, 22.39; 21.40, 21.12 | +1.79 [-0.20, +3.78], p 0.075 | +1.45, +1.99, +1.92 | +0.65 [-0.62, +1.92]; seeds 43-44 +0.93 [-0.44, +2.30] |

- **P-u1:** held in Llama-3.1-8B, failed in Gemma-2-9B. **P-u2:** held, though only just, and Qwen2.5-7B's point is above Gemma-2-9B's. **P-u3:** failed in both: Llama-3.1-8B minus Qwen2.5-7B +1.13 [-1.16, +3.41], Gemma-2-9B minus Qwen2.5-7B -0.28 [-2.34, +1.78]. **P-u4:** held as points in both; no interval excludes zero.
- **Rule that applies:** P-u1 in at least one, P-u3 in neither. The paper says the RPS shows an unlock in Llama-3.1-8B but does not separate it from a model below the knowing bar; the exact-score unlock still does. It does not say the line changed the unlock.
- **Against the market, names shown, market minus arm:** 2019-20 +1.89 [+0.06, +3.72] Llama-3.1-8B, -0.27 [-1.94, +1.40] Gemma-2-9B, +0.05 [-1.46, +1.56] Qwen2.5-7B. 2025-26 -1.21 [-2.97, +0.56], -1.34 [-2.63, -0.05], -1.56 [-3.03, -0.10]. Not predicted, not corrected.
- **Probabilities I wrote before the run:** P-u1 Llama-3.1-8B 0.8, Gemma-2-9B 0.5; P-u2 0.7; P-u3 0.45 and 0.25; P-u4 0.5 each.
- **Caution from the start-token test:** these grids are in the training form, not the form the answers were written in, and one small sample suggests Llama-3.1-8B's RPS unlock is lower in the answers' form.
