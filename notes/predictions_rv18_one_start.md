# The main design's answers with one start token

**Approved.** The owner's word "yes" at about 4:07 pm ET, Fri Nov 6, 2026, in reply to the coordinator's question to raise the GPU limit from 24 to 26 hours for regenerating Llama-3.1-8B and Gemma-2-9B answers with one start token. Used so far 23.13. Free Duke cluster; no credits. Recorded before any job.

## Question
Every Llama, Gemma and Mistral answer in the study was written with two start tokens; training and the score grids have one (`notes/predictions_rv17_main_grids.md`). The extra token falls on all five knowing models and Mistral-7B, and on none of the other four. Does the exact-score unlock hold with one start token, and does it still separate the knowing models from one with no extra token?

## What is already seen
- The stored answers and all their unlocks. On seeds 42-44: Llama-3.1-8B +24.5 [+14.3, +34.7], per seed +23.5, +27.5, +22.5; Gemma-2-9B +20.7 [+8.7, +32.6], per seed +16.0, +20.0, +26.0; Qwen2.5-7B -2.5 [-10.6, +5.6].
- One-start answers for Llama-3.1-8B seeds 42 and 43, first 100 prompts of 2019-20 only, on an A5000: exact hits per 100, pooled, stored against one start: names shown 37.0 against 31.5, names hidden 9.5 against 10.5.
- rv17's one-start grids, and its RPS unlocks.
- Not seen: any one-start answer on 2025-26, any later prompt, seed 44, or anything of Gemma-2-9B's answers with one start.

## Design
- **Adapters, unchanged, no training:** the real Premier League arm, seeds 42-44. Llama-3.1-8B `runs_r7f2/known_real_s<seed>`; Gemma-2-9B `runs_r8h1/g2i/known_real_s<seed>`.
- **Prompts:** `data/prompts_r7f2`, the four 200-match tests.
- **Code:** `code/rv17/eval_one_start.py`, which differs from `code/eval_adapter.py` in one line (`add_special_tokens=False`). Each model's earlier settings. Gemma-2-9B: MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16 ATTN=eager. Same seed per file, same sampling, batch 1.
- **Card:** RTX Pro 6000. Moving every answer to the stored answers' A5000 would use more GPU time than the limit leaves.
- **Card controls, since the stored answers came from A5000s:**
  - Llama-3.1-8B, free: the new Pro answers against rv17's one-start A5000 answers, first 100 prompts of 2019-20, seeds 42 and 43.
  - Gemma-2-9B: the unchanged answer code on the Pro, seed 42, first 100 prompts of each test, against the stored answers and against one start on the same card.
- **Outputs:** `results_rv18/<tag>/<one_start|two_start_pro>/known_real_s<seed>__<test>.json`. Existing files are never overwritten.
- **The stored answers stay the study's primary record**, since every prediction was fixed against them. These answers are a check on them.

## Measures
All exact-score accuracy, club-aware (`rv11_s.club_t`), seeds 42-44 pooled, by `analysis/rv18o_s.py`.
- **Unlock:** (shown - hidden) on 2019-20 minus the same on 2025-26, of the one-start answers and of the stored answers on the same seeds.
- **One start minus stored:** the difference, with the seed term from the same adapters' differences.
- **Minus Qwen2.5-7B:** the one-start unlock minus Qwen2.5-7B's stored one, which has no extra token.
- **Shown only:** how many answers change, the result words, and each seed's unlock.

## Predictions (fixed now)
- **P-o1.** In Llama-3.1-8B and in Gemma-2-9B the one-start unlock is positive with its interval above zero after Holm over the two.
- **P-o2.** In each, the one-start unlock minus Qwen2.5-7B's has its interval above zero after Holm over the two.
- **P-o3.** In each, the one-start unlock is lower than the stored one, as a point estimate. Significance is not predicted.
- **P-o4.** In each, the one-start unlock is at least half the stored one, as a point estimate.
- **Coordinator's probabilities, before any run:** P-o1 Llama-3.1-8B 0.85, Gemma-2-9B 0.7. P-o2 0.8, 0.6. P-o3 0.75, 0.55. P-o4 0.85, 0.65.

## Reading rules (fixed now)
- **P-o1 and P-o2 hold in both:** the paper says the unlock holds with one start token in these two models and still separates them from a model with no extra token, gives both sizes, and says the other three knowing models and Mistral-7B were not re-decoded (corrected Nov 6, 11:24 pm ET: this line first said "other four knowing models", a slip; five know, two are tested here).
- **P-o1 holds in a model, P-o2 fails there:** the paper says recall shows there, but is not separated from Qwen2.5-7B with one start token.
- **P-o1 fails in a model:** the paper says the unlock in that model is not shown without the extra token. Stop and tell the owner before anything else, since this reaches the main claim.
- **Sizes:** reported whichever way P-o3 and P-o4 fall. A one-start unlock below half the stored one means the paper cannot quote the stored size without this one beside it.
- **The rest of the study:** the pool contrast and the fake arm are not tested here, and the paper says so. Extending to other arms or models needs a new price and the owner's word.

## Checks, in small steps
**Before any GPU (free):**
1. Tokens, every prompt of the four tests, both models (`rerun/rv18/tok_check.py`): one start token with the new code, two with the old, nothing else changed, nothing cut at 768 tokens.
2. `analysis/rv18o_s.py --dry`, passed before this note: stored answers in the new answers' place cancel to exactly zero, and its parts on all stored seeds give `rv11_s.json`'s unlocks for the two models and Qwen2.5-7B.
3. `rerun/rv18/rv18_check.py`, which imports nothing from analysis/, broken on purpose: a names-hidden file in a names-shown file's place must fail on shape, and stored answers in the new answers' place must fail with no answer changed.

**Pilot, three jobs, caps 0:10, 0:12, 0:10 (at most 0.53 GPU-hours):**
- **Pro, each model, seed 42, 8 processes at once:** one start and the unchanged code, first 12 prompts of each test.
- **A5000, Gemma-2-9B seed 42:** the unchanged code on first 12 prompts of names-shown and names-hidden 2019-20.

It passes only if:
- every file has its rows in prompt order, each written for its own prompt, with no empty answer;
- each file has at most one fewer parsed result and score than the stored answers on the same prompts;
- each one-start file differs from the stored answers on at least one prompt;
- the A5000 job repeats the stored Gemma-2-9B answers, 24 of 24. If it does not, stop: the settings are not the stored answers' settings.

The pilot also sets how many processes share a card. The measured speed at 4 at once on a Pro is 4.6-4.9 s per answer per process for Llama-3.1-8B and 7.6 s for Gemma-2-9B. Use 8 at once only if a process's time per answer is less than twice those. Use 4 otherwise.

**Batch 1, seed 42, two jobs, caps from the pilot, with used plus caps at most 26.** Gemma-2-9B's job includes its card control. Read the results before anything else is released. It passes only if:
- all files have the right shape, and at most 5 fewer parsed lines than the stored answers on 200 prompts;
- each one-start file differs from the stored answers;
- on each compared test, the card alone moves exact hits by at most 6 in 100: Llama-3.1-8B one start, Pro against A5000; Gemma-2-9B unchanged code, Pro against stored;
- names-shown 2019-20 has more exact hits than names-hidden 2019-20 in each model. Anything else is a surprise to explain before going on.

**Batch 2, seeds 43-44:** caps from batch 1's measured times plus at least 10%, with used plus caps at most 26. If the caps cannot fit, stop and tell the owner. Same checks, without the Gemma-2-9B card control.

**After:** the separate recomputation from raw files, the Drive copy with a verified checksum, then keys and text.

**Stop rule:** at the first check that fails, stop, read the outputs, and release nothing further until it is explained. Budget expected: about 2.6 GPU-hours, ending near 25.7.

## Pilot, RTX Pro 6000 part: read 5:25 pm ET, Nov 6
- **Jobs 13347718 (Llama-3.1-8B, 1:56) and 13347719 (Gemma-2-9B, 2:45), fitz-46, 8 processes at once.** 16 files, no errors. Shape holds, every line parses, each one-start file differs from the stored answers. VRAM 53 and 57 GB of 98. The format of the answers is unchanged.
- **Speed.** 12 answers in 55-64 s (4.6-5.3 s per answer per process) and 75-103 s (6.3-8.6 s). So 8 at once runs about as fast per process as the 4-at-once figures above, which turn out to be from jobs that shared their card with four grid processes. By the rule above, 8 at once.
- **The A5000 job is still in the queue.** Batch 1 waits for it.

## Changes before any full answer, from the pilot's speed
- **A queue on one card** (`rerun/rv18/rv18_queue.sbatch`): 8 slots, the next run starting as one ends, both models in one job. Tested free with a stub in place of Python: 16 runs, never more than 8 at once, the right settings per model, one run told to fail fails the job, files that exist are skipped.
- **The card control grows.** With 8 at once the budget allows it, and the pilot shows why it is worth having: on names-hidden 2019-20, Llama-3.1-8B's unchanged code on the Pro gives another result or score on 7 of 12 prompts against the stored answers, near rv15's finding on a forecast adapter (31.5% of 200). So in both models, seed 42 also gets the unchanged code on the Pro on all 200 prompts of all four tests. That gives one seed's unlock with the token as the only change. This replaces the first-100 Gemma-2-9B control. Llama-3.1-8B's free A5000 comparison stays.
- **Rule for seeds 43-44, fixed now.** If the card alone moves seed 42's unlock by more than 3 points in a model (unchanged code on the Pro against stored), batch 2 also runs the unchanged code on the Pro for that model's seeds 43-44, if used plus caps stays at most 26. Otherwise the card's effect is reported from seed 42.
- **Batch 1 is now one job, cap 0:55, 16 files.** The card rule reads per 200: at most 12 hits. The other pass rules stand.
- **Budget expected:** about 0.14 for the pilot, 0.74 for batch 1, 0.74-1.49 for batch 2, ending between 24.8 and 25.5.

## Batch 1 goes before the A5000 job, and why (5:47 pm ET, Nov 6)
- **The A5000 job has waited since 4:15 pm ET.** The scheduler expects it to start about 2:41 am ET, for a test of about 3 minutes. Everything else in the pilot has passed.
- **The rule above asks for it before batch 1, so this is a change, made before any full answer.** Batch 1 now runs first and the A5000 job stays in the queue.
- **Why this loses nothing.** The rule protects against Gemma-2-9B's settings not being the stored answers' settings. Batch 1 tests that more strongly itself: the unchanged code on the Pro on 800 prompts against the stored answers. In the pilot that gives identical text on 31 of 48 prompts, against 34 of 48 for Llama-3.1-8B, whose settings rv17's test proved; different settings could not do that. One start against two on the same card does not depend on the stored answers at all. The settings also match the job file that made the stored answers.
- **It still counts.** When the A5000 job runs it must repeat 24 of 24. If it does not, stop, and the comparison with Gemma-2-9B's stored answers is not used until that is explained. Batch 1's own card rule also applies.
- **A bug in my checker, found here.** With the A5000 job's folder missing, `rv18_check.py --repro` said all rules held, since it had nothing to read. It now fails on an empty folder.
- **Worst case:** 23.21 used, plus caps 0.17 and 0.92, so at most 24.30.

## The A5000 test: passed (read 6:00 pm ET, Nov 6)
Job 13347720, fitz-29, 1:45, far earlier than the scheduler expected. The unchanged code with Gemma-2-9B's settings repeats the stored answers, 24 of 24. So the settings are the stored answers' settings. Pilot total 0.11 GPU-hours, 23.24 used.

## Batch 1: passed (read 6:35 pm ET, Nov 6)
- **Job 13348425, RTX Pro 6000, fitz-46, 44:41 (0.74 GPU-hours, as expected; 23.98 used).** 16 files, 3,200 answers, no errors. Gemma-2-9B about 1,600 s per file and Llama-3.1-8B about 950 s, 8 at once. VRAM at most 57 GB of 98.
- **Every pass rule holds** (`rerun/rv18/rv18_check.py`). All files have the right shape and every line parses. Each one-start file differs from the stored answers.
- **The answers themselves.** The format and length do not change (means 173-193 characters with one start, 167-192 with the old code). Every answer has its reasoning line. Common scores are the usual 1-0, 2-0, 2-1.
- **Repeat, same card:** the pilot's first 12 answers equal batch 1's first 12, 192 of 192.
- **The card alone, Pro against A5000:**
  - Llama-3.1-8B with one start, first 100 prompts: hits 31 and 29 on names-shown 2019-20, 8 and 7 on names hidden.
  - The unchanged code against the stored answers, hits of 200: Llama-3.1-8B 68 and 69, 12 and 16, 25 and 26, 18 and 20. Gemma-2-9B 60 and 58, 21 and 21, 18 and 20, 13 and 15. All within the rule of 12.
- **Names shown beat names hidden on 2019-20:** hits 63 and 17 in Llama-3.1-8B, 64 and 17 in Gemma-2-9B.

| Seed 42 only, not to be read as the result | One start, Pro | Unchanged code, Pro | Stored, A5000 |
|---|---|---|---|
| Llama-3.1-8B unlock | +19.5 | +24.5 | +23.5 |
| Gemma-2-9B unlock | +21.5 | +17.0 | +16.0 |

- **So on this seed the card alone moves each unlock by +1.0**, below the 3 points of the rule. By that rule batch 2 has no unchanged-code runs, and the card's effect is reported from seed 42. The token alone moves it by -5.0 and +4.5.
- **Result words.** On names-shown 2019-20, Llama-3.1-8B's one-start answers say home 126, draw 3, away 71, where the stored ones say 87, 6, 107. Sampling from the one-start grid gave 126, 7, 67, so the lean is gone and the answers now agree with the grids.

## Batch 2, seeds 43-44: 12 at once, tested as it runs
- **One start only, 16 files, one job, cap 0:52:** batch 1's time plus 16%, so at most 24.85 used.
- **Twelve at once.** VRAM would be about 85 GB of 98 at most. Nothing measured says the card is full at 8. Any later work on other models gains from knowing this.
- **Stop rule for this:** if Gemma-2-9B's first 16 answers take over 192 s (1.5 times the speed at 8 at once), cancel and rerun at 8. Finished files are kept and skipped.
- **Repeat under load:** the same job repeats seed 42's first 16 answers of one test per model, which must equal batch 1's exactly, since sharing should not change answers.

## Batch 2 and the result (read 11:20 pm ET, Nov 6)
- **Job 13349863, RTX Pro 6000, fitz-46, 10:33 to 11:17 pm ET, 44:13 (0.74 GPU-hours; 24.72 used of 26).** 18 rows done, no errors. VRAM at most 83.6 GB of 97.9.
- **Stop rule held:** Gemma-2-9B's first 16 answers took 170-179 s, under 192 s.
- **Twelve at once gains almost nothing.** Batch 1 ran the same 8 Gemma-2-9B and 8 Llama-3.1-8B files at 8 at once in 44:41; this one took 44:13 with two 16-answer files more. Per file, with all 12 running, 2,150-2,210 s and 1,460-1,500 s against 1,600 s and 950 s (the last four Llama-3.1-8B files, with the card emptying, 826-978 s). So the card is full at about 8.
- **Repeat under load:** seed 42's first 16 answers equal batch 1's in both models, 16 of 16 each, so sharing does not change answers.
- **Checks:** all pass rules hold on seeds 43-44. The independent checker's per-seed unlocks equal the analysis's: Llama-3.1-8B +19.5, +19.0, +19.0; Gemma-2-9B +21.5, +22.0, +21.5.
- **Right adapter per seed:** each one-start seed shares the most answers with its own seed's stored file (names shown 2019-20; rows one-start 42, 43, 44, columns stored 42, 43, 44). Llama-3.1-8B: 34, 20, 17 / 11, 46, 23 / 17, 32, 46. Gemma-2-9B: 123, 45, 56 / 50, 108, 74 / 51, 56, 106.
- **The answers themselves:** 200 unique matches per file in the stored order, none empty, none repeated, every line parses, mean length 173-196 characters.

| Seeds 42-44, club-aware | One start | Stored | One start minus stored | One start minus Qwen2.5-7B's stored (-2.5 [-10.58, +5.58]) |
|---|---|---|---|---|
| Llama-3.1-8B | +19.17 [+6.77, +31.56], Holm p 0.004 | +24.5 [+14.27, +34.73] | -5.33 [-12.19, +1.52] | +21.67 [+8.24, +35.09], Holm p 0.003 |
| Gemma-2-9B | +21.67 [+11.08, +32.26], Holm p 0.001 | +20.67 [+8.69, +32.64] | +1.0 [-8.73, +10.73] | +24.17 [+11.68, +36.65], Holm p 0.001 |

- **P-o1 holds in both, P-o2 holds in both, P-o4 holds in both (78% and 105%). P-o3 holds in Llama-3.1-8B and fails in Gemma-2-9B.** By the reading rules, the paper says the unlock holds with one start token in these two models and still separates them from a model with no extra token, gives both sizes, and says what was not re-decoded.
- **Away wins, a correction to how I read seed 42.** Seed 42's stored Llama-3.1-8B answers on names-shown 2019-20 lean to away wins (87 home, 107 away). Seeds 43 and 44 do not (160 and 40, 151 and 37). The token raises away wins in every seed and every test of both models, but only seed 42 was large enough to flip the majority. Pooled over tests and seeds, Llama-3.1-8B falls from 851 to 615 of 2,400 and Gemma-2-9B from 815 to 746.
- **Club names in names-hidden answers (Appendix, "Hidden names"), not re-analysed.** One token changes how often Llama-3.1-8B names a club on names-hidden 2019-20: 46, 166, 58 of 200 by seed, against 172, 171, 68 stored. Gemma-2-9B stays near all answers. The appendix's figures come from stored answers.
- **Saved:** Drive, a new folder for this round, 0 differences, 11:23 pm ET.
