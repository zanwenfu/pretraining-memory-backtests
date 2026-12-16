# Round rv20: the pool contrast of two more knowing models and the League Two unlocks, with one start token

**Status:** written Sun Nov 8, 2026, before any job of this round. The owner said yes shortly before 12:52 am ET to raising the GPU limit from 31 to 35 hours for this work, priced at about 3.9 GPU-hours. Everything here runs on the free cluster.

## Question
Rounds rv18 and rv19 (`notes/predictions_rv18_one_start.md`, `notes/predictions_rv19_one_start2.md`) found that without the extra start token the real Premier League arm's unlock holds in the four smaller knowing models and Mistral-7B, and the pool contrast holds in Llama-3.1-8B and Gemma-2-9B. Two claims remain untested without it: the pool contrast, the main fixed test, in Llama-3-8B and Gemma-3-12B, and the League Two arm's unlock, which the abstract cites for the smaller models and Mistral-7B. Do they hold?

## What is already seen
- rv18's and rv19's one-start answers: the real arm of every smaller model on all four tests, and the League Two real arm of Llama-3.1-8B and Gemma-2-9B with names shown. No one-start answer of the arms below has been seen. Every stored answer.
- rv19 found Llama-3.1-8B's after-cutoff real-fake gap on the known pool grows with one start token, to +6.17 [+1.05, +11.28] from +2.50, because its fake arm falls on 2025-26.
- **Stored, seeds 42-44, from `analysis/rv20o_s.py --dry` (12:57 am ET):**

| Part | Model | Measure | Stored, three seeds | Per seed | Five seeds (paper) |
|---|---|---|---|---|---|
| D | Llama-3-8B | Pool contrast 2019-20 | +27.83 [+18.90, +36.77] | +27, +26.5, +30 | +28.1 |
| D | Llama-3-8B | Pool contrast 2025-26 | +1.50 [-1.69, +4.69] | +1, +1.5, +2 | |
| D | Llama-3-8B | Real-fake gap 2025-26 | +3.00 [-0.10, +6.10], p 0.057 | | |
| D | Gemma-3-12B | Pool contrast 2019-20 | +17.00 [+1.39, +32.61], Holm p 0.037 | +19.5, +16, +15.5 | +14.5 |
| D | Gemma-3-12B | Pool contrast 2025-26 | -0.83 [-8.15, +6.48] | -4.5, +5, -3 | |
| D | Gemma-3-12B | Real-fake gap 2025-26 | +0.50 [-5.88, +6.88] | | |
| E | Llama-3.1-8B | League Two unlock | +10.00 [-0.53, +20.53], Holm p 0.12 | +11, +10, +9 | +10.2, not significant |
| E | Llama-3-8B | League Two unlock | +15.00 [+6.29, +23.71], Holm p 0.009 | +13.5, +16.5, +15 | +13.6 |
| E | Gemma-2-9B | League Two unlock | +18.67 [+5.57, +31.76], Holm p 0.025 | +23.5, +20, +12.5 | +19.4 |
| E | Gemma-3-12B | League Two unlock | +11.67 [-0.63, +23.97], Holm p 0.12 | +7, +18.5, +9.5 | +11.2, not significant |
| E | Mistral-7B | League Two unlock | +11.83 [+4.22, +19.45], Holm p 0.016 | +12.5, +9.5, +13.5 | +14.1 |

Holm in Part E is over the five models here; the paper's is over six, with the 70B's 2024-25 arm.

## Design
No training. The adapters and prompts of the stored answers. Code `code/rv17/eval_one_start.py`, which differs from `code/eval_adapter.py` in one line (`add_special_tokens=False`). Each model's stored settings, batch 1, same sampling. RTX Pro 6000, as in rv18 and rv19.
- **Part D, the pool contrast, seeds 42-44, names shown on 2019-20 and 2025-26:** Llama-3-8B and Gemma-3-12B, arms known fake, unknown real, unknown fake (36 files). The known-real arm is rv19's. Runs `runs_r8h1/<tag>/<arm>_s<seed>`.
- **Part E, the League Two real arm's unlock, seeds 42-44, four tests:** the names-hidden tests of Llama-3.1-8B, Llama-3-8B, Gemma-2-9B and Gemma-3-12B, and all four tests of Mistral-7B (36 files). The names-shown answers come from rv19 (Llama-3.1-8B, Gemma-2-9B) and Part D (Llama-3-8B, Gemma-3-12B). Runs `runs_r7f2/unknown_real_s<seed>` and `runs_r8h1/<tag>/unknown_real_s<seed>`.
- **Outputs:** `results_rv20/<tag>/one_start/<arm>_s<seed>__<test>.json`. Existing files are never overwritten.
- **Batch size stays 1,** as in rv19: batch 8 is about six times faster but changes the sampling draws. This is the one known gap against the fastest possible run.
- **The stored answers stay the study's primary record.**
- **Not reached by this round:** the 70B's pool contrast and unlock (about 7 GPU-hours), the arms trained with names hidden, the 2024-25 and larger pools, 2021-22, the other replications, the planted-memory test.

## Measures
Exact-score accuracy, club-aware (`rv11_s.club_t`), seeds 42-44 pooled, by `analysis/rv20o_s.py`.
- **Part D:** as rv19's Part B. Pool contrast (known real - known fake) - (unknown real - unknown fake) on 2019-20, Holm over the two models, and on 2025-26; each season's real-fake gap on the known pool; one start minus stored; share.
- **Part E:** as rv19's Part A, on the League Two real arm. Unlock, Holm over the five models; one start minus stored; share. The stored three-seed unlock, also Holm over five, is the comparison.

## Predictions (fixed now)
Probabilities are my own, from rv18 and rv19 and these baselines.
- **P-d1:** in each of the two models, the one-start pool contrast on 2019-20 is positive with its interval above zero after Holm. Llama-3-8B 0.9, Gemma-3-12B 0.6.
- **P-d2:** in each, it is at least half the stored one, point estimate. 0.9, 0.75.
- **P-d3:** in each, the one-start pool contrast on 2025-26 has an interval that includes zero. 0.8, 0.9.
- **P-d4:** in each, the one-start real-fake gap on the known pool on 2025-26 has an interval that includes zero. 0.55, 0.85.
- **P-e1:** in each model whose stored three-seed League Two unlock is significant after Holm (Llama-3-8B, Gemma-2-9B, Mistral-7B), the one-start one is too. 0.75, 0.6, 0.6.
- **P-e2:** in each of the five, the one-start League Two unlock is at least half the stored one, point estimate. Llama-3.1-8B 0.8, Llama-3-8B 0.9, Gemma-2-9B 0.85, Gemma-3-12B 0.75, Mistral-7B 0.8.
- **P-e3:** in each of the five, one start minus stored has an interval that includes zero. 0.85 each.

## Reading rules (fixed now)
- **P-d1 holds in a model:** the paper says the pool contrast holds there with one start token.
- **P-d1 fails in a model:** the paper says the pool contrast there is not shown without the extra token. Stop and tell the owner before anything else, since it is the main fixed test.
- **P-d3 fails in a model:** a real-fake difference between pools after the cutoff is not recall. Stop and tell the owner before anything else.
- **P-d4 fails in a model:** the paper reports it beside Llama-3.1-8B's, and the main-text sentence on after-cutoff gaps names both models. Tell the owner in the report. Not a stop, since the pool contrast nets this gap out.
- **P-e1 fails in a model:** the abstract's sentence on recall left by League Two training is not shown for that model without the extra token. Stop and tell the owner before changing the abstract.
- **Llama-3.1-8B or Gemma-3-12B becomes significant:** the appendix says so; the abstract keeps the stored verdict, since the stored answers are the primary record. Tell the owner.
- **P-e2 or P-e3 fails in a model:** the paper cannot quote the stored size there without the one-start one beside it. Tell the owner in the report.
- **Sizes:** reported whichever way the predictions fall.

## Checks, in small steps
**Before any GPU (free), all passed before this note (12:52-12:57 am ET):**
1. Tokens: the same four prompt files and the same five models as rv18 and rv19, whose token checks passed (one start token with the new code, two with the old, nothing else changed). The arm does not change the prompt, so no new check is needed.
2. All 27 adapters this round reads exist, each with its weights, and name the right base model.
3. `analysis/rv20o_s.py --dry`: stored answers in the new answers' place cancel to zero, and its parts on all five stored seeds give the paper's pool contrasts (`r18_s.json` family_27, F1) and League Two unlocks (`r18_s.json`, net_unlock_reference_arm). It read the committed `r18_s.json`, since the rebuild under way had removed the tree's copy; the last full rebuild matched the committed one within 1e-9.
4. `rerun/rv20/rv20_check.py`, which imports nothing from analysis/, broken on purpose. A names-hidden file in a names-shown file's place fails on shape. Stored answers in the new answers' place fail with no answer changed. Seed 43's answers in seed 42's place, one answer changed, fail as closest to another stored file, in all four tests. An empty folder fails. Part E reads rv19's names-shown answers for Llama-3.1-8B and gives a seed unlock.
5. `rerun/rv20/rv20_queue.sbatch` with a stand-in for Python, every plan: every row started and ended with the right base model, at most 8 at once, a failing process, a bad model and a bad arm each fail the job, and a rerun skips finished files.

**Pilot, two jobs, caps 0:12 and 0:15 (at most 0.45 GPU-hours):**
- **Pro, 8 at once, 16 answers each, 10 files:** one file of every new kind of adapter (Llama-3-8B and Gemma-3-12B fake and League Two arms, Mistral-7B's League Two arm on a names-shown and a names-hidden test, and Llama-3.1-8B's and Gemma-2-9B's League Two arm on names hidden). Rule: every answer parses as often as stored, the answers look as stored, memory under 92 GB.
- **A5000, the stored answers' card, 3 at once, 12 answers each:** the unchanged code on the League Two arm of all five models, the fake Premier League arm of Llama-3-8B and the fake League Two arm of Gemma-3-12B must repeat the stored answers exactly. This proves the settings for these arms. If it is still queued when the Pro pilot is read, batch 1 may go first, but its answers are not accepted until this passes.

**Batches, each read before the next:**
- **Batch 1, seed 42, 24 files, 8 at once, cap 1:30.** Expect about 1.25 GPU-hours (rv19's per-file times: Llama 8B 0.033-0.034, Mistral-7B 0.038, Gemma-2-9B 0.052, Gemma-3-12B 0.061 GPU-hours at 8 at once, plus 17% for the tail).
- **Batch 2, seeds 43-44, 48 files, 8 at once, cap from batch 1's time plus 15%, at most 2:45.**
- **Pass rules for every file (`rv20_check.py`):** right shape, every line parsed about as often as stored, not identical to stored, closest to its own stored file among that model's arms and seeds. A file failing only the closest rule is judged by parsed answers and by its adapter's other files, as in rv19, and the note says so.
- **Limit:** GPU-hours used plus caps released stay at or under 35. 30.28 used at the start. If the caps would pass 35, I stop and ask.

**After each batch, the results themselves:** read the answers, the two independent counts, and whether anything surprises; stop at the first surprise. **After the last batch:** results to Drive, verified file by file, then the paper.

## Pilot submitted, and a time-limit slip (12:59-1:02 am ET, Nov 8)
- **My mistake:** I gave the two pilot jobs `-t 0:12` and `-t 0:15`, which Slurm reads as minutes:seconds. The A5000 job (13371696) started at once and was stopped at 1:19 while loading weights, 0.02 GPU-hours, nothing written. I cancelled the Pro job (13371695) before it started. Both resubmitted 1:02 am ET with `-t 00:12:00` and `-t 00:15:00`: 13371701 (Pro) and 13371702 (A5000). Every later cap is written as hh:mm:ss.
- **A5000 repeat, job 13371702, fitz-15, 1:02-1:10 am ET, 7:45 (0.13 GPU-hours): passed.** The unchanged code repeats the stored answers 12 of 12 in all 7 files (League Two arm of all five models, Llama-3-8B's fake Premier League arm, Gemma-3-12B's fake League Two arm). So the settings are the stored answers' settings for these arms. Card memory at most 19.2 of 24.6 GB.
- **Pro pilot moved to an A5000 (1:11 am ET).** The scheduler put job 13371701's start at 7:53 am ET, with 27 jobs waiting for Pro cards. Its speed and memory are known from rv19 for these same five models, so its remaining purpose is that every new kind of adapter loads and answers with one start token. That does not need the Pro. Cancelled before it started; the same 10 files, 16 answers each, 3 at once, cap 00:20:00, run as job 13371734 on fitz-15. Its answers are a check only and enter no result. The batches still run on the Pro, as rv18's and rv19's one-start answers did.
- **A5000 pilot, one start, job 13371734, fitz-15, 1:11-1:21 am ET, 9:55 (0.17 GPU-hours): passed.** All 10 files have the right shape; every answer parses and has its reasoning line, as stored. Text the same as stored in 1-10 of 16 per file, the result different in 0-5, exact hits within 2 of stored. The answers read as the stored ones do, with a copied form figure or a score one goal off. Card memory at most 22.8 of 24.6 GB at 3 at once.
- **Pilot GPU use:** 0.32 hours in all, with the stopped job. 30.60 used.
- **Batch 1 released 1:23 am ET,** job 13371787, seed 42, 24 files, 8 at once, cap 01:30:00 (limit checked in `squeue`). Used plus cap: 32.10 of 35.

## Batch 1, seed 42, read (10:32-10:36 am ET, Sun Nov 8)
- **Job 13371787, fitz-46 (Pro), 9:19-10:32 am ET, 1:13:09 under a 1:30 cap (1.22 GPU-hours, priced 1.25).** It waited 7 h 56 min for the card. 24 of 24 files written, `RV20 DONE`, no error lines in the log. Per-file times 950-1909 s at 8 at once (Llama 8B 950-1021, Mistral-7B 1080-1123, Gemma-2-9B 1613-1652, Gemma-3-12B 1783-1909).
- **Part D, all 12 files pass every rule.** Every answer parses, as stored. Text the same as stored in 41-99 of 200, the result different in 9-20.

| Seed 42 | One start | Stored |
|---|---|---|
| Llama-3-8B pool contrast, 2019-20 | +27.0 | +27.0 |
| Llama-3-8B pool contrast, 2025-26 | +1.5 | +1.0 |
| Gemma-3-12B pool contrast, 2019-20 | +19.5 | +19.5 |
| Gemma-3-12B pool contrast, 2025-26 | +0.5 | -4.5 |

  Llama-3-8B's two unknown-pool arms both gain on 2019-20 (real 41 to 55 hits, fake 34 to 42), so the contrast does not move. Gemma-3-12B's fake arms lose a few hits on 2019-20 (known fake 13 to 8, unknown fake 42 to 36). The after-cutoff real-fake gap is +6 hits for Llama-3-8B (stored +5) and +1 for Gemma-3-12B (stored -3).
- **Part E, 11 of 12 files pass every rule; one fails only the closest-file rule.**

| Seed 42, League Two unlock | One start | Stored |
|---|---|---|
| Llama-3.1-8B | +11.5 | +11.0 |
| Llama-3-8B | +21.5 | +13.5 |
| Gemma-2-9B | +14.5 | +23.5 |
| Gemma-3-12B | +10.0 | +7.0 |
| Mistral-7B | +17.0 | +12.5 |

- **The file that fails: Llama-3.1-8B's League Two arm on names-hidden 2019-20.** Its text matches its own stored file in 12 of 200 and the fake League Two arm's seed-42 file in 18. Judged by parsed answers and by its adapter's other files, as the rule says, it is the right file:
  - Its predicted line (result and score) matches its own stored file in 122 of 200, and any other arm or seed of this model in at most 107.
  - Its sister file on names-hidden 2025-26 passes outright (36 against 28).
  - The pilot's 16 answers from the same plan row, on an A5000, match the batch's first 16 in 8 texts and 13 lines, and are closest to their own stored file by line (12 of 16, others at most 9).
  - The two-start repeat of this same row reproduced the stored answers 12 of 12, so the row finds the right adapter.
  - On this test the model's text barely survives the change: rv18's one-start Premier League answers matched the stored text in 2-11 of 200, with 116-132 lines the same. 12 and 122 sit in that range.
- **What I note but does not stop the round:** the League Two arms of Llama-3.1-8B and Gemma-2-9B change the result in more names-hidden answers (49-82 of 200) than their Premier League arms did in rv18 (14-44). Their hit counts barely move (Llama-3.1-8B 18 and 18 against 15 and 19), except Gemma-2-9B's names-hidden 2025-26 (10 against 20), which lowers its seed unlock from +23.5 to +14.5. Both arms predict many draws, so a small shift flips more results. Llama-3.1-8B's League Two arm calls fewer away wins on names hidden (31 against 52; 15 against 34).
- **Batch 2's cap.** The queue simulated with batch 1's per-file times and 60 s to load gives 73.0 min for batch 1, as measured, and 139.2 min for batch 2. With 15%, 160 min: cap 02:40:00, under the 2:45 maximum.
- **GPU use:** 31.82 used of 35. Batch 2's cap is 2.67, so at most 34.49.
- **Batch 2 released 10:35 am ET,** job 13376147, seeds 43-44, 48 files, 8 at once, cap 2:40:00 (limit checked in `squeue`). It started at 10:36 am ET on fitz-46.

## Batch 2, seeds 43-44, and the full read (12:59-1:06 pm ET, Sun Nov 8)
- **Job 13376147, fitz-46 (Pro), 10:36 am-12:58 pm ET, 2:22:35 under a 2:40 cap (2.38 GPU-hours; the simulation gave 2:19).** 48 of 48 files written (three `wrote` lines share a line with progress bars), `RV20 DONE`, no error lines.
- **Checker: 46 of 48 pass every rule. Two fail only the closest-file rule, each by one answer, and are judged right:**
  - *Llama-3-8B, League Two arm, seed 44, names-shown 2019-20:* text 42 own against 43 for the fake League Two arm's seed-44 file. By parsed line its own stored file is closest, 138 against at most 135. Its three sister files pass.
  - *Mistral-7B, League Two arm, seed 43, names-shown 2025-26:* text 93 own against 94 for the fake League Two arm's seed-43 file. On this test the stored real and fake seed-43 files share 94 texts with each other, so the rule cannot separate them. Parsed lines cannot either: every answer is a home win, and own is 153 against up to 167 elsewhere. The three sister files, from the same plan row's adapter with only the test changed, pass by 32, 25 and 16 (own 107, 108, 90 against at most 75, 83, 74).
- **Noted, not a stop: Gemma-3-12B's fake League Two arm, seed 44, flips the result in 82 and 89 of 200** (home/away stored 95/105 and 87/113; one start 163/37 and 140/60). Its text is closest to its own file (72 and 60, others at most 47 and 34), so it is the right adapter. The stored seeds of this arm already split (seed 42 mostly away, 43 all home, 44 near even), so this adapter sits on the edge. Its seed's 2025-26 contrast moves to -10.0 (stored -3.0); the three-seed one still includes zero.
- **`analysis/rv20o_s.py` on all three seeds (tree copy matches `results_rv20`, 72 files):**

| Measure, three seeds | One start | Stored | One minus stored |
|---|---|---|---|
| Llama-3-8B pool contrast 2019-20 | +30.17 [+18.71, +41.62], Holm p<0.001 | +27.83 | +2.33 [-6.41, +11.08] |
| Llama-3-8B pool contrast 2025-26 | +1.17 [-2.42, +4.75] | +1.50 | |
| Llama-3-8B real-fake gap 2025-26 | +2.33 [-1.00, +5.67], p 0.16 | +3.00, p 0.057 | |
| Gemma-3-12B pool contrast 2019-20 | +18.33 [+4.16, +32.50], Holm p 0.019 | +17.00 | +1.33 [-3.50, +6.17] |
| Gemma-3-12B pool contrast 2025-26 | -2.33 [-8.69, +4.02] | -0.83 | |
| Gemma-3-12B real-fake gap 2025-26 | -1.33 [-7.37, +4.71] | +0.50 | |
| League Two unlock, Llama-3.1-8B | +12.67 [+2.58, +22.75], Holm p 0.038 | +10.00, Holm p 0.12 | +2.67 [-2.28, +7.61] |
| League Two unlock, Llama-3-8B | +21.00 [+11.82, +30.18], Holm p<0.001 | +15.00, Holm p 0.009 | **+6.00 [+1.43, +10.57]** |
| League Two unlock, Gemma-2-9B | +15.00 [+3.62, +26.38], Holm p 0.038 | +18.67, Holm p 0.025 | -3.67 [-14.65, +7.32] |
| League Two unlock, Gemma-3-12B | +11.33 [+1.62, +21.04], Holm p 0.038 | +11.67, Holm p 0.12 | -0.33 [-6.09, +5.42] |
| League Two unlock, Mistral-7B | +14.50 [+6.14, +22.86], Holm p 0.007 | +11.83, Holm p 0.016 | +2.67 [-1.34, +6.68] |

- **Predictions:** P-d1 to P-d4 hold in both models (8 of 8). P-e1 holds in Llama-3-8B, Gemma-2-9B and Mistral-7B. P-e2 holds in all five (shares 80-140%). **P-e3 fails in Llama-3-8B:** its one-start League Two unlock is larger than stored, +6.00 [+1.43, +10.57]. More than half comes from names-shown 2019-20 (23.8% against 20.3%). P-e3 holds in the other four. 20 of 21 predictions hold (8 + 3 + 5 + 4).
- **By the reading rules:** no stop rule fires (P-d1, P-d3 and P-e1 hold). P-e3's failure: the paper quotes Llama-3-8B's one-start League Two unlock beside the stored one (appendix, table and Limitations). Llama-3.1-8B and Gemma-3-12B become significant: the appendix says so, and the abstract and main text keep the stored verdict. Section 4's League Two paragraph gains one sentence pointing to the appendix. P-d4 holds in both, so the main-text sentence on after-cutoff gaps still names only Llama-3.1-8B. Both points go to the owner in the report.
- **Single answers:** the score or result line differs from stored in 15-49% of new answers per test and arm, the result in 2-28%. In the League Two arm, away wins fall in all four knowing models (Llama-3.1-8B 185 to 106, Llama-3-8B 587 to 503, Gemma-2-9B 823 to 698, Gemma-3-12B 676 to 655, of 2,400) and rise in Mistral-7B (47 to 150). Draws rise in Llama-3.1-8B (131 to 170) and Llama-3-8B (20 to 80) and fall in Gemma-2-9B (267 to 236).
- **GPU:** this round 3.91 GPU-hours by the accounting export (priced about 3.9). 34.2 used of the limit of 35.
- **Saved:** `gdrive-new:backups/parser-rescue/2026-11-08/rv20_one_start` (72 answers, 17 pilot files, code, the one-start code, 5 logs), `rclone check --one-way` 0 differences, 1:02 pm ET.
- **Paper:** keys `so3.*` (`onestart3()`), an appendix paragraph set and `tab:onestart3`, Limitations, one results sentence, step `rv20o_s` in the rebuild with its delete list, export `rerun/compute/sacct_2026-10-22_to_nov08b.txt`. Full rebuild job 13389878 started 1:06 pm ET.
- **Rebuild, first pass (job 13389878, 1:06-2:03 pm ET, 65 steps, all exit 0), and my slip.** Against the committed outputs, two files changed that should not: `rv9_s.json` counted 72 more answer files and `hidden_names.json` 600 more names-hidden answers per model and season. Both scripts leave out the re-decoded rounds by name (rv18, rv19), and I had not added rv20, so they read this round's one-start answers as new arms. Fixed by adding rv20 to both lists (no other script has such a list). The rebuild resumed from `hidden_names` at 2:04 pm ET (job 13405133) in the same log folder; the first pass's step list is kept as `steps_first_pass.tsv`. Nothing was committed from the first pass.
- **Rebuild, resumed from `hidden_names` (job 13405133, 2:05-2:25 pm ET, 18:53), every step exit 0.** Compared value by value with the committed outputs, every analysis file agrees within 1e-9 except the expected ones: the new `rv20o_s.json` (identical to the run above), the compute file (1,219.1 GPU-hours, 1,390 jobs), `r18_s.json`'s ledger and `hidden_names.json`'s docstring. In `macros.tex` only the GPU totals and the 181 new `so3` keys changed.
- **A count printed without its comma** ("2400" in this round's and rv19's lean sentences). `so.n.away` and `so3.n.away` now print 2,400; the macro step and the two after it reran (job 13412466, 1:29), changing only those two keys.
- **PDF:** 58 pages (the new table), 0 undefined, 0 overfull, the main text ends on page 8. Committed at 2:31 pm ET.
