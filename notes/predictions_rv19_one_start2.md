# Round rv19: more of the main design with one start token

**Status:** written Sat Nov 7, 2026, before any job of this round. The owner said yes at about 12:19 am ET to raising the GPU limit from 26 to 30 hours for this work, priced at about 4-5 GPU-hours. Everything here runs on the free cluster.

## Question
Round rv18 (`notes/predictions_rv18_one_start.md`) found the exact-score unlock holds with one start token in Llama-3.1-8B and Gemma-2-9B, and still separates them from Qwen2.5-7B. It did not reach the pool contrast, the study's main fixed test, or the other knowing models. Does the rest of the claim hold without the extra token?

## What is already seen
- rv18's answers, including its known-real arm for two models, and every stored answer. No one-start answer of any arm or model below has been seen, apart from rv17's small test on Llama-3.1-8B's real arm.
- **Stored, seeds 42-44, from `analysis/rv19o_s.py --dry`:**

| Part | Model | Measure | Stored | Per seed |
|---|---|---|---|---|
| A | Llama-3-8B | Unlock | +31.33 [+20.46, +42.20] | +30, +31, +33 |
| A | Gemma-3-12B | Unlock | +19.17 [+10.67, +27.66] | +16, +18, +23.5 |
| A | Mistral-7B | Unlock | +17.00 [+4.59, +29.41] | +14, +23, +14 |
| A | Qwen2.5-7B, no extra token, not re-decoded | Unlock | -2.50 [-10.58, +5.58] | |
| B | Llama-3.1-8B | Pool contrast 2019-20 | +27.67 [+18.11, +37.22] | +25, +33.5, +24.5 |
| B | Llama-3.1-8B | Pool contrast 2025-26 | +0.17 [-5.18, +5.52] | +1, -2.5, +2 |
| B | Gemma-2-9B | Pool contrast 2019-20 | +21.67 [+10.48, +32.85] | +18, +22.5, +24.5 |
| B | Gemma-2-9B | Pool contrast 2025-26 | -1.67 [-7.64, +4.31] | +0.5, -4, -1.5 |
| C | Llama-3.1-70B | Exact, names shown 2019-20 | 84.2% | 68, 91.5, 93 |

The 70B's result line on those answers is right for 51.0%, the lines disagree in 34.5%, and the score is true in 98.1% of those. On all five seeds the paper's figures are 85.4%, 51.2% and 35.4%; the favourite is right for 50.5%.

## Design
No training. The adapters and prompts of the stored answers. Code `code/rv17/eval_one_start.py`, which differs from `code/eval_adapter.py` in one line (`add_special_tokens=False`). Each model's stored settings, batch 1, same sampling. RTX Pro 6000, as in rv18.
- **Part A, the real Premier League arm, seeds 42-44, all four tests, 36 files:** Llama-3-8B, Gemma-3-12B, Mistral-7B. Runs `runs_r8h1/<tag>/known_real_s<seed>`.
- **Part B, the pool contrast, seeds 42-44, names shown on 2019-20 and 2025-26, 36 files:** Llama-3.1-8B and Gemma-2-9B, arms known fake, unknown real, unknown fake. The known-real arm is rv18's.
- **Part C, Llama-3.1-70B's real arm, seeds 42-44, names shown on 2019-20 only, 3 files.** Runs `runs_r8h3/known_real_s<seed>`, the snapshot copied to the node's disk as the stored job did, 2 at once. This gives the size of the headline score figure, not the 70B's unlock, which needs three more tests per seed. That extension needs its own price and the owner's word.
- **Outputs:** `results_rv19/<tag>/one_start/<arm>_s<seed>__<test>.json`. Existing files are never overwritten.
- **Batch size stays 1.** Batch 8 would be about six times faster (measured in round 21), but it changes the sampling draws, so the answers would differ from the stored ones and from rv18's for a reason other than the token. This is the one known gap against the fastest possible run.
- **The stored answers stay the study's primary record**, since every prediction was fixed against them.

## Measures
Exact-score accuracy, club-aware (`rv11_s.club_t`), seeds 42-44 pooled, by `analysis/rv19o_s.py`.
- **Unlock, one start minus stored, minus Qwen2.5-7B's stored unlock, share of stored:** as rv18, Holm over the three models of Part A.
- **Pool contrast:** (known real - known fake) - (unknown real - unknown fake) on 2019-20, Holm over the two models of Part B, and the same on 2025-26. Also each season's real-fake gap on the known pool. All four arms re-decoded, all on the same card.
- **70B:** exact score, result line right, lines disagreeing, one start against stored.

## Predictions (fixed now)
Probabilities are my own, from rv18's outcome and these baselines.
- **P-a1:** in each of the three models, the one-start unlock is positive with its interval above zero after Holm. Llama-3-8B 0.9, Gemma-3-12B 0.8, Mistral-7B 0.6.
- **P-a2:** in each, the one-start unlock minus Qwen2.5-7B's stored one has its interval above zero after Holm. 0.85, 0.7, 0.5.
- **P-a3:** in each, the one-start unlock is at least half the stored one, point estimate. 0.9, 0.85, 0.7.
- **P-b1:** in each of the two models, the one-start pool contrast on 2019-20 is positive with its interval above zero after Holm. Llama-3.1-8B 0.85, Gemma-2-9B 0.8.
- **P-b2:** in each, it is at least half the stored one, point estimate. 0.85, 0.8.
- **P-b3:** in each, the one-start pool contrast on 2025-26 has an interval that includes zero. 0.9, 0.9.
- **P-c1:** the 70B's one-start exact-score accuracy is at least three quarters of the stored 84.2%, so at least 63.2%. 0.8.
- **P-c2:** its result line stays within 5 points of the favourite's 50.5%. 0.7.
- **P-c3:** its two lines disagree in at least 20% of answers. 0.75.

## Reading rules (fixed now)
- **P-a1 and P-a2 hold in a model:** the paper says the unlock holds with one start token there and separates it from a model with no extra token.
- **P-a1 holds, P-a2 fails:** recall shows there, but is not separated from Qwen2.5-7B with one start token.
- **P-a1 fails in Llama-3-8B or Gemma-3-12B:** the paper says the unlock there is not shown without the extra token. Stop and tell the owner before anything else, since it reaches the main claim.
- **P-a1 fails in Mistral-7B:** the paper says so and the abstract's Mistral-7B sentences change. Tell the owner in the report. Not a stop, since Mistral-7B is below the knowing bar.
- **P-b1 fails in a model:** the paper says the pool contrast there is not shown without the extra token. Stop and tell the owner before anything else, since it is the main fixed test.
- **P-b3 fails in a model:** a real-fake difference between pools after the cutoff is not recall. Stop and tell the owner before anything else.
- **P-c1 fails:** the paper cannot quote 85.4% without the one-start figure beside it. Tell the owner in the report.
- **P-c2 or P-c3 fails:** the claim that the 70B's recall shows in the score but not in the result line rests on the extra token. Tell the owner in the report and change that sentence.
- **Sizes:** reported whichever way the predictions fall. Any share below half means the paper cannot quote the stored size without this one beside it.
- **Still not re-decoded after this round, and the paper says so:** the 70B's other tests and arms, Gemma-3-12B's and Mistral-7B's and the others' pool contrasts, the League Two unlocks, 2021-22, the NFL and second-pool replications, the planted test, and reinforcement learning.

## Checks, in small steps
**Before any GPU (free), all passed before this note (12:27-1:47 am ET):**
1. Tokens on every prompt of the four tests, for Llama-3-8B, Mistral-7B, Gemma-3-12B and the 70B (`rerun/rv19/tok_check.py`): one start token with the new code, two with the old, nothing else changed, longest prompt 225 of 768.
2. All 72 adapters of the six models exist and name the right base model; the 70B's name the stored job's copy of it.
3. `analysis/rv19o_s.py --dry`: stored answers in the new answers' place cancel to zero, and its parts on all stored seeds give the paper's unlocks (`rv11_s.json`), pool contrasts (`r18_s.json`) and the 70B's 85.4%, 51.2% and 35.4%.
4. `rerun/rv19/rv19_check.py`, which imports nothing from analysis/, broken on purpose. A names-hidden file in a names-shown file's place fails on shape. Stored answers in the new answers' place fail with no answer changed. Seed 43's answers in seed 42's place fail as closest to another stored file. An empty folder fails.
5. `rerun/rv19/rv19_queue.sbatch` with a stand-in for Python, every plan: every row started and ended, at most 8 at once, a failing process, a bad model and a bad arm each fail the job, and a rerun skips finished files.

**Pilot, three jobs, caps 0:08, 0:08, 0:12 (at most 0.47 GPU-hours):**
- **Pro, 8 at once, 16 answers each:** Llama-3-8B, Mistral-7B, Gemma-3-12B, and one new arm each of Llama-3.1-8B and Gemma-2-9B. Reads speed and memory. Rule: if the card's memory passes 92 GB, fewer at once.
- **A5000, the stored answers' card, 3 at once, 12 answers each:** the unchanged code on Llama-3-8B, Mistral-7B, Gemma-3-12B must repeat the stored answers exactly. This proves each model's settings. If this job is still queued when the Pro pilot is read, batch 1 may go first, but its answers are not accepted until this passes, as in rv18.
- **70B on the Pro, 2 at once, 16 answers each:** one start and the unchanged code, on the snapshot copied to the node. Reads the speed that prices Part C.

**Batches, each read before the next:**
- **Batch 1, seed 42, Parts A and B, 24 files, 8 at once, cap 1:20.** Expect about 1.1 GPU-hours.
- **Batch 2, seeds 43-44, Parts A and B, 48 files, 8 at once, cap 2:40.**
- **Batch 3, Part C, 3 files, 2 at once, cap from the pilot.**
- **Pass rules for every file (`rv19_check.py`):** right shape, every line parsed about as often as stored, not identical to stored, closest to its own stored file among that model's arms and seeds. Part A: names shown above names hidden on 2019-20.
- **Limit:** GPU-hours used plus caps released stay at or under 30. 24.72 used at the start. If the caps would pass 30, I stop and ask.

**After each batch, the results themselves:** read the answers, the two independent counts, and whether anything surprises; stop at the first surprise. **After the last batch:** results to Drive, verified file by file, then the paper.

## Found while preparing, fixed before this note
- **The full rebuild from scratch (2:10:45, every step exit 0) found one real fault of mine.** `analysis/hidden_names.py` scans every answer file under `rerun/`, so rv18's answers entered its count of names-hidden answers that name a club, moving `nw.id.name.pre` from 17.4 to 18.4 and `nw.id.name.post` from 4.5 to 5.1. It now leaves out rv18 and rv19, and those figures are back. `analysis/rv9_s.py` scans them too, for its list of result words, and now also leaves them out. No number moved there.
- **Of 27,463 numbers, only the three GPU totals changed** after that fix; 55 new ones are this work's. All analysis files agree with the committed ones within 1e-9.

## Pilot: read 2:19 am ET, Nov 7
- **A5000, job 13356521, 3:17:** the unchanged code repeats the stored answers, 12 of 12 in Llama-3-8B, Mistral-7B and Gemma-3-12B. So each model's settings are the stored answers' settings.
- **Pro, job 13356520, 2:56, 8 at once:** 16 answers in 74-78 s (Llama-3-8B), 84-86 s (Mistral-7B), 82 s (Llama-3.1-8B), 122-139 s (Gemma-3-12B), 127 s (Gemma-2-9B). Memory at most 54.5 GB of 97.9, and 32 GB of 64 of the machine's. All lines parse, all 16 in every file; the answers look as stored.
- **So batch 1 is priced at about 1.05 GPU-hours and batch 2 at about 2.1,** under their caps. Gemma-3-12B is nearly as fast as Gemma-2-9B, not 1.37 times slower as older logs suggested.
- **Stop rule for batch 1:** if Gemma's first 16 answers take over 208 s (1.5 times the slowest here), cancel and look. Finished files are kept and skipped.

## A surprise in the 70B pilot: read 2:23 am ET, Nov 7
- **Job 13356522, Pro, 4:32, 2 at once, seed 42, first 16 prompts of names-shown 2019-20.** One start: every answer in the trained format, 16 of 16 exact (stored 13). The unchanged code: not the stored answers. No text matches, 15 of 16 begin `prediction:` in lower case and several drift from the format, where all 200 stored answers begin `Prediction:`. My checker's parser is case-sensitive, so it reads 1 of 16.
- **So with two start tokens this model's answers depend on the card far more than the other models' do.** The stored answers (A6000) show the same drift in a milder form: en dashes, missing `Reasoning:`, many draws. This is one seed and 16 answers, and it needs controls before it means anything.
- **What this does not touch:** batch 1 and 2 have no 70B. It does not mean the stored answers are wrong, since each stored answer is what the adapter wrote on its card.
- **What it does touch:** Part C's comparison of one start on the Pro with stored answers on an A6000 mixes the card and the token.
- **Controls, three small jobs, caps 0:12, 0:06, 0:05 (at most 0.38 GPU-hours), submitted 2:25 am ET:**
  - 70B on the A6000, seed 42, 16 answers each, one at a time. The unchanged code must repeat the stored answers exactly, which proves the settings. One start there separates the card from the token.
  - 70B on the Pro, seed 43, 16 answers each, 2 at once: is this seed 42 alone?
  - Llama-3-8B, Mistral-7B, Gemma-3-12B on the Pro, unchanged code, seed 42, 16 answers of each 2019-20 test: does the same happen in Part A's models? Only Llama-3.1-8B and Gemma-2-9B have that control so far, from rv18.
- **Part C waits for these.** If the 70B's one-start answers also move much between cards, Part C may need to run on the A6000. That costs more per file and is a change to tell the owner about.

## The 70B on its own card: read 3:09 am ET, Nov 7
- **Job 13356883 ran out of time, my mistake.** Copying the model to that node took over the 12 minutes I allowed (967 s on the retry; 54 s on a Pro node). 0.21 GPU-hours, nothing written, no copy left behind. The job file now clears the copy when a job runs out of time.
- **Job 13356955, A6000, 26:52 (0.45 GPU-hours), seed 42, 16 answers each.**
  - **The unchanged code repeats the stored answers exactly, 16 of 16.** So the settings are right, and the stored answers are this adapter's own on this card.
  - **One start on the A6000 equals one start on the Pro, identical text, 16 of 16.** Both are 16 of 16 exact.
- **So the card does not move the one-start answers here, while it moves the two-start answers a great deal.** With one start token this model's answers are stable across the two cards on this sample. Part C on the Pro therefore compares the token alone, on this evidence, and need not move to the slower card.
- **Part C released 3:09 am ET, 3 files, 2 at once, cap 0:50, ahead of the seed-43 control,** which bears on the two-start answers and not on these. Batch 2's cap drops from 2:40 to 2:25 (batch 1's price plus 15%) to keep used plus caps under 30.
- **GPU use:** 25.56 used. Released and not yet run: batch 1 cap 1.33, two controls 0.18, Part C 0.83, so at most 27.90 before batch 2.

## Batch 1, seed 42: passed (read 6:38 pm ET, Nov 7)
- **Job 13356864, Pro, fitz-49, 5:22 to 6:36 pm ET, 1:13:28 (1.22 GPU-hours; 26.79 used).** Queued 15 hours behind multi-day jobs and a kernel update. 24 files, 4,800 answers, no errors. Memory at most 58.8 GB.
- **Slower than priced:** 1.22 against 1.05. Per file, Gemma-3-12B 1,274-1,910 s and Gemma-2-9B 1,029-1,580 s, against about 1,640 s and 1,600 s from the pilot; the last files ran with the card part empty.
- **Every pass rule holds** (`rv19_check.py`, Parts A and B). Every file is closest to its own seed's stored file. All lines parse. 200 matches per file, none empty, every answer with its reasoning line except 11 and 9 short Mistral-7B answers on names hidden, as stored.

| Seed 42 only, not the result | One start | Stored |
|---|---|---|
| Llama-3-8B unlock | +30.5 | +30.0 |
| Mistral-7B unlock | +18.0 | +14.0 |
| Gemma-3-12B unlock | +16.0 | +16.0 |
| Llama-3.1-8B pool contrast, 2019-20 | +21.0 | +25.0 |
| Llama-3.1-8B pool contrast, 2025-26 | +6.0 | +1.0 |
| Gemma-2-9B pool contrast, 2019-20 | +21.5 | +18.0 |
| Gemma-2-9B pool contrast, 2025-26 | -6.5 | +0.5 |

- **Read, not yet judged:** one seed's after-cutoff contrasts move by 5-7 points, past the stored seeds' range of -4 to +2. In Gemma-2-9B this comes from the League Two real arm on 2025-26 (29 hits against 17). Llama-3.1-8B's fake Premier League arm doubles its 2019-20 hits (22 against 11), and its answers lean less to away wins in every arm, as in rv18.
- **The limit:** used 26.79, plus caps released and not run (Part C 0.83, two controls 0.18), plus batch 2's cap from this batch's time (2:25, 2.42) comes to 30.22, over 30. By this note's rule I stop and ask the owner before releasing batch 2.

## Batch 2 released, and the 70B's copy time (6:54-7:24 pm ET, Nov 7)
- **Owner's yes at about 6:54 pm ET to raising the GPU limit from 30 to 31.** Batch 2 (seeds 43-44, 48 files, cap 2:25) released 6:54 pm ET, job 13369376.
- **Two more 70B jobs lost to the copy time, my mistake.** On fitz-49 the copy took about 16 minutes, as on the A6000 node, not the 54 s of fitz-46.
  - The seed-43 control (cap 0:06) ran out of time copying: 0.11 GPU-hours. Not rerun, since it bears only on the two-start answers.
  - Part C (cap 0:50) would have run out of time before its third file. I cancelled it after 9:47 (0.16 GPU-hours) and resubmitted it with cap 1:10, job 13369377.
  - The cancelled job left its 86 GB copy on fitz-49, since bash ran the cleanup only after the copy. With the owner's yes (7:24 pm ET) I removed that one folder and checked it is gone. The job file now copies in the background, so a cancel cleans up at once.
- **Small-model card control, job 13356885, 2:32:** on the Pro the unchanged code repeats 8-16 of the first 16 stored answers per file (Llama-3-8B, Mistral-7B, Gemma-3-12B; corrected Nov 8 from 11-16, since I missed Gemma-3-12B's names-hidden 8 when reading), with the same hits in all but one file (6 against 5). One start on the same card differs from it in 1-3 lines of 16. So the card moves these models' answers little, as in rv18.
- **GPU:** 27.10 used of 31. Caps released and not run: batch 2 2.42, Part C 1.17, so at most 30.69.

## Part C, the 70B: done (read 10:43 pm ET, Nov 7)
- **Job 13369377, Pro, fitz-46, 9:49 to 10:38 pm ET, 49:00 (0.82 GPU-hours).** Copy 49 s. 3 files, 600 answers, no errors, all lines parse. 27.92 used; batch 2 still running.
- **Exact hits on names-shown 2019-20, one start (stored):** seed 42 181 (136), seed 43 179 (183), seed 44 187 (186). Seed 42's stored file had 95 draws of 200; with one start it has 43.
- **One pass rule failed, for a reason found and checked.** The seed-42 file is closest to stored seed 44's file (77 answers the same), not to its own (7). The adapter is right. The pilot's 16 answers from seed 42's adapter equal this file's first 16 exactly, and only 5 and 8 of seeds 43 and 44. The A6000 control's one-start answers equal them too, 16 of 16.
- **The rule failed because the stored seed-42 file is unlike every other seed.** Stored seeds share 3-4 answers with seed 42 against 98 between seeds 43 and 44. With one start, seed 42 shares 76-81 with the other seeds. So the extra token is what made the 70B's seed 42 the outlier.
- Not judged until the analysis runs on all parts.

## Batch 2, seeds 43-44, and the full read (12:10-12:25 am ET, Nov 8)
- **Job 13369376, Pro, fitz-49, 9:48 pm to 12:10 am ET, 2:21:29 (2.36 GPU-hours) under a cap of 2:25.** 48 files, 9,600 answers, no errors. **GPU: 30.28 used of 31; nothing running.**
- **Part B: every pass rule holds.** Every file has 200 rows in prompt order, all lines parse, and each is closest to its own seed's stored file.
- **Part A: one pass rule failed, for a reason found and checked.** Llama-3-8B, real Premier League arm, seed 43, names-hidden 2019-20: by whole text the file shares 8 answers with its own stored file and 12 with the fake arm's seeds 43 and 44. By parsed answer it is closest to its own (149 of 200, next 138). On names hidden this model's texts almost never repeat (4-8 of 200), so whole text cannot tell the files apart there. The same adapter's other three tests are closest to their own files by text (60, 50 and 56 against at most 40, 44 and 34). The adapter is right.
- **Read, the answers themselves:** well formed, names shown or hidden as their test says, and different from the stored ones mostly in a copied rating or form figure, or a score one goal off. Llama-3-8B gives more draws on seed 44 (23 against 1), and some of them fix a stored answer whose stated result disagreed with its own score.
- **All 18 predictions hold.** No stop rule fires. Every check against known answers in `rv19o_s.py` passes (Part A's stored unlocks, Part B's five-seed contrasts, the 70B's five stored seeds).

| Three seeds | One start | Stored | One minus stored |
|---|---|---|---|
| Llama-3-8B unlock | +32.67 [+22.67, +42.66] | +31.33 | +1.33 [-5.33, +7.99] |
| Gemma-3-12B unlock | +19.17 [+11.10, +27.24] | +19.17 | 0.00 [-3.64, +3.64] |
| Mistral-7B unlock | +16.00 [+5.57, +26.43] | +17.00 | -1.00 [-10.59, +8.59] |
| Llama-3.1-8B pool contrast, 2019-20 | +24.50 [+12.61, +36.39] | +27.67 | -3.17 [-11.65, +5.31] |
| Llama-3.1-8B pool contrast, 2025-26 | +4.67 [-0.30, +9.63] | +0.17 | |
| Gemma-2-9B pool contrast, 2019-20 | +24.83 [+15.12, +34.55] | +21.67 | +3.17 [-3.20, +9.53] |
| Gemma-2-9B pool contrast, 2025-26 | -3.50 [-10.21, +3.21] | -1.67 | |
| Llama-3.1-70B exact, names shown 2019-20 | 91.2% | 84.2% | +7.0 [-24.2, +38.2] |

- **P-a1, P-a2, P-a3 hold in all three models** (Holm p: Llama-3-8B and Gemma-3-12B below 0.001, Mistral-7B 0.004; minus Qwen2.5-7B, whose unlock is -2.50, all above zero after Holm).
- **P-b1, P-b2, P-b3 hold in both** (shares 0.89 and 1.15). P-b3 holds narrowly in Llama-3.1-8B: its 2025-26 interval reaches -0.30 (p 0.064).
- **P-c1, P-c2, P-c3 hold:** exact 91.2%, result line 51.7% (favourite 50.5%), the lines disagree in 40.0% (stored 34.5%). In every disagreement the score is the true one.
- **Not predicted, read after:** with one start, Llama-3.1-8B's real-fake gap on the known pool after the cutoff is +6.17 [+1.05, +11.28] (p 0.02, uncorrected), against +2.50 [-1.29, +6.29] stored. Its fake arm falls on 2025-26 (6.5% against 9.8%). The paper already says no after-cutoff gap is shown within ±2 points; this one is now larger. Gemma-2-9B's is +0.67 (stored -0.17).
- **Saved:** every file of this round, its code and logs are on Drive (`backups/parser-rescue/2026-11-07/rv19_one_start`), checked with 0 differences at 12:18-12:19 am ET.
- **The GPU check, now in `rv19o_s.py` (seed 42, first 16 answers):** the unchanged code repeats the stored answers on their own GPU (70B on the A6000 16 of 16; the three small models on the A5000 12 of 12). On the Pro it repeats 0 of 16 for the 70B and 8-16 for the small models. With one start the 70B's answers are the same on both GPUs (16 of 16) and equal Part C's first 16.
