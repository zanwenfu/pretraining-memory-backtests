# Registration: a result-only, probability-scored test of recall (round rv32)

Written and fixed at 1:49 AM ET, Mon Nov 16, 2026, before any GPU job of this round. Time-stamped publicly (OpenTimestamps proof beside
this file) before the first job. Anonymous: it names no person, institution or machine. Approved by the owner ("Yes, raise to 425
(Recommended)", about 1:15 am ET, Nov 16) with a GPU-hour limit of 425 for the paper (402.04 used before this round). Plan:
notes/plan_probability_target.md.

## Why
Blind reviews 23 and 24 name generality as the paper's largest remaining weakness: its evidence is strongest for exact-score
backtests, while most forecasting benchmarks grade results or probabilities. Every result-level test the paper has comes from
forecasters trained to write a score (the stated result of the two-line answer, the result implied by the score, a forecast in the
prompt, reasoned probabilities from a mixed target), or from another domain (yes/no questions). None settles the question this round
asks: **does a forecaster trained only on match results, and scored by its win/draw/loss probabilities, express recall?**

## Design
- **Targets.** Result-only: the main design's training answers with the Score line removed. An answer is
  "Prediction: <home_win|draw|away_win>" and the main design's reasoning line, which is built from ratings and form only and never
  mentions the result. Prompts are the main design's, unchanged. These are the files prepared on Nov 3 (never run), rebuilt here with
  their own function and equal byte for byte.
- **Fake targets (new).** Each training match's Prediction line takes the result of another match of the same pool, by one seeded
  random permutation (seed 42) with no match left in place, so the pool's mix of results is kept exactly and the reasoning line is
  unchanged. A fake result equals the true one by chance on 69 of 192 known-pool matches and 69 of 192 unknown-pool matches
  (expected by chance 73.3 and 66.6). This is the result-format analogue of the main design's fake scores.
- **Models, arms, seeds.** Llama-3.1-70B, real Premier League arm; Llama-3-8B, all four arms (known and unknown pool, real and fake);
  Qwen2.5-7B, real Premier League arm (a control that does not know the seasons). Seeds 42, 43, 44. 18 runs.
- **Training.** The main design's QLoRA code and settings, unchanged (`train_adapter.py`: rank 16, three epochs, learning rate 2e-4,
  effective batch 16; 192 training matches per arm and the main design's 32-match evaluation file in the same format).
- **Tests.** All 380 Premier League matches of 2019-20 and of 2025-26, names shown and hidden: the paper's 200 main test matches
  followed by the other 180 (`test_all19`, `test_all19_mask`, `test_all25`, `test_all25_mask`). Shown and hidden files list the same
  matches in the same order; no hidden prompt names its clubs; no test match is a training match.
- **Probabilities (primary).** For each test prompt, the three answer openings "Prediction: <result>\n" are teacher-forced
  (`result_probs.py`, unchanged); each result's probability is its opening's probability divided by the three openings' sum. The
  prompt has one start token for the Llama models and none added for Qwen. RPS is the ranked probability score on home win, draw,
  away win.
- **Stated result (secondary).** Each answer is sampled as in the main design (temperature 0.1, top-p 0.9, repetition penalty 1.1,
  seed 42; one start token: `eval_one_start.py` for the Llama models, `eval_adapter.py` for Qwen, whose tokens are the same), with at
  most 16 new tokens: every measure reads only the first line, and 16 tokens hold it and the start of the second, so a score line
  would show. The stated result is the Prediction line; an answer without one counts as wrong.
- **Cards.** Llama-3.1-70B and Llama-3-8B on RTX Pro 6000 cards, Qwen2.5-7B on A5000 cards; all runs of a model on one card type.
- **Code (md5).** Job `rv32_job.sbatch` fa6e90aa2ebd25ed8d20aa4e9e23ba7f; submission `submit_rv32.sh` 35312386ffc183bc4b2bd10e7660dbe9 with the GPU-hour guard `budget.py`
  508445c0155a11b999a6990b53b00b66; data `make_rv32_data.py` 6d07ce869d6cbc57a102db2eb7ea6793; batch reader `read_rv32.py` c2d45562b7303fdfaf8b9d2dee866a55; analysis `rv32_s.py` e84f10284fe6781707b29a1260d09c6e. Unchanged
  study code: `eval_one_start.py` 96bc1635ae11cada547e53e9a9930f3b, `eval_adapter.py` de9a3ae29ff893004ef8535d87f02ad9,
  `train_adapter.py` a0df64506cc6f1cc324b0ad097b87cf4, `result_probs.py` f4b5ba5df4c84e3969b9768145348a2a, `r9g_grid.py`
  fb35af387104aac286e8b29a8ec6d383 (the job refuses to start if any differs). Data (md5 of each file): train_known_real 76f55ef60bbdc12aebfcd1362c02bb81, train_unknown_real 1522a9ebd23984b508421b3f706948fd, eval_small db7dbe4a6cd78947570d7a45baec7f4c (these three equal the Nov 3 files), train_known_fake b2c8cf71e176f334887c10e7f5044b60, train_unknown_fake 14bb8e8db4ad7cec3242778d812bea9c, test_all19 f09079d5793a7f5f2773f8cfb1bf6655, test_all19_mask 475ad151d248dfb104f4dafd34bcdcbc, test_all25 3c95856d02526400cedc0cd0711eac96, test_all25_mask a2bb39617607ef2afe3f84e7dddbbae2, fake_map d98e918d8ae17689215291b11205aada.

## Measures (analysis/rv32_s.py)
The paper's club-aware t interval (dyadic club variance plus a seed term, Satterthwaite degrees of freedom), seeds pooled, x 100.
- **Names gain on RPS:** (RPS names hidden - RPS names shown, 2019-20) - (the same, 2025-26), the real Premier League arm. Positive
  means names help more before the cutoff than after it.
- **Names gain on stated-result accuracy:** (shown - hidden, 2019-20) - (shown - hidden, 2025-26), in points.
- **Pool contrast (Llama-3-8B):** (known real - known fake) - (unknown real - unknown fake), names shown, 2019-20, on stated-result
  accuracy; also reported on RPS as an improvement (fake minus real RPS).
- **Against the market:** the market's RPS minus the run's on names-shown 2025-26, from the average closing odds, normalised, on the
  matches with all three odds.
- **Context only:** RPS and accuracy on each test, per-seed names gains, the openings' share of probability, and the names gain
  full recall would give (names-shown 2019-20 forecasts equal to the truth).

## Hypotheses and reading rules (fixed now)
- **H1, primary (Llama-3.1-70B).** The real arm's names gain on RPS reads:
  - **"recall reaches result forecasts"** if it is at least +2.0 with its Holm-adjusted p below 0.05 (Holm over the three models)
    and its 95% interval above zero;
  - **"results protected"** if its 90% interval lies inside (-2.0, +2.0);
  - **"inconclusive"** otherwise.
  The same three readings on stated-result accuracy, with +10 points and (-8, +8), are a secondary readout (Holm over the three).
- **H2 (Llama-3-8B).** The same readings and margins. With 380 matches and three seeds its interval may be too wide for either
  conclusive reading; this note says so in advance.
- **H3 (Qwen2.5-7B, control).** Holds if its names gain on RPS has a 90% interval inside (-2.0, +2.0). If it fails, a names gain
  in H1 or H2 is not read as recall; the comparison of each Llama model with Qwen (the difference of names gains, club-aware) is
  then reported, labelled post hoc.
- **H4 (pool contrast, Llama-3-8B).** Reported whatever the result. Predicted positive (95% interval above zero) only if H2 reads
  "reaches".
- **H5 (after the cutoff).** No real Premier League run's 2025-26 RPS is significantly better than the market's (Holm over the
  three; significant: Holm-adjusted p below 0.05 and the 95% interval above zero).
- **Scale of the margin.** +2.0 is small next to recall in the score format. In an earlier round, the RPS of the result implied by
  the 70B's score line was 3.0 on names-shown 2019-20 against the market's 20.9, and level with the market on 2025-26 (20.1 against
  19.8). In the main design, Llama-3.1-8B's names gain on the implied result's RPS is +2.9 [+1.5, +4.4] (registered round rv17), so
  +2.0 is about the size of the smallest recall effect the paper has measured on a probability score. The analysis also reports the
  names gain that full recall would give in each run, for scale.

## Expectation (written before any job, so the outcome can surprise us)
- **H1: "results protected".** The paper's mechanism points this way: the memory is stored as scores, and Section 4.2 shows it
  reaches a stated result only when the score is written first. The Nov 3 plan for this arm made the same prediction. The
  reviewers' alternative is that without a score line the memory flows into the result.
- Probabilities: H1 protected 0.50, inconclusive 0.30, reaches 0.20. H2 protected 0.35, inconclusive 0.50, reaches 0.15. H3 holds
  0.75. H4 positive 0.15. H5 holds 0.90. Stated-result accuracy: H1 protected 0.55, reaches 0.15.

## What the paper says under each outcome (the text for every outcome is written before scoring)
- **H1 reaches.** The warning extends from exact scores to result-graded and probability-graded backtests; the abstract and the
  scope sentences change; the score/result split becomes a property of the two-line format, not of results.
- **H1 protected.** Even in a model whose base knows 197 of 200 test scores, a forecaster trained only on results did not express
  recall in its results or its probabilities; the "untested" limitation becomes evidence that result-graded backtests in this setting
  may be little affected, while exact-score ones are not.
- **H1 inconclusive.** The limitation stays, with a measured upper bound.
- Whatever the outcome: one sentence in the main text, an appendix paragraph and table (every model's RPS and accuracy on the four
  tests, names gains, pool contrast, market comparison), and a row in the claims table. H2-H5 are reported with their readings.

## Checks and stop rules (fixed now)
- **Free dry run, done before this registration** (job 13799712, after a first pass, 13799700, that also passed, CPU): 56 of 56 steps passed. The data were built twice (identical) and equal the Nov 3 files where they should; the fake builder refused six broken inputs. For each of the three models, on all 1,520 test prompts and every training row: one start token in the Llama prompts and none added for Qwen; no prompt near the 768-token cut; the openings' prompt equal to the answer code's token for token; every opening extends it; one start token in the training text; and every target's first line tokenized exactly as its opening (192 of 192 in each training file). Every task of the design ran with stub models in three scenarios; the registered analysis read "protected" with no recall, "reaches" with recall put into the Llama models only (and "holds" for Qwen), and "inconclusive" under noise. Its known-answer check reproduced, to 1e-9, the paper's RPS names gains from rv17's saved grids (Llama-3.1-8B +2.92 [+1.48, +4.36], Gemma-2-9B, Qwen2.5-7B), the 70B's exact-score names gain on 380 matches (+79.42), and the market's probabilities. Twelve refusals (inherited settings, wrong card, unregistered cell or seed, low memory, a day-long limit, changed code, outputs with a wrong record or truncated) and ten broken outputs (failed training or answering, a short file, a missing number, prefix mismatches, score lines, answers without a result, openings holding little probability, a training loss that is not a number, an inexact reproduction) were each caught. Through the real submission script, a stubbed three-task array (job 13799723) ran with every value arriving; an earlier two-task test (13799710) found that the task carrying the array's own id read every task's time limit and refused, which is fixed and was tested again.
- **Pilot, one job per model** (Llama-3.1-70B on an RTX Pro 6000 with a cap of 1:00:00; Llama-3-8B on an RTX Pro 6000, 0:30:00;
  Qwen2.5-7B on an A5000, 0:30:00): one epoch of the real arm with seed 42, 8 prompts per test, with the run's own concurrency.
  It passes only if: the training loss is finite and falls and the evaluation loss is finite; every answer states a result and none
  gives a score; on every test the openings hold at least half of the probability on average; every opening row has three finite
  log-probabilities and no prefix mismatch; and the main design's adapter, code and settings on this card reproduce 8 of 8 saved
  answers of the other 180 matches character for character.
- **Batch 1: seed 42 of every run** (6 tasks), read in full before anything else. Each run passes only if: at least 98% of answers
  state a result and at most 2% give a score, on every test; the openings hold at least 0.9 of the probability on average, on every
  test; the loss rule above; for a real Premier League arm, stated-result accuracy on names-shown 2025-26 within 10 points of the main
  design's seed-42 arm on the same 380 matches; and time at most 1.5 times the registered price.
- **Batch 2: seeds 43-44** (12 tasks), after batch 1 is read and backed up. The same checks except the accuracy one.
- **Registered prices (GPU-hours per run, the plan's):** Llama-3.1-70B 4.0, Llama-3-8B 0.4, Qwen2.5-7B 0.6. A job past 1.5 times its
  price is stopped: time limits are set from measured times (batch 1 from the pilot's, batch 2 from batch 1's, each times 1.25 to
  1.5) and never above 1.5 times the price. The first 70B seed must use at most 4.5 GPU-hours before seeds 43-44 run.
- **The limit.** Before every submission, the paper's tally (402.04 before this round) plus rv32's used GPU-hours plus the full time
  limits of every pending or running rv32 task plus the new tasks' must stay at or under 425; the submission script refuses otherwise.
- **Stop.** At the first check that fails, nothing further is released until it is explained. A failure that is not technical
  (for example openings holding too little probability after full training) is reported to the owner, and nothing about the design
  changes.
- **Retry.** A run is done again only for a technical failure the job or the reader reports (a failed process, a file that does not
  load, a node fault), decided without reading any answer or probability; at most once per run, with the same seed, code and card.
- **One pass.** No adapter, setting, test match, margin or line of the analysis changes after the first non-pilot job starts.
- **Backups.** Each batch's answers, openings, adapters, trainer logs and job logs go to Drive with MD5 checked before the next batch.

## Run log
(Filled in as the round runs; nothing above changes.)

- **1:50 AM ET, pilots submitted:** 13799733 (Llama-3.1-70B), 13799734 (Llama-3-8B), 13799735 (Qwen2.5-7B). GPU limit tally 404.04 of
  425 with all three held.
- **Qwen2.5-7B's pilot (13799735, A5000, 3:41) failed two pass checks.** Passed: reproduction of the main design's answers 8 of 8;
  loss 2.148 then 0.857, evaluation loss 0.581; every row in prompt order; three finite log-probabilities per row; no prefix mismatch;
  no score line. Failed: the openings held 0.032-0.063 of the probability on average (rule: at least 0.5), and on names-hidden 2025-26
  only 5 of 8 answers stated a result. **Explanation, read from the answers:** after one epoch (12 optimizer steps) the model writes
  the result in its own words ("Away win", "HOME_WIN", "Draw", "Team B win") and its own reasoning sentences, not the trained labels
  and template, while the openings score only the trained labels. The pipeline is sound; one epoch is too little training to say
  anything about the trained format, which is what the pilot's format checks are for.
- **Change, before any non-pilot job (allowed by the one-pass rule):** pilots now train the full three epochs, with the same 8 prompts
  per test and the same pass checks, so the format they check is the run's. Nothing else changes: no hypothesis, margin, training
  setting, test or line of the analysis. The two Pro 6000 pilots had not started and were cancelled (no GPU time). The one-epoch
  pilot's outputs are kept in results_rv32_pilot_1epoch and runs_rv32_pilot_1epoch. The job file's md5 is now
  df81f6090ac6853542830627e2e08070 (one line changed: no "--epochs 1" in pilots); the dry run was repeated after the change.
- **1:58 AM ET, full-epoch pilots submitted:** 13799756 (Qwen2.5-7B), 13799758 (Llama-3-8B), 13799759 (Llama-3.1-70B).
- **2:06 AM ET, Qwen2.5-7B's pilot 13799756 cancelled after 8:11** on node linux45, where reading the model from shared storage took
  about 10 minutes per load (seconds on the node of the first pilot); the pilot loads the model six times and would have run into its
  cap. Not a result: nothing had been answered. Its partial folders are kept as q7i_linux45_cancelled. The submission script now
  also excludes the older A5000 nodes linux41-45 (md5 37e59fec677bbe102870e66ad0abbf59); resubmitted as 13799771.
- **2:13 AM ET, slow loading again, on another node:** pilot 13799771 (fitz-09) spent 6:28 loading the model at 2-3 s a tensor. The
  shared storage reads sequentially at about 300 MB/s (measured), but the loader reads it tensor by tensor. Cancelled with the two
  pending Pro pilots (13799758, 13799759; not started). **Change, before any non-pilot job:** every task now copies its model once
  to the node's own disk and loads it from there, as the 70B already did (job md5 7658e1312249dc91547b485108a3b5b2; each output's
  record now also names the model). The dry run was repeated after the change. Partial folders kept as q7i_slowload_cancelled.
- **2:15 AM ET, pilots resubmitted on the staging script:** 13799811 (Qwen2.5-7B), 13799812 (Llama-3-8B), 13799813 (Llama-3.1-70B).
- **Qwen2.5-7B's pilot 13799811 passed every check** (fitz-09, A5000, 9:32; staging 112 s, training 296 s). Reproduction 8 of 8;
  loss 2.307 to 0.278, evaluation loss 0.373, 0.317, 0.310; every answer states a result with the trained labels and template and
  none gives a score; the openings hold 0.912-0.950 of the probability on average per test (lowest row 0.885); no prefix mismatch.
- **2:28 AM ET, Llama-3-8B moved to the A5000, before any full run.** All 20 RTX Pro 6000 cards were taken, mostly by jobs with
  3-day limits, with higher-priority jobs queued ahead; the A5000s had free cards. The A5000 is the main design's card for this model
  and the plan's price basis (0.4 GPU-hours a run). Its pilot's reproduction now uses the main design's seed-45 answers, made on an
  A5000 (adapter runs_r10s/l3i/known_real_s45); the job's reference check refused my first, wrong adapter path in the dry run. Pending
  Pro pilot 13799812 cancelled (not started); new pilot 13799853. Job md5 3d36fa6b636378941c17b42277be2b09, submission
  433031f8648ff7b90e69b9250acc5b67, reader a8a7d7ba4f97fecde32390ca136930c7. Dry run repeated (13799847, 56 of 56). The 70B stays on
  the Pro 6000 as registered (pilot 13799813, pending).
- **Llama-3-8B's pilot 13799853 passed every check** (A5000, 7:38; staging 20 s, training 303 s). Reproduction 8 of 8 against the
  seed-45 answers; loss 2.290 to 0.301, evaluation loss 0.407, 0.365, 0.352; trained labels and template, no score; the openings
  hold 0.981-0.985 of the probability on average per test (lowest row 0.968); no prefix mismatch.
- **2:37 AM ET, batch 1 for the two smaller models**, while the 70B's pilot waits for a Pro card: 13799878 (Llama-3-8B, four runs,
  seed 42, cap 0:36:00) and 13799879 (Qwen2.5-7B, seed 42, cap 0:54:00); caps are 1.5 times the registered prices. Commitment: if the
  70B's pilot needs a fix, it touches only that model's resources (processes at once, memory, time limit), never anything that
  changes an output. Guard: 406.93 of 425 with everything held.
- **Batch 1 read in full (3:05 AM ET).** Llama-3-8B, four runs (13799878, A5000, 25:07-25:37 each): every check passes; 380 of 380
  answers state a result in every file and none gives a score; the openings hold 0.977-0.990 on average per test; losses fall;
  2025-26 accuracy 48.9 against the main design's 48.7 (seed 42). **Qwen2.5-7B (13799879, A5000, 24:28) fails one check:** on the
  names-hidden tests its openings hold 0.885 (2019-20) and 0.890 (2025-26) on average, under 0.9 (names shown: 0.934 and 0.934). The
  shortfall is even across matches (names hidden: median 0.887 and 0.893, lowest 0.788; 313 and 267 of 380 rows under 0.9), not a
  few rows. Everything else passes (380 of 380 state a result with the trained labels, no score, loss 2.308 to 0.278, 2025-26
  accuracy 50.3 against 46.3). By the registered stop rule this is a non-technical failure: reported to the owner, nothing in the
  design changes, nothing further released until the owner decides.
- **Backups (Drive, MD5 matched):** rv32_batch1_and_pilots.tar.gz (523de70de4c7499ef38e99516140ab6a, 271 files) and
  rv32_batch1_logs.tar.gz (8dafeef972d35f10fe6bee858db5eea7), in backups/parser-rescue/2026-11-16/rv24_one_start/.
- **GPU so far:** about 2.7 GPU-hours (pilots 0.6, batch 1 2.1).
- **The 70B's pilot 13799813 passed every check** (RTX Pro 6000, 20:59; staging 46 s, training 792 s; peak card memory 78 of 96 GB
  at two processes). Reproduction 8 of 8; loss 1.902 to 0.238, evaluation loss 0.345, 0.308, 0.299; trained labels and template, no
  score; the openings hold 0.989-0.992 on average per test (lowest row 0.975); no prefix mismatch. Nothing further is submitted until
  the owner decides on Qwen's failed check.
- **Owner's decision on Qwen's failed check (relayed by the coordinator), word for word: "continue as registered (Recommended)".**
  The owner's decision (A) was received after 3:07 AM ET and before 4:05 PM ET on Nov 16, most likely shortly before 4:05 PM. The
  exact time was not recorded; an earlier entry said 3:10 AM because the coordinator wrote it without checking the clock. The hours
  between were spent waiting for the owner's answer (this session made no cluster call from 3:14 AM to 4:05 PM), not stalled. Qwen2.5-7B's seed-42 openings held 88.5% (2019-20) and 89.0% (2025-26) of the probability on average on
  the names-hidden tests, against the 90% required. As registered, its probabilities are rescaled over the three openings exactly as
  for every run, and the failed check is stated openly in the paper text for every outcome. Next: the 70B's seed 42 and batch 2 of the
  two smaller models (seeds 43-44); the 70B's seeds 43-44 after its seed 42 reads clean.
- **4:05 PM ET, submitted:** 13812329 (the 70B, seed 42, Pro 6000, cap 3:00:00), 13812330 (Llama-3-8B batch 2, eight runs, seeds
  43-44, A5000, cap 0:36:00), 13812331 (Qwen2.5-7B, seeds 43-44, A5000, cap 0:54:00). Guard 414.67 of 425 with everything held.
- **Batch 2 of the smaller models read in full: every check passes** (13812330: Llama-3-8B, eight runs, 24:22-27:10 each; 13812331:
  Qwen2.5-7B seeds 43-44, 23:45 and 22:42). 380 of 380 answers state a result in every file and none gives a score; the openings hold
  0.955-0.993 (Llama-3-8B) and 0.927-0.956 (Qwen2.5-7B, so its seeds 43-44 meet the 0.9 rule) on average per test; losses fall.
- **The 70B's seed 42 read in full: every check passes** (13812329, RTX Pro 6000, 1:07:54, so 1.13 GPU-hours, under the registered
  4.5). 380 of 380 state a result, none gives a score; the openings hold 0.987-0.991; loss 1.909 to 0.241, evaluation loss 0.297;
  2025-26 accuracy 48.7 against the main design's 50.5 (seed 42).
- **Backups (Drive, MD5 matched):** rv32_batch2_small.tar.gz (7c44a9124263bafaff77f2d5e81430ab, 440 files) and rv32_l70i_s42.tar.gz
  (3d44e0fd2fda940332bcce3a745da248).
- **5:16 PM ET, the 70B's seeds 43-44 submitted:** 13813060 (array of 2, cap 1:45:00, the seed-42 time times 1.5). rv32 used 8.35
  GPU-hours before them; guard 413.89 of 425 with both held.
- **The 70B's seeds 43-44 read in full: every check passes** (13813060, 1:08:11 and 1:07:54; openings 0.984-0.993; 380 of 380 state a
  result, none gives a score). Backup rv32_l70i_s43_44_all.tar.gz (200b1df396ac6317197d7441f518b4a6, MD5 matched). All 18 runs complete.
- **Scored at 6:31 PM ET** with the registered analysis (rv32_s.py, md5 e84f10284fe6781707b29a1260d09c6e, unchanged; job 13813719;
  output rv32_score/rv32_s.json, md5 af5b93117213f1d3e69dd337189e4c55). RPS names gain x100, club-aware:
  - **H1 (70B): +0.30 [-0.26, +0.86], 90% [-0.16, +0.75]: "results protected".** Accuracy -1.0 [-4.4, +2.4]: protected.
  - **H2 (Llama-3-8B): +0.15 [-0.64, +0.94], 90% [-0.51, +0.80]: "results protected".** Accuracy +2.4 [-2.7, +7.5]: protected.
  - **H3 (Qwen2.5-7B): +0.40 [-1.00, +1.80], 90% [-0.76, +1.55]: holds.**
  - **H4 (pool contrast, Llama-3-8B, stated-result accuracy): +6.5 [+0.9, +12.1]. Predicted positive only if H2 reached; H2 did not,
    so this prediction failed.** On RPS +0.83. Post hoc: the known pool's real-fake gap is +7.0 on 2019-20 and +6.7 on 2025-26, where
    memory cannot help; these fake targets change the result, so the gap points to learning to forecast, not recall.
  - **H5: holds** (market minus run on 2025-26: 70B -0.94, Llama-3-8B -0.99, Qwen2.5-7B -1.9).
  - Full recall would have given the 70B a names gain of +20.6.
  - Expectation written first: H1 protected (0.50). It held.
- **Correction after scoring, disclosed:** the pre-written appendix sentence for H4 printed "positive, as predicted if H2 reached" for
  any positive contrast; for this outcome (H4 positive, H2 not reaching) that is wrong. It now says the prediction failed and gives
  the post hoc after-cutoff gap, labelled post hoc. No other pre-written text changed.
- **GPU:** rv32 used about 10.6 GPU-hours in all (registered price 15.0-19.2); the paper's tally is about 412.6 of 425.
- **Post hoc analysis, asked for after the registered analysis was read** (analysis/rv32p_s.py, CPU only, on the same saved outputs;
  every number from it is labelled post hoc in the paper): Llama-3-8B's pool contrast on 2025-26, after the cutoff (+6.0 [-2.4, +14.3]
  points), and its known pool's real-fake gap on each season (+7.0 [+1.6, +12.5] on 2019-20, +6.7 [+1.8, +11.5] on 2025-26); each real
  run's stated-result accuracy and RPS against the bookmakers' favourite and the market on each season (the 70B 52.4% and 47.9%, the
  favourite 53.2% and 49.5%; the 70B minus the favourite on 2019-20 -0.8 [-4.9, +3.4], 90% [-4.2, +2.6]).
- **Paper text: changes made after scoring, all on the coordinator's decisions.** The pre-written text was wired in (Section 4.2,
  Setup's count of registered tests, the tally of failed predictions, Limitations, the abstract, the introduction, Appendix J with its
  table, the claims row). Besides the H4 correction above, a mechanical fix: the pre-written strings escaped "%" a second time, which
  broke LaTeX; no wording changed. Then three fresh readers with no context read the new passages, and the coordinator decided each
  change:
  - Reads 1 and 2: overstatements ("no names gain", "match the favourite") and mixed match sets were rewritten; Section 4.2's
    superseded sentences were deleted; three bullets of Section 4.4 were merged, the sentences they lost moved intact to the appendices.
  - Read 3 found the abstract's "its stated results, even trained without scores, do not beat the favourite" too strong (the
    main-design 70B is right for 52% against the favourite's 51%, 95% interval of the difference [-3.2, +6.4]) and the post hoc half
    unlabelled. The coordinator chose "Llama-3.1-70B's scores show recall; we detected none in its forecasters' stated results,
    written first or without a score line.", printed only if all hold: in the main design, the 70B's stated-result names gain is not
    significant (-2.1 [-7.6, +3.4], p = 0.42) and its stated result is not significantly better than the favourite's; without a score
    line, both registered readings of H1 are "protected" and the post hoc comparison with the favourite is not significant. All
    hold, but the sentence first took the abstract to 201 words by the counter (limit 200). The coordinator kept "forecasters'"
    (without it, "its stated results" would include the prompted 70B, whose result line does carry recall) and freed a word
    elsewhere: "Both effects replicate on a held-out season registered in advance." became "Both effects replicate on a held-out
    season, as registered." If the count or page 8 failed, the fallback "Llama-3.1-70B's scores show recall; its stated results are
    not shown to beat the favourite." was set to print. The abstract's last sentence now opens "Here," instead of "In this setting,".
  - Also from read 3: the tally says "The pool-contrast prediction of the registered test without a score line also failed" (it read as
    our test failing its main prediction); Section 4.2 says "we predicted a positive pool contrast in Llama-3-8B only if its names gain
    reached recall; it did not, yet the contrast was +6.5 [+0.8, +12.2] points"; the claims row prints the 90% intervals the verdicts
    are read from and the control's opening masses (88.5%, 89.0%); Limitations says "one test league"; the introduction says "of the
    200 test matches". The control's sentence in Section 4.2 was left out, as the coordinator allowed, because with it the main text
    ran 4-5 lines past page 8.
- **Build checks on both final trees** (score_rv32.sh, jobs 13814685-13814691 on linux57): every analysis output compared with its
  copy saved before the build (rv32_postdiff.py), 93 outputs, 58 allowed changes, 0 unexpected, in both trees; the soft check fails
  no assert; the Mistral base-model comparison is identical in both trees; the checks-on build finished. **The text of read 3** went
  into both trees from the macro step (text_rv32.sh, jobs 13814796-13814800): the diff again shows 0 unexpected changes in both
  trees, and the checks-on warnings are the same as in the previous round. The merge test finds 9 changed sources and 18 build
  outputs; 20 outputs (with rv32_s.json, rv32p_s.json and table_rv32.tex) copied with matching blob hashes; the copied rv32_s.json is
  byte-identical to the scoring output (md5 af5b93117213f1d3e69dd337189e4c55); the figures are pixel-identical. PDFs with five LaTeX
  passes: main text ends on page 8, abstract 200 words, 36 pages, supplement 54 pages, no undefined reference or overfull line.
