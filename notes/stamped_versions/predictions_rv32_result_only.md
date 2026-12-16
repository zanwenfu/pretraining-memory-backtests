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
