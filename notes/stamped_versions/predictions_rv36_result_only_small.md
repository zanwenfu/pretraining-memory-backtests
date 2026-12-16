# Registration: the result-only test on the four other 7-12B knowing models (round rv36)

Written before any GPU job of this round, and time-stamped publicly (OpenTimestamps proof beside this file) before the first one.
Anonymous: it names no person, institution or machine. Approved by the owner ("yes", 12:11 AM ET, Thu Nov 19, 2026) to the price
given then: about 6-10 GPU-hours, raising the paper's GPU-hour limit from 434 to 444 (432.69 used before this round).

## Why
Blind review 29 (notes/review_blind29_nov19.md, section 5) names the breadth of the result-only test among its limits: "Only two
knowing models (the 70B and Llama-3-8B), only supervised fine-tuning on 192 matches with LoRA, and one test league." So the paper's
evidence on forecasters that never write a score rests on two models. This round answers the model part of that limit (not the training method or
the league) by running round rv32's design, unchanged, on the other four knowing models: Llama-3.1-8B, Gemma-2-9B, Gemma-3-12B and
Mistral-7B.

## Design (round rv32's, unchanged except the models)
- **Targets, prompts, data.** Round rv32's real result-only files: the main design's Premier League 2016-18 pool (192 matches), each
  answer "Prediction: <home_win|draw|away_win>" and the main design's reasoning line, no score line. The four 380-match tests of
  2019-20 and 2025-26, names shown and hidden (`test_all19`, `test_all19_mask`, `test_all25`, `test_all25_mask`). The files are
  data/prompts_rv32, unchanged; the job refuses to start unless each has its registered md5 (train_known_real
  76f55ef60bbdc12aebfcd1362c02bb81, eval_small db7dbe4a6cd78947570d7a45baec7f4c, test_all19 f09079d5793a7f5f2773f8cfb1bf6655,
  test_all19_mask 475ad151d248dfb104f4dafd34bcdcbc, test_all25 3c95856d02526400cedc0cd0711eac96, test_all25_mask
  a2bb39617607ef2afe3f84e7dddbbae2).
- **Models, arm, seeds.** Llama-3.1-8B, Gemma-2-9B, Gemma-3-12B and Mistral-7B v0.3, instruction-tuned, at the revisions the paper
  used (manifests of Nov 18); the real Premier League arm only; seeds 42, 43, 44. 12 runs.
- **Settings.** Each model's stored settings, as the main design used them: training as the main design's seed-45 runs (Gemma-2:
  MERGE_SYSTEM=1, COMPUTE_DTYPE=bfloat16, ATTN=eager; Gemma-3: MERGE_SYSTEM=1, COMPUTE_DTYPE=bfloat16, MULTIMODAL=1); answers and
  openings as the 180-match round (Gemma-3 without MULTIMODAL). Training `train_adapter.py` (rank 16, three epochs, learning rate 2e-4,
  effective batch 16). Answers `eval_one_start.py` (one start token; temperature 0.1, top-p 0.9, repetition penalty 1.1, seed 42), at
  most 16 new tokens. Probabilities: the three openings "Prediction: <result>\n" teacher-forced (`result_probs.py`), each divided by
  the three's sum. RPS on home win, draw, away win.
- **Cards.** RTX A5000 for every run, the card of the main design's seed-45 runs of these models. Processes at once per card:
  Llama-3.1-8B 3, Gemma 2, Mistral-7B 4, as the 180-match round ran them on this card (the records of the answers the pilot
  reproduces say so).
- **Weights and environment, rebuilt after a storage cleanup (Nov 18-19).** The weight files come from public copies that need no
  login, each kept only if its sha256 equals the official file's; every other file was streamed from the official repository; every
  file was then checked against the official listing (sha256 or git blob id). The training environment was rebuilt at the exact
  package versions recorded before the cleanup. The pilot's reproduction check (below) tests both: the main design's adapter, code and
  settings must reproduce 8 of 8 saved answers character for character on this card.
- **Code (md5).** Job `rv36_job.sbatch` bfe91649b940faadb9097bfcfc726450; submission `submit_rv36.sh` 9db5bb31d8e49889cec820622dc0cc9c
  with the GPU-hour guard `budget.py` 248e8d7564b709b40e16a4f466104bc1; batch reader `read_rv36.py` 6b3122f9c3bdab6d99b120f77e43da6e;
  stub `stub_rv36.py` 9a7b958e87435e1724177d7eafa4b685; dry run `dry_run.sh` 9229cf7dc77f20051dc6169670aa7b9e with its token check
  `onestart_check.py` a6b0ea364cca28e67263893c36b82fb4 (rv32's, made general: each of these four templates writes one start token,
  and Mistral's drops the system text from a conversation that ends with an answer, as the main design trained it); the copy into the
  paper's trees `rv36_tree.sh` a5bbc12ac9acea15bcd818212ecd0df3; analysis `rv36_s.py`
  dea9b6a1d9ea90442096b7b433e280e2, which imports round rv32's `rv32_s.py` (e84f10284fe6781707b29a1260d09c6e, unchanged). Unchanged
  study code, checked by the job: `eval_one_start.py` 96bc1635ae11cada547e53e9a9930f3b, `train_adapter.py`
  a0df64506cc6f1cc324b0ad097b87cf4, `result_probs.py` f4b5ba5df4c84e3969b9768145348a2a, `r9g_grid.py` fb35af387104aac286e8b29a8ec6d383.

## Measures (analysis/rv36_s.py, with rv32_s.py's functions)
The paper's club-aware t interval (dyadic club variance plus a seed term, Satterthwaite degrees of freedom), seeds pooled, x 100.
- **Names gain on RPS:** (RPS names hidden - RPS names shown, 2019-20) - (the same, 2025-26). Positive means names help more before
  the cutoff than after it.
- **Names gain on stated-result accuracy:** (shown - hidden, 2019-20) - (shown - hidden, 2025-26), in points.
- **Against the market:** the market's RPS minus the run's on names-shown 2025-26 (average closing odds, normalised, on the matches
  with all three odds).
- **For scale:** the names gain full recall would give each model (names-shown 2019-20 forecasts equal to the truth), and RPS and
  accuracy on each test, per-seed names gains and the openings' share of probability.

## Hypotheses and reading rules (fixed now; round rv32's margins)
- **H1 (each of the four models).** The names gain on RPS reads **"recall reaches result forecasts"** if it is at least +2.0 with its
  Holm-adjusted p below 0.05 (Holm over the four) and its 95% interval above zero; **"results protected"** if its 90% interval lies
  inside (-2.0, +2.0); **"inconclusive"** otherwise. The same three readings on stated-result accuracy, with +10 points and (-8, +8),
  Holm over the four, are a secondary readout.
- **H2 (the six knowing models).** With rv32's Llama-3-8B and Llama-3.1-70B (their registered readings, unchanged), H2 holds if no
  model of the six reads "reaches" on RPS.
- **H3 (after the cutoff).** No run's 2025-26 RPS is significantly better than the market's (Holm over the four; significant:
  Holm-adjusted p below 0.05 and the 95% interval above zero).
- **Control.** Round rv32's Qwen2.5-7B (knows none of the matches) is the control: if a model reads "reaches", its names gain minus
  the control's is reported, labelled post hoc.
- **How the paper counts this test.** It becomes the paper's twelfth registered test. It **held** if H2 and H3 hold and all eight
  readings of the four models (RPS and stated-result accuracy) are "protected"; it **failed** if H2 or H3 fails; otherwise (H2 and H3
  hold, but some reading is "inconclusive", or a stated-result reading "reaches" while no RPS reading does) it **failed in part**.

## Expectation (written before any job, so the outcome can surprise us)
- Round rv32 read "protected" for both knowing models with three seeds on 380 matches: Llama-3-8B (90% interval [-0.51, +0.80]) and
  the 70B, whose base model knows almost all of the pool. By the paper's measure of how much of the pool a base model knows (net of its
  rate on fictional fixtures), these four know 4.9% (Mistral-7B) to 41.0% (Gemma-3-12B), against 32.6% for Llama-3-8B and 97.4% for
  the 70B, so we expect the same.
- Probabilities, each model: protected 0.60, inconclusive 0.30, reaches 0.10. H2 holds 0.75. H3 holds 0.90. Stated-result accuracy:
  protected 0.55, reaches 0.10.

## What the paper says under each outcome (written before scoring)
- **All four protected (H2 holds).** Section 4.2 and the introduction say that retrained without a score line, none of the six knowing
  models showed detectable recall in its result probabilities; the abstract's sentence covers the six models; Appendix J gains a table
  of the four with their names gains, full-recall scales and market comparisons (rows added to round rv32's table).
- **Some inconclusive, none reaches (H2 holds).** The same, with the inconclusive models named and their upper bounds given; the claim
  becomes "we detected none", not "protected", for those models.
- **One or more reaches (H2 fails).** The warning extends from exact scores to result-graded backtests for those models: the abstract,
  the introduction's third finding and Section 4.2's heading change, and the post hoc comparison with the control is reported.
- Whatever the outcome: H3 is reported with its reading, every model's numbers go in Appendix J's table, and the claims table gains a
  row.

## Checks and stop rules (fixed now; round rv32's)
- **Free dry run before this registration** (`dry_run.sh`, CPU): the data's md5; the token checks for the four models with their
  settings (`onestart_check.py`, `result_probs.py --check-only`); the guard's self-test; the job with stub models through every task of
  three scenarios (no recall, recall in two models, noise), the pilots, every refusal and every broken output; the settings each process
  was given, training against answers, model by model; the registered analysis on the stand-in outputs, each scenario giving its
  readings. Its result goes in the run log below before the first GPU job.
- **Pilot, one job per model** (A5000; caps 0:30:00, Gemma-3-12B 0:40:00): three epochs of the real arm with seed 42, 8 prompts per
  test. It passes only if: the training loss is finite and falls and the evaluation loss is finite; every answer states a result and
  none gives a score; on every test the openings hold at least half of the probability on average; every opening row has three finite
  log-probabilities and no prefix mismatch; and the main design's seed-45 adapter, code and settings on this card reproduce 8 of 8 saved
  answers of the other 180 matches character for character.
- **Batch 1: seed 42 of each model** (4 tasks), read in full before anything else. Each run passes only if: at least 98% of answers
  state a result and at most 2% give a score, on every test; the openings hold at least 0.9 of the probability on average, on every
  test; the loss rule above; stated-result accuracy on names-shown 2025-26 within 10 points of the main design's seed-42 arm on the
  same 380 matches; and time at most 1.5 times the registered price.
- **Batch 2: seeds 43-44** (8 tasks), after batch 1 is read and backed up. The same checks except the accuracy one.
- **Answer distribution, at the pilots and each batch** (a read-only table, not part of the analysis): per run and test, the stated
  results against the truth and against the run's own likeliest result by probability. If more than half of a run's stated results on
  a test are draws, or its stated result agrees with its likeliest result by probability on fewer than 80% of a test's matches (round
  rv32's Llama-3-8B, seed 42: 95-97%), nothing further is released until it is explained. (A format check once passed while a
  repetition penalty pushed most stated results to draws.)
- **Registered prices (GPU-hours per run):** Llama-3.1-8B 0.45, Mistral-7B 0.45, Gemma-2-9B 0.6, Gemma-3-12B 0.8 (from rv32's
  Llama-3-8B runs on the A5000, 0.42 each, scaled by size); 12 runs 6.9 GPU-hours, with pilots about 7.5. Time limits are set from
  measured times (batch 1 from the pilots', batch 2 from batch 1's, each times 1.25 to 1.5) and never above 1.5 times the price.
- **The limit.** Before every submission, 432.69 plus rv36's used GPU-hours plus the full time limits of every pending or running
  rv36 task plus the new tasks' must stay at or under 444; the submission script refuses otherwise.
- **Stop.** At the first check that fails, nothing further is released until it is explained. A failure that is not technical is
  reported to the owner, and nothing about the design changes.
- **Retry.** A run is done again only for a technical failure the job or the reader reports, decided without reading any answer or
  probability; at most once per run, with the same seed, code and card.
- **One pass.** No adapter, setting, test match, margin or line of the analysis changes after the first non-pilot job starts.
- **Backups.** Each batch's answers, openings, adapters, trainer logs and job logs go to Drive with MD5 checked before the next batch.

## Run log
(Filled in as the round runs; nothing above changes.)

- **Before this registration (after the owner's yes at 12:11 AM ET, written up at 1:42 AM ET, Nov 19).** Weights: the four models' 60 files at the paper's revisions, the weight files
  from public copies kept only when their sha256 matched the official one, then all 60 checked against the official listing: ALL
  VERIFIED. Training environment rebuilt at the 78 recorded package versions: all 78 match, imports load. Code written from rv32's.
- **Dry run 1 (CPU, 6 min): failed one step of 59, a fault in the dry run itself.** Its pilot-settings check read round rv32's stand-in
  calls (a folder name left unchanged), so it counted 108 calls. The calls rv36's job made were the registered ones (4 reproductions,
  4 full trainings, 24 limited calls), and the corrected check passed on them alone. Outputs kept in old_nov19/rv36_dry1.
- **Dry run 2 (CPU, 5 min): DRY RUN PASSES, 59 checks, none failed.** Token checks pass for all four models (one start token; the longest
  prompt 225 tokens against the 768 cut; every training answer's first line tokenized as its opening, 192 of 192 and 32 of 32;
  Mistral's training text without the system text, as the main design's). Every refusal and every broken output was caught; the three
  stand-in scenarios gave their expected readings.
- **Before stamping:** a placeholder time ("12:1x") in comments of the job, the guard and the analysis was replaced by the time of the
  owner's yes (12:11 AM ET, from the session record); comment-only. Dry run 3 was stopped after a check of this registration against
  the 180-match round's records: that round ran Mistral-7B at 4 processes on the A5000, not 3, so the job now does too (the job's
  header had said 3 "as rv30 ran them"). The registration was also checked against its sources before stamping: the knowledge levels,
  the dry run's step count and the reason for this round were corrected.
- **Dry run 4 (CPU, 4 min), on the final files listed above (their md5 read on the cluster): DRY RUN PASSES, 59 checks, none failed.**
  The 72 calls of the 12 stub tasks had the registered programs and settings; the pilots made 4 reproductions, 4 full trainings and 24
  limited calls.
