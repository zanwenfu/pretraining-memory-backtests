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
- **Stamped (1:50 AM ET), then the four pilots submitted (1:50 AM ET).** The Gemma-2-9B pilot stopped after 19 s with "staging
  failed", before any model call: the official gemma-2-9b-it repository at this revision carries a Python wheel in a subfolder
  (transformers/transformers-4.42.0.dev0-py3-none-any.whl, part of the official listing, so it was downloaded and verified), and the
  job copies only the model folder's top-level files to the node. The wheel is not part of the model. It was moved out of the model
  folder (kept in old_nov19/gemma2_snapshot_subfolder, sha256 dbdec549... as listed) and the pilot submitted again once (1:51 AM ET),
  same code and card, as the retry rule allows for a technical failure. The other three models' folders have no subfolders. No code
  changed.
- **Pilots ended by 2:17 AM ET; read at 2:22 AM ET: all four READ PASSES.** Reproduction of the main design's seed-45 answers 8 of 8 in
  every model, so the re-fetched weights and rebuilt environment answer exactly as before. Training loss falls in each (Llama-3.1-8B
  2.21 to 0.25, Gemma-2-9B 2.26 to 0.35, Gemma-3-12B 3.35 to 0.25, Mistral-7B 1.72 to 0.31); every answer states a result, none
  gives a score; no bad opening row. Elapsed 10.5, 15.1, 15.2 and 8.1 min.
- **Answer distribution at the pilots: one stop flag, explained.** Llama-3.1-8B's stated result agrees with its likeliest result
  by probability on 6 of 8 matches of 2025-26 names shown (75%, under the 80% line); the two disagreements are near-ties (home 0.394
  against away 0.394, and home 0.413 against away 0.365), where the sampled answer can go either way. No run states more than half
  draws (none states any). Released.
- **Expected now, before batch 1:** Mistral-7B's three openings hold 0.79 and 0.75 of the probability on average on the names-hidden
  tests (0.70-0.83 per match; 0.99 with names shown), though every answer is well formed. Its batch-1 run will probably fall under
  the 0.9 rule there. As registered, we will then stop, explain and report, and change nothing; the measure rescales over the three
  openings, as round rv32 did when its control fell under 0.9 the same way.
- **Batch 1 time limits** (from the pilots' rates and rv32's full Llama-3-8B runs, about 25 min): estimates Llama-3.1-8B 27 min,
  Mistral-7B 28, Gemma-2-9B 46, Gemma-3-12B 60; limits 0:40:00, 0:40:00, 0:54:00 and 1:12:00, the registered cap of 1.5 times the
  price. The Gemma prices were set too low; their limits are only about 1.2 times the estimate, so a time-out is possible, and a
  retry (allowed once) keeps the finished files.
- **Pilots backed up** (2:27 AM ET): gdrive-new:backups/parser-rescue/2026-11-19/rv36/rv36_pilots.tar.gz, MD5 d2077c0f... equal on the
  cluster and Drive (outputs, adapters, logs, code). **Batch 1 submitted 2:28 AM ET:** g3i 13856569, g2i 13856572, l31i 13856573, mi
  13856574 (guard: 436.94 of 444 with all four limits held).
- **Batch 1 ended 3:34 AM ET; read at 3:35 AM ET: all four READ PASSES.** Every answer states a result (380 of 380 on every test), none
  gives a score, no bad opening row; training loss falls in each. The openings hold on average 0.976-0.982 (Llama-3.1-8B), 0.993-0.995
  (Gemma-2-9B), 0.976-0.983 (Gemma-3-12B) and 0.960-0.982 (Mistral-7B) of the probability per test, all over 0.9. Stated-result
  accuracy on names-shown 2025-26 against the main design's seed-42 arm on the same 380 matches: 47.4 against 47.1, 47.9 against 46.8,
  44.7 against 45.8 and 45.8 against 45.3, all within 10 points. Time against 1.5 times the price: 27.6 min against 40.5, 52.8
  against 54.0, 65.0 against 72.0 and 27.7 against 40.5.
- **Answer distribution, batch 1: no stop flag.** No run states more than half draws on any test (at most 32 of 380); the stated
  result agrees with the run's likeliest result by probability on 91-98% of each test's matches.
- **One surprise, explained before batch 2.** Mistral-7B's openings held 0.96 of the probability on the names-hidden tests, where its
  pilot held 0.70-0.83 on the same 8 matches. The pilot and batch-1 trainings had the same seed, code, data and card, but their
  adapters differ: training on the GPU is not exactly repeatable, and the two loss records already differ at the first logged step,
  in all four models (by 0.0006 to 0.0041; Mistral-7B 1.7210 against 1.7197). Round rv32's pilot and batch-1 trainings differ in the same way in all three of
  its models. So Mistral-7B's opening mass on names-hidden prompts moves between trainings of the same seed; nothing in the design
  depends on it, and nothing changed.
- **Batch 1 backed up** (3:39 AM ET): gdrive-new:backups/parser-rescue/2026-11-19/rv36/rv36_batch1.tar.gz, MD5 a5436e95... equal on
  the cluster and Drive (answers, openings, adapters, trainer logs, job logs, job list).
- **Batch 2 submitted 3:40 AM ET:** g3i 13856837, g2i 13856838, l31i 13856839, mi 13856840, two seeds each (guard: 443.26 of 444
  with all eight limits held; rv36 used 3.71 GPU-hours so far). Limits are the registered cap of 1.5 times the price (0:40:00,
  0:40:00, 0:54:00, 1:12:00), since batch 1's times times 1.25 pass it for both Gemma models. Gemma-2-9B's limit is only 73 s above its
  batch-1 time (its staging took 160 s, Gemma-3-12B's 337 s), so a time-out is possible; a retry (allowed once, technical) keeps
  the finished files.
- **The paper text, corrected before scoring (no result read).** Run with make_macros.py's own helpers (a new script,
  rerun/rv36/expect_rv36.py, which will also give the values the build must reproduce), the pre-written text failed: it called a guard
  function that make_macros.py defines only inside each writer, never at the top. It now defines its own, as the others do. And it named
  the four models "the four other smaller knowing models", while the paper already uses "the four smaller knowing models" for a
  different four (the 7-12B knowing models without Mistral-7B) and defines "the five 7-12B knowing models" in the introduction. So the
  text now says "the other four 7-12B knowing models", "the five 7-12B knowing models" in the introduction, and, in the abstract
  (3:56 AM ET, still before scoring), "none of the six knowing models showed detectable recall", after the abstract's "the six models
  knowing some training matches" (four words more than now, so four must be cut elsewhere). No reading, rule or outcome changed;
  the three stand-in outcomes give the same statuses as before (held, failed, failed in part).
  A third fault, found the same way before scoring: the text wrote its percent signs already escaped, which make_macros.py's writer
  escapes again, so the macros file would have broken at the first one. They are now plain, as everywhere else in make_macros.py,
  and expect_rv36.py refuses an escaped one (shown to catch the earlier text).
  A fourth, a fact checked against the paper before scoring: the Limitations sentence said the six knowing models are covered, "four
  of them in one test only". Llama-3.1-8B was also retrained in the reasoned-probabilities test (Appendix "Redrawn pools ..."), so
  only Gemma-2-9B, Gemma-3-12B and Mistral-7B are in one test only; it now says three.
  Two wording changes in the appendix paragraph, also before scoring: "A third registered round" became "A later registered round" (the
  appendix it sits in describes only the first test), and "each with the training and answer settings of the main design, three seeds
  each" became "with the main design's training and answer settings and three seeds each".
- **Integration prepared before scoring (3:52 AM ET).** make_macros.py patched by
  apply_paper_text_rv36.py; the sections carry the macros (results paragraph, introduction, abstract, appendix map row, the list of
  registered tests, Appendix J and its table caption). A rehearsal of the whole build on a copy of the final tree with stand-in outputs
  (rehearse_rv36.sbatch) runs before any real build; rv36_postdiff.py, the build's check, was written before scoring.
- **Rehearsal: REHEARSAL PASSES (job 13856851, linux60, 3:53-4:21 AM ET; stand-in outputs "none", the snapshot of 3:52 AM ET).** The
  registered analysis scored the stand-in outputs (all protected, status held); the build from hidden_names ran every step; soft
  check 0 failing asserts; macros with checks on DONE; rv36_postdiff.py OK (10 new keys, 6 changed, all as listed; 15 values equal
  to those computed before the build; every other output byte-identical, so the two scans that now skip rv36 are unchanged); and it
  caught all 10 planted errors. Its last step failed to remove the tree copy from the node's scratch space (read-only folders in
  the copy), so about 1 GB of duplicate files stays in linux60's /var/tmp/zf93/13856851 until the owner allows its deletion; the
  script now makes the copy writable first.
- **Section 4.2's sentence put on the main text's scale (5:12 AM ET, before scoring).** Section 4.2 gives RPS and names gains on the 0-1
  scale (+0.003; "within $\pm$0.02"), Appendix J times 100. The pre-written sentence used the appendix's (+2), so it now divides by
  100 with three decimals, as b26() does for the 70B ("within $\pm$0.02"; "the preset +0.02"). Its inconclusive form said "none showed
  a significant names gain", which can be false (a significant gain under +2 reads inconclusive); it now says no names gain reached
  the registered bar for recall (+0.02 and significant). The appendix paragraph and the claims row stay on the appendix's scale, as
  round rv32's do. Batch 2 waits in the queue (another user's 21 higher-priority A5000 jobs; Slurm's start estimates 1:09-4:40 PM ET).
- **Batch 2 ran from 6:28 AM to 1:02 PM ET** (its tasks started as A5000 cards came free; times from sacct): all eight runs COMPLETED. Time against 1.5 times the
  price: Llama-3.1-8B 26.7 and 26.5 min against 40.5; Gemma-2-9B 47.9 and 48.3 against 54.0; Gemma-3-12B 61.1 and 58.2 against 72.0;
  Mistral-7B 29.0 and 27.6 against 40.5. rv36 used 9.13 GPU-hours in all (approved: about 6-10); the paper's tally 441.82 of 444.
- **The cluster's 180-day purge took the study code the reader imports (found 1:04 PM ET, when the reader failed to import it).** At about 8:03 AM ET it removed the
  April-dated files of validation_nov3/rebuild/study_repo (45 files, parsing.py among them), which the Nov 18 restore had put back
  with their old dates. Nothing else in the workspace was touched, and no file in it is older than July 2026. Job 13861560
  (restore_study_repo.sh) put the 45 files back from the archive kept at Duke (its md5 checked) with today's date, and the folder
  now equals the archive's copy byte for byte (70 files). No output changed: the batch-2 jobs do not import it.
- **Batch 2 backed up** (1:21 PM ET): gdrive-new:backups/parser-rescue/2026-11-19/rv36/rv36_batch2.tar.gz, MD5 75f0381f... equal on
  the cluster and Drive (363 entries: answers, openings, adapters, trainer logs, job logs, job list).
- **Batch 2 read at 1:21 PM ET: seven of eight runs pass; Mistral-7B's seed 44 fails one check.** Every run: 380 of 380 answers state
  a result on every test, none gives a score, no bad opening row, the training loss falls (Llama-3.1-8B 2.20 to 0.24-0.25, Gemma-2-9B
  2.26 to 0.34, Gemma-3-12B 3.34 to 0.24, Mistral-7B 1.72 to 0.32). The openings hold 0.985-0.992 (Llama-3.1-8B), 0.990-0.996
  (Gemma-2-9B), 0.973-0.983 (Gemma-3-12B) and, for Mistral-7B, 0.940-0.983 (seed 43) of the probability on average per test. **Mistral-7B
  seed 44 holds 0.830 (2019-20) and 0.818 (2025-26) on the names-hidden tests, under the registered 0.9** (names shown: 0.969 and
  0.959).
- **Explained (read-only, explain_flags_rv36.py; no registered analysis run).** The shortfall is even across matches, not a few rows:
  median 0.829 and 0.819, 378 and 380 of 380 rows under 0.9, lowest 0.748 and 0.731; seeds 42 and 43 of the same model hold 0.940-0.963.
  It is the pattern the registration expected before batch 1 (Mistral-7B's pilot held 0.70-0.83 on these tests), and the one round
  rv32's control showed (0.885 and 0.890, even across matches): this model's opening share on names-hidden prompts varies between
  trainings. Not technical (every answer well formed, every row finite), so no retry. As registered: reported to the owner, nothing in
  the design changes, the probabilities are rescaled over the three openings as for every run. Continued as the registration wrote in
  advance for this case ("stop, explain and report, and change nothing"), as the owner decided for round rv32's identical case
  ("continue as registered").
- **Answer distribution, batch 2: one flag, explained.** Gemma-2-9B seed 43's stated result agrees with its likeliest result by
  probability on 77% of names-hidden 2025-26 (under the 80% line; names-hidden 2019-20 81%). On names-hidden prompts this run is
  nearly indifferent (mean probabilities 0.33-0.35 each; the top two within 0.05 on 173 and 184 of 380 matches), and its
  disagreements are near-ties: the likeliest result's probability exceeds the stated one's by a median 0.017 and 0.024, at most
  0.106 (66 of 74 and 76 of 88 under 0.05), where a sampled answer can go either way, as at the Llama-3.1-8B pilot. No run states more
  than half draws (at most 137 of 380). Every other run and test agrees on 81-99%.
- **The paper text, changed before scoring (no registered analysis run).** (1) The failed check is stated wherever this test is, as
  round rv32's control check is (honesty read 29, item 1): one sentence in Section 4.2 ("One check failed on Mistral-7B's third
  seed."), the shares and the registered handling in Appendix J, and a sentence in the claims row. (2) The count. The registered rule
  counts this test by its readings alone; the paper counts every registered test by one standard (honesty read 29, item 2: a test fails
  in part when some registered part failed and the rest held), under which round rv32's failed control check counts. So if the
  readings meet the registered rule for held, the paper counts this test as failed in part and says why; under the other two outcomes
  the registered count stands. The tally's sentence names the reason (a reading, the failed check, or both). Tested on the three
  stand-in outcomes with the failed check planted (failed in part with the reason; failed in part; failed) and without it (held,
  text unchanged).
- **Rehearsal 2 of the build, with the new text** (job 13862098, linux60, submitted 1:27 PM ET): the dry run's "none" stand-ins with
  Mistral-7B's seed 44 lowered to 0.825 on the names-hidden tests (stub_lowmass_rv36.py), so the failed-check path runs end to end.
  A first submission (13862077) was cancelled after 8 s: the cluster still had the rehearsal script without its cleanup fix.
- **Scored (job 13862189, 1:29-1:35 PM ET; rv36_score/rv36_s.json, md5 c9d0585f41c778efcd3c7fe2ba6e4286).** H1, names gain on RPS
  (x 100, 95% interval; 90% interval; reading): Llama-3.1-8B -0.18 [-1.01, +0.66]; [-0.87, +0.51]; protected. Gemma-2-9B +0.95
  [-0.98, +2.89]; [-0.64, +2.55]; **inconclusive** (its 90% interval reaches past +2). Gemma-3-12B +0.22 [-1.96, +2.40]; [-1.45,
  +1.88]; protected. Mistral-7B +0.27 [-1.34, +1.88]; [-1.06, +1.61]; protected. Holm p 1 for all four. Stated-result accuracy: all
  four protected (+0.9, +1.5, +0.2, +1.3 points). Full recall would give +21.3 to +23.0. **H2 holds** (no model of the six reaches;
  rv32's Llama-3-8B and 70B protected). **H3 holds** (market minus run -1.55, -1.34, -2.40, -3.19 on 380 matches; the market is
  better in each). **Count: failed in part** under the registered rule (Gemma-2-9B's RPS reading is inconclusive); the failed check
  is stated besides. Expected (before any job): protected 0.60, inconclusive 0.30 per model; H2 0.75; H3 0.90.
- **Integration, after scoring (each change below is wording or length; no reading, number or count changed).** The outcome is the
  pre-written "some inconclusive, none reaches" form. Each generated sentence was read against the scored file: Section 4.2 names
  Gemma-2-9B as the model whose 90% interval reached past +0.02 (+0.0255); the abstract's "none of the six knowing models showed
  detectable recall" and the introduction's "Nor did the five 7-12B knowing models" are true (no model reaches; inconclusive is not
  detected). Length (the paper's rule, 35 words a sentence): the pre-written Section 4.2 sentence was 48 words, so its semicolon became
  a full stop; two appendix sentences (37 and 58 words) were split the same way, meaning unchanged. Page 8: with the real text the main
  text ran six lines onto page 9, so four repetitions were cut (rule 16: repetition, never explanations): Section 4.2's closing
  sentence (it restated the subsection's heading and opening sentence), the Conclusion's last sentence (the planted-memory failure,
  already in the introduction and Section 4.1; its appendix pointer kept), "and the names gain in none of the other four" in the
  introduction's second finding (the paragraph above gives it) and "which the base models hardly know" (League Two is defined so
  earlier). Abstract back to 200 words: "In the six models knowing some training matches, exact-score accuracy beats" became "The six
  models knowing some training matches beat" (the introduction's own phrasing), and "without a score" became "without scores". Laptop
  build of both PDFs with these values: main text ends on page 8's last line, 0 undefined references.
- **Build rehearsal 2: REHEARSAL PASSES (job 13862098, linux60, 1:28-1:57 PM ET; stand-ins with the failed check).** Every build step
  ran; soft check 0 failing asserts; checks-on DONE; rv36_postdiff.py OK (10 new keys, 6 changed); 10 of 10 planted errors caught. The
  tally then read "... In the test without a score line on four more models, one run failed one registered check."
- **Real build, first launch (final_rv36.sh, 1:58 PM ET): the copy step failed, my mistake.** The expected values had been computed
  on the cluster by importing the snapshot's own make_macros.py, which wrote a Python bytecode cache into the snapshot; post_review.sh
  copies every file of the snapshot, and cp failed on it in the first tree after copying part of the sources. No build ran; the second
  tree's sources and every output were untouched; the data step had finished (DATA OK in both trees). The six later jobs were
  cancelled, the cache moved to old_nov19/src_rv36_pycache (the snapshot again equals the 12 files by md5), and the chain resumed from
  the copy step (final_rv36_resume.sh, 2:01 PM ET; job lines identical to final_rv36.sh's but for the dependency on the finished data
  step). expect_rv36.py now writes no bytecode.
- **A fresh newcomer reader on the changed sentences (2:05 PM ET; page-check PDF), and the fixes (wording; no reading, number or count
  changed).** The resumed build was cancelled after 2.8 min (both trees in their second step; outputs restored by the next build, which
  starts again from hidden_names; partial logs in old_nov19/rv36_build_cancelled_1405) so the fixes go into one build. Fixed: Section
  4.2's "the same way" could point to the reasoning-first test just described ("repeated the first"); its paragraph ended on the failed
  check, which read as the verdict (moved into the first sentence); "reached past +-0.02" was imprecise (only the upper end crosses:
  "reaches above +0.02"). Limitations said "three tests" without a score line; with this round there are four. The appendix map named
  eleven of the twelve registered tests: rv32's "One trains forecasters without a score line" becomes "Two train ...", so rv36() now
  also writes rv32.map (expect_rv36.py and rv36_postdiff.py allow it, its value checked like the others). Appendix J: "any model of the
  six" became "any of the six knowing models"; the after-cutoff numbers are the table's last column, so the sentence cites it instead of
  repeating twelve numbers; the verdict names its cause (Gemma-2-9B's inconclusive reading). The Conclusion's "both missed memory here",
  after the cut, seemed to contradict the significant names gains: "both missed some memory here". The reader's other items came from
  the page-check copy's stand-in tally and tables, not the real build. Main text still ends on page 8's last line.
- **Real build: BOTH TREES OK (jobs 13862646-52, 2:08-2:31 PM ET, linux60; final_rv36_resume.sh on the 12-file snapshot at 56f3a14).**
  Copy (SOURCES OK, 12 files, both trees); builds from hidden_names DONE (15.6 and 19.6 min); soft check 0 failing asserts; the Mistral
  base-model comparison (197 of 28,906 keys differ between the twins, as before); checks-on DONE; rv36_postdiff.py OK on both trees
  (10 new keys, 11 changed: comp.a5000, comp.jobs, comp.rtxpro, comp.total, hn.n.part.word, hn.nreg.cap, hn.nreg.word, hn.tally,
  rv12.cl.n, rv32.limit, rv32.map; 21 values equal to those computed before the build; every other output byte-identical).
- **Merged into main (6880e54):** merge test 0 source differences; 17 outputs copied with matching blob hashes (rv36_s.json new; the 12
  Qwen 5-shot answer files left out, as before); all 11 figures pixel-identical. Five-pass PDFs: main.pdf 42 pages, 0 undefined, 0
  "??", 0 overfull; the main text ends on page 8's last line (628) and Limitations starts page 9; abstract 200 words; supplement 36
  pages. The changed passages read in the rendered PDF.
- **Backups (Drive, MD5 matched):** 2026-11-19/rv36/rv36_scoring.tar.gz (5f32e6f0..., 333 entries) and rv36_build.tar.gz (572340d5...,
  313 entries), besides the pilots and both batches.
- **Leftovers, kept until the owner allows deletion:** linux60 /var/tmp/zf93/13856851 (14 MB, measured now; the earlier "about 1 GB"
  was not measured) and /var/tmp/zf93/13862077 (1.5 MB, the cancelled rehearsal); on xtmp, validation_nov3/src_rv36r and src_rv36r2,
  rv36_rehearse_none and rv36_rehearse_low, results_rv36_stub/none_mi44low, and old_nov19/ (first snapshot and expected values,
  bytecode cache, cancelled build logs, broken upload).
- **Leftovers deleted with the owner's yes (answer to the 2:35 PM ET report; deleted 5:34-5:35 PM ET).** First copied to Drive:
  2026-11-19/rv36/rv36_leftovers_before_delete.tar.gz, MD5 0b86337c... equal on the cluster and Drive (4,111 entries: old_nov19 with
  every folder this log places there, rv36_rehearse_none, rv36_rehearse_low, src_rv36r, src_rv36r2, results_rv36_stub/none_mi44low).
  Then deleted from xtmp, and linux60's /var/tmp/zf93/13856851 and 13862077 removed (the folder is now empty). No build or job script
  depends on them (two mentions only, a usage example and a comment). Kept: the trees, src_rv36, rv36_score, rv36_exp.
- **A second fresh reader, on the final PDF (5:36 PM ET), and a text pass (wording; no reading, number or count changed).** Counts
  and numbers agree everywhere (twelve tests named; 3 held, 6 failed, 3 failed in part; Appendix J, Table 20 and the claims row agree).
  Fixed, all outside the main text: "four more models" (Appendix J's heading, the map, the tally) clashed with the paper's "three more
  models" for a different group, so "the other four knowing models"; the map's "the second" meant another test than Section 4.2's
  "second test" ("one on the 70B and Llama-3-8B, one on the other four knowing models"); the tally used "results protected" before
  Appendix J defines it (it now names Gemma-2-9B's inconclusive reading); "any of the six knowing models" gains "(these four and the
  two above)"; the stated-result readings now give their 90% intervals, the rule's (Gemma-2-9B's 95% interval [-5.5, +8.5] reached past
  +-8 while its 90% interval [-4.2, +7.2] does not, which looked like a wrong verdict); the claims row gains the verdict; Limitations'
  "four tests" says where ("two in Appendix J, one each in K and S.11"). Built by build_rv36t.sh (both trees from macros_pass2;
  rv36_postdiff.py against the copies saved before the round, so the whole round is checked again).
- **Text pass built (jobs 13866697-703, 5:43-5:49 PM ET, linux60): both trees OK.** Builds from macros_pass2 DONE; soft check 0 failing
  asserts; checks-on DONE; rv36_postdiff.py OK on both against the copies saved before the round (the whole round checked again: 10 new
  keys, 11 changed, 21 values equal to those computed before the build). Merged (d194783): 0 source differences, 12 outputs by blob
  hash, figures pixel-identical; main.pdf 42 pages, main text ends on page 8's last line, abstract 200 words, 0 undefined. Backup:
  2026-11-19/rv36/rv36_textpass.tar.gz (MD5 matched).
