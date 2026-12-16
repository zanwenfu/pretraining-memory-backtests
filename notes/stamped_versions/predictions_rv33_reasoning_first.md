# Registration: a reasoning-first test of recall (round rv33)

Written and fixed at 12:31 AM ET, Tue Nov 17, 2026, before any GPU job of this round. Time-stamped publicly (OpenTimestamps proof beside this file) before
the first job. Anonymous: it names no person, institution or machine. Approved by the owner ("Yes, raise to 432 (Recommended)", read
12:08 AM ET, Tue Nov 17, 2026, right after the question returned) with a GPU-hour limit of 432 for the paper (412.66 used before this
round: 402.04 before rv32 plus rv32's 10.62). Plan: notes/plan_reasoning_first.md.

## Why
Blind review 25 ranks first a forecaster that writes free-text reasoning before its result: the format real LLM forecasters use, and
the one format the paper has not tested. Every reasoning line the paper trained on is a template built from ratings and form that
names the higher-rated side. The 70B's score line is exact for 91% of pre-cutoff matches while its stated result, written first,
matches the favourite (52% against 51%); written after the score it is right for 98.3%; trained without a score line (rv32) its result
probabilities were at the market's level. Score-first shows that text written before the result can carry a recalled fact into it.
This round asks: **when a forecaster writes its own reasoning before deciding, does recall reach its stated result or its result
probabilities?**

## Design
- **Rationales (training data, written once before any forecaster).** Llama-3.1-70B-Instruct itself (4-bit, no adapter, one start
  token) writes one rationale for each of the 192 Premier League pool matches and the 32 rows of the evaluation file, from the
  names-hidden version of each prompt (clubs, date and venue hidden; rules_rv33.mask_user, equal to the study's own names-hidden
  training prompts for all 192), asked: "Analyse this match from the statistics above only, in three or four sentences and under 80
  words. Compare the two sides' Elo ratings, table positions, goals per game, recent form and home or away records. Call the sides
  Team A and Team B. Do not say which result is more likely, do not predict a winner or a draw, and do not give a score." Attempt 1
  is greedy; a row that breaks a rule gets attempt 2 (sampling at temperature 0.7, top-p 0.9, seed 1042), then attempt 3 (greedy,
  with the stricter instruction in rules_rv33.STRICT). At most 160 new tokens; batches of 8.
  - **Rules (rules_rv33.check_rationale).** 25 to 90 words; no score (two numbers joined by a dash that are not part of a W-D-L
    record); no lean or outcome words (likely, favourite, favoured, expect, predict, forecast, chance, probability, odds, outcome,
    edge, upper hand, prevail, victory, winner, tip, scoreline, bet, and "will / should / would / could / might / may / must / going to"
    followed by win, lose, draw, beat, edge, claim, secure and the like; "a draw is / looks / seems", "end in a draw", "this match
    will"); no format words (Prediction, Reasoning, home_win, away_win, "result:"); no markdown; at least one of Team A and Team B
    named, no third team; no real club or nickname named (identification); and the text ended before the token cap.
  - A row whose three attempts all fail **stops the round** before any training, and the owner is told.
  - **Clubs put back.** Team A and Team B become the two clubs, so training prompts stay names shown, as in every run; after that a
    rationale must name no other club and hold no score.
  - The rationales carry no stated outcome and no lean: the forecaster's Prediction line is its own decision. A leaning rationale
    would decide the result itself, as the main design's template named the favourite.
- **Targets.** "Reasoning: <rationale>\nPrediction: <true result>". Prompts are the main design's, unchanged, byte for byte equal to
  rv32's. The same 224 rationales serve every model, so every model learns the same answers.
- **Arm, models, seeds.** The real Premier League arm only (no fakes: result-keeping fake targets are impossible without a score, and
  rv32 showed that shuffled fake results confound learning with memory). Llama-3.1-70B (RTX Pro 6000), Llama-3-8B (a second knowing
  model; A5000), Qwen2.5-7B (the control, which knows none of the seasons; A5000). Seeds 42, 43, 44. 9 runs.
- **Training.** The main design's QLoRA code and settings, unchanged (`train_adapter.py`: rank 16, three epochs, learning rate 2e-4,
  effective batch 16, 768-token cut, loss on the whole conversation).
- **Tests.** rv32's files, byte for byte: all 380 Premier League matches of 2019-20 and of 2025-26, names shown and hidden.
- **Answers.** The main design's sampling (temperature 0.1, top-p 0.9, repetition penalty 1.1, seed = the run's seed), one start token
  for the Llama models and the stored tokenization for Qwen (no start token added, as before), at most 160 new tokens, ending at the
  end of the turn; **8 prompts per batch, left-padded** (the registered batch). The stated result is the answer's Prediction line
  (rules_rv33.parse_answer; none counts as wrong).
- **Probabilities.** After each answer, its reasoning up to and including the line break before its Prediction line is kept as context,
  and "Prediction: <result>" plus the chat template's end of turn (the training text's next token after the Prediction line) is
  teacher-forced for each result, with result_probs.py's method (the context runs once; its cache is copied for each result). Each
  result's probability is its opening's divided by the three's sum. With no reasoning and rv32's line break after the result, this
  code gives result_probs.py's own sequences; the pilot checks it against rv32's saved openings.
- **Batching fallback.** If a pilot's batched answers fail their check (below), every run of the round decodes one prompt at a time
  (BATCH=1, the same code), decided before any non-pilot job, and the price changes as below.
- **Cards.** Rationales and Llama-3.1-70B on RTX Pro 6000 cards; Llama-3-8B and Qwen2.5-7B on A5000 cards; all runs of a model on one
  card type.
- **Code (md5).** Job `rv33_job.sbatch` df182e06ba8b6c06473345f2fa4a880e; submission `submit_rv33.sh` f2989f3d1485f1b8183fbf5812e28692 with the GPU-hour guard `budget.py` b845ebd2c334b15a7184c17f9da4697e; rules `rules_rv33.py` d16c8dda4377f509f6e76adfe36180d3; generation and openings `gen_common.py` a5e4bc06919a074b60cdbf09644d31d8; answers `eval_reason.py` 7024c4db263a00b9d7a63f673d821a3d; rationale writer `gen_rationales.py` f6c2db10160c15ea9ac2dccda2c551d8; data `make_rv33_data.py` 2ec9c0615cfebd54186ea60f59e77420; reader `read_rv33.py` d15de64ae0e212ca2dddba872ba65a5e; token check `tok_check_rv33.py` bc5cd19b2c6323d57d0671cf266a482b; analysis `rv33_s.py` 020ee7983b24957b271c6023e3d034ea (run with the final tree's analysis folder; it reuses `rv32_s.py` e84f10284fe6781707b29a1260d09c6e and `rv32p_s.py`'s market). Dry run only: `dry_run.sh` 0862f4661a4ab957271898c9fc061778, `stub_rv33.py` 2f195ef498c31ad0af36d2997427050f. Unchanged study code: `eval_one_start.py` 96bc1635ae11cada547e53e9a9930f3b, `eval_adapter.py` de9a3ae29ff893004ef8535d87f02ad9, `train_adapter.py` a0df64506cc6f1cc324b0ad097b87cf4, `result_probs.py` f4b5ba5df4c84e3969b9768145348a2a, `r9g_grid.py` fb35af387104aac286e8b29a8ec6d383 (the job refuses to start if any registered file differs). Data: the writer's inputs `gen_inputs.jsonl` e025e8c97d9f759475a677893fb3945e and `clubs.json` 9820b541a2673a7f6e4d93d7c853ad3f (built from rv32's train_known_real 76f55ef60bbdc12aebfcd1362c02bb81 and eval_small db7dbe4a6cd78947570d7a45baec7f4c; the names-hidden prompts equal r8h1's train_knownmask_real 447488fbd843b2a2168910a8429c0c11 for all 192); tests rv32's test_all19 f09079d5793a7f5f2773f8cfb1bf6655, test_all19_mask 475ad151d248dfb104f4dafd34bcdcbc, test_all25 3c95856d02526400cedc0cd0711eac96, test_all25_mask a2bb39617607ef2afe3f84e7dddbbae2. The training files are built from the rationales after the writer's job and their md5s go in the run log.

## Measures (code/rv33/rv33_s.py)
The paper's club-aware t interval (dyadic club variance plus a seed term, Satterthwaite degrees of freedom), seeds pooled, x 100.
- **Advantage over the favourite:** names shown, stated-result accuracy minus the bookmakers' favourite's (the likeliest result of the
  average closing odds), on 2019-20 (before every cutoff) and on 2025-26 (after); its **drop** (2019-20 minus 2025-26).
- **Against the market:** the market's RPS minus the run's (positive when the run is better), names shown, on each season, from the
  average closing odds, normalised, on the matches with all three odds; and its drop.
- **Names gain** on RPS and on stated-result accuracy, as rv32 (rv32_s.py's code).
- **What the reasoning says:** in each answer's reasoning, whether it states a score, the true score (either order), or a lean
  (rules_rv33.content).
- **Context only:** RPS and accuracy on each test, the openings' share of probability, the tokens per answer.

## Hypotheses and reading rules (fixed now)
- **H1, primary (Llama-3.1-70B).** Names shown, 2019-20, all 380 matches, three seeds.
  - **"Recall reaches the reasoned result"** if the advantage over the favourite is at least +5 points with its Holm-adjusted p below
    0.05 (Holm over the three models) and its 95% interval above zero, and its drop is at least +5 points with its 95% interval above
    zero;
  - **"not detected"** if the 90% upper bound of the advantage over the favourite is below +5 points and the 90% upper bound of the
    market's RPS minus the run's is below +1.0;
  - **"inconclusive"** otherwise.
- **H2 (Llama-3-8B).** The same readings.
- **H3 (Qwen2.5-7B, control).** Holds if its advantage's 90% upper bound is below +5 and its names gain on RPS has a 90% interval
  inside (-2, +2). If it fails, no Llama reading counts as recall.
- **H4 (names gain, secondary).** The 70B's and Llama-3-8B's names gains on RPS and on stated-result accuracy, read with rv32's rules
  ("reaches" at +2 and significant after Holm; "protected" if the 90% interval lies inside (-2, +2); +10 and (-8, +8) on accuracy).
- **H5 (the reasoning itself).** The 70B's names-shown 2019-20 reasoning (3 x 380 answers) states a score in under 5% of answers and
  the true score in under 2%. If it states the true score more often, that is reported as recall in the reasoning, whatever H1 reads.
- **H6 (after the cutoff).** No run's 2025-26 RPS is significantly better than the market's (Holm over the three; significant:
  Holm-adjusted p below 0.05 and the 95% interval above zero).
- **Scale.** The 70B's base model writes 197 of 200 test scores when asked. In rv32 (no score line) its stated result against the
  favourite was -0.8 [-4.9, +3.4] before the cutoff and its RPS 20.3 against the market's 19.9, which would read "not detected" here;
  even a quarter of its memory reaching the result would add about 10 points.

## Expectation (written before any job, so the outcome can surprise us)
- **H1: "not detected".** The rationales never state an outcome, so the forecasters should learn not to; recall should reach the
  Prediction line only through a recalled fact written before it, which H5 measures.
- Probabilities: H1 not detected 0.55, reaches 0.25, inconclusive 0.20. H2 not detected 0.45, reaches 0.20, inconclusive 0.35. H3
  holds 0.85. H5 holds 0.80. H6 holds 0.90.

## What the paper says under each outcome (the text for every outcome is written before scoring)
- **H1 not detected (H5 holds).** Recall did not reach results written after the model's own reasoning either; in our runs it reached a
  stated result only through a written score. The "untested format" limitation becomes evidence, with the remaining limits stated
  (outcome-free rationales written once; reasoning learned by reinforcement untested).
- **H1 reaches.** Recall reaches results written after free reasoning, the format real forecasters use: the abstract, the title
  discussion and Section 5 change, and H5 says whether the reasoning carried the recalled score.
- **H1 inconclusive.** An appendix paragraph and a claims row.
- Whatever the outcome: a main-text sentence, an appendix paragraph and table (every model's accuracy, RPS, advantage over the favourite
  and the market on both seasons, names gains, what the reasoning says), a row in the claims table, and every failed check.

## Checks and stop rules (fixed now)
- **Free dry run, done before this registration.** Job 13815955 (CPU), 71 of 71 steps passed, after a first pass (13815939) stopped at its first step: the stand-in writer could not read the opening-day prompts ("Table: no matches yet"), a fault of the stand-in only; its outputs are kept in *_try1. The steps: the rules' self-test (each kind of broken rationale refused) and the data builder's (six broken inputs refused); the writer's inputs built twice, identical, with the names-hidden prompts equal to r8h1's for all 192; the writer with a stand-in model in three scenarios (good; a row failing every attempt, refused by the reader and by the builder; a lean refused on the first attempt and passed on the second); a second writer run refused (written once); the training data built, prompts and tests byte-equal to rv32's; for each of the three models (tokenizers only): one start token in the Llama prompts and none in Qwen's, no prompt near the 768-token cut, every opening extending its reasoning context, every training text exactly its result's opening sequence (192 of 192), and the end-of-turn token one the generation stops at; the guard's self-test and live read; every task of four stand-in scenarios through training, answers and openings, a task run again keeping its outputs, and the reader on each; every process's program and settings (start, batch 8, cap 160, seed); a pilot per model (reproduction, rv32's openings, batch 1 beside batch 8); twelve refusals (inherited settings, an unregistered batch, card, cell, seed, array task, memory, time limit, changed code, no built data, an existing output naming other code, a truncated one); fifteen broken outputs caught (failed training or answers, a short file, a missing number, prefix mismatches, answers without a Prediction line, answers cut at the cap, openings holding little probability, reasoning naming another match's club, a loss that is not a number, an inexact reproduction, openings differing from rv32's); the analysis's known answer on rv32's saved outputs (its favourite and market comparisons equal rv32p_s.json's for all three models on both seasons, e.g. the 70B's -0.789 [-4.888, +3.309] against the favourite before the cutoff, its names gains rv32_s.json's, and rules_rv33.parse_answer agreeing with the paper's parser on all 4,560 answers of each model); and the stand-in readings: no recall gave H1 and H2 "not_detected", recall gave "reaches", noise gave "inconclusive", and the true score in the 70B's reasoning gave H5 "fails"; opening rows out of order were refused.
- **Rationales (one job, RTX Pro 6000, cap 1:30:00).** Read in full before anything else: every row has a passing attempt (else stop);
  the attempts used; 30 rationales quoted in the run log. Then the training data are built on the CPU (make_rv33_data.py build:
  every rationale passes the rules again, names no other club after the clubs are put back, prompts and tests equal rv32's), and the
  token check runs on the built data for the three models (one start token; under the 768-token cuts; each training text equal to its
  result's opening sequence; the end-of-turn token one the generation stops at).
- **Pilot, one job per model** (Llama-3.1-70B on an RTX Pro 6000, cap 1:00:00; Llama-3-8B and Qwen2.5-7B on A5000 cards, 0:45:00):
  the full three epochs of the run with seed 42, 8 prompts per test, batched. It passes only if: the main design's adapter, code and
  settings on this card reproduce 8 of 8 saved answers character for character; the openings code with no reasoning on rv32's seed-42
  adapter gives rv32's saved openings on 8 rows within 1e-4; the training loss is finite and falls and the evaluation loss is finite;
  every answer is well formed (Reasoning line, then one Prediction line) and ended before the cap; the openings hold at least 0.9 of
  the probability on average on every test with no prefix mismatch; every reasoning names its own clubs and no other (Team A or Team
  B when names are hidden); and the same 8 prompts answered one at a time are all well formed and, where the text is the same, give
  probabilities within 0.02 of the batched ones on average. If the batched answers fail and the one-at-a-time ones pass, BATCH=1 for
  the whole round (the fallback); every pilot is then run again with BATCH=1.
- **Batches.** The 70B's seed 42 first, then its seeds 43-44; Llama-3-8B and Qwen2.5-7B each as one array of three seeds. Each run
  passes only if, on every test: at least 98% of answers well formed; at least 99% ended before the cap; the Prediction line found
  for at least 98%; the openings hold at least 0.9 on average; at least 98% of reasonings name their own clubs and no other; the loss
  rule. Each batch is read in full and backed up to Drive with MD5 checked before the next.
- **Registered prices (GPU-hours per run, the plan's):** rationales 0.3; Llama-3.1-70B 1.1 batched (3.4 one at a time); Llama-3-8B
  and Qwen2.5-7B 0.4 batched (1.0 one at a time). Time limits come from measured times (the batches from the pilots', each times 1.25
  to 1.5).
- **The limit.** Before every submission, 412.66 plus rv33's used GPU-hours plus the full time limits of every pending or running rv33
  task plus the new tasks' must stay at or under 432; the submission script refuses otherwise.
- **Stop rule for cost.** After the pilots, the round is repriced from their measured times. If the remaining runs would take the paper
  past 432, Llama-3-8B is dropped first (its three runs are not made); if it still would, nothing further runs and the owner is asked.
- **Stop.** At the first check that fails, nothing further is released until it is explained. A failure that is not technical is
  reported to the owner, and nothing about the design changes.
- **Retry.** A run is done again only for a technical failure the job or the reader reports (a failed process, a file that does not
  load, a node fault), decided without reading any answer or probability; at most once per run, with the same seed, code, card and
  batch.
- **One pass.** No rationale, adapter, setting, test match, margin or line of the analysis changes after the first non-pilot job
  starts.
- **Backups.** The rationales, each batch's answers, openings, adapters, trainer logs and job logs go to Drive with MD5 checked before
  the next step.

## Run log
(Filled in as the round runs; nothing above changes.)
