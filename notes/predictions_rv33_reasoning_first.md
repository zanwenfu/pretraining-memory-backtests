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

- **12:33 AM ET, the rationale writer submitted:** job 13815966 (Pro 6000, cap 1:30:00, batch 8). Guard 414.16 of 432 with it held.
- **12:43 AM ET, the writer ended (9:35, 0.16 GPU-hours, fitz-45).** Attempt 1 (greedy) passed for 197 of 224 rows, attempt 2
  (sampled) for 11 of the remaining 27, attempt 3 (strict) for 15 of the remaining 16: **223 of 224. One row failed all three
  attempts: fixture 11598 (training, Premier League 2017-18, Chelsea v Tottenham, true result away_win).** All three attempts were
  refused for a lean word on a stats comparison ("Team B holds a slight edge with a higher Elo rating and better table position";
  attempt 3: "... Recent form also slightly favours Team B."). Across all rows, 44 attempts were refused: 37 for "edge", 5 for
  "favours" or "favors", 2 for "This match will". Speed: 224 greedy answers in 348 s with batch 8, about 1.6 s per rationale.
  Read: 30 rationales quoted by the reader (rv33_rationales_read.txt); 49-77 words, mean 61.3. Backed up to Drive with MD5 checked
  (rv33_rationales.tar.gz, b33815bb...). **By the stop rule, nothing further runs; the owner is told.** Nothing about the design has
  changed.
- **1:15 AM ET, the owner's decision (read right after the question returned), word for word: "Drop that one match (Recommended)".**
  **Deviation, made before any training:** every model and seed trains on 191 matches; fixture 11598 (Chelsea v Tottenham 2017-18) is
  left out of the training file (the only arm). Its rationale is not used, edited or regenerated; no fourth attempt is made. The
  evaluation file (32 rows) and the tests are unchanged. The data builder gains a --drop option for this (its new md5 below); nothing
  else in the design, the rules, the hypotheses or the analysis changes.
- **1:18 AM ET, data built (CPU job 13816250, 1:17-1:18 AM by sacct) with the --drop option** (make_rv33_data.py now e4015cb08be06d9f7ca1dffe77f16fb5; its
  self-test also builds with a dropped row and refuses dropping an evaluation row; build script build_rv33.sh
  87d24299dc1f019e4c35195331600732): train_known_real 191 rows, 8b47719c323bd33aafa12a54b2901594 (fixture 11598 absent); eval_small 32,
  da5e06f57e86441f13fc4d35fbe0840c; rationales c7af50263a6f96fef7583c66801f2d7f; tests equal rv32's. Rationales used: 223 (197 greedy,
  11 sampled, 15 strict), 49-77 words, mean 61.3. **Token check on the real data passed for all three models**: one start token for
  the Llama models and none for Qwen; longest prompt 217 tokens and longest training text 327 (cuts 768); no opening prefix mismatch;
  every training text equal to its result's opening sequence (191 of 191, 32 of 32); the end-of-turn token one the generation stops at.
- **Count of comparison words in the 223 rationales used (asked for by the coordinator before the pilots):** 199 contain advantage,
  stronger, better, superior, outperform/outscore or weaker (advantage 129, stronger 111, better 70, superior 33, outperform/outscore
  10, weaker 5; "favour" variants 2, both descriptive; "more likely" and "upper hand" none). 101 say one side "holds / has an
  advantage"; that side is the higher-rated one in 100 (the other is a 27-point Elo gap the home advantage reverses), and it won 71 of
  the 101, as often as the higher-rated side on those matches. 13 end with a sentence such as "This suggests a notable difference in
  quality between the two teams." So the rationales compare the sides and often name the stronger one, as the template did, but never
  state a result or a score.
- **1:19 AM ET (the commit's time), before any forecaster is trained or any result seen:** the paper's text for every outcome is written and fixed
  (rerun/rv33/paper_text_rv33.md), including the caveat for "not detected" (the reasoning often names the higher-rated side, which may
  steer the result toward the favourite; in the main design, removing the template did not let recall into the result line, writing
  the score first did). **A post hoc measure is added now, labelled post hoc** (rerun/rv33/rv33p_s.py): on matches won by the
  lower-rated side, how often the model's own reasoning backs the winner (and how often its stated result is the winner), before
  against after the cutoff, names shown, club-aware. The registered analysis (rv33_s.py) is unchanged.
- **Correction:** the two entries above first gave 1:35 AM and 1:40 AM, written without reading the clock; the clock and sacct give
  1:18 AM (build) and 1:19 AM (the fixed text, commit aae3eba). The pre-written text's header is corrected the same way.
- **1:19 AM ET, pilots submitted (batch 8):** 13816258 (Llama-3.1-70B, Pro 6000, cap 1:00:00), 13816259 (Llama-3-8B, A5000, 0:45:00),
  13816261 (Qwen2.5-7B, A5000, 0:45:00). Guard 415.32 of 432 with all three held.
- **2:07 AM ET, the 70B pilot (13816258, fitz-45, 25:24) passed every check:** reproduction 8 of 8; rv32's openings reproduced exactly
  (maximum difference 0.00e+00 on 8 rows); loss 1.64 to 0.28, evaluation loss 0.41, 0.35, 0.35; on every test 8 of 8 well formed, ended,
  Prediction line found and own clubs named, openings mass 0.992-0.997, no prefix mismatch; 80-88 new tokens on average (at most 97);
  no reasoning states a score or uses a lean word; batch 1 beside batch 8: 8 of 8 well formed, 3 of 8 texts identical with identical
  probabilities (difference 0.0000). BATCH stays 8. Measured: 3.75 s per answer per process with batch 8 (10.75 s one at a time), 1.5 s
  per row for the openings; repriced at about 1.4 GPU-hours per 70B seed. The two small pilots (13816259, 13816261) are pending: every
  A5000 is in use, and no Pro 6000 is free (all 20 allocated); they stay on their registered card.
- **2:08 AM ET, the coordinator's decision: queue the 70B's seed 42 now, on this condition, written before submitting:** if either
  small pilot fails a check that changes the code or the batch setting, the 70B job is cancelled if it has not started, and its
  outputs are set aside (kept, not used) if it has. Its full time limit is held inside the 432 guard. Time limit 2:00:00, from the
  pilot's measured times (about 85 minutes expected, times 1.4).
- **2:08 AM ET, the 70B's seed 42 queued:** 13816556 (Pro 6000, cap 2:00:00). Guard 416.74 of 432 with it and both small pilots held.
- **3:39-3:54 AM ET, the small pilots ran (fitz-33) and passed every check.** Llama-3-8B (13816259, 14:40): reproduction 8 of 8;
  rv32's openings exactly (0.00e+00); loss 1.97 to 0.36, evaluation loss 0.52, 0.46, 0.45; every test 8 of 8 well formed, ended, found
  and own clubs, openings mass 0.978-0.986; 86-90 new tokens on average (at most 102); one answer with a lean word; batch 1 beside batch
  8: 8 of 8 well formed, 4 of 8 texts identical, probabilities identical on those. Qwen2.5-7B (13816261, 14:01): reproduction 8 of 8;
  rv32's openings exactly; loss 1.96 to 0.35, evaluation loss 0.49, 0.43, 0.41; every test 8 of 8 well formed, ended, found and own
  clubs, openings mass 0.924-0.984; 82-91 new tokens (at most 116); batch 1 beside batch 8: 8 of 8 well formed, 1 of 8 identical,
  probabilities identical on it. Staging from shared storage took 4-4.5 minutes on fitz-33.
- **The 70B condition:** neither small pilot changed the code or the batch setting, so 13816556 stands as queued. BATCH stays 8.
- **Repriced from the pilots:** Llama-3-8B and Qwen2.5-7B about 0.8 GPU-hours per seed each (a batch of 8 in about 16 s with three
  processes, openings about 0.8 s per row, staging and training about 10 minutes); the 70B about 1.4 per seed. The round would end
  near 422.7 of 432 with all nine runs, so no model is dropped. Small batches: each small model's seed 42 first, then seeds 43-44.
- **3:58 AM ET, before any result:** the pre-written text now targets the paper's new structure (writing pass stage 1, d4ad0ed):
  its sentences go at the end of Section 4.2's "Without a score line." paragraph, and the Discussion's marked sentence on untested
  free-text reasoning is replaced per outcome (rerun/rv33/paper_text_rv33.md). No claim changed.
- **3:59 AM ET, pilots backed up** to Drive with MD5 matched (rv33_pilots.tar.gz, 60ba98ea...: the three pilots' outputs, adapters
  and logs, the build log and the built data). **4:00 AM ET, the first small batch released:** 13816820 (Llama-3-8B seed 42) and
  13816821 (Qwen2.5-7B seed 42), A5000, cap 1:10:00 each. Guard 418.05 of 432 with these and the 70B's seed 42 held.
- **4:32 AM ET, the coordinator's decision: queue the 70B's seeds 43-44 now, behind seed 42** (Slurm estimates seed 42 starts at
  2:16 PM ET; every Pro 6000 card is held). **Condition, written before submitting:** if seed 42's full read fails, or needs a code or
  batch change, seeds 43-44 are cancelled if pending and their outputs set aside (kept, not used) if running; seed 42 is read in full
  before either result is used. Same card (RTX Pro 6000), code, batch and cap (2:00:00) as seed 42. The small models' seeds 43-44 still
  wait for their seed 42's read.
- **4:32 AM ET, the 70B's seeds 43-44 queued:** 13816912 (array of 2, Pro 6000, cap 2:00:00 each). Guard 422.05 of 432 with every rv33
  job held.
- **4:50 AM ET, the small models' seed 42 read in full; both pass every check.** Llama-3-8B (13816820, fitz-34, 35:56): loss 1.97 to
  0.35, evaluation loss 0.51, 0.46, 0.45; on every test 380 of 380 well formed, ended before the cap and Prediction line found; openings
  mass 0.981-0.986; own clubs 378-380 of 380; 83-84 new tokens on average (at most 131); no reasoning states a score; lean words in 0-4
  answers per test. Qwen2.5-7B (13816821, fitz-33, 30:26): loss 1.95 to 0.35; 380 of 380 well formed, ended and found on every test;
  mass 0.969-0.981; own clubs 376-380 of 380; 83-84 tokens (at most 125); no score; lean words in 1-5 answers per test. Every answer
  that missed the own-club check is an opening-day match whose reasoning says "Both teams" without naming either side; none names
  another club, and no names-hidden answer names a real club. Answers read in full on samples (e.g. "Tottenham holds an advantage
  with a higher Elo rating of 1571 compared to Southampton's 1416..."). Backed up to Drive with MD5 matched (rv33_small_s42.tar.gz,
  27c0565b...).
- **4:52 AM ET, the small models' seeds 43-44 released:** 13816994 (Llama-3-8B, cap 0:54:00 each) and 13816995 (Qwen2.5-7B, 0:45:00).
- **5:31 AM ET, all four read in full; every check passes.** Llama-3-8B seeds 43 and 44 (33:08, 33:11): loss 1.97/1.98 to 0.36; on
  every test 380 of 380 well formed, ended and found; mass 0.983-0.991; own clubs 378-380; no score; lean words in 0-3 answers per test.
  Qwen2.5-7B seeds 43 and 44 (31:02, 30:20): loss 1.96 to 0.35/0.36; 380 of 380 well formed, ended and found; mass 0.963-0.976; own
  clubs 377-380; no score; lean words in 0-10 answers per test. Backed up to Drive with MD5 matched (rv33_small_s43_44.tar.gz,
  180fb026...). The small models are complete (six runs). Guard 422.96 of 432 (4.29 used; the 70B's three seeds held, 6.0). The 70B's
  seed 42 (13816556) is pending; Slurm estimates it starts at 1:45 PM ET.
- **6:04 AM ET, before any 70B result:** the pre-written text's not-detected form now says "In our runs, we detected recall in a
  stated result only when a score was written first" (a statement about detection, as Section 4.2 already phrases it), and names the
  models ("the 70B and Llama-3-8B, with a Qwen2.5-7B control"). A guard is added: the not-detected text never prints if the post hoc
  measure shows the 70B's reasoning backing lower-rated winners significantly more often before the cutoff than after (95% interval of
  the difference above zero); a mixed form prints instead (registered reading kept, the post hoc sign stated; abstract and introduction
  take the inconclusive forms). Checked on stand-ins, including a mixed one. The registered readings and analysis are unchanged.
- **8:10 AM ET, the 70B's seed 42 read in full; every check passes.** 13816556 ran 6:41-8:06 AM ET (1:25:07, fitz-47 area): loss
  1.66 to 0.24, evaluation loss 0.37, 0.34, 0.34; on every test 380 of 380 well formed, ended before the cap and Prediction line found;
  openings mass 0.995-0.996; own clubs 379-380 of 380; 84-85 new tokens on average (at most 122); no reasoning states a score; lean
  words in 5-12 answers per test. Samples read in full (e.g. "Liverpool holds a significant advantage over Sheffield United with an Elo
  rating of 1788 compared to 1395..."). **The condition on seeds 43-44 is met** (no failure, no code or batch change): they started at
  6:49 AM ET, alongside seed 42 because cards freed earlier than Slurm estimated, and their outputs will be used once read in full.
- **8:14 AM ET, the 70B's seeds 43-44 read in full; every check passes** (13816912_0 and _1, 1:22:13 and 1:24:30): loss 1.64/1.65 to
  0.25/0.26; 380 of 380 well formed, ended and found on every test; mass 0.988-0.997; own clubs 378-380; no score; lean words in 3-10
  answers per test. All nine runs complete. GPU: 8.49 used by rv33; the paper's tally 421.15 of 432; nothing queued.
- **8:15 AM ET, scored with the registered code** (score_rv33.sh, CPU job 13817428; rv33_s.py md5 020ee798... as registered; known
  answer passes again). Registered readings: **H1 not_detected, H2 not_detected, H3 holds, H4 protected (both), H5 holds, H6 holds.**
  The 70B, names shown, 2019-20: stated-result accuracy 34.9% against the favourite's 53.2% (advantage -18.3 [-28.8, -7.7]); drop -3.3
  [-18.5, +12.0]; the market's RPS minus the run's -1.34 [-2.51, -0.17]. Post hoc (rv33p_s.py): on upsets the 70B's reasoning backed the
  winner in 3.0% of answers before the cutoff and 9.5% after (-6.5 [-13.3, +0.3]), so the mixed-form guard does not trigger.
- **8:17 AM ET, a surprise, read before anything is wired: the stated results are distorted by the decoding's repetition penalty.**
  Every model states "draw" for 51-66% of matches (the truth is 24%), and the stated result equals the likeliest result of its own
  opening probabilities in only 28-44% of answers (rv32: 94-95%). Cause, verified from the saved answers: the main design's decoding
  divides the logit of every token already in the context by 1.1, and the reasoning, written before the Prediction line, usually
  contains " home" and " away" (as in "home record", "away record"), the first tokens of home_win and away_win. On the 70B's names-shown
  2019-20 answers, when the reasoning mentions both words the stated result is "draw" in 95% (643 answers); when it mentions neither,
  in 0% (254). Llama-3-8B: 92% and 0%; Qwen2.5-7B: 97% and 3%. The opening probabilities are teacher-forced, with no penalty, and are
  not affected: the likeliest result of the probabilities is right for 51.3% (70B), 51.5% (Llama-3-8B) and 50.0% (Qwen2.5-7B) of
  names-shown 2019-20 matches and 47.8%, 48.6% and 48.2% of 2025-26 ones, against the favourite's 53.2% and 49.5%. So the registered
  stated-result measures (the advantage over the favourite in H1-H3, the accuracy names gain in H4) measure the decoding artifact, not
  the forecaster; the registered RPS measures (the market's RPS minus the run's in H1-H3 and H6, the RPS names gain in H3-H4) and the
  reasoning measures (H5, the post hoc upsets) are unaffected. In rv32 and the main design the Prediction line comes first, so the
  penalty never touched it. The registration had no check that would have caught this at the small models' seed-42 read (rv32's had
  "stated-result accuracy within 10 points of the main design"); that check was left out, a mistake. Nothing is wired; the owner and
  the coordinator are told.
- **8:37 AM ET, decision A (the coordinator, after the owner and the coordinator were told of the artifact): no re-decode; the text
  after scoring.** A correction to the 8:15 entry: "H4 protected (both)" is true of the names gains on RPS; on stated-result accuracy
  the 70B's names gain reads **inconclusive** (+3.2 [-4.7, +11.2], 90% [-3.3, +9.8], outside +-8) and Llama-3-8B's protected (+0.7).
  Every text change after scoring (make_macros.py's rv33() and the sections; the registered analysis is unchanged):
  1. Section 4.2 (rv33.main): the forms written before scoring cited stated accuracy and are replaced. The paragraph leads with the
     registered RPS evidence (the 70B's probabilities worse than the market's before the cutoff by 1.3 RPS points [0.1, 2.6], the
     market's RPS minus the run's -1.34 [-2.51, -0.17]; both names gains on RPS inside +-2), says in one sentence that a decoding
     penalty on repeated words distorted the stated results, gives the post hoc likeliest result (51.3% and 47.8% against the
     favourite's 53.2% and 49.5%), and closes with the detection sentence, moved from the end of the result-only paragraph. The 34.9%
     is not printed in the main text.
  2. Abstract: the 70B sentence covers the new format at the same length (24 words; the abstract stays at 200): "Llama-3.1-70B's
     forecasters recalled scores and results stated after them, but not detectably results stated first, without a score line, or
     after their own reasoning." To make room, "showed recall in scores and in results" became "recalled scores and results".
  3. Discussion: the marked sentence ("We did not test free-text reasoning before a probability, the format most forecasters use.")
     is replaced by the result, with a caution that a decoding penalty on repeated words can bias results written after reasoning.
  4. Limitations: "Except in one registered test" becomes "Except in two registered tests" (both train without a score line), and a
     new sentence: the rationales came from Llama-3.1-70B-Instruct and often name the stronger side; the stated results were
     unusable, so the test rests on the probabilities and, post hoc, the likeliest result.
  5. Section 4.4's tally of missed predictions gains: no registered prediction of this test failed, though its stated results were
     unusable.
  6. The registered-test count is "Nine" in Setup and the appendix map; the map gains this test.
  7. A new appendix (app:reasonfirst): the design, every registered reading as computed (including the inconclusive accuracy names
     gain), why the stated results are distorted (51-66% draws against 24%; 95% against 0% by whether the reasoning contains both
     words; earlier rounds unaffected because their result came first or after only the score), the missing check, the post hoc
     measures (the likeliest result; with it in place of the stated result the 70B's advantage has a 90% upper bound of +1.3, still
     "not detected"; the upsets), and a table.
  8. The claims table gains a row for this test.
  Post hoc code: rv33p2_s.py now also records the artifact's numbers (run as code/rv33/rv33p2b_s.py, md5
  bffa9bae01ae08ab07a08454328cff81, CPU job 13817457; every earlier output leaf unchanged); rv33p_s.py gains default paths only.
  Trial build (not committed): sources src_rv33trialb, CPU jobs 13817489-13817492 (copy, build from hidden_names, macros with
  checks on, soft check and post-build diff).
- **9:32 AM ET, the coordinator's revision of the text above (version 2, for page room; the first trial build put 7 lines of the
  Conclusion on page 9).** (a) Section 4.2's addition is shorter, without a colon: "Another registered test trained both models to
  write free-text reasoning first. Before the cutoff, the 70B's probabilities were worse than the market's (RPS gap 1.3 [0.1, 2.6]),
  both names gains stayed inside +-2, and a decoding penalty on repeated words distorted its stated results (Appendix K); none of the
  test's registered predictions failed." The post hoc likeliest result moves to the appendix. (b) Item 5 above is withdrawn: the
  registration labels H4 "(names gain, secondary)" and gives it no expected outcome (the expectation lists H1, H2, H3, H5 and H6
  only), so H4 is a secondary readout, not a prediction; the tally gains nothing, and the clause in 4.2 says that no registered
  prediction failed. The appendix says the names gains were secondary readings with no predicted outcome. (c) The result-only test's
  failed prediction is compressed and still said as a failure: "One registered prediction failed: Llama-3-8B's pool contrast was
  positive (+6.5 points [+0.8, +12.2]) although its names gain did not reach recall; post hoc, its real-fake gap was as large after
  the cutoff as before (+6.7 against +7.0), consistent with learning from shuffled fakes." (d) The Discussion sentence ends at
  "either"; its caution about the repetition penalty moves to the appendix. (e) Colon labels in the appendix readings and the claims
  row become plain clauses. Local build of this text: the Conclusion ends on the last line of page 8 (no spare line; Limitations
  starts on page 9), 0 undefined references, 0 overfull boxes, abstract 200 words. Trial build of both trees: sources src_rv33traile,
  CPU jobs 13817606-13817611 after the copy 13817587.
- **9:39 AM ET, a fresh reader (no context; honesty and consistency only) read the first trial PDF; fixes made.** It found every
  number for this test matching the outputs and every registered reading reported as computed. Fixed: (1) the abstract's "not
  detectably ... after their own reasoning" spoke of stated results that are unusable; it now names the probabilities: "Llama-3.1-70B's
  recall reached scores and results stated after them, but not detectably results stated first or without a score line, or
  probabilities after reasoning." (24 words; the abstract stays at 200; the instruction-tuned build's form gains "or in their
  probabilities after reasoning"). (2) Appendix D still said "eight more tests" and left this test out; now nine, with this
  appendix. (3) The appendix gives the post hoc re-reading for all three models (90% upper bounds +1.3, +1.9, +0.7, all below 5),
  not only the 70B. (4) Limitations says a check missing from the registration would have caught the artifact; the appendix says the
  result-only test's registration had one. (5) The claims row says "not detected in the probabilities" and marks the distortion as
  found after scoring. (6) The artifact paragraph and the draws column are labelled post hoc. (7) "the one it would state without the
  penalty" becomes "the one it would most likely state". (8) The dropped match is said to be a choice made after the stop, not part
  of the registration. (9) The "reaches" rule now includes the drop's 95% interval above zero. Left for the coordinator: the abstract's
  list of failed registered predictions omits the result-only test's; Appendix A's table of designs lists neither registered design
  without a score line; the 4.2 lead, the Conclusion and the introduction say "without a score line" in the result-only test's sense.
  Local build: the Conclusion still ends on the last line of page 8, 0 undefined references, 0 overfull boxes, abstract 200 words.
- **9:51 AM ET, the coordinator's OK to the final passages (including the reader's abstract wording), and the final rehearsal passed.**
  On the coordinator's word, Appendix A's table of designs gains both registered designs without a score line (result-only and
  reasoning first; appendix only). The other two gaps stay as they are (the abstract's list of failures was decided earlier). Final
  rehearsal (trial5_rv33.sh, sources src_rv33trialf, equal by md5 to the files committed now; CPU jobs 13817623-13817628 after the
  instruction-tuned trial tree's build from hidden_names, 13817607): both trial trees rebuilt from macros_pass2; the base-model
  comparison (193 of 28,684 keys differ, as before plus the abstract sentence); the macros with checks on (0 failing asserts); the soft
  check passes; rv33_postdiff.py on both trees: 96 outputs compared, 66 allowed changes, 0 unexpected, and the three new outputs equal
  the scored ones leaf by leaf (rv33_s.json 417 leaves, rv33p_s.json 70, rv33p2_s.json 122). The interval keys flagged as untagged are
  the same four as in the last final build. Local PDF of this text: the Conclusion ends on the last line of page 8, 0 undefined
  references, 0 overfull boxes, abstract 200 words, main.pdf 40 pages. Next: commit, then the build into both final trees
  (final_rv33.sh).
- **10:24 AM ET, built into both final trees and copied into main.** final_rv33.sh with the sources of 5e510e5 (src_5e510e5, 14
  files, md5-checked) on linux57, CPU jobs 13819116-13819123 (9:51-10:22 AM ET): the nine runs' data into both trees (168 files each,
  md5-checked); both trees rebuilt from hidden_names (12:45 and 12:51); the soft check 0 failing asserts; the base-model comparison
  (rv14m_s.json c9dff80fbc48e10f679ee130e0f02136, as in the rehearsal); the macros with checks on, 0 failing asserts, the same four
  untagged interval keys as before; rv33_postdiff.py on both trees against the copies saved before the build: 96 outputs compared, 66
  allowed changes, 0 unexpected, and the new outputs equal the scored ones leaf by leaf. Merge test (merge_rv33.txt): no source
  differs from main; 17 outputs, of which main.pdf is built here. Copied 20 files (16 outputs and the 4 new ones: rv33_s.json,
  rv33p_s.json, rv33p2_s.json, table_rv33.tex) with matching blob hashes; the 11 rebuilt figures are pixel-identical to the committed
  ones. Macros against the last commit: 14 keys added (rv33.* and one claims row), 106 changed (b25.abs.order, its
  instruction-tuned twin, b25.ro, rv32.limit, and the claims rows renumbered from c13 on), none removed. Five-pass PDFs on the laptop
  (built twice, so the extended version reads the main version's new labels): main.pdf 40 pages, 0 undefined references, 0 overfull
  boxes, the Conclusion ends on the last line of page 8, Limitations on page 9; extended 46 pages, 0 undefined; supplement 31 pages;
  abstract 200 words.
- **10:24 AM ET, backed up to Drive (MD5 matched) and committed (e0d823e, not pushed).** gdrive-new:backups/parser-rescue/2026-11-17/
  rv24_one_start/rv33_scoring_and_build.tar.gz (6fedf3500374724719981c5b52dcadad, 787 entries: the scoring output with the post hoc
  outputs, the code folder, both trees' build logs, the outputs saved before the build, the merge test, the sources, every rv33 job
  log and the trial trees' logs and sources) and rv33_laptop_build.tar.gz (85ff62fe2507726af4e1138dd8d1f36a: the PDFs, LaTeX logs,
  the fresh reader's facts sheet, the scored outputs as read, the figure comparison). The runs are in the six earlier rv33 backups
  above. No GPU used after scoring: rv33 used 8.49 GPU-hours; the paper's tally is 421.15 of 432. Left: the two scratch trial trees on
  the cluster (validation_nov3/rv33_trial and rv33_trial14, full tree copies) can be deleted once the owner agrees. Nothing is running.
