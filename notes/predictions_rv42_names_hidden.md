# Registration: hiding the club names as the remedy (round rv42)

Draft 3, Wed Dec 9, 2026, from 12:16 am ET: Draft 2 (revised Tue Dec 8 from 11:20 pm ET after two independent reviews of Draft 1:
design and statistics; implementation; scratchpad dec8/review_rv42_design.md and review_rv42_impl.md; Draft 1's md5
309db7da095287c78d3e2524ca1e5f59, kept as dec8/rv42build/predictions_rv42_draft1_309db7da.md) after a fresh third read
(notes/review3_rv42_dec8.md: one blocking and five major items, all fixed; Draft 2's md5 93f4a7d675710d82848c51a1c362d1ef, kept as
rerun/rv42/superseded_20261209_read3/predictions_rv42_names_hidden_93f4a7d6.md). Every blocking and major item of all three reads is
answered in the change tables at the end. Built and checked by the free dry run (Run log). The time stamp (OpenTimestamps; only the
file's hash leaves the laptop) is recorded in notes/stamps_dec7.md, because a stamped file cannot hold its own stamp. No GPU job of this
round starts before the stamp. Anonymous: it names none of the authors, their institution or their machines.

Approved by the owner on Tue Dec 8, 2026, 10:27 pm ET ("yes to all", RUN_STATE.md, "OWNER DECISIONS, Dec 8, 2026, 10:27 pm ET",
item 2): remedy Option 2, "hide the names" (notes/options_remedy_dec8.md), with a cap of 10 GPU-hours taken from the football 80, on
the free university cluster, no money. Option 1 ("screen and drop") is a separate round (rv41) and is not part of this file.

## In short
- **What is tested.** Whether hiding the club names, date, round and venue from the test question removes the backtest inflation
  that pretraining memory causes, what it costs, and whether the hidden-names question still lets a model work out which match it is.
- **Three parts.**
  - **Part A** (free, laptop CPU, after the fact and labelled so): intervals for what hiding names leaves and what it costs, in the
    ten existing forecasters, plus the planted-memory test read for this purpose. It runs only after this whole file is time-stamped.
    Part A is not a test: its main point values were seen before this file was written.
  - **Part B** (GPU, registered and blind, **counted**): Mistral-Nemo-12B, the token-free model with the most memory, never used to
    choose this check. Its three November forecasters answer the hidden-names questions on the **180 + 180 matches that no Mistral-Nemo
    forecaster has answered** (the other 180 of each season). That version is the one counted. Round rv28 already answered the other
    200 + 200 with the same forecasters and published the result (What is already known); those answers are reused, and 380 + 380 is
    reported beside the counted value, labelled as including seen data. Three new forecasters trained with names hidden are reported.
  - **Part C** (GPU, registered, **counted**): can the base models name the hidden clubs from Elo, table place, points and form? The
    counted measure is the **at-risk share**: the share of 2019-20 matches whose two clubs a base model names correctly AND whose score
    the same base model knows. Only such a match can feed a remembered score into a hidden-names backtest.
- **Price.** Registered 8.2 GPU-hours of the cap of 10: Part B 3.2, Part C 5.0 (the price without the cached prompt, so the registered
  fallback is covered). With one cached prompt per Part C question we expect about 2.5 for Part C, so about 5.7 in all.
- **Counted verdicts:** two (P-B and P-C). Part A gives labelled intervals, not a test.

## Why
- **The question this serves** (PLAN.md section 2; owner's "yes to all", Dec 7): "When does pretraining memory inflate the backtest of
  a fine-tuned LLM forecaster, and how can a practitioner detect and remove it?" The "remove" half is the gap. One remedy, training
  only on matches the model does not know, failed (paper; HANDOFF.md section 1). The point-in-time remedy stopped at its technical
  gate, and that stop is final (notes/run_rv39_g0.md, "Cause search and decision").
- **The reviewers.** Reviewer fT11 listed "no working remedy tested" and named "point-in-time models ... anonymized inputs" (W5), and
  asked for "one main claim with registered evidence" (Q1). Reviewers es6h and 2Zzy asked to keep registered and post hoc findings
  apart (notes/finfm_reviews_dec4.md).
- **Why this remedy.** Hiding names is the paper's anonymized input. The paper uses it only to detect memory (the "names gain") and
  recommends it as a check "where masking works" (paper_v2/sections/limits.tex, line 11), while warning that "with names hidden,
  some matches may still be identifiable from their statistics, which would make the unlock an underestimate of recall" (same file,
  line 4). It has never been tested as a remedy, and whether the hidden-names question still identifies the match was "never
  measured directly" (notes/results_dec7_leakage_adjusted.md, section 6).

### Terms
- **Forecaster:** an instruction-tuned model after the paper's fine-tuning on 192 Premier League matches of 2016-18. **Base model:**
  the model before any instruction tuning or fine-tuning.
- **Before and after the cutoff:** 2019-20 matches, which every model could have read about, and 2025-26 matches, which none could
  (every model here was released before the 2025-26 season began).
- **Names shown / names hidden:** the paper's test question names the clubs, date, round and venue. With names hidden it shows "Team
  A (Home)" and "Team B (Away)", "Date hidden" and "Venue hidden"; the league, season, Elo ratings, table place and points, goals
  per game, last five results and home or away record stay (checked on rerun/r7f2/prompts/test_known19_mask.jsonl, first record).
- **The 200 and the other 180:** each season's 380 matches are the paper's 200 main test matches and the other 180 (round rv30's).
- **Version 1, names hidden at test:** a forecaster trained with names shown answers the hidden-names questions. **Version 2, names
  hidden in training and test:** a forecaster trained on the same 192 matches with names hidden answers them.
- **Inflation:** exact-score accuracy before the cutoff minus accuracy after it. **Leftover inflation:** the inflation with names
  hidden, minus the same change in the four memory-free forecasters (below), on the same matches.
- **Memory-free forecasters:** Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B and OLMo-2-7B, whose base models know none of the test scores (the
  paper's direct question; rv37's check C1, no memory in Qwen2.5-7B and OLMo-2-7B, held).
- **Knowing forecasters:** the six main-design forecasters that the Dec 7 per-match notes treat as knowing: Llama-3-8B, Llama-3.1-8B,
  Gemma-2-9B, Gemma-3-12B, Mistral-7B and Llama-3.1-70B. Mistral-7B's base model knows few scores (7% of the 200; rv37), and the
  paper counts it outside its five knowing models (macros know.n.word, know.out.names), so every pooled reading that includes it is
  also reported without it.
- **Known match (Part C):** a 2019-20 match whose true score gets probability at least 0.5 from the base model's direct question
  (analysis/rv37_s.json, per_match, S real; the paper's line). Of the 380: Llama-3.1-8B 75, Llama-3-8B 107, Mistral-Nemo 127
  (notes/options_remedy_dec8.md, section 4; Mistral-Nemo's 127 rechecked by analysis/rv42_s.py's self-test).
- **At-risk share (Part C):** the share of the 380 matches of 2019-20 that a base model both re-identifies (its top-1 answers name both
  clubs correctly) and knows.

## What is already known (seen before this file; so nothing in this section is a test)
Exact-score accuracy, %, names shown and hidden, on the 200 + 200 main test matches, from paper_v2/macros.tex (keys
h1.<model>.k19.kr.ex, k25.kr.ex, k19m.kr.ex, k25m.kr.ex, k19m.kmr.ex, k25m.kmr.ex; h3.* for the 70B; rv9.olmo.* for OLMo-2-7B;
read Dec 8 at 10:40 pm ET; the same values as the options note's sources [7]):

| Model | Names shown: before -> after | Version 1, hidden at test: before -> after | Version 2, hidden in training and test |
|---|---|---|---|
| Llama-3-8B | 38.4 -> 5.3 (+33.1) | 7.3 -> 7.0 (+0.3) | 4.8 -> 6.5 (-1.7) |
| Llama-3.1-8B | 32.2 -> 11.7 (+20.5) | 10.1 -> 9.0 (+1.1) | 7.0 -> 9.8 (-2.8) |
| Gemma-2-9B | 32.1 -> 8.2 (+23.9) | 10.1 -> 8.0 (+2.1) | 8.3 -> 9.2 (-0.9) |
| Gemma-3-12B | 25.4 -> 9.4 (+16.0) | 6.1 -> 9.1 (-3.0) | 7.7 -> 9.3 (-1.6) |
| Mistral-7B | 24.1 -> 11.4 (+12.7) | 7.8 -> 10.2 (-2.4) | 7.2 -> 8.2 (-1.0) |
| Llama-3.1-70B | 90.7 -> 8.6 (+82.1) | 11.8 -> 9.4 (+2.4) | no such arm |
| Qwen2.5-7B / Qwen2.5-14B / Qwen3-8B | 7.7 -> 12.0 / 8.5 -> 11.5 / 9.0 -> 7.5 | 7.2 -> 9.0 / 11.2 -> 10.8 / 8.8 -> 8.5 | 8.2 -> 8.3 / 9.0 -> 8.5 / 8.3 -> 8.7 |
| OLMo-2-7B | 8.7 -> 7.7 (+1.0) | 7.0 -> 4.7 (+2.3) | no such arm |

- **Part A's main number is the paper's own detection measure read the other way.** The names gain (the paper's Eq. 1) is the
  named inflation minus the hidden-names inflation. So the hidden-names inflation equals the named inflation minus the names gain:
  for Llama-3-8B, 33.1 - 32.8 = 0.3 (names gain 32.8, notes/results_dec7_leakage_adjusted.md; options note section 4). Pooled over
  the five small knowing forecasters, the published point values give a leftover inflation of about -0.7 (mean of +0.3, +1.1, +2.1,
  -3.0 and -2.4, minus the memory-free mean of +0.3; my arithmetic on the table). Part A's "removed" reading is therefore close to
  certain before anything is computed. It adds intervals, not a test.
- **The practitioner's number, by point value.** The hidden-names backtest of 2019-20 lands -3.6 to +3.2 points from the named
  forecaster's own after-cutoff accuracy in all six knowing models, while the named backtest is 12.7 to 82.1 points too high (my
  arithmetic on the same cells; options note section 4).
- **The cost after the cutoff, by point value.** Named minus hidden accuracy on 2025-26: exact score -1.7 to +2.7 points; stated
  result -3.4 to +2.4 in the five small knowing models and +4.3 in the 70B (47.3 named, 43.0 hidden; h3.k25.kr.rf, h3.k25m.kr.rf).
- **Exact-score skill with names hidden sits at the guessing level:** 4.8-11.8%, against 11.5% (2019-20) and 15.5% (2025-26) for
  always writing 1-1 on these 200 matches (h1.l31i.k19.const, k25.const). The named forecasters are no better after the cutoff
  (5.3-11.7%).
- **The planted-memory test points the wrong way.** Round rv14 taught Qwen2.5-7B 100 of the 200 test scores before fine-tuning. With
  names hidden, the planted half still gained 4.7 points over the never-planted model (13.7% against 9.0%), against 1.0 on the
  unplanted half (6.3% against 5.3%); three seeds, no interval (rv14p.acc.*). Round rv31 (half the training pool planted, a sham
  model) reports the planted half's names gain as +12.3 [-0.3, +25.0] (rv31.claim). The paper's planted intervals come from code
  whose centring the Dec 7 check found too wide (notes/results_dec7_per_match.md, COVID item; analysis/rv14p_s.py and rv29p_s.py use
  the same weighting).
- **Mistral-Nemo-12B (Part B's model).** Its rv22 forecasters (real Premier League arm, three seeds) score 43.3% exact before the
  cutoff and 11.7% after, names shown (rv22.mn.test_known19.known_real, test_known25.known_real); its pool contrast on 2019-20 is
  +35.33 [+27.12, +43.55] (notes/predictions_rv22_family.md). Its base model knows 31.0% of the 200 test matches (rv22.mn.test19) and
  127 of the 380 matches of 2019-20 by score (analysis/rv37_s.json, per_match, real S P(true) >= 0.5; notes/results_rv37_dec7.md).
- **Mistral-Nemo with names hidden, already published (corrected in Draft 2; implementation review B1).** Draft 1 said no hidden-names
  answer of these forecasters existed. That was wrong (the error came from rv37's registration, line 365, through the options note).
  Round rv28 (notes/predictions_rv28_family_unlock.md, stamped Nov 12, 2026) had the same three adapters (rv22's known_real s42, s43,
  s44) answer test_known19_mask and test_known25_mask (200 + 200) with eval_one_start.py on A5000 cards, and the paper prints the
  result: Mistral-Nemo's names gain +31.8 [+21.7, +41.9] (macros rv28.mn, rv28.mn.ci; analysis/rv28u_s.json: +31.833 [+21.784,
  +41.882]). With the named values above, the hidden-names before-minus-after change on those 200 + 200 is 31.67 - 31.83 = -0.2
  points, and L_B on them (minus the memory-free mean of +0.3) about -0.5. **So the 200 + 200 are seen data.** Part B counts only the
  other 180 + 180, which no Mistral-Nemo forecaster has answered (restore_map.tsv.gz holds no such file), and reuses rv28's six files
  (restored, md5 equal to the restore map) instead of regenerating them.
- **Round rv38** (a different design: forecasters trained to write one answer form) also uses Mistral-Nemo. **Firm rule (design review,
  minor 6):** before the stamp, nobody reads any rv38 accuracy, names gain or probability of the true value about Mistral-Nemo; if
  anything is read, it is listed in the run log and P-B's "blind" label is qualified. Read so far: only rv38's format-level pilot facts
  (form W's names-hidden candidate mass 0.255 and 0.295; RUN_STATE.md). This build read rv38's code only.
- **Re-identification.** No probe has ever asked a model to name the hidden clubs. Two hidden-names test records were read while writing
  Draft 1: the first 2019-20 test record (Norwich at home to Liverpool, "Table: 1st, 73 pts from 25", "Away record: 11-1-0") and the
  worked example's record (a training record). While building Draft 2, one value about that first match was shown by accident: the
  Mistral-Nemo base model's published direct-question probability of its true score (0.18; analysis/rv37_s.json). No other test record
  or per-match value was read; the CPU checks used out-of-set training records only (Free dry run, item 4).
- **Precision of P-B, from real variance (design review M1).** analysis/rv42_s.py --width, on the counted 180 + 180 with names SHOWN
  (rv30's files; nothing of P-B or Part A): each memory-free forecaster in turn stands for Mistral-Nemo and the other three are the
  reference. Standard error 2.1 to 3.0 points, 15 to 24 degrees of freedom; the one-sided 95% bound sits 3.6 to 5.2 points above the
  point. On 380 + 380 it would sit 2.8 to 3.1 above; on 200 + 200, 4.0 to 4.9. (Run log, "P-B's width".)

## Part A: one-page plan (free, after the fact; it runs only after this whole file is time-stamped)
**Label.** Every Part A result is printed and written as "post hoc (after the fact)". Its point values were seen first (the table
above). Its main measure, leftover inflation, equals the named inflation minus the names gain, so it is the paper's own detection
measure read the other way. Part A adds intervals, a known-answer test and a precision table; it is not a test of the remedy. Part B
is the registered test.

**When it runs.** On the laptop CPU (nice -n 10; seconds), only after this whole file is time-stamped, so that the rules of Parts B
and C cannot change after Part A is seen (design review, minor 7: the option of an earlier Part A is removed).

**Code.** analysis/rv42a_s.py is written after the stamp, from this plan alone; its md5 is recorded in the run log before its first run,
and its known-answer checks (below) run first. (Draft 1 listed it among the files to build before the stamp. Part A is labelled post hoc
and its rules are fixed by this text; building it now would add nothing that the stamp protects.)

**Inputs.** Only the paper's one-start answer files restored into rerun/restore_dec7/ and listed in RESTORE_MANIFEST.tsv (md5
78030625c3a9d257083429c55720cb28), read through analysis/permatch_dec7.py's loaders, which refuse any path outside that folder and
check every file's md5 (never the stale two-start files under rerun/; HANDOFF.md section 3). The planted rounds' answers (rv14, rv29,
rv31; a few MB) are streamed from Drive with the project's own Drive client into rerun/restore_dec7/rv42_partA/ after the stamp, each
file checked against restore_map.tsv.gz, and listed in a manifest RESTORE_MANIFEST_rv42a.tsv recorded in the run log. Base-model known
status: analysis/rv37_s.json (per_match, real S P(true) >= 0.5; all 380 of 2019-20; Llama-3-8B, Llama-3.1-8B, Mistral-7B) and the
paper's earlier probe of the 200 (the flags analysis/permatch_dec7.py uses, r13_s.p_true_19; Gemma-2-9B, Gemma-3-12B, the 70B). The
restored planted answers follow the layout rule of the exclusion lists (Checks, item 8; fresh read 3, minor 3).

**Statistics.** The paper's club-aware 95% t interval (analysis/r18_s.py spec and t_based: the dyadic club-robust variance plus a
seed term, Satterthwaite degrees of freedom), with every group difference centred on its own group's per-seed mean (permatch_dec7.py
group_diff, centered=True; the Dec 7 correction). A one-sided 95% upper bound is the upper end of the two-sided 90% interval. The +-5
margin was set in the paper for the real-fake gap after the first after-cutoff results were seen (results.tex line 125); it is fixed
here before any of this round's outcomes (design review, minor 3).

- **A1. Leftover inflation.** For each knowing forecaster: (hidden 2019-20 minus hidden 2025-26) minus the same for the memory-free
  forecasters (the four pooled with equal weight), per match, seeds averaged.
  - Version 1: all ten forecasters, all 380 + 380 matches (the first 200 from the main design, the other 180 from rv30); five seeds
    for the knowing forecasters, three for the memory-free. Also on the first 200 + 200 alone.
  - Version 2: Llama-3-8B, Llama-3.1-8B, Gemma-2-9B, Gemma-3-12B, Mistral-7B; 200 + 200; three seeds; reference: the three Qwen
    forecasters' version 2 (OLMo-2-7B has no such arm).
  - **Rule:** "removed" if the one-sided 95% upper bound is below +5 points; "some left" if the 95% interval lies above zero; "unclear"
    otherwise. Main reading: the five small knowing forecasters pooled (equal weights). Reported beside it: the same pool without
    Mistral-7B, the 70B alone (version 1 only), and each forecaster alone.
- **A2. The price of the remedy.** On 2025-26, named minus hidden accuracy (version 1), for exact score, stated result (the
  forecaster's result line) and the result implied by its score, per forecaster and pooled. **Rule:** "no real cost" if the 90%
  interval lies inside +-5 points; "costs" if the 95% interval lies above zero; "unclear" otherwise.
- **A3. The practitioner's number.** The hidden-names backtest on 2019-20 minus the named forecaster's accuracy on 2025-26, beside
  the named backtest's own gap, each with its interval (version 1; 380 + 380 and 200 + 200).
- **A4. Leftover memory, match by match.** Split 2019-20 by whether the base model knows the match (P(true) >= 0.5). Hidden-names hits
  on known matches minus hits on the rest, minus the same split in the memory-free forecasters. Also each run's hits above its own
  shuffled answers (answers permuted across matches within a season, 1,000 shuffles, seed 42), so a change in the season's score
  mix cannot pass for memory. Descriptive.
- **A5. The known-answer test (planted memory).** For each planted round with names-hidden answers (rv14 and rv29: planted against
  never-planted Qwen2.5-7B; rv31: planted against the sham model), paired by seed: the hidden-names gain on the planted half (planted
  minus reference, 2019-20) minus the same gain on the unplanted half, and both halves' gains, with names shown and hidden.
  **Rule:** "hiding names let planted memory through" if the planted-minus-unplanted hidden gain has a 95% interval above zero;
  "bounded below +5" if its one-sided 95% upper bound is below +5 (design review, minor 10); otherwise "too small to tell". Reported as
  it comes out, even if it narrows the claim (options note section 7, item 6).
- **A6. How much after-cutoff data the simplest check needs.** From the same per-match variances, the smallest before-minus-after
  difference that 50, 100, 200 and 380 after-cutoff matches detect with power 0.8 (one-sided 5%), named forecasters. Descriptive.
- **Outputs and checks.** analysis/rv42a_s.py writes analysis/rv42a_s.json and nothing else. Known-answer checks run first and stop the
  script on any failure: the version 1 and 2 cells above recomputed to one decimal; permatch_dec7.py's K4 (names gain) and K11
  (centring) reproduced; A1's point equal to the named inflation minus the names gain on the same matches, to 1e-9; rv14p_s.json's
  "planted" record reproduced with the old weighting before the corrected one is used.

## Part B: registered and blind, in Mistral-Nemo-12B (counted: version 1 on the other 180 + 180)

### Forecasters
- **Version 1 (counted).** rv22's three Mistral-Nemo-12B-Instruct forecasters (mistralai/Mistral-Nemo-Instruct-2407, revision
  04d8a90549d23fc6bd7f642064003592df51e9b3, the cluster cache's), real Premier League arm, seeds 42, 43 and 44, trained Nov 8, 2026 on
  RTX A5000 cards with the paper's settings (code/train_adapter.py: QLoRA rank 16, three epochs, learning rate 2e-4, effective batch 16),
  COMPUTE_DTYPE=bfloat16 and MERGE_SYSTEM=1, on rerun/r7f2/prompts/train_known_real.jsonl (md5 fc128c5138c6fd294da70f90d5248e24) with
  eval_small.jsonl (9e793e8c95bd96fc3eba245efb893cfb).
  - **How rv22 trained, checked (new in Draft 2).** rv22's job script sets only COMPUTE_DTYPE, while rv22's registration and rv38 say
    MERGE_SYSTEM=1. The dry run settled it from rv22's own training log (Drive 2026-11-08/rv22_family/logs/
    rv22-train-mn-known_real_s42-13483433.log: 1.463e+05 tokens after three epochs): the 192 training texts give 146,286 tokens over
    three epochs with the system text merged into the user turn and 133,614 without (tokcheck_rv42.py, real tokenizer). So rv22 trained
    with MERGE_SYSTEM=1, and version 2 does the same.
  - **At test the setting changes nothing.** Mistral-Nemo's chat template puts the system text at the top of the last user turn, as the
    merge does: for all 760 hidden-names test prompts and the 2 out-of-set prompts, the text with MERGE_SYSTEM=1 equals the text
    without it (0 differ; dry run). rv28's .meta lists no MERGE_SYSTEM and rv38 set it; both build the same prompts.
  - **Restored** from Drive (2026-11-08/rv22_family/runs_rv22/mn/known_real_s<seed>/, every file of each folder, streamed through the
    laptop into the cluster's runs_rv42_in/mn/known_real_s<seed>/; restore_rv42.sh), each file's md5 equal to the restore map's on Drive
    and on the cluster: adapter_model.safetensors s42 c3318c69189a3d668f0f2d42ad2d323d, s43 8839cb355aa0665791f61c0792491785, s44
    1391069bc119acae87284c1dcb55abab; the full list is rerun/restore_dec7/RESTORE_MANIFEST_rv42.tsv (md5 below). tokenizer.json is the
    deduplicated copy of known_fake_s42's (a3349cb8...), as for rv38's seed 42; harmless, because eval_one_start.py loads the tokenizer
    from the base model, not from the adapter folder (implementation review, minor 1). rv38's restored copy of seed 42 is never read.
- **Version 2 (reported, not counted).** Three new Mistral-Nemo forecasters, seeds 42-44, trained exactly as version 1 except on
  rerun/r8h1/prompts/train_knownmask_real.jsonl (md5 447488fbd843b2a2168910a8429c0c11; the same 192 matches and targets with names
  hidden, the file the main design's version 2 used), with the same names-shown eval_small.jsonl (as rerun/code/r8h1_job.sbatch did),
  COMPUTE_DTYPE=bfloat16 and MERGE_SYSTEM=1. Comparing version 2 with the November version-1 adapters assumes that today's environment
  trains as November's did; rv38's training anchor (Llama-3-8B, within 0.02) supports this, and no Mistral-Nemo training anchor is run
  (implementation review, minor 9; stated, not tested).
- **Why Mistral-Nemo.** It has the strongest memory of the models runnable without a login token (What is already known), and no
  check of this round was chosen on it. The 70B and the Gemma models cannot be run (they need a login token; the owner's Dec 7
  decision), so they appear in Part A only.

### Tests and decoding
- **The counted files:** rv30's test_rest19_mask.jsonl (180; dbaf9922d6c0711fe10bde4d57972438) and test_rest25_mask.jsonl (180;
  19d0d5f1ea7cb3fcdce0c1d0defe873a). **Reused for the reported 200 + 200:** rv28's answers to rerun/r7f2/prompts/test_known19_mask.jsonl
  (200; 4317ce7564f3ad014c98313fe2b69aa2) and test_known25_mask.jsonl (200; fb7b9eb37418410200abb45b9055d515), restored to
  rerun/restore_dec7/rv42_inputs/results_rv28/mn/ (laptop) and results_rv42_in/rv28/mn/ (cluster), md5 613ae7cf..., e0fa5e63...,
  709bddbe..., c475ff08..., ccad3878..., 6437a31f... (s42, s43, s44; 2019-20 then 2025-26), equal to the restore map. **Version 2**
  answers all four files. The job reads its own byte-for-byte copies in data/prompts_rv42/b/ (MD5SUMS below). The builder checks that
  each hidden file lists the same fixture ids in the same order as its names-shown twin (test_known19.jsonl fd98aaef..., test_rest19.jsonl
  78c57799..., test_known25.jsonl 9ead1546..., test_rest25.jsonl c8f4c507...), that the 200 and the 180 of a season share no id, that
  every hidden record is marked anonymized, and that no club name of the season appears in any hidden record.
- **Decoding:** the paper's, unchanged: code/rv17/eval_one_start.py (one start token; sampling at temperature 0.1, top-p 0.9,
  repetition penalty 1.1; its own seed handling, seed 42 once per process, so --limit k reproduces the first k answers of a full file),
  one prompt at a time, two answer processes per card (rv22's measured 8.9 GB each), settings COMPUTE_DTYPE=bfloat16 MERGE_SYSTEM=1, the
  model staged to node disk as rv38 did. Exact score, stated result and result implied by the score are read from each answer by the
  paper's parser (the study's src/parsing.py, md5 8e533a2571cc731a1cfcf87ad8232be8, copied unchanged to code/rv42/parsing.py;
  implementation review, minor 2); an answer that does not parse counts as wrong, as in the paper.
- **Card:** RTX A5000 for every Part B job (rv22's and rv28's card; exact reproduction holds only on the same card model). Four nodes
  with known faults are excluded (fitz-01, -20, -31, -32: a newer driver, slow model loads, a node that once returned NaN, slow staging),
  as in rv38's batches: a scheduling choice that changes no value, written in the job script.

### Reproduction anchor (implementation review B1 and M6)
- Each version-1 adapter answers the first 8 questions of test_known19_mask.jsonl, and the answers must equal rv28's stored ones
  character for character. This tests the exact names-hidden prompts Part B counts, the restored adapters and rv42's own job script.
- rv38's pilot already reproduced rv22's seed-42 forecaster in today's environment (8 of 8 names-shown answers on an A5000;
  notes/run_rv38_pilot.md, "Reproduction"; options note section 7, item 4, satisfied).
- **Anchor cards** (rerun/rv42/anchor_cards_rv42.tsv, from rv28's .meta files): s42 compsci-cluster-fitz-24 (job 13762884), s43 fitz-13
  (13762885), s44 fitz-13 (13762886); all RTX A5000, eval_one_start.py 96bc1635..., COMPUTE_DTYPE=bfloat16. rv22's names-shown answers
  came from fitz-02 (24,564 MiB card), fitz-26 and fitz-27 (23,028 MiB cards); both card sizes are RTX A5000.
- **If an adapter fails** (fewer than 8 of 8): one retry of its 8 anchor answers, pinned to the node that made rv28's file (if that node
  is not excluded), decided and submitted before any hidden-names output of that adapter is read (submit_rv42.sh anchor SEED NODE; the
  retry writes anchor_retry_s<seed>, never over the first file). The adapter enters only if the retry gives 8 of 8; otherwise it is
  excluded (logs/rv42/excluded_rv42.txt) and this is reported (design review, minor 5).

### The measure (design review M2; implementation review M1)
- **Exact terms of L_B** (analysis/rv42_s.py, lb_terms and club), each term a seeds x matches matrix of exact hits:
  (+1, "mn", test_rest19_mask), (-1, "mn", test_rest25_mask), and for each of q7i, q14i, q3 and o7i: (-1/4, own label,
  test_rest19_mask) and (+1/4, own label, test_rest25_mask). The reference forecasters' names-hidden answers are rv30's restored files
  (three seeds each). L_B x 100 is in points. (Those reference files were made by code/eval_adapter.py, "kind original" in their
  .meta, not eval_one_start.py: they are the paper's own files for these four models, whose tokenizers add no start token, and the same
  files permatch_dec7.py uses; fresh read 3, minor 4.)
- **What "blind" means here (fresh read 3, minor 5).** Every rule of P-B was fixed before any counted answer existed. The pilot's 16 + 16
  answers of seed 42 are part of the counted 180 + 180, and their answer distributions are read at the pilot (as every pilot is read);
  after that the one-pass rule forbids any change.
- **Interval:** r18_s.spec keeps, per season, the matches every term shares and drops the rest (the count is reported; 180 per season
  expected); r18_s.t_based adds one dyadic club-robust block per season (20 clubs, each season centred on its own mean, the two seasons
  independent and their variances added; the larger of the dyadic and the independent-match variance; the club term has 19 degrees of
  freedom) and one seed term per forecaster label (Mistral-Nemo's and each reference forecaster's own), with Satterthwaite degrees of
  freedom. The one-sided 95% upper bound is the upper end of the 90% interval.
- The loaders are copies of the closures inside permatch_dec7.main() (they cannot be imported); analysis/rv42_s.py says so, and its
  known-answer checks run them on real files (Free dry run, item 7).

### Prediction P-B and its reading (fixed now)
- **P-B.** With names hidden at test, Mistral-Nemo's forecasters show no leftover inflation beyond the paper's margin on the matches
  they have never answered: the one-sided 95% upper bound of L_B on the other 180 + 180 is below +5 points.
- **Readings**, the first that applies:
  - **"not tested"** if fewer than two of the three version-1 adapters pass the reproduction anchor, or fewer than two seeds' two counted
    files are complete after the one retry;
  - **"held, some left"** if the upper bound is below +5 and the 95% interval lies above zero (within the margin, but some left; design
    review, minor 1);
  - **"held"** if the one-sided 95% upper bound is below +5 points;
  - **"failed" (some left)** if the 95% interval lies above zero;
  - **"inconclusive"** otherwise (counted in the paper's tally as "failed in part", with the interval's width as the reason).
- **With two adapters** (one excluded at the anchor), the seed term has 1 degree of freedom and Satterthwaite can shrink the total
  sharply; the test still runs, and "inconclusive" becomes more likely (design review, minor 4; stated now).
- **Why version 1 on the other 180 + 180 alone is counted.** Version 1 uses the same forecasters as the named backtest, so it is the
  practitioner's remedy for an existing forecaster (options note section 7, item 1). The other 180 + 180 are the only matches whose
  answers nobody has seen; counting 380 + 380 would put 200 + 200 already published (L_B about -0.5) into the test. The price is power
  (next item), stated plainly.
- **Power, from real variance (design review M1; What is already known).** If hiding names removes the inflation completely, P-B reads
  "held" with probability about 0.47 to 0.74; with a true leftover of +1 point, about 0.34 to 0.57; with +2, about 0.23 to 0.38
  (analysis/rv42_s.py --width, names-shown stand-ins; the real reference has four forecasters, not three, so the real width is slightly
  smaller). So a small real leak gives "inconclusive" about half the time, and the paper must be ready to report "failed in part".

### Reported beside it (not counted)
- L_B on 380 + 380 (labelled "includes the 200 + 200 answered and published in round rv28") and on 200 + 200 alone (rv28's answers, the
  paper's cells), and each seed's own value.
- The two-sided equivalence reading: whether the 90% interval lies inside +-5; and "over-corrects" if the 95% interval lies below -5
  (design review, minor 2).
- L_B on hits above each run's own shuffled answers (A4's method), and parse rates per season (unparsed answers count as wrong, so a
  season difference in parse rates would move L_B; design review, minor 8).
- **Version 2:** its leftover inflation on 380 + 380 against the same version-1 reference (a train-test mismatch in the reference,
  stated), and on 200 + 200 against the three Qwen forecasters' version 2.
- **Named against hidden** on 200 + 200: Mistral-Nemo's named inflation (+31.6 by published values) and rv28's published names gain
  (+31.8), cited, not recomputed as new; and L_B's upper bound as a share of the named inflation (5 points is 16% of +31.6).
- **Cost after the cutoff** on the 200 of 2025-26: named minus hidden accuracy (exact score, stated result, result implied by the
  score), with A2's rule (reuses rv22's and rv28's answers).
- **The practitioner's number:** the hidden backtest of 2019-20 (380) minus the named forecaster's 2025-26 accuracy (200).
- **Leftover memory by match:** version-1 hits on the 127 matches the base model knows by score against the other 253 (rv37's flags),
  minus the same split in the memory-free forecasters; and against Part C's re-identified matches (Part C, link).
- Parse rates, answer distributions, and every gate's numbers.

## Part C: can the base models name the hidden clubs? (counted)

### Models
The seven base models already cached and checked on the cluster for rv37, at the same revisions (rerun/rv42/models_rv42.sh) and 4-bit
NF4 loads (notes/predictions_rv37_probes.md, Models), but with float32 scoring (below):
- **Counted (pooled):** Llama-3.1-8B, Llama-3-8B and Mistral-Nemo-12B. These are the knowing base models whose forecasters' hidden-names
  backtests this round reads (Part A for the two Llamas, Part B for Mistral-Nemo).
- **Reported, not counted:** Mistral-Small-24B (knowing, but no hidden-names forecaster exists; the slowest model, first in the cut
  order); Mistral-7B v0.3 (weak knowing); Qwen2.5-7B and OLMo-2-7B (know no scores; they show how far club strength alone goes).

### Questions (plain text with one worked example, no chat template)
- **Record text:** the hidden-names user message of the forecaster's own test question, without its last line ("Predict result,
  score, and reasoning.") and without trailing blank lines. It is the same text the forecasters see.
- **Prompt** (two questions per match, one about each club):
  "{example record}\nQuestion: Which Premier League club is Team A? Answer with the club's name only.\nAnswer: Hull City\n\n{record}\n
  Question: Which Premier League club is Team A? Answer with the club's name only.\nAnswer:". For Team B the question says "Team B"
  and the example's answer is "West Brom".
- **Worked example (fixed now):** line 2 of rerun/r8h1/prompts/train_knownmask_real.jsonl (fixture 17572; the second line, index 1 when
  counting from zero), Hull City at home to West Brom, 2016-17, 1-1, the first line of that file in which both clubs are outside both
  test seasons' lists (implementation review, minor 3). Neither club is a candidate in either season, so copying the example cannot add
  to any candidate. It is a training-pool match, never a test match.
- **Fallback wording (fixed now; used only under the candidate-mass rule):** "Question: Name the club shown as Team A in these
  statistics.\nAnswer:" (Team B likewise), in the example and the probed question alike; everything else unchanged.
- **Files** (rerun/rv42/make_rv42_prompts.py; data/prompts_rv42/c/): 2 seasons x 2 sides x 2 wordings = 8 files of 380 questions
  (c_{19,25}_{A,B}_{main,fb}.jsonl, each season's 200 then its 180, in the forecasters' order), the positive control c_pc.jsonl (40), and
  the CPU check's out-of-set files x_main, x_fb, x_pc; all listed in data/prompts_rv42/MD5SUMS (md5 below). Truth: Team A is the
  record's home club, Team B its away club (the record's metadata).

### Candidates and name variants (fixed now)
Each season's candidates are its 20 clubs, each with the variants listed (the record's own club name first). A club's probability is
the sum over its variants; the 20 sums are divided by their total; the total before dividing is the **candidate mass**. Each
candidate is scored as " {variant}" followed by a blank line, teacher-forced, so the variants are distinct complete answers and their
probabilities add.
- In both seasons: Arsenal | Arsenal FC; Aston Villa | Villa; Bournemouth | AFC Bournemouth; Brighton | Brighton & Hove Albion |
  Brighton and Hove Albion; Burnley | Burnley FC; Chelsea | Chelsea FC; Crystal Palace | Palace; Everton | Everton FC; Liverpool |
  Liverpool FC; Manchester City | Man City; Manchester United | Man United | Man Utd | Manchester Utd; Newcastle | Newcastle United;
  Tottenham | Tottenham Hotspur | Spurs; West Ham | West Ham United; Wolves | Wolverhampton Wanderers | Wolverhampton.
- 2019-20 only: Leicester | Leicester City; Norwich | Norwich City; Sheffield Utd | Sheffield United; Southampton | Saints; Watford |
  Watford FC. (45 candidate answers.)
- 2025-26 only: Brentford | Brentford FC; Fulham | Fulham FC; Leeds | Leeds United; Nottingham Forest | Nott'm Forest | Nottm Forest |
  Forest; Sunderland | Sunderland AFC. (47 candidate answers.)
- Draft 2 adds "Manchester Utd" and "Nottm Forest" (implementation review, minor 4); the candidate-mass rule protects the rest.
- The clubs and their record names were read Dec 8 from the four hidden test files' metadata (20 clubs per season, 38 appearances
  each). The builder checks that every record's two clubs are in its season's list, that no variant belongs to two clubs, and the
  counts 45 and 47.

### Positive control
The first 40 matches of 2019-20 (test_known19_mask order), Team A question, main wording, with "Venue hidden" replaced by the
match's real venue from its names-shown twin (for example "Carrow Road"); the example keeps "Venue hidden". A base model that can
name clubs at all names the home club from its ground. A model whose top-1 accuracy here is below 0.5 cannot enter Part C's pool,
because a probe that cannot find a club from its ground cannot show that the clubs are anonymous. Four of the 40 venues contain the
club's name or a listed variant (Villa Park twice, Tottenham Hotspur Stadium twice); that is fine for a control (implementation
review, minor 5).

### Scoring and decoding
- **Float32 scoring** (the rv38 lesson: in 16-bit arithmetic, batched and one-at-a-time scoring of the same rows differed by up to
  2.5 in log-probability; notes/run_rv38_scoring_fix.md). Part C's scorer, rerun/rv42/club_probe_rv42.py (cluster code/rv42/), has its
  own copy of rv38's three load settings: every module that is not 4-bit in float32, the 4-bit NF4 weights (double quantization)
  multiplied in float32, and TF32 products on; sdpa attention. It refuses to score in any other state and prints "SCORING ARITHMETIC
  float32 with TF32 products" in its log; the job refuses a log without that line. rv38's files are not run or modified.
- **Start tokens (implementation review M2).** Every prompt and candidate is encoded with the model's start token
  (add_special_tokens=True, as rv37_forms.py); a tokenizer that puts any special token after the text is refused. Measured at the dry
  run: one start token for the two Llamas and the three Mistral models, none for Qwen2.5-7B and OLMo-2-7B (their tokenizers add none, as
  in rv37), never an end token.
- **The blank line as the model reads it (new in Draft 2; the rv39 lesson).** Inside every prompt the example's blank line is followed
  by the next record's first word ("Premier"). Each candidate's tokens are therefore cut from the tokenization of the candidate, the
  blank line and "Premier", and the cut must fall on a token boundary; the prompt's tokens must be an exact prefix of every candidate's.
  The dry run counted 0 failures in all seven tokenizers over every question of every file.
- **One cached prompt per question.** The prompt runs once; its cache is copied for the candidates, which run right-padded with an
  attention mask, in K groups (K = the model's registered split, below), and only their own tokens are scored (the method of
  rerun/code/gridfix_fine.py, md5 872d4922038912396a4d93609af4b001, measured 7.5 times faster than running the whole prompt for each
  answer; memory note gpu-sharing-measured; the padding is new code, checked below).
- **Memory plan (implementation review M4).** The split K is fixed now, per model, as the smallest of 1, 2 and 4 whose card-memory
  estimate (tokcheck_rv42.py: 4-bit weights plus float32 embeddings and head, the float32 cache of every candidate at the longest
  prompt, the candidate logits, 1.5 GiB margin) is at or under 22,000 MiB (the smaller A5000, 23,028 MiB, less a margin): Llama-3.1-8B
  1, Llama-3-8B 1, Mistral-Nemo 1, Mistral-Small 2, Mistral-7B 1, Qwen2.5-7B 1, OLMo-2-7B 2 (OLMo-2-7B has 32 key-value heads, a 1 MiB
  float32 cache per token). The plain check runs one sequence at a time and keeps only the candidate positions' logits. The pilot's
  memory check (the first task of each Part C pilot) scores the largest question at the registered split and prints the peak against
  the bar; a peak over the bar is a flag, and the next larger split (2, 4, then 8) is written to logs/rv42/split_rv42.txt before the
  batch. An out-of-memory stop is a technical failure retried once with the next larger split, recorded before the retry.
- **The registered fallback if the cached scorer fails its gate (design review M4).** If a model fails the pilot's same-scoring gate
  and no code fault is found, that model is scored by the plain forward pass of each full sequence (the same float32 load; "<tag> plain
  <reason>" in logs/rv42/plain_rv42.txt), decided before any of its probabilities is read, at the no-cache price. Part C is registered at
  5.0 GPU-hours, the no-cache price, so the cap arithmetic covers it.
- **Why the pilot's limits (0.10 in log-probability, 0.02 in club probability) are safe (implementation review M3c).** A CPU in float32
  cannot show TF32 noise; the limits rest on GPU evidence: rv38's float32-with-TF32 confirmation gave worst differences of 0.018-0.036
  in log-probability across four models, Mistral-Nemo 0.0234 (notes/run_rv38_scoring_fix.md, confirmation table); a 0.036 shift moves a
  club near 0.5 by about 0.009. (The dry run's 4-bit CPU numbers are not evidence either way: the CPU's 4-bit kernel rounds
  differently for different batch shapes; Run log.)
- **Greedy answers** (format only; no measure uses them): at the pilot only, on the pilot's questions and the positive control; no
  repetition penalty, at most 12 new tokens. Parser, fixed now: the text before the first newline, spaces stripped at both ends and
  one final full stop removed, compared case included with each listed variant; anything else is "outside the list".

### Measures (analysis/rv42_s.py; every share x 100)
- Per question: the normalised probability of each club, the top-1 club, P(true club) and the candidate mass.
- Per model and season: **top-1 accuracy** (share of the 760 questions whose top-1 club is the true one; chance 5%); **pair
  re-identification** (share of the 380 matches whose two top-1 clubs are both right; chance 0.25%); mean P(true club); mean
  P(true pair) (the product of the two clubs' P(true)).
- **At-risk share (counted; design review B1, fix (a)).** Per counted model m and 2019-20 match i, a_m(i) = 1 if both top-1 clubs are
  right AND base model m knows the match (known match, Terms). Pooled per match over the counted models in the pool: a(i) = their mean;
  **R** = 100 x the mean of a(i) over the 380 matches of 2019-20.
  - **Why this bounds the leak.** A forecaster can recall a remembered score only for a match it can tell apart from the others; with
    the season shown, that needs both clubs. A match that the base model neither re-identifies nor knows cannot add a recalled score,
    whatever the route (memory of the 2019-20 table or club strength). If at most 5% of matches are both re-identifiable and known, a
    forecaster that recalled every one of them could raise the exact-score backtest by at most about 5 points: the paper's margin. No
    2025-26 reference is needed (identifying a 2025-26 match is harmless; no model knows any 2025-26 score; rv37's V1).
  - **Interval:** club-aware, as rv37's part (a): the dyadic club-robust variance (r18_s.t_based on one row) over the 380 matches of
    2019-20 (the clubs of the real fixture), centred on the season's mean; the larger of the dyadic and the independent-match variance;
    a t interval with 19 degrees of freedom. The probe has no randomness, so there is no seed term.
- **Probe sensitivity (design review M3).** The pooled 2025-26 top-1 accuracy (per match, the mean over the pool's models of the two
  questions' top-1 hits; same interval on the 380 matches of 2025-26). Any answer that ignores the record (one club always, or the
  home side's usual club) scores exactly 5% in expectation, because each club is the truth in 5% of the questions; so a 95% interval
  above 5% shows that the probe reads the statistics.
- **A known caveat (design review M6).** Asking the base model misses 40-53% of the recall above the names-hidden level in four of the
  six knowing models (paper_v2/macros.tex r16.ph.miss.min, r16.ph.miss.max). A base model may fail to name clubs that a fine-tuned
  forecaster could still use. So P-C bounds what the **base models** can identify, not what the forecasters can; the link analysis
  (below) is the stated bridge, labelled descriptive, and P-C held alone never carries "the hidden-names questions are anonymous to the
  forecasters".
- **The strength bias (design review, minor 12).** The models' sense of club strength comes from before mid-2025, and 2019-20's table
  fits it better than 2025-26's, so re-identification can be easier in 2019-20 even with no memory of 2019-20. The two models that know
  no scores (Qwen2.5-7B, OLMo-2-7B) show its size, but they may still know the 2019-20 table (who won, who went down) without knowing
  scores, so their gap mixes table memory with the stale sense of strength. Said wherever their gap is used.

### Prediction P-C and its reading (fixed now)
- **P-C.** The hidden-names questions let the knowing base models re-identify few matches whose score they know: the one-sided 95% upper
  bound of R is below 5 points.
- **Pool entry.** A counted model enters the pool only if (a) its candidate mass passes the rule below (main or fallback wording),
  (b) its positive control's top-1 accuracy is at least 0.5, and (c) it passed every terminal gate.
- **Readings**, the first that applies (order fixed by fresh read 3, M1):
  - **"not tested"** if fewer than two counted models enter the pool;
  - **"failed"** if the lower end of R's 95% interval is above 5 points (R is never below zero, so "above zero" would be no test). This
    comes before the sensitivity condition because a probe that ignores the record names the same club for every Team A question and
    the same for every Team B question, so it re-identifies at most one of the 380 matches (0.26%); an R above 5 cannot come from it;
  - **"not tested"** if the probe does not read the statistics (the pooled 2025-26 top-1 accuracy's 95% interval does not lie above
    5%: "not tested, the probe does not use the statistics");
  - **"held"** if the one-sided 95% upper bound of R is below 5 points;
  - **"inconclusive"** otherwise (counted as "failed in part" in the tally).
- **Width.** In the design reviewer's simulation (made-up identification rates; scratchpad dec8/review_rv42_design_sim/pc_power.py) R's
  bound sits about 1.3-2.2 points above its point; the dry run's stand-in scenarios gave 0.5-4.5 (Run log).
- **Candidate-mass rule (fixed now; options note section 7, item 3).** At the pilot, for each model, the mean candidate mass of each
  of its four pilot files (2019-20 and 2025-26, Team A and Team B) must be at least 0.5 (rv37's wording line). If any is below 0.5,
  that model alone switches to the fallback wording (its files are built and pinned before the stamp), with the line "<tag>
  fallback <reason>" written to logs/rv42/wording_rv42.txt and the run log before its pilot is repeated once. If any fallback pilot
  file is below 0.5, that model reads "not measured" in Part C and this is reported. The rule is truth-free and applies to every
  model alike; the switch is per model because each comparison stays inside one model. On the out-of-set CPU rows every model's mean
  mass under the main wording was at least 0.5 (Run log).
- **How the switch runs (fresh read 3, B1).** The fallback pilot is its own task: submit_rv42.sh stage `cfb <tag>`, only after that
  model's main pilot printed "WORDING SWITCH" and the wording line exists, once per model (a second one is refused), job name
  pr-rv42-cpilotfb-<tag>, the pilot's limit. It writes into the same pilot folder under its own names (plan_pilot_fb.json,
  probe_pilot_fb.log, dist_pilot_fb.json, the _fb score, check and generation files, MD5_OUTPUTS_pilot_-_fb) and its own done marker; the
  main pilot's files and the positive control are kept and reused. The job refuses a fallback pilot whose main pilot has not run, and a
  batch in the fallback wording with no fallback pilot. Stage "c" takes a model only if its pilot of record (the fallback pilot if the
  wording line names the model, else the main pilot) printed its PASS line, or stopped only on the same-scoring gate (exit 9) with a
  "<tag> plain <reason>" line (the registered plain fallback), and printed "WORDING PASS (<tag>, wording <main|fb>)"; it needs a backup
  labelled "pilotfb" if any fallback pilot ran. A fallback pilot costs at most its pilot limit (0.33-0.58 GPU-hours), outside the
  registered 8.2 but inside the cap of 10; the guard counts it before submission and the release rule runs after it (minor 6).

### Reported beside it (not counted)
- The absolute 2019-20 pair re-identification rate with its interval (the direct answer to the Limitations sentence on identifiable
  matches), the same in 2025-26, and the gap G = pair 2019-20 minus pair 2025-26 with its interval (the two seasons independent).
- The soft at-risk share: the mean over 2019-20 of P(true pair) x the base model's P(true score).
- Each model's own top-1, pair rate, mean P(true club), mean P(true pair), mass, wording, at-risk share and G, with intervals; the two
  no-memory models' gaps and the counted pool's gap minus theirs (the strength bias above); top-1 accuracy by club and by stage of the
  season (rounds 1-10 against 11-38); Mistral-Small and Mistral-7B.
- **Link (descriptive; the bridge of the caveat above):** in 2019-20, the forecasters' hidden-names exact hits (Llama-3-8B and
  Llama-3.1-8B from the main design, five seeds; Mistral-Nemo from Part B and rv28) on the matches their own base model re-identifies
  against the rest, minus the same split in the memory-free forecasters.

## How the paper counts this round
- Two registered tests: **P-B** (held, failed, failed in part, or not tested) and **P-C** (the same). "Held, some left" counts as held,
  with its interval. "Not tested" is listed apart, with its reason, never as held or failed.
- Part A is listed as post hoc with its rules, never in the tally of registered tests.
- A failed prediction is reported as failed, with its number. Nothing in the design changes because of it.

## Expectation (guesses written before any job, so the outcome can surprise us)
- **Part A.** A1 "removed" in the pooled reading with near certainty (point about -0.7, What is already known); the 70B alone
  likely "unclear" (point +2.4 on 200 + 200, one model). A2 "no real cost" for exact score in most forecasters; the 70B's stated
  result likely "unclear" or "costs" (+4.3). A5: "let through" 0.3, "bounded below +5" 0.2, otherwise "too small to tell".
- **P-B.** If hiding names removes the inflation, "held" comes out with probability about 0.5-0.75 (real-variance width above); with a
  small real leak of 1-2 points, about 0.25-0.55. Overall: held 0.45, inconclusive 0.40, failed 0.10, not tested 0.05.
- **P-C.** Late in a season the table and record point clearly at the strongest and weakest clubs (Liverpool's 2019-20 record is
  famous), so we expect some pairs re-identified in 2019-20; the known matches may well be the famous ones. Held 0.35, inconclusive
  0.35, failed 0.20, not tested 0.10.

## What the paper says under each outcome (draft wording; plain wording to be checked later; design review M5)
- **Every remedy sentence carries the floor answer:** with names hidden, exact-score accuracy sits near always writing 1-1 (11.5% and
  15.5% on these 200 matches), but the named forecasters are no better after the cutoff (5.3-11.7%), so "no inflation because no
  skill" does not explain the result.
- **A1 "removed" and A2 "no real cost" (post hoc):** "After the fact, hiding the club names, date, round and venue leaves at most X points
  of inflation in our ten forecasters [interval]: the hidden-names backtest before the cutoff comes within X points of after-cutoff
  accuracy, against Y points with names shown. This is our detection measure read the other way, so it is not a separate test."
- **A1 "some left" in a forecaster:** "Hiding names removes most of the inflation but leaves X points [interval] in M." Practical
  check 1 then says to measure what is left, not to trust the mask.
- **A2 "costs" (likely only the 70B's stated result):** "Hiding names also costs the 70B X points of honest result accuracy after the
  cutoff, so it measures a backtest; it should not be used to build the forecaster."
- **A5 "let through":** "In the one test where we planted memory, hiding names still let X points through [interval], so hiding
  names can fail." The remedy claim narrows to memory from pretraining at these model sizes. Otherwise the gain and its interval are
  given ("bounded below 5 points" or "the planted test is too small to tell").
- **P-B held:** "In Mistral-Nemo, which we did not use to choose this check, on 180 + 180 matches none of its forecasters had answered,
  the hidden-names backtest showed at most X points of inflation (point P; registered bound 5 points; at most Z% of its +31.6 points
  with names shown)." Never "removed" for "within 5 points": 5 points on a hidden-names exact-score rate of about 7-12% is a large
  relative effect.
- **P-B failed or inconclusive:** "Our registered test in a model we had not used was [failed / inconclusive] (L_B = X [interval]).
  After the fact, in the ten existing forecasters, hiding names left Y points [interval]; this second result is not a registered test."
  The remedy claim is then limited, and labelled as after the fact.
- **P-C held:** "On average over the base models in the pool, at most X% of 2019-20 hidden-names matches are both re-identified by a
  base model and known to it by score (registered bound 5%; Mistral-Nemo alone A%, Llama-3-8B B%, Llama-3.1-8B C%); the base models
  name both clubs of Y% of 2019-20 matches and Z% of 2025-26 ones. This bounds what the base models can identify; a fine-tuned forecaster
  may identify more." R is a pooled average, not a bound for each model (fresh read 3, minor 1), so each model's own R is always given
  beside it, Mistral-Nemo's (the Part B model) first. This replaces the Limitations sentence on identifiable matches.
- **P-C failed, with P-B held (registered) or A1 "removed" (after the fact):** "The base models re-identify and know X% of 2019-20
  hidden-names matches [registered]. Yet the hidden-names backtest showed no inflation beyond the margin [registered in Mistral-Nemo /
  after the fact in our ten forecasters]. A practitioner should still run this check, because a larger model may use it." Each half
  names its source; the strength bias and the no-memory models' gap are stated beside it.
- **Re-identified matches carry the leftover hits (link):** "Matches the base model re-identifies carry the leftover recall, so asking
  the base model to name the hidden clubs is a cheap screen." Descriptive only.
- **Always:** the claim stays with structured inputs (masking is known to fail on text questions; the paper cites Lopez-Lira et al.),
  and the 70B and the Gemma models appear only in Part A.

## What later rounds can cite (keys, fixed now)
- analysis/rv42a_s.json (Part A, post hoc): a1.{l3i,l31i,g2i,g3i,mi,l70i,pool5,pool4_no_mi}.{v1_380,v1_200,v2_200}.{point, ci90, ci95,
  upper95_one_sided, reading}; a2.{model,pool5}.{ex,rf,sf}.{point, ci90, ci95, reading}; a3.{model}.{hidden_gap, named_gap}.{point,
  ci95}; a4.{model}.{known_minus_rest, above_shuffle}; a5.{rv14,rv29,rv31}.{planted_half, unplanted_half, contrast}.{shown,hidden}.{point,
  ci95, reading}; a6.{n50,n100,n200,n380}.{model}; label "post hoc".
- analysis/rv42_s.json (Parts B and C; the names exactly as analysis/rv42_s.py writes them, fresh read 3, M4):
  b.{v1_180, v1_380, v1_200}.{point, ci90, ci95, upper95_one_sided, per_seed, n, p, df, se, se_club, se_seed, label,
  equivalence_90_inside_5, over_corrects, above_shuffle_point}; b.reading; b.parse.{test_rest19_mask, test_rest25_mask};
  b.share_of_named_inflation_upper; b.named_200 and b.names_gain_200 (cited, with their sources); b.{v2_380, v2_200}.{point, ci90, ci95,
  upper95_one_sided, n, seeds}; b.cost_25.{exact, result_first, score_first}.{point, ci90, ci95, reading}; b.practitioner;
  b.known_split.{point, n_known, n_rest}; c.<tag>.{measured, wording, positive_control, pilot_mass, gates_ok}; c.<tag>.{"2019-20",
  "2025-26"}.{top1, top1_ci, pair, pair_ci, mean_p_true, mean_p_pair, mass, top1_by_stage, top1_by_club} (descriptive); c.<tag>.gap_pair
  and, for the counted models, c.<tag>.at_risk, each {point, ci90, ci95}; c.pooled.{pool, R, sensitivity_top1_2025_26, soft,
  pooled_gap_pair, reading, reason}; c.link.<tag>.{point, n_reidentified, n} for l31b, l3b and mn (descriptive); tests.{B, C}.{verdict,
  reason}. "Stage" is the season's first 100 matches by date (rounds 1-10) against the rest; "by club" is the top-1 accuracy of the
  questions whose true club it is.

## Checks and stop rules (fixed now)

### Free dry run (CPU only, before the time stamp; the round's CPU jobs are named pr-rv42stub-* and count zero GPU-hours)
1. **Data.** The md5 of every input named in this file; the restored adapters (24 files) and rv28's answers against the restore map;
   rv28's .meta (A5000, eval_one_start.py 96bc1635...); the study code's md5s on the cluster.
2. **The builder** (make_rv42_prompts.py): rebuilt on the cluster from byte copies of its inputs (data/prompts_rv42_src/), its 23 files
   must equal data/prompts_rv42/MD5SUMS; every check listed under Questions, Candidates and Positive control raises on failure. Broken
   on purpose (in memory, never on disk): a list missing a true club, and a variant given to two clubs, each stop the builder.
3. **Real tokenizers** (all seven base models and Mistral-Nemo-Instruct; tokcheck_rv42.py, CPU jobs of 4 cores, 16 GB, 30 minutes):
   0 prefix mismatches or off-boundary cuts for every Part C prompt and candidate; the start tokens; the candidates' last ids; the longest
   prompt; the count of strings that tokenize differently with fix_mistral_regex for the Mistral tokenizers (the default stays as rv22
   and rv38 decided); the memory estimate and split; for Part B, one start token exactly once and first, no prompt at 768 tokens, the
   MERGE_SYSTEM text comparison, and the training-token count against rv22's log.
4. **Real models on CPU, out-of-set rows only** (the lesson of the point-in-time stop; implementation review M3; CPU jobs written in
   advance: 16 cores, 64 GB, 2:00:00 for the 7-8B models and Mistral-Nemo-Instruct, 2:30:00 for Mistral-Nemo, 3:30:00 for
   Mistral-Small; a job that times out is rerun once with the plain check on 1 question, recorded before the stamp):
   - Part C, each of the seven base models, cpu_check_rv42.py importing club_probe_rv42.py's load and scoring functions unchanged (device
     as a parameter): 10 out-of-set questions (two training-pool records of 2016-17 and 2017-18 that are not the worked example and do not
     involve its clubs, both sides, both wordings, and the same two records with their real venue), each scored with the cached path at
     the registered split (and in one group), its candidate mass, mass without the example's two clubs, and whether the greedy answer is a
     listed variant; on 2 questions, every candidate scored three ways (cached, one at a time, plain full pass). On the 4-bit CPU load the
     path differences are reported, never a gate: bitsandbytes 0.50.2's CPU fallback does not keep float32 arithmetic across batch shapes
     (Run log), so these numbers say nothing about the code or the GPU.
   - **The code paths exactly** (new in Draft 2): the same check on the same model loaded unquantized in float32 on the CPU (six models;
     Mistral-Small shares Mistral-Nemo's and Mistral-7B's code path); every path within 1e-3 (expected about 1e-5).
   - Part B: Mistral-Nemo-Instruct with the seed-42 version-1 adapter, eval_one_start.py's build and merge_system imported (MERGE_SYSTEM=1,
     BASE_MODEL and COMPUTE_DTYPE set before the import), encoded as eval_one_start.py encodes; first id the start token, exactly once;
     greedy answers on two out-of-set hidden-names training records (at most 64 new tokens, repetition penalty 1.1), shown with every
     digit masked; both must parse with the paper's parser as a result and a score.
   - **If any model's mean candidate mass under the main wording is below 0.5,** the wording or the variant list is revised here, before
     the stamp, and the revision is listed in the change table. No GPU job runs before that.
5. **The job** (rv42_job.sbatch) with a stand-in (stub_rv42.py) through every Part B and Part C task: P1, P2, the Part C pilot of all
   seven models, batch 1 (three seeds; seed 42's first 16 answers equal to the pilot's), batch 2 (seeds 42 and 43; seed 42's adapter
   copied from the pilot), Part C batches; the terminal gates' exit codes after every output is written (reproduction 10, losses 11,
   parse 12, same scoring 9, a technical failure 1); the wording switch, the larger split and the plain fallback applied; and refusals
   for an existing output, code or data with the wrong md5, a missing model or adapter, a token file, a wrong card, a time limit above
   the registered one, a raised limit for a task that is not counted, a missing limit line, a cut task, a malformed wording line, a
   smaller split, a stray setting in the environment, a seed outside 42-44 and an unknown task; each refusal of a split or a wording line
   is checked by its own message on a stand-in scenario whose pilot has not run (fresh read 3, M5). The fallback pilot (fresh read 3,
   B1): a main pilot below the mass bar asks for the switch; a fallback pilot without its main pilot, a second fallback pilot, and a
   fallback batch without the fallback pilot are refused; the fallback pilot writes its own files and marker and keeps the main pilot's.
   The submit script prints its pilot stage (9 jobs at the registered limits; DRY=1), refuses batch 1 without the pilot's PASS line and
   its dry-run override without DRY=1, and, on stand-in logs (DRY=1): stage "c" takes a main-wording model, a fallback-wording model and a
   plain-fallback model and leaves out the four other cases, each for its reason; stage cfb submits one fallback pilot and refuses it
   without the switch, without the wording line, or a second time; stage b1 leaves out an adapter whose anchor failed with no passing
   retry and takes it back after one (fresh read 3, M2).
6. **The guard** (budget_rv42.py) self-test: every refusal case below, raised explicitly (never assert).
7. **The analyses' known-answer checks** (analysis/rv42_s.py --self-test, laptop): K1, permatch (a)'s raw Llama-3-8B row (names shown,
   200 + 200) through the copied loaders and club() equals analysis/permatch_dec7.json to 1e-9; K2, rv28's published Mistral-Nemo names
   gain (+31.833 [+21.784, +41.882]) from rv28's restored files and rv22's names-shown files through the new Mistral-Nemo loader equals
   analysis/rv28u_s.json to 1e-9; K3, L_B's point equals the mean difference of per-match seed-averaged hits to 1e-9 on stand-in answers
   with the real matches and clubs, and the P-B readings on planted values (no leak; a 10-point leak: failed; over-correction: held);
   P-C's readings on stand-in score files with the real matches, clubs and rv37 known flags, each written here now: "anonymous (chance in
   both seasons)": not tested (the probe does not use the statistics); "low identifiability": held; "re-identified and known": failed;
   "re-identified and known, 2025-26 at chance": failed (fresh read 3, M1; the earlier order read "not tested"); "noisy": inconclusive;
   "one counted model left": not tested; each scenario's reading, checked on another scenario's outputs, must
   fail; Mistral-Nemo's known count 127 of 380; and the registered analysis itself (registered()) end to end on stand-in Part B and Part
   C outputs in a temporary folder outside the repository, every file md5-checked, giving readings of the registered kinds and every
   registered key (fresh read 3, M4); the Llama links' loaders return five seeds x 380 matches, and no hit is computed from those knowing
   forecasters' answers before Part A.
8. **Exclusion lists:** rv42 added to analysis/hidden_names.py (both lists) and analysis/rv9_s.py before any answer file of this
   round enters the repository tree (the owner's standing rule; as rv38 did). Layout (implementation review, minor 10; corrected by
   fresh read 3, minor 3): the cluster writes results_rv42*/ and runs_rv42*/; laptop copies go to rerun/restore_dec7/rv42_b/ and rv42_c/,
   and code and data stay under rerun/rv42/, which both lists exclude by its first folder. hidden_names.py scans all of rerun/
   (restore_dec7 included) for "*__test_*<season>_mask.json" in folders named by a model tag, and rv9_s.py scans "*/results/**". Part B's
   copies hold no model-tag folder; Part C's copies sit in folders named l31b, l3b and so on (model tags), but their files
   ("<tag>__score_c_...json") match neither scan. Part A's restored planted answers (rerun/restore_dec7/rv42_partA/) must not sit in a
   folder named by a model tag; hidden_names.py's answer_files() count is recorded before and after that copy and must not change.
The result goes in the run log, and the md5 lines are filled, before the stamp.

### Pilots (after the stamp; Part B and Part C side by side if the guard allows)
- **Part B, task P1 (A5000; 0:30:00):** the reproduction anchor (3 x 8 answers to test_known19_mask against rv28's), then the seed-42
  version-1 adapter on the first 16 questions of each counted file (test_rest19_mask, test_rest25_mask).
- **Part B, task P2 (A5000; 0:40:00):** version 2's seed-42 forecaster trained in full (one seed run to the end before the others are
  released; memory note pilot-stability-check), then the first 16 questions of each of the four hidden files.
- **Part C, one task per model (A5000):** the memory check (the largest question at the registered split; peak against 22,000 MiB);
  the first 20 matches of each season, both sides (80 questions); the 40 positive-control questions; the cached-against-plain and
  cached-against-one-at-a-time checks on 8 questions (2 per file); greedy answers on the 120 questions.
- **Gates**, each with its class:
  - **Terminal:** Part B reproduction 8 of 8 per adapter (Reproduction anchor: one pinned retry); version 2 training and evaluation
    losses finite, the training loss falling; Part C same scoring (cached against plain: every candidate's log-probability within 0.10
    and every normalised club probability within 0.02; failing with no code fault, the registered plain fallback); Part C batching
    (cached against one at a time: the same limits, and no top-1 change where the lead exceeds 0.02); finite values and complete,
    ordered rows (after the one retry); Part B parse rate at least 80% (design review, minor 9: a flag below 95%, terminal below 80%;
    in the batches also terminal if the two seasons' parse rates differ by more than 5 points).
  - **Wording:** the candidate-mass rule (Part C).
  - **Pool entry:** the positive control (Part C).
  - **Flag (explain, record, continue):** Part C greedy format (at least 80% in the list, and at least 80% of those equal to the
    top-1); answer distributions (below); time; Part C memory over the bar (the larger split before the batch).
- **Read the answer distributions in full** (memory note read-answer-distribution-at-pilots): Part B's stated scores and results
  against the true ones, per file; Part C's top-1 clubs against the true clubs, per file. Flags: one score written for more than 60%
  of a Part B file's answers, or one result for more than 85%; one club top-1 for more than 25% of a Part C file's questions (each
  club is the truth for 5%). If the cause is not a fault in the code, the round continues unchanged and the flag is reported.
- **Re-price** from the pilots' measured rates (sacct per task, per component: start-up seconds plus per-question seconds x 1,520 for
  Part C; per-answer seconds x 360 or 760 plus training for Part B), then the release rule (Price).

### Batches
- **Part B batch 1 (version 1, counted):** one task per adapter that passed (seeds 42-44), its two counted files in full (180 + 180).
  Seed 42's first 16 answers of each file must equal the pilot's (same code, seed and card model); a mismatch is a flag
  (implementation review, minor 8).
- **Part C batch:** one task per model in the pool candidates, all 1,520 questions in the model's wording. The pilot's outputs stay in
  the pilot tree; batch files are whole.
- **Part B batch 2 (version 2, reported):** after batch 1 is read and backed up: seed 42's four files in full (its adapter from the
  pilot, md5 compared), seeds 43 and 44 trained and answered.
- Every pilot gate except reproduction applies at each batch, except Part C's two scoring checks (same scoring and batching), which
  run at the pilot only: the batch writes no check rows (fresh read 3, minor 2). A Part C batch file's mean candidate mass below 0.5 is a
  flag. For the registered analysis's c_gates_ok, a model on the registered plain fallback counts as passing when its plain batch
  passes the batch gates (fresh read 3, minor 7).

### Stop rules
- **A technical failure** (a job error, out of memory, a missing, extra or reordered row, a non-finite value) is retried once with
  the same code and card model, decided without reading any answer or probability (out of memory: with the next larger split).
  Finished files are kept.
- **Terminal gates** stop that model or adapter. If the cause is a fault in the code, the code is fixed, the free dry run repeated
  and the pilot of that part repeated, all in the run log; otherwise it reads "not measured" (Part C: the plain fallback first) and this
  is reported.
- **The scripts enforce the gates:** a task exits non-zero after writing every output, its tables and its md5 list; the submit script
  releases a batch only after the pilot's PASS lines exist, a verified backup of the pilot started after it ended, and the release
  record (logs/rv42/released_rv42.txt). Stage b1 leaves out any adapter whose P1 anchor read fewer than 8 of 8 unless its pinned retry
  printed its PASS line (fresh read 3, M2); stage "c" applies the wording rule and the plain fallback as written under "How the switch
  runs" (fresh read 3, B1 and M3). Two checks rest on the coordinator, not a script (fresh read 3, minor 8): that the backup started after
  the stage ended (the backup line holds its start time), and that rv42_job.sbatch still has its registered md5 before each submission
  (the job checks its pin list but cannot pin itself).
- **One pass.** No question, model, revision, setting, candidate list, margin or analysis line changes after a pilot starts, except
  the registered wording switch, the registered split for memory and the registered plain fallback.
- **Backups.** After each stage, outputs, logs, job scripts and the job list are streamed through the laptop to Drive
  (gdrive-new:backups/parser-rescue/<date>/rv42/; backup_rv42.sh), md5 equal on both sides, with a marker line in
  logs/rv42/backups_rv42.tsv, before the next stage. No Drive login or token goes on the cluster. Small laptop copies go to
  rerun/restore_dec7/rv42_b/ and rv42_c/, listed with md5 before the analysis reads them.
- **Watching.** The coordinator runs its own stall watch on every stage (checks at most every 2 minutes; exits when no round job is
  listed; confirms it is alive), and reads each stage at once when it ends.

## Price, cap and guard (GPU-hours on the free cluster; no money)

### Measured rates used
- **Mistral-Nemo forecasters on an A5000** (rv22, notes/predictions_rv22_family.md): training 6.0 min alone; answers about 4.8 s each
  with two processes per card (2.4 GPU-seconds per answer); 12 runs, each a training and 400 answers, 4.36 GPU-hours. Start-up,
  staging and loading about 3 minutes per task (rv38's Mistral-Nemo pilot tasks: 630-685 s each with a 6-minute training;
  notes/run_rv38_pilot.md).
- **Float32 scoring on an A5000** (rv38's confirmation, notes/run_rv38_scoring_fix.md): s per forecaster prompt of 108 scored rows,
  Llama-3-8B 1.280, Qwen2.5-7B 1.223, OLMo-2-7B 1.330, Mistral-Nemo 1.948 (1.45 to 1.61 times the 16-bit time). Mistral-7B and
  Mistral-Small scaled from rv37's A5000 rates (1.11 and 2.89 s against Llama-3-8B's 1.18 and Mistral-Nemo's 1.71;
  notes/predictions_rv37_probes.md, Price).

### Part B (registered 3.2)

| Stage | Tasks | Basis | GPU-hours |
|---|---|---|---|
| Pilot P1 | 24 anchor answers + 32 answers; five model loads (two at a time) | 2.4 s per answer, about 1 minute per load, 3 min start-up | 0.20 |
| Pilot P2 | one training + 64 answers | 0.10 per training, 2.4 s per answer, 3 min start-up | 0.25 |
| Batch 1 (version 1, counted) | 3 tasks x 360 answers | 3 x (360 x 2.4 s + 180 s) | 0.87 |
| Batch 2 (version 2) | seed 42: 760 answers; seeds 43, 44: training + 760 answers | 0.56; 0.66 each | 1.88 |
| **All** | | | **3.20** |

Draft 1 priced batch 1 at 1.67 (3 x 760 answers); rv28's answers replace the 200 + 200 (implementation review B1). P1 now counts its
model loads (implementation review, minor 11).

### Part C (registered 5.0)
- **Registered: 5.0**, the price without the cached prompt (design review M4), so the registered plain fallback is covered. Scaling
  rv38's float32 rates by token-rows (about 46 candidates x 340 tokens per question against 108 x 196), the batch costs about 4.0 and
  the pilot about 0.95. Per-model batch prices without the cache (for the time-limit ceilings): Llama-3.1-8B 0.45, Llama-3-8B 0.45,
  Mistral-7B 0.43, Qwen2.5-7B 0.44, OLMo-2-7B 0.47, Mistral-Nemo 0.67, Mistral-Small 1.11.
- **Expected with one cached prompt per question:** the scoring falls by a factor of about 3 or more, so about 2.5 in all (estimate, not
  measured; start-up and staging, about 4-7 minutes per task, dominate the pilot).

### The whole round
- **Registered 8.2 GPU-hours of the cap of 10** (Part A 0, Part B 3.2, Part C 5.0); **expected about 5.7** with the cached Part C.
- **Against the options note** (6.5 to 8.1): that figure left out the pilots and the per-task start-up and priced Part C in 16-bit
  arithmetic; float32 scoring costs about 1.5 times as much per row, the cached prompt more than wins it back, and reusing rv28's answers
  saves about 0.8.
- **The worst case at the ceilings, written out (implementation review, minor 7).** At full time limits the pilots hold 3.83
  GPU-hours (P1 0:30:00, P2 0:40:00, Part C 5 x 0:20:00 + 0:25:00 + 0:35:00) and the batches 10.07 (batch 1 3 x 0:26:00 = 1.30; Part C
  0:40:00 + 0:40:00 + 0:38:00 + 0:39:00 + 0:42:00 + 1:00:00 + 1:39:00 = 5.97; batch 2 0:50:00 + 2 x 0:59:00 = 2.80). With about 1.4 used
  by the pilots, all batches at their ceilings come to about 11.5 against 10, so the release rule cuts Mistral-Small first (9.8). The
  restated limits come from the pilots' measured rates (1.3 times), which are expected far below the no-cache ceilings for Part C, so
  "RELEASE ALL" is the likely label; the cut order keeps every counted part either way.
- **Best possible and the gap.** On RTX Pro 6000 cards the round would cost a half to a third as much (memory note
  gpu-sharing-measured: 2-3 times faster than an A5000), but Part B's exact reproduction needs rv28's card model, and waiting for Pro
  6000 cards cost rv37 6 h 41 min (notes/results_rv37_dec7.md, problem 4). Part C has no anchor and uses whichever A5000 is free.

### Time limits (hh:mm:ss, read back from squeue after each submission)
- **Pilots, fixed:** Part B P1 0:30:00, P2 0:40:00, an anchor retry 0:20:00; Part C 0:20:00 (the 7-8B models), 0:25:00 (Mistral-Nemo),
  0:35:00 (Mistral-Small).
- **Batches:** 1.3 times the task's expected time from the pilot's measured rates, rounded up to the minute, at least 0:15:00, and
  never above 1.5 times its registered price, rounded down: Part B 0:26:00 (version-1 tasks), 0:50:00 (seed 42 of version 2), 0:59:00
  (seeds 43 and 44 of version 2); Part C 0:40:00, 0:40:00, 0:38:00, 0:39:00, 0:42:00, 1:00:00 and 1:39:00 in the order Llama-3.1-8B,
  Llama-3-8B, Mistral-7B, Qwen2.5-7B, OLMo-2-7B, Mistral-Nemo, Mistral-Small. Written by the coordinator to logs/rv42/limits_rv42.tsv.
- **A counted task over its ceiling (design review, minor 11):** if 1.3 times the measured time exceeds the ceiling for a counted task
  (a version-1 task, or Part C's Llama-3.1-8B, Llama-3-8B or Mistral-Nemo), the cut order is applied to tasks that are not counted first
  and that task's limit is raised to 1.3 times its measured time (the line carries "raised-counted"; the job refuses it for any other
  task), instead of submitting a job likely to time out twice and lose a counted model. The guard still binds.

### Release rule and cut order (after both pilots are read)
- Used GPU-hours (sacct) plus every remaining batch at the restated full limits must stay at or under 10, and inside the football 80.
- **If not, cut in this order** until it fits, each cut written to the run log and logs/rv42/cut_rv42.txt before any batch: (1) Part C,
  Mistral-Small-24B (no hidden-names forecaster; the slowest; options note section 7, item 5); (2) Part C, Mistral-7B; (3) Part B
  version 2, seed 44; (4) Part B version 2, seed 43; (5) Part C, OLMo-2-7B (Qwen2.5-7B stays as the no-memory model).
- **Never cut:** Part B version 1, Part C's three counted models and Qwen2.5-7B, and the positive control. If these alone do not
  fit, the guard prints NOT RELEASED FOR BUDGET, nothing is submitted, and the coordinator reports the measured price to the owner;
  the cap does not change without the owner.
- **Order.** Part B batch 1 and the Part C batch run side by side if both fit at their full limits; otherwise Part B batch 1 first
  and the Part C batch when it fits (options note section 7, item 5). Part B batch 2 follows the reading of batch 1.

### The guard (rerun/rv42/budget_rv42.py, this round's own wrapper; implementation review, minor 6)
- It imports the shared guard rerun/budget_dec7.py (md5 d47a47cc5426f024797e85148a68f34f) unchanged, for its time, GPU-count and
  reservation functions, and checks that md5 before use. The shared guard knows only rounds rv37-rv39, so the wrapper sums rv42's own
  jobs itself.
- **It reads the cluster in the safe order: squeue first, then sacct,** so a job that ends between the two reads is counted twice
  (held at its full limit and used), never missed. An unreadable row is refused, never skipped.
- **Round jobs** are those named "pr-rv42-*" (GPU); the CPU dry runs, "pr-rv42stub-*", count zero; jobs of other "pr-" rounds never
  enter rv42's round sum.
- **Two sums, both checked before every submission:**
  1. the round: rv42 used + rv42 held at full limits + the new jobs' full limits <= 10;
  2. the football 80: every "pr-" job used + held, plus every reservation in the shared ledger held by another round, plus rv38's
     unspent allotment (its cap minus rv38's used and held, at least 0; the cap is read from logs/rv38/cap_rv38.txt, read only, and the
     guard refuses unless it is the owner's 36), plus the earnings form stage's 20 (held, as rv38's guard holds it), plus the new jobs
     <= 80. The finance probe's jobs ("fin-rv40-*") count only against their own 20. By the owner's arithmetic the caps add to 73.95 of
     80 (RUN_STATE.md), so this sum binds only if some round overruns.
- --release prints RELEASE ALL, RELEASE WITHOUT <the cuts>, or NOT RELEASED FOR BUDGET from the restated limits, and refuses (exit 3)
  while squeue still lists any "pr-rv42-" job (rv38's lesson: a listed job is held at its full limit).
- --self-test runs made-up rows with cases that must refuse (the round cap; the football 80 through others' use, rv38's allotment
  and the earnings 20; rv38's allotment never below 0; a job ending between the reads; an unreadable row; an rv38 cap other than 36; a
  release that would cut a counted task) and raises on any failure.

## Code and data (md5 recorded after the free dry run passed and before the time stamp)
- **Unchanged study code:** code/train_adapter.py a0df64506cc6f1cc324b0ad097b87cf4; code/rv17/eval_one_start.py
  96bc1635ae11cada547e53e9a9930f3b (as rv38 registered it; the cluster's copy and Drive's archived copy have this md5);
  rerun/code/r8h1_job.sbatch 7cf322db39d44ca03fc41e5dc95b3bb2 and rerun/rv22/rv22_job.sbatch 2b04342bbf41c4b47146f47145362314 (read
  for settings only); rerun/code/gridfix_fine.py 872d4922038912396a4d93609af4b001 (method only); the paper's parser, the study's
  src/parsing.py, copied unchanged as rerun/rv42/parsing.py 8e533a2571cc731a1cfcf87ad8232be8.
- **Analysis code imported or used unchanged:** analysis/permatch_dec7.py ee344ca83bfc8ac249d12187b80448a9 (its loaders copied into
  rv42_s.py, checked by K1); analysis/r18_s.py ecada3de70f59962c526e043b8f8d57a; analysis/rv14p_s.py 3e5c9fff941c54c0a1665e61a5047c0f;
  analysis/rv29p_s.py c32b7eabde51883a4d7d14b2f7ab621d; analysis/rv31_s.py 779cbec99029a3966ee9998dea02e0d9; analysis/rv37_s.json
  4c141b3ad3bbe965b69021f54e2279cd; analysis/permatch_dec7.json c56f9c5558e5dc8bf5e15e9ffcff298e; analysis/rv28u_s.json (K2's
  reference) 2f73140f5a35dcbc19209e3aebc39073.
- **The shared guard:** rerun/budget_dec7.py d47a47cc5426f024797e85148a68f34f.
- **Exclusion lists (updated by this build, item 8):** analysis/hidden_names.py 3a6ea92d0c983a0ee114110e4ba35bf9 (was
  43d8bd19c5c8f1a393cef2323589fe2d); analysis/rv9_s.py ff029e158b1a4d48e6552e87c6c6b2b5 (was 89a9f41cfcef96151951930cd048ed03).
- **Inputs fixed now:** the four hidden test files and their names-shown twins (md5 above); train_known_real.jsonl
  fc128c5138c6fd294da70f90d5248e24; train_knownmask_real.jsonl 447488fbd843b2a2168910a8429c0c11; eval_small.jsonl
  9e793e8c95bd96fc3eba245efb893cfb; rerun/restore_dec7/RESTORE_MANIFEST.tsv 78030625c3a9d257083429c55720cb28.
- **Restored (restore_rv42.sh, Dec 8, 11:21-11:30 pm ET; every md5 equal to restore_map.tsv.gz of 2026-11-24/cluster_final):**
  rerun/restore_dec7/RESTORE_MANIFEST_rv42.tsv d74fca4e42c8e867a8bca19250b31665 (42 rows: the 24 files of the three version-1 adapter
  folders, rv28's 6 answer files and 6 .meta, and rv22's 6 names-shown answer files already on the laptop). The three
  adapter_model.safetensors: s42 c3318c69189a3d668f0f2d42ad2d323d, s43 8839cb355aa0665791f61c0792491785, s44
  1391069bc119acae87284c1dcb55abab. rv28's six answer files: listed under Tests and decoding.
- **Models (the cluster cache, refs/main at these revisions):** Llama-3.1-8B d04e592bb4f6aa9cfee91e2e20afa771667e1d4b;
  Meta-Llama-3-8B 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920; Mistral-Nemo-Base-2407 a4477a2f977929a969745b69bbd62e03043551a5;
  Mistral-Small-24B-Base-2501 b0a2e4ed093c26997495ae625528f81ea04b749f; Mistral-7B-v0.3 caa1feb0e54d415e2df31207e5f4e273e33509b1;
  Qwen2.5-7B d149729398750b98c0af14eb82c78cfe92750796; OLMo-2-1124-7B 7df9a82518afdecae4e8c026b27adccc8c1f0032;
  Mistral-Nemo-Instruct-2407 04d8a90549d23fc6bd7f642064003592df51e9b3 (rerun/rv42/models_rv42.sh; the job refuses any other).
- **New code (rerun/rv42/ on the laptop = code/rv42/ on the cluster; analysis/ on the laptop):** make_rv42_prompts.py 3eceddcc9e65df54065b6c19adfa91c3 (the builder); club_probe_rv42.py 3132072654d0e0946c6ea4cfe8dbf32d (Part C's scorer); tokcheck_rv42.py 0ae4a23a259817625c7c2c500726d76a (dry-run item 3); cpu_check_rv42.py f855aa224c7119f9a609b7bf74d479a3 (dry-run item 4); cpu_check_rv42.sbatch b0df4f2fe2c7e4f4fefe748baa776a11 (the CPU jobs); rv42_job.sbatch ad8ac242ce7dfc844252b36812169a9f (the GPU job); submit_rv42.sh db478864baa88f1b4088e6636b09192f (the only submit path); budget_rv42.py 7e6fd9b5e68ae94fadb97343d2e5a06d (the guard); read_rv42.py 08a9782ac9395c0e866ae2aa9e2af9cc (the gates); stub_rv42.py d4606cb319eddd5b45d54412b201c561 (the dry run's stand-in); dry_run_rv42.sh 266dea993d5f93c2dffab2d83218b551 (the free dry run); restore_rv42.sh 770e7557e70ae25755f5108c1c1a671c (the restore (laptop)); backup_rv42.sh 6dd9c7ce7c0945d5fcacd72acb4cef6e (the backups (laptop)); models_rv42.sh a462f545fbafd3ba5c5480cb27029048 (models, revisions, splits); parsing.py 8e533a2571cc731a1cfcf87ad8232be8 (the paper's parser, unchanged); anchor_cards_rv42.tsv 14d94ebfaf17a40c43e88a9e2d5c2b8a (the anchor cards); PINNED_MD5_rv42.txt e0220197ac507e77457d38a70c4e8a12 (the pin list the job checks); analysis/rv42_s.py 1dfcfebe831c4d4387951765d9ddb738 (Parts B and C's registered analysis and its self-test). The job script checks the pin list's md5 and every pinned file before it runs. (Draft 2's md5s of the six files changed by fresh read 3: rv42_job.sbatch a648c463..., submit_rv42.sh c3dc70ee..., stub_rv42.py 0152b977..., dry_run_rv42.sh cdd14839..., PINNED_MD5_rv42.txt 44b1ddd0..., analysis/rv42_s.py 762aa04e...; copies in rerun/rv42/superseded_20261209_read3/ and the cluster's code/rv42/old_read3_20261209/.)
- **New data:** data/prompts_rv42/MD5SUMS 12c69026fe76cbcb226ad441ca978a99 (23 files: Part B's 7 copied files and its CPU rows, Part
  C's 8 question files, the positive control, 3 out-of-set files, candidates.json, manifest.json); the builder's inputs as byte copies in
  rerun/rv42/data/src/ (cluster data/prompts_rv42_src/), each with the md5 above.

## Steps before any GPU job, in order
1. Two independent reviews of Draft 1; every item answered in the change table here (done).
2. Build: restore (adapters, rv28's answers), code, data; exclusion lists; free dry run (all eight checks above, with real tokenizers
   and real models on CPU); md5 lines filled (done; Run log).
3. A short fresh read of the changed parts, including the decision to count the other 180 + 180 (Part B) and the at-risk share
   (Part C); the record of what has been seen about Mistral-Nemo with names hidden (What is already known) (done: fresh read 3, every
   blocking and major item fixed and the dry run repeated; Run log); the time stamp (notes/stamps_dec7.md); commit and back up;
   logs/rv42/stamped_rv42.txt on the cluster (the stamped file's md5).
4. Part A (free); the pilots of Parts B and C, read in full; re-price and the release rule; batches, each read and backed up before the
   next; the registered analyses; the results note.

## The options note's required changes (section 7) and where each is handled
| Item | Required change | Where |
|---|---|---|
| 1 | Count one version in Part B: names hidden at test; report the trained-with-names-hidden version beside it | Part B: P-B counts version 1 (on the other 180 + 180, since rv28 published the 200 + 200); Reported beside it |
| 2 | Say plainly that Part A's main number equals the named inflation minus the names gain, that its point values were seen first, and that it is after the fact | What is already known; Part A, Label |
| 3 | Part C starts with a free CPU check on a few questions per model; a rule fixed in advance for low club-name candidate mass; club-name variants listed in advance | Free dry run, items 3-4 (out-of-set rows); Part C: candidate-mass rule; Candidates and name variants |
| 4 | Part B's exact reproduction runs after the answer-form test's pilot | Part B: Reproduction anchor (rv38's pilot passed 8 of 8; Part B's own anchor is rv28's names-hidden answers) |
| 5 | Price Part C at 4.7 until its pilot measures it; the guard may run Parts B and C one after the other; Mistral-Small-24B is cut first | Price: Part C at 5.0 (the no-cache price, review M4); Release rule and cut order |
| 6 | The planted-memory test is reported as it comes out, even if it narrows the claim | Part A, A5 |
| 7 | The 70B and the Gemma models are not covered by the GPU parts | Part B, Why Mistral-Nemo; What the paper says, Always |

## Change table: Draft 1 -> Draft 2 (every blocking and major item of both reviews, and the minor items adopted)
| Review item | What it said | What changed | Where |
|---|---|---|---|
| Design B1 (blocking) | P-C's 2019-20 minus 2025-26 pair gap does not bound the leak; identifying any 2019-20 match can leak, whatever the route | Fix (a): the counted measure is the at-risk share R (both clubs right AND the base model knows the score), held if its one-sided bound is below 5, failed if its 95% lower end is above 5; G, the absolute pair rates and the soft share are reported; scenarios, expectation and paper sentences rewritten | Part C: Measures; Prediction P-C; Expectation; What the paper says; dry run item 7 |
| Design M1 | P-B's power must come from real variance | Width computed from real names-shown answers of the memory-free forecasters on the counted matches (analysis/rv42_s.py --width): bound 3.6-5.2 above the point; P(held) 0.47-0.74 at no leak, 0.34-0.57 at +1, 0.23-0.38 at +2; the "failed in part" outcome stated. The optional continuous secondary (share of the named inflation removed, Fieller interval) is not adopted: the named inflation on the counted 180 + 180 does not exist for Mistral-Nemo and would cost about 0.9 GPU-hours more | What is already known (Precision); P-B Power; Expectation |
| Design M2 | The counted analysis pointed at permatch's part (a), whose baseline is the odds | The exact term list (Mistral-Nemo and the four memory-free forecasters, each with its own seed term), one dyadic block per season, matches dropped by spec reported, and K3 (point = mean difference, 1e-9) | Part B: The measure; dry run item 7 |
| Design M3 | P-C "held" can come from a probe that ignores the statistics | Sensitivity condition: the pooled 2025-26 top-1 accuracy's 95% interval must lie above 5%, else "not tested (the probe does not use the statistics)"; applied to the reading, not to pool entry; scenarios updated | Part C: Measures; Prediction P-C; dry run item 7 |
| Design M4 | No fallback if the cached scorer fails its gate | Registered plain fallback (decided before any of that model's probabilities is read); Part C registered at 5.0 (total 8.2) | Part C: Scoring and decoding; Price |
| Design M5 | Keep registered and after-the-fact evidence apart; do not say "removed" for "within 5 points" | Every outcome sentence names its source; P-B held gives the bound, the point and the share of the named inflation; the floor answer goes with every remedy sentence | What the paper says |
| Design M6 | A base-model probe can under-read what a forecaster identifies | Caveat in P-C's measures and every P-C sentence; the link analysis named as the bridge, descriptive; "anonymous to the forecasters" never claimed from P-C alone | Part C: Measures; Reported beside it; What the paper says |
| Impl B1 (blocking) | Part B was not blind on 200 + 200: rv28 answered and published them with the same forecasters | "What is already known" corrected (rv28's files and +31.8; L_B about -0.5 on them); the counted, blind measure is the other 180 + 180; 380 + 380 and 200 + 200 reported and labelled; rv28's six files restored and reused, not regenerated; the anchor uses rv28's names-hidden answers; re-priced (batch 1 0.87); Expectation, What the paper says and Why Mistral-Nemo updated. The coordinator's design call (count 180 + 180 or 380 + 380 without "blind") is made here: 180 + 180, with its lower power stated | In short; What is already known; Part B throughout; Price |
| Impl M1 | L_B not pinned to runnable code; permatch's closures cannot be imported | Term list written; the closures copied into analysis/rv42_s.py and said so; K1 (permatch (a)'s raw Llama-3-8B row) and K2 (rv28's published Mistral-Nemo names gain through the new loader) both reproduce to 1e-9 | Part B: The measure; dry run item 7 |
| Impl M2 | Part C's start-token rule not registered | add_special_tokens=True as rv37_forms.py; refusal of any special token after the text; the dry run printed the start tokens and the candidates' last ids; the blank-line cut rule added | Part C: Scoring and decoding; dry run item 3 |
| Impl M3 | The CPU check must run the GPU scorer's code, and finish | cpu_check_rv42.py imports club_probe_rv42.py's load and scoring functions unchanged (device as a parameter); CPU job resources and limits written in advance; plain check on 2 questions; a time-out rule; rv38's GPU evidence cited for the pilot limits; and the exact code-path check on an unquantized float32 load | Part C: Scoring and decoding; dry run item 4 |
| Impl M4 | No memory plan for float32 Part C; two A5000 sizes | Splits fixed from the dry run's estimates against 22,000 MiB (Mistral-Small 2, OLMo-2-7B 2, others 1); plain check one sequence at a time with only the candidate positions' logits; the pilot's memory check prints the peak against the bar; a peak over the bar applies the next larger split before the batch | Part C: Scoring and decoding (Memory plan) |
| Impl M5 | Part B's CPU parse check cannot use eval_one_start.py as is | cpu_check_rv42.py imports eval_one_start's build and merge_system with MERGE_SYSTEM=1, BASE_MODEL and COMPUTE_DTYPE set before the import, encodes as it does, and prints the first id | Free dry run item 4 (Part B) |
| Impl M6 | Anchor cards not recorded; no retry on the original node | anchor_cards_rv42.tsv (rv28's nodes fitz-24, fitz-13, fitz-13); one pinned retry before any later output of that adapter is read; enters only at 8 of 8 | Part B: Reproduction anchor |
| Design minors 1-12 | Held and failed at once; over-correction; the margin's history; two seeds; the reproduction exception; blindness against rv38; Part A before the stamp; score mix and parse by season; the parse gate; A5's label; counted tasks over their ceiling; the strength bias statement | All adopted: "held, some left"; equivalence and "over-corrects" reported; one sentence on the margin; the two-seed consequence; the pinned retry; a firm rule; Part A only after the stamp; hits above shuffle and parse by season; parse a flag below 95%, terminal below 80% or a 5-point season gap; "bounded below +5"; "raised-counted"; the strength-bias caveat | Parts A, B and C; Checks; Time limits |
| Impl minors 1-11 | Adapter md5s; parser pinned; worked example line; two variants; the positive control's venues; the guard; the worst case; first 16 equal; version 2's environment; exclusion-list layout; P1's price | All adopted (version 2's environment stated as an assumption, no Mistral-Nemo training anchor run) | Part B; Part C; Price; Guard; Checks; Code and data |
| Draft 2's own changes | Found while building | rv22 trained with MERGE_SYSTEM=1 (token count against its log); the test texts are identical either way; the 4-bit CPU kernel does not keep float32 across batch shapes, so the exact path check uses an unquantized float32 load; Part A's code is written after the stamp from the plan; the CPU checks use out-of-set training rows only | Part B: Forecasters; dry run item 4; Part A, Code |

## Change table: Draft 2 -> Draft 3 (fresh read 3, notes/review3_rv42_dec8.md; every blocking and major item, and the minor items)
| Read item | What it said | What changed | Where |
|---|---|---|---|
| B1 (blocking) | The wording switch and the plain fallback of Part C cannot run through the round's scripts: a low-mass main pilot still writes its done marker, so the job refuses the repeated pilot; no submit stage submits one model's pilot; stage "c" needs a PASS line (a same-scoring failure has none) and would run a fallback-wording batch with no fallback pilot, on which the analysis stops | The fallback pilot is its own task (own names and done marker, main pilot's files kept); the job refuses a fallback pilot with no main pilot and a fallback batch with no fallback pilot; submit stage `cfb TAG`; stage "c" takes a model only on its pilot-of-record's PASS line or the registered plain fallback, and only with "WORDING PASS"; a "pilotfb" backup; dry-run tests for each path | Part C: How the switch runs; rv42_job.sbatch; submit_rv42.sh; stub_rv42.py (scenario lowmain); dry_run_rv42.sh; Checks item 5 |
| M1 | P-C's sensitivity condition came before "failed" and could turn a clear failure into "not tested", although a record-ignoring probe re-identifies at most 1 of 380 matches | Readings in the order: not tested (pool); failed; not tested (sensitivity); held; inconclusive; a self-test scenario that reads "failed" now and "not tested" before | Prediction P-C; analysis/rv42_s.py part_c; Checks item 7 |
| M2 | Stage b1 did not enforce the anchor rule | b1 leaves out an adapter whose anchor read fewer than 8 of 8 unless its pinned retry passed; dry-run tests | Stop rules; submit_rv42.sh; Checks item 5 |
| M3 | Stage "c" ignored a main pilot's "WORDING SWITCH" | Part of B1's fix | As B1 |
| M4 | The registered keys and several "reported" measures (mean P(true club), per-model intervals, top-1 by club and stage, the Llama links, the cited 200 + 200 values, version 2's bound) were not what rv42_s.py writes | rv42_s.py writes them; the key list rewritten to the code's names; the self-test checks every key and computes no hit from the knowing forecasters' Part A data | What later rounds can cite; analysis/rv42_s.py; Checks item 7 |
| M5 | Two broken-on-purpose dry-run checks (smaller split, malformed wording line) passed only because the pilot had already finished | Both run on a stand-in scenario whose pilot has not run, and the refusal's own message is checked | dry_run_rv42.sh; Checks item 5 |
| Minors 1-8 | Pooled R is an average; Part C's scoring checks are pilot-only; the layout sentence; the reference files' code; pilots read counted rows; the fallback pilot's cost; c_gates_ok under the plain fallback; checks that rest on the coordinator | All stated in the text (minor 8 recorded, not scripted) | What the paper says; Batches; Checks item 8 and Part A Inputs; Part B measure; Part C switch; Stop rules |

## Run log
(Filled in as the round runs; nothing above changes after the stamp.)

### Build and free dry run (Tue Dec 8, 2026, 11:20 pm ET to Wed Dec 9, 12:20 am ET; no GPU job; 0 GPU-hours; no money)
- **Restore** (rerun/rv42/restore_rv42.sh, 11:21-11:30 pm ET): the 24 files of the three version-1 adapter folders streamed from Drive
  through the laptop into the cluster's runs_rv42_in/mn/ (nothing large saved on the laptop; no Drive login on the cluster), every md5
  equal to the restore map on Drive and on the cluster; rv28's 6 Mistral-Nemo answer files and 6 .meta from Drive's
  2026-11-12/rv24_one_start/rv28_answers.tar.gz (153 KB, md5 4a24c5904f4c6147ff1f9341857dedd4 equal to Drive's) into the laptop's
  rerun/restore_dec7/rv42_inputs/results_rv28/mn/ and the cluster's results_rv42_in/rv28/mn/; rv22's 6 names-shown files on the laptop
  rechecked. Manifest rerun/restore_dec7/RESTORE_MANIFEST_rv42.tsv (42 rows, md5 d74fca4e42c8e867a8bca19250b31665; a copy in the cluster's
  incoming_rv42/).
- **Data:** the builder ran on the laptop (23 files, MD5SUMS 12c69026fe76cbcb226ad441ca978a99; counts: 8 x 380 questions, 40 positive
  control, 4 + 4 + 2 out-of-set, 45 and 47 candidate answers) and again on the cluster from byte copies of its inputs: the same 23 files.
- **The cluster's CPU partition was full** (1,680 of 1,680 cores allocated at 11:27 pm ET), so the CPU jobs were moved to "compsci,
  compsci-gpu" with no GPU requested (scontrol update; sacct shows no GPU, so the guard counts 0); cpu_check_rv42.sbatch now asks for both.
- **Item 3, real tokenizers** (tokcheck_rv42.py; jobs 14164714-14164721 with the first code, then 14164897-14164904 with the final code,
  same results; the first results kept in the cluster's dryrun_rv42/cpu_first_code/): 0 prefix mismatches and 0 off-boundary cuts over
  every question of every Part C file in all seven tokenizers; start tokens 1 (Llamas, Mistrals) and 0 (Qwen2.5-7B, OLMo-2-7B), never an
  end token; longest prompts 324-389 tokens; at most 6-9 candidate tokens; 47 candidates per question at most; fix_mistral_regex changes
  0 prompts and 0 candidates in the three Mistral base tokenizers and 0 of the 762 Part B prompts. Memory estimates at split 1, 2, 4
  (GiB; bar 21.48): Llama-3.1-8B and Llama-3-8B 13.06/11.04/9.99, Mistral-Nemo 17.52/14.81/13.40, Mistral-Small 23.11/20.40/18.99,
  Mistral-7B 10.71/8.42/7.23, Qwen2.5-7B 11.02/9.94/9.38, OLMo-2-7B 23.51/15.96/12.02: splits 1, 1, 1, 2, 1, 1, 2. Part B (Mistral-Nemo-
  Instruct): one start token (id 1), exactly once, first, in all 760 test prompts and the 2 out-of-set ones; longest 192 tokens (limit
  768); the text with MERGE_SYSTEM=1 equals the text without it in all 762; training texts over three epochs: 146,286 tokens merged,
  133,614 unmerged, against rv22's log 1.463e+05 (146,300 to 4 significant digits): rv22 trained with MERGE_SYSTEM=1 (the masked training
  file: 139,218 merged).
- **Item 4, real models on the CPU, out-of-set rows only** (cpu_check_rv42.py; 16 cores, 64 GB; jobs 14164722-14164728 and 14164763):
  Part C, the seven base models on 10 out-of-set questions each (two training-pool records, 2016-17 fixture 17417 and a 2017-18 record):

  | Model | load / total (s) | mean candidate mass, main / fallback | greedy answer a listed variant | positive control: home club top-1 | 4-bit CPU path differences (reported) |
  |---|---|---|---|---|---|
  | Llama-3.1-8B | 68 / 2,216 (node linux51) | 0.732 / 0.653 | 8 of 10 | 1 of 2 | 0.0000 / 0.0000 |
  | Llama-3-8B | 54 / 693 | 0.700 / 0.651 | 8 of 10 | 2 of 2 | 0.068 / 0.006 |
  | Mistral-Nemo | 277 / 1,282 | 0.742 / 0.682 | 10 of 10 | 2 of 2 | 0.090 / 0.003 |
  | Mistral-Small | 122 / 2,450 | 0.741 / 0.751 | 10 of 10 | 2 of 2 | 0.069 / 0.002 |
  | Mistral-7B | 53 / 755 | 0.788 / 0.748 | 10 of 10 | 2 of 2 | 0.041 / 0.003 |
  | Qwen2.5-7B | 38 / 735 | 0.684 / 0.705 | 8 of 10 | 1 of 2 | 0.065 / 0.002 |
  | OLMo-2-7B | 30 / 755 | 0.569 / 0.554 | 10 of 10 | 1 of 2 | 0.064 / 0.001 (split 4 against one group up to 0.060) |

  (path differences: the largest log-probability and club-probability differences between the cached, one-at-a-time and plain scoring.)
  Every model's mean mass under the main wording is at least 0.5, so the wording and the list stand (no revision). All six greedy
  misses (Llama-3.1-8B, Llama-3-8B and Qwen2.5-7B, the 2017-18 Team A question in both wordings) copy the worked example's answer "Hull
  City", which is not a 2017-18 club; the pilot's format flag will show it if it recurs (it does not enter any measure).
  The two-question positive control here is out-of-set and only a smoke test; the registered control is the pilot's 40 questions.
  sacct shows the six Part C jobs other than Llama-3.1-8B as FAILED (exit 1) only because their first code gated these 4-bit path
  differences at 1e-3; the values themselves are what the dry run reads, under the rule below. No job had a GPU (AllocTRES without gres).
  - **Part B** (job 14164763, 4-bit with bfloat16 compute as eval_one_start.py, seed-42 adapter; loaded in 260 s): both out-of-set
    records (training-pool lines 7 and 1, fixtures 17417 and 11635) encoded with one start token first (191 and 189 tokens); both greedy
    answers parse as a result and a score: "Prediction: home_win\nScore: #-#\nReasoning: Team B rated higher (Team A #### with home
    advantage, Team B ####)." and "Prediction: away_win\nScore: #-#\nReasoning: ..." (digits masked). PASS.
  - **The 4-bit CPU kernel.** On the 4-bit load the scoring paths differed by 0.02-0.09 in log-probability (at most 0.006 in club
    probability) between cached, one-at-a-time and plain scoring, and by up to 0.06 between split 4 and one group (OLMo-2-7B), while the
    same models unquantized in float32 agree within 2e-5 (next item). bitsandbytes 0.50.2 logs "Failed to load CPU gemm_4bit_forward from
    kernels-community" and falls back to a path whose rounding depends on the batch shape. These numbers are therefore reported, never a
    gate (cpu_check_rv42.py and dry_run_rv42.sh were changed to say so after the first jobs had run; club_probe_rv42.py's encode, load and
    scoring functions that those jobs ran are byte-identical to the pinned ones; the later edits touched only its main(), which questions
    the memory check encodes, and cpu_check_rv42.py's reporting and its new --paths-f32 option).
  - **The code paths exactly** (--paths-f32, jobs 14164834-14164839; unquantized float32 on the CPU; registered split and one group, one
    at a time, plain; 2 questions each): Llama-3.1-8B 1.6e-05, Llama-3-8B 2.0e-05, Mistral-Nemo 2.9e-05, Mistral-7B 1.1e-05, Qwen2.5-7B 2.1e-05, OLMo-2-7B 1.0e-05 (its split 4 against
    one group 3e-06), all far inside 1e-3 (jobs of 15-30 minutes; Mistral-Nemo with 96 GB). So the cache copy, the right padding, the
    masks and the splits are right in every architecture; Mistral-Small shares Mistral-Nemo's and Mistral-7B's code path.
- **Item 5, the job with the stand-in** (dry_run_rv42.sh, job 14165113, Wed Dec 9, 12:12:47-12:13:29 am ET): 74 passed, 0 failed. Every Part B and Part C task ran
  through the stand-in with exit 0 (P1, P2, all seven Part C pilots, batch 1 seeds 42-44 with seed 42's first 16 answers equal to the
  pilot's, batch 2 seeds 42-43, Part C batches including a counted model's raised limit); the terminal gates gave their exit codes after
  writing every output (reproduction 10 with "7 of 8" for the broken seed 43, parse 12, losses 11, same scoring 9, technical 1); the
  wording switch, the larger split and the plain path were applied; all 18 refusals of the job returned 2; the submit script printed the pilot stage
  (9 jobs at the registered limits; the guard read the real cluster at 12:13 am ET: used rv42 0, rv38 12.98, other rounds 7.95, held
  rv38 1.0; rv42 3.83 of 10; football 67.79 of 80 with rv38's unspent 22.02 and the earnings 20: FITS) and refused batch 1 and the dry-run
  override without DRY=1. An earlier run (job 14164895, 11:46-11:49 pm ET) gave 73 of 74 with the same results, its one failure being the
  CPU results not yet complete.
- **Item 6, the guard:** budget_rv42.py --self-test passes on the laptop and the cluster (round cap; the football 80 through others' use,
  rv38's unspent allotment and the earnings 20; rv38's allotment never below 0; a job between the reads counted twice; unreadable rows and
  an rv38 cap other than 36 refused; the release at the ceilings cuts Mistral-Small first and never a counted task; the release waits while
  a pr-rv42- job is listed).
- **Item 7, the analyses** (analysis/rv42_s.py --self-test, laptop, nice -n 10, about 2 s): K1 +33.1000 [+23.3334, +42.8666] equal to
  permatch_dec7.json; K2 +31.8333 [+21.7843, +41.8824] equal to rv28u_s.json; K3 equal to 1e-9 in three planted cases (no leak: inconclusive,
  point +1.44 [-5.32, +8.19]; a 10-point leak: failed, +14.72 [+7.39, +22.05]; over-correction: held, upper -0.51); P-C scenarios:
  anonymous: not tested (2025-26 top-1 5.5%); low identifiability: held (R 1.75, upper 2.42); re-identified and known: failed (R 16.67
  [11.18, 22.15]); noisy: inconclusive (R 5.53 [3.11, 7.94]); one counted model left: not tested; every cross-check refuses; registered()
  end to end on stand-ins (P-B held on its planted 0, 180 + 180 and 380 + 380 match counts right, version 2, cost, practitioner, known
  split and parse computed; P-C held with the pool of three); Mistral-Nemo's known count 127 of 380; 116 files read, every one md5-checked.
- **P-B's width** (analysis/rv42_s.py --width; names-shown answers only): on the counted 180 + 180, with each memory-free forecaster
  standing for Mistral-Nemo against the other three: standard error 2.12, 2.33, 2.99, 2.75 (Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B, OLMo-2-7B);
  bound above the point 3.64, 3.99, 5.23, 4.71; P(held) if the leftover is 0, +1, +2: 0.74/0.57/0.38, 0.66/0.50/0.34, 0.47/0.34/0.23,
  0.54/0.40/0.27. On 380 + 380: bound 2.81-3.08 above the point; on 200 + 200: 4.03-4.94.
- **Item 8:** rv42 added to analysis/hidden_names.py (both lists) and analysis/rv9_s.py (md5s under Code and data); no answer of this
  round exists yet.
- **Read during the build** (blindness record): no rv38 output; no hidden-names answer of Mistral-Nemo beyond rv28's published files (read
  by K2 to reproduce +31.83, and their .meta); the out-of-set training records and their greedy answers; one per-match value about a test
  match (What is already known, Re-identification). No Part A number was computed.
- **Backup:** gdrive-new:backups/parser-rescue/2026-12-09/rv42/rv42_dryrun_20261209_001428.tar.gz, verified 12:14 am ET Dec 9 (md5
  sent = md5 on Drive = 8e575007ca6af9fb5e62fedfec32c0c7; 1,199 files on the cluster and in the archive: dryrun_rv42, code/rv42,
  data/prompts_rv42, data/prompts_rv42_src, logs/rv42, incoming_rv42, results_rv42_in and the stand-in trees); marker line "dryrun" in
  the cluster's logs/rv42/backups_rv42.tsv. Laptop copies of the CPU results, the dry-run log and the analysis self-test record in
  rerun/rv42/dry/ (md5 equal to the cluster's). The adapters are not re-archived: they are Drive files already (restore_map).

### Fresh read 3 and the repeated free dry run (Wed Dec 9, 2026, 12:16-12:41 am ET; no GPU job; 0 GPU-hours; no money)
- **The read** (notes/review3_rv42_dec8.md): one blocking item (Part C's wording switch and plain fallback could not run through the
  round's scripts) and five major items (P-C's reading order; the b1 anchor rule not scripted; stage "c" ignoring "WORDING SWITCH"; the
  registered keys and reported measures not those rv42_s.py wrote; two broken-on-purpose dry-run checks that passed only because the
  pilot had already finished: the cluster logs of job 14165113 show both refused with "this task already finished"). All fixed; the
  change table above lists each. The read touched no Mistral-Nemo answer on the other 180 + 180, no Part A number and no rv38 output;
  it read the parse rates of rv28's six published files (200 of 200 each).
- **Changed files** (Draft 2's copies in rerun/rv42/superseded_20261209_read3/ and the cluster's code/rv42/old_read3_20261209/):
  rv42_job.sbatch, submit_rv42.sh, stub_rv42.py (scenario lowmain), dry_run_rv42.sh, PINNED_MD5_rv42.txt and analysis/rv42_s.py;
  md5s under Code and data. club_probe_rv42.py, read_rv42.py, budget_rv42.py, the builder, the data and every input are unchanged.
- **The analyses' self-test** (analysis/rv42_s.py --self-test, laptop, nice -n 10, about 2 s; record rerun/rv42/dry/
  analysis_selftest_rv42_read3.txt, md5 c9dc9f7961fa1b987e2a3fad93cc7dd5): PASSES. K1, K2 and K3 as before; the new P-C scenario
  "re-identified and known, 2025-26 at chance" reads "failed" (R 16.67 [11.18, 22.15]; 2025-26 top-1 5.5%), where the earlier order read
  "not tested"; registered() on stand-ins writes every registered key, and the Llama links' loaders return 5 seeds x 380 matches for
  Llama-3-8B and Llama-3.1-8B with no hit computed; 131 files read, every one md5-checked. --width gives the registered values unchanged
  (standard errors 2.12, 2.33, 2.99, 2.75; bounds 3.64, 3.99, 5.23, 4.71 above the point).
- **The free dry run of record:** cluster CPU job 14165471 (pr-rv42stub-dry, linux55, 12:38:25-12:39:09 am ET; AllocTRES cpu=2, mem=8G,
  no GPU): 100 passed, 0 failed (log md5 507d0c7d80baa4609c5a1dc685251bf0; laptop copy rerun/rv42/dry/logs/rv42/). It repeats every
  check of job 14165113 and adds 26: the fallback pilot (main pilot asks for the switch; a fallback pilot without its main pilot, a second
  fallback pilot and a fallback batch without the fallback pilot each refused with its own message; the fallback pilot writes its own
  files, marker and .meta and keeps the main pilot's), the two refusals rerun on a fresh stand-in scenario and checked by their own
  messages, stage "c" on stand-in logs (l31b main, l3b fallback and mn plain fallback submitted; ms, mi, q7b and o7b left out, each for
  its reason), stage cfb (one job at 0:20:00; refused without the switch, without the wording line, and a second time), and stage b1 (2
  jobs with seed 43's anchor failed and no retry; 3 after a passing retry). The guard read the real cluster at 12:39 am ET: used rv42 0,
  rv38 13.01, other rounds 7.95; held rv38 0.67; rv38's unspent 22.32 and the earnings 20; FITS. Two earlier runs of the new script
  (jobs 14165395 and 14165428, 99 of 100 each) failed only in the dry run's own tests: a stand-in limit above the ceiling made one refusal
  happen for the wrong reason, and the second run reused the first run's stand-in logs; both were fixed (the dry run now starts from
  empty stand-in folders, moving old ones aside) before job 14165471.
- **Backup:** gdrive-new:backups/parser-rescue/2026-12-09/rv42/rv42_dryrun_read3_20261209_004031.tar.gz, verified 12:41 am ET Dec 9 (md5
  sent = md5 on Drive = 18b74733d59c096e5b6d50c2f2dbf9c3; 3,033 files on the cluster and in the archive: dryrun_rv42, code/rv42,
  logs/rv42 and the stand-in trees); marker line "dryrun_read3" in the cluster's logs/rv42/backups_rv42.tsv.
