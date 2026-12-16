# Registration: can the base models name the hidden clubs? (round rv44, the redesigned club probe)

Draft 2, Fri Dec 11, 2026: Draft 1 (written 1:00-3:05 am ET, md5 b84ec007c77fb7a9e5090d2cd23fc6e6) revised 3:11-3:20 am ET
after the independent review notes/review_rv44_dec11.md (no blocking; 5 major and 8 minor items, all applied; change table at the
end). Free dry run passed (Run log). Not yet time-stamped. It becomes the registration after two independent
reviews, the free dry run with the real models and tokenizers on CPU, a fresh read, and the OpenTimestamps stamp (recorded in
notes/stamps_dec7.md, because a stamped file cannot hold its own stamp). No GPU job of this round starts before the stamp. Anonymous:
it names none of the authors, their institution or their machines.

Approved by the owner on Fri Dec 11, 2026, about 12:45 am ET ("yes to all", RUN_STATE.md, "OWNER APPROVAL, Fri Dec 11"): rv44, the
re-identification probe redesigned, cap 2 GPU-hours from the football 80, free university cluster, no money.

Template: notes/predictions_rv42_names_hidden.md (stamped; never edited), whose Part C this round redesigns. Its run logs
(notes/run_rv42_pilot.md) say why Part C failed. This file is shorter: where a rule is rv42's, unchanged, it says so and points there.

## In short
- **Question.** When the club names, date, round and venue are hidden, can a base model still tell which match a test question is
  about, from what the question still shows (Elo, table place and points, goals per game, the last five results, the home or away
  record)? A forecaster can recall a remembered score only for a match it can identify, so this asks whether "hide the names" can
  leak memory at all.
- **Where.** On the 180 + 180 matches on which rv42's registered remedy test P-B was counted (the other 180 matches of 2019-20 and of
  2025-26). They were chosen because they are P-B's matches, because no club probe has ever scored them, and because the cap of 2 does
  not cover the 200 + 200 as well. They span both whole seasons (Aug 10, 2019 to Jul 26, 2020; Aug 15, 2025 to May 24, 2026). The
  paper's unlock is measured on the other 200 + 200, so P-R speaks for P-B's matches, not directly for the unlock's. 2025-26 is the
  reference: no model here was trained on any of it, so what a model can do there comes from club strength alone.
- **Counted test P-R.** The base models of the three knowing forecasters, pooled, name both clubs of few 2019-20 matches (the two
  clubs in either order, since the record says which side is at home): the one-sided 95% upper bound of that share is below 5%.
  Each model's own share and bound is printed beside it, Mistral-Nemo's first.
- **What changed from rv42's Part C.** rv42's base models copied the worked example's answers ("Hull City", "West Brom"), so most of
  their probability fell outside the 20 clubs and the registered candidate-mass rule ruled every counted model out. rv44 (1) lists the
  season's 20 clubs in every question, (2) uses worked examples whose answers are clubs of neither test season and share no first word
  or first token with any club we score, so a copied answer cannot add to a scored club, (3) checks the candidate mass before the
  stamp on real models, on rows of the same two seasons with the same club lists (rv42's CPU check used 2016-18 rows whose lists held
  the example's clubs, so copies counted as mass there and the check missed the failure), and (4) has a fallback wording that changes
  the examples (two worked examples), not only the question line.
- **Price.** Expected about 1.34 GPU-hours of the cap of 2; about 1.59 at the release rule's limits. If the fallback wording is
  needed, Qwen2.5-7B's batch is cut first; if the release check is still above 2.0, the round stops and is reported (no overrun; the
  owner is asked once). Cases under "Price, cap and guard".
- **One counted verdict** (P-R). rv42's P-B (held) stays the paper's main remedy evidence; P-R says how far the hidden question can
  leak identity to a base model.

## Why
- **The paper's open sentence.** The paper warns that "with names hidden, some matches may still be identifiable from their
  statistics, which would make the unlock an underestimate of recall" (paper_v2/sections/limits.tex, line 4). rv42's P-C was meant to
  measure this and read "not tested" (notes/results_rv42_dec9.md). So whether the hidden-names question still identifies the match
  has never been measured.
- **The measure the paper needs.** rv42's post-stamp design review (M1) found that the at-risk share R (re-identified AND known by
  score) does not bound the leak, because forecasters recall scores that the base model gives less than 0.5. The coordinator decided
  that the Limitations sentence is answered by the absolute 2019-20 pair re-identification rate with its interval, Mistral-Nemo first,
  the 2025-26 rate beside it (notes/run_rv42_pilot.md, "Coordinator decisions"). P-R counts that rate. R is reported, never counted.
- **The reviewers.** fT11 (W5, Q1) asked for a tested remedy with registered evidence; es6h and 2Zzy asked to keep registered and post
  hoc apart (notes/finfm_reviews_dec4.md).

### Terms
- **Base model:** the model before any instruction tuning or fine-tuning. **Forecaster:** an instruction-tuned model after the paper's
  fine-tuning on 192 Premier League matches of 2016-18.
- **Names hidden:** the test question shows "Team A (Home)" and "Team B (Away)", "Date hidden" and "Venue hidden"; the league,
  season, Elo, table place and points, goals per game, last five results and home or away record stay (rv42, Terms).
- **Counted matches:** the other 180 matches of each season (rv30's test_rest19_mask and test_rest25_mask, the files rv42's P-B was
  counted on). **Out-of-set rows:** rows of the paper's 200 main test matches of each season, never scored in this round's counted
  measure.
- **Top-1 club:** of the season's 20 clubs, the one with the highest probability for a question. **Pair hit:** a match whose Team A
  and Team B top-1 clubs are the match's two clubs, in either order (review M2: a model that names both clubs but swaps the sides has
  still found the fixture, because the record says which side is at home). Chance about 0.5%. The ordered pair hit (both sides right)
  and the **swap** (both clubs named, sides exchanged) are reported beside it.
- **Known match:** a 2019-20 match whose true score gets probability at least 0.5 from the base model's direct question
  (analysis/rv37_s.json, per_match, S real). On the 180 counted 2019-20 matches: Mistral-Nemo 65, Llama-3-8B 47, Llama-3.1-8B 34
  (counted Dec 11; Mistral-Nemo's 65 equals the figure in notes/results_rv42_dec9.md).
- **Candidate mass:** the total probability a question's 20 clubs (all listed name variants) get before they are renormalised.

## What is already known (seen before this file; so nothing in this section is a test)
- rv42's P-B held: with names hidden, Mistral-Nemo's forecasters showed no leftover inflation beyond 5 points on the counted 180 + 180
  (L_B +0.1 [-4.9, +5.0], bound +4.2; analysis/rv42_s.json).
- rv42's Part C pilots (main and fallback wording) scored rows 0-19 of each season's 200 (out of set here) with the old prompt. Their
  top-1 counts were read (notes/run_rv42_pilot.md): in the fallback wording, 2019-20 top-1 right on 1-7 of 20 per file, 2025-26 on
  0-3, under heavy copying. No question of the counted 180 + 180 has ever been scored by any club probe. Of rv44's pilot rows (20-39
  of each season's 200), rows 20-23 were scored by this round's CPU check (a smoke test: mass and greedy answers); the other pilot
  rows have never been scored.
- This round's free CPU check (below) reads the candidate mass and the greedy answers of rows 20-23 of each season's 200 (out of set)
  before the stamp. The mass is truth-free; the greedy answers and a two-question positive control are a smoke test, not a result.

## The probe

### Models
rv42's base models at the same pinned revisions and 4-bit NF4 loads with float32 scoring (code/rv42/models_rv42.sh; rv42, Models):
- **Counted (pooled):** Llama-3.1-8B, Llama-3-8B, Mistral-Nemo-12B: the knowing base models whose forecasters' hidden-names backtests
  the paper reads (rv42 Part A for the two Llamas, Part B for Mistral-Nemo).
- **Reported, not counted:** Qwen2.5-7B, which knows none of the test scores (rv37), so its 2019-20 minus 2025-26 gap shows how far
  club strength and the models' sense of the 2019-20 table go without score memory.
- Dropped from rv42's list, to fit the cap of 2: Mistral-Small-24B, Mistral-7B and OLMo-2-7B (OLMo-2-7B would need four candidate
  groups at these prompt lengths and its batch would be cut by the release rule anyway).

### Questions (plain text, no chat template)
- **One block** is the record, then the list, then the question:
  "{record}\nClubs this season: {the season's 20 clubs, alphabetical, by their record names}.\nQuestion: Which of these clubs is Team
  A? Answer with the club's name only.\nAnswer:" (Team B likewise). The record is the forecaster's own hidden-names user message
  without its last line ("Predict result, score, and reasoning."), as rv42.
- **Main wording:** one worked example block, a blank line, then the probed block. The worked example is line 136 of
  rerun/r8h1/prompts/train_knownmask_real.jsonl (fixture 17372, Swansea at home to Stoke City, 2016-17, 2-0, played Apr 22, 2017;
  table after 33 matches), with 2016-17's 20 clubs listed; its answer is "Swansea" for Team A and "Stoke City" for Team B.
- **Fallback wording (only under the candidate-mass rule):** two worked example blocks, then the probed block. The second is line 63
  (fixture 11679, Stoke City at home to Huddersfield, 2017-18, 2-0; table after 23 matches) with 2017-18's 20 clubs; its answers are
  "Stoke City" and "Huddersfield". The fallback prompt is the main prompt with the second example block added and nothing else changed
  (the builder checks this).
- **Example rules (fixed now; the builder and the tokenizer job refuse otherwise):** (a) every example answer is a club of its own
  example season and of neither test season, so copying it cannot add to any scored club; (b) no example answer shares its first word
  with any listed name variant of either test season, and with every real tokenizer its first answer token differs from the first
  answer token of every scored variant (rv42's "West Brom" copied as "West" lifted "West Ham"); (c) the example record is a
  training-pool match with a table after at least 10 matches for both clubs (not a season opener).
- **Files** (rerun/rv44/make_rv44_prompts.py, which imports rv42's builder unchanged; data/prompts_rv44/c/, listed in MD5SUMS):
  c_{19,25}_{A,B}_{main,fb}.jsonl (the counted 180 per file, in rv30's order; qid {19|25}{A|B}{i:03d}); p_{19,25}_{A,B}_{main,fb}.jsonl
  (the pilot's 20 out-of-set questions per file, rows 20-39 of the 200); c_pc.jsonl (the positive control, 40); x_main, x_fb, x_pc
  (the CPU check: rows 20-23, both sides, 16 per wording, and the control's first 2); candidates.json. Truth: Team A is the record's
  home club, Team B its away club.

### Candidates, positive control, scoring
- **Candidates:** rv42's lists and name variants, unchanged (45 candidate answers in 2019-20, 47 in 2025-26; rv42, Candidates). A
  club's probability is the sum over its variants, renormalised over the 20 clubs; the sum before renormalising is the candidate mass.
- **Positive control:** rv42's, in the new main wording: the first 40 of 2019-20's 200 (out of set), Team A, with "Venue hidden"
  replaced by the real venue. A model whose top-1 is the home club on fewer than 20 of the 40 cannot enter the pool.
- **Scoring:** rv42's scorer, rerun/rv42/club_probe_rv42.py, unchanged (md5 3132072654d0e0946c6ea4cfe8dbf32d): float32 scoring with
  TF32 products, the start-token rule, each candidate teacher-forced as " {variant}" plus the blank line as the model reads it before
  "Premier" (every block starts with "Premier League"), one cached prompt per question. **Splits** (the smallest of 1, 2 and 4 whose
  memory estimate for the longest rv44 prompt, the fallback's, is at or under 22,000 MiB; tokcheck_rv42.py at the dry run):
  Llama-3.1-8B 1, Llama-3-8B 1, Mistral-Nemo 2, Qwen2.5-7B 1. rv42's memory fallback (a larger split after a memory flag) applies.
- **Same scoring and batching** (rv42's two gates at the main pilot, unchanged limits 0.10 in log-probability and 0.02 in club
  probability; a failure is a terminal gate, exit 9). rv42's plain-path fallback is not carried over: rv42's pilots passed both gates
  in every model with the same scorer (largest differences 0.0074 and 0.0095), and the plain path would not fit the cap. Those margins
  are not direct evidence here: the prompts are 1.6-2.4 times as long and Mistral-Nemo now runs in 2 candidate groups. A gate failure
  in Mistral-Nemo leaves P-R without the P-B model (it reads "not measured"; with the two Llamas still in the pool, P-R is read on them
  and every sentence says so).
- **Greedy answers** (format only; no measure uses them): rv42's rule, plus the share of answers that copy an example answer.

## Measures (analysis/rv44_s.py, which imports analysis/rv42_s.py unchanged; every share x 100)
- Per question: the renormalised probability of each club, the top-1 club, P(true club), the candidate mass.
- Per model and season (180 matches, 360 questions): top-1 accuracy (chance 5% for a random answer; the best constant answer scores
  8.06% in 2019-20, Burnley for Team A and Sheffield Utd for Team B, and 7.22% in 2025-26, Manchester United and Chelsea, because the
  180 are not balanced by club), pair hits in either order with their own interval and one-sided bound (review M3), ordered pair hits,
  swaps, mean P(true club), mean candidate mass; the gap G = pair rate 2019-20 minus 2025-26; for the counted models the at-risk share R
  (rv42's definition).
- **Counted: Q19** = 100 x the mean over the 180 counted 2019-20 matches of the share of pooled counted models with a pair hit (either
  order). Reported beside it: the ordered rate, the swap share, and the pooled soft pair rate (the mean probability given to the true
  pair, both orders) with its interval.
- **Interval** (rv42's, unchanged): the club-aware t interval of rv42_s.club_interval on one season's 180 matches (dyadic
  club-robust variance, the larger of it and the independent-match variance). The probe has no randomness, so there is no seed term.
- **Probe sensitivity** (rv42's rule, unchanged): the pooled 2025-26 top-1 accuracy and its 95% interval must lie above 5%. A random
  answer scores 5%; a constant answer scores up to 7.22% here, but its club-aware interval is wide ([-2.50, 16.95] in the review's
  check), so it still fails the condition (the constant-answer stand-in below reads "not tested").
- **Why 5%.** Each identified match can add at most one exact hit to a forecaster's exact-score backtest. If at most 5% of the matches
  can be identified, recall through identification can add at most about 5 points, the paper's margin. This assumes that a
  forecaster identifies no more matches than its base model's first choice does (caveat 1 below), and the soft pair rate is reported
  for that reason. A constant answer names one pair for every match and so finds at most 2 of the 180, in either order (1.1%).
- **Caveats, said wherever P-R is used.** (1) P-R bounds what the base models can identify, not what a fine-tuned forecaster can:
  asking the base model misses 40-53% of the recall above the hidden-names level in four of the six knowing models (rv42, Measures,
  M6). The listed clubs make the probe easier than the forecaster's real question, so a "held" is conservative for these three base
  models; larger models (the 70B, the Gemma models) are not probed. (2) The models' sense of club strength comes from before mid-2025
  and fits 2019-20 better than 2025-26, so G mixes memory of the 2019-20 season with this stale-strength bias. There is one reference
  model, Qwen2.5-7B, from another family, which may know the 2019-20 table without knowing scores, and whose gap on 180 matches is
  wide. So G is never attributed to memory. If the release rule cuts Qwen2.5-7B's batch, the text says "G has no reference".

## Prediction P-R and its reading (fixed now)
- **P-R.** With names hidden, the knowing base models name both clubs (in either order) of few 2019-20 matches: the one-sided 95%
  upper bound of Q19 (the upper end of its 90% interval) is below 5.
- **Pool entry** (each counted model): its candidate mass passes the rule below (main or fallback wording), its positive control is at
  least 20 of 40, and it passed every terminal gate. The gates file is written by `analysis/rv44_s.py --make-gates` from the laptop
  copies of the job logs, never by hand; the code refuses a control that is not a count of 40 and a mass outside 0-1, and tests the
  count (at least 20) and every pilot mass (at least 0.5) itself (review minor 6).
- **Readings, the first that applies:**
  - **"not tested"** if fewer than two counted models enter the pool;
  - **"failed"** if the lower end of Q19's 95% interval is above 5 (this cannot come from a probe that ignores the record, which finds
    at most 2 of the 180 pairs);
  - **"not tested"** if the probe does not read the statistics (the pooled 2025-26 top-1 accuracy's 95% interval does not lie above
    5%);
  - **"held"** if the one-sided 95% upper bound of Q19 is below 5;
  - **"inconclusive"** otherwise (counted as "failed in part" in the tally).
- **Width (review M1).** Real models will name the same easy matches, and those cluster on a few clubs, which widens the club-aware
  interval. In the review's simulation (hits shared by all three models, the registered interval on the real 180), "held" needs at
  most 5 of 180 matches (2.8%), or 4 (2.2%) when the hits cluster on Liverpool, Manchester City and Norwich; "failed" needs about 18
  of 180 (10%). In this file's stand-ins: 3 shared clustered hits (1.7%) read held (bound 3.3); 8 (4.4%) read inconclusive; 18 spread
  hits (10%) read inconclusive (interval [4.4, 15.6]); 25 spread hits (13.9%) read failed; 25 hits clustered on those three clubs
  still read inconclusive (interval [1.2, 26.6]). So "held" needs about 2.5% or less, "failed" about 10-14% or more, spread over
  clubs, and "inconclusive" covers the large middle.
- **Candidate-mass rule (re-specified; fixed now).**
  1. *Before the stamp:* on the free CPU check (real models, out-of-set rows of the same two seasons with the same club lists), each
     model's mean mass must be at least 0.5 in each of its four season-and-side groups (4 questions each), in the main wording and in
     the fallback wording. If not, the wording is revised here, before the stamp, and the revision is listed in a change table.
  2. *At the pilot (GPU):* each of the four main-wording pilot files' mean mass must be at least 0.5 (rv42's bar). If one is below, a
     counted model switches to the fallback wording ("<tag> fallback <reason>" in logs/rv44/wording_rv44.txt and the run log, decided
     from the mass lines alone), and its fallback pilot runs once (memory check, the 80 pilot questions, greedy answers; the main
     pilot's scoring checks and control are kept). If any fallback pilot file is below 0.5, that model reads "not measured". Qwen2.5-7B
     gets no fallback pilot: below the bar in the main wording, it reads "not measured". On the CPU check the fallback wording gave
     Mistral-Nemo and Qwen2.5-7B lower masses than the main wording (0.57-0.64 against 0.67-0.68; 0.56-0.72 against 0.76-0.84), so a
     main-wording failure for Mistral-Nemo most likely means "not measured" (review minor 5).
  3. *At the batch:* a counted file's mean mass below 0.5 is a flag, recorded and reported with that model's numbers.
  The rule is truth-free and the same for every model; the switch is per model, because every comparison stays inside one model.

## Reported beside it (not counted)
- The pooled 2025-26 pair rate Q25 and the gap G = Q19 - Q25 with its interval (the two seasons independent): the 2025-26 reference.
  The ordered Q19 and G, the swap share, the soft pair rates.
- Each model's own top-1, pair rate (either order, with its one-sided bound), ordered pair rate, swaps, mean P(true club), mass,
  wording, G and (counted models) R, with intervals, Mistral-Nemo first; the one reference model's G (Qwen2.5-7B) beside the pooled G;
  top-1 by stage of the season (rv42's split) and by club; the pooled R (with the M1 caveat).
- The pilot's greedy format and copy share; the positive control.

## How the paper counts this round
- One registered test, P-R (held, failed, failed in part, or not tested). "Not tested" is listed apart, with its reason.
- A failed prediction is reported as failed, with its number. Nothing in the design changes because of it.

## Expectation (guesses written before any job, so the outcome can surprise us)
- With the 20 clubs listed and late-season tables, the strongest and weakest clubs of 2019-20 (Liverpool's record, Norwich's) should
  be easy to name for a model that remembers the season, and the pair needs both. rv42's copying-tainted fallback pilots already put
  2019-20 top-1 at 5-35% per file for the counted models. If top-1 is near 25% per side, pairs are near 6-10%, which mostly reads
  inconclusive (Width), and the hits will cluster on a few famous clubs.
- P-R (revised after review M1): inconclusive 0.45, failed 0.20, held 0.25, not tested 0.10. The mass rule should pass in the main
  wording (the list removes the reason to copy); fallback used by any counted model 0.15.

## What the paper says under each outcome (draft wording; plain wording checked later)
- **Always:** rv42's P-B is the remedy evidence, in rv42's M4 wording: "on 180 + 180 matches these three forecasters had never
  answered, Mistral-Nemo's hidden-names backtest showed at most 4.2 points of leftover inflation; the same forecasters' published
  200 + 200 result had already shown none, so this is a registered repeat on new matches". Never "worked" or "removed". P-R is stated
  beside it and never replaces it. Mistral-Nemo's own rate and bound come first in every P-R sentence.
- **P-R held** (review M3, M4a): "Given the season's club list, the three base models we probed (Llama-3.1-8B, Llama-3-8B,
  Mistral-Nemo-12B) name both clubs of at most X% of these 180 2019-20 matches [on average over the pooled models, when Mistral-Nemo's
  own bound is 5 or more or it is not in the pool], Mistral-Nemo A% (bound B); Y% of 2025-26 matches, where no model can know the
  season. The list makes our probe easier than the forecaster's question, so the bound is conservative for these models; we did not
  probe larger models such as the 70B, and a fine-tuned forecaster may identify more than its base model." The Limitations sentence
  on identifiable matches is narrowed to these models and matches, not removed. Never "the hidden question gives a base model little
  to recall from" in general.
- **P-R failed** (review M4b): "Given the season's club list, the base models name both clubs of X% [interval] of 2019-20 matches (Y%
  in 2025-26). On these same matches, Mistral-Nemo's hidden-names backtest showed at most 4.2 points of leftover inflation
  (registered). So the models can often name the clubs, but we found no sign that the forecasters use this; a practitioner should
  measure what is left after hiding names." The Limitations sentence becomes this measured result.
- **P-R inconclusive:** the rate with its interval, and "we cannot rule out that up to Z% of matches are identifiable"; the
  Limitations sentence keeps the worry, with the number.
- **P-R not tested:** the Limitations sentence stays as it is; the appendix reports that a second probe design could not measure
  identification, with its reason.
- **Beside every reading:** G with Qwen2.5-7B's G, labelled descriptive, with the stale-strength caveat.

## What later rounds can cite (keys, fixed now)
analysis/rv44_s.json: c.<tag>.{measured, wording, positive_control (a count of 40), pilot_mass, gates_ok}; c.<tag>.{"2019-20",
"2025-26"}.{top1, top1_ci, pair (ordered), pair_ci, pair_unordered, swaps, mean_p_true, mean_p_pair, mass, top1_by_stage,
top1_by_club}; c.<tag>.{gap_pair (ordered), gap_pair_unordered}; c.<tag>.at_risk (counted models); pooled.{pool, Q19, Q19_ordered,
swap_share_19, soft_pair_19, soft_pair_25, Q25, G, G_ordered, sensitivity_top1_2025_26, R_reported, soft_reported, reading, reason,
mn_own_bound_below_5}; tests.R.{verdict, reason}. Each interval is {point, ci90, ci95, df, se}; the one-sided 95% bound is ci90[1].

## Checks and stop rules (fixed now)

### Free dry run (CPU only, before the stamp; jobs named pr-rv44stub-*, counted as zero GPU-hours)
1. **Data and code:** data/prompts_rv44 equals its MD5SUMS, whose md5 is the job's; every pinned file (PINNED_MD5_rv44.txt: rv42's
   scorer, reader, builder, stand-in, model list, guard, tokenizer and CPU checks, the shared guard, and rv44's code) has its md5.
2. **The builder** (make_rv44_prompts.py): rebuilt on the cluster from rv42's byte copies of the inputs (data/prompts_rv42_src/), its
   23 files equal MD5SUMS. Broken on purpose, in memory, each refused for its own reason: an example answer that is a scored club, one
   that shares a first word with a candidate ("West Brom"), a season-opener example, a candidate list missing a true club.
3. **Real tokenizers** (four base models; rv42's tokcheck_rv42.py unchanged, and tokfirst_rv44.py; CPU jobs of 4 cores, 16 GB, 30
   minutes): 0 prefix mismatches or off-boundary cuts in every question of every file; one kind of start token; the memory estimate's
   split no larger than the registered one; no example answer shares its first answer token with a scored variant.
4. **Real models on CPU, out-of-set rows only** (rv42's cpu_check_rv42.py unchanged, its scorer imported unchanged; 16 cores; 64 GB,
   3:00:00 for the 7-8B models; 96 GB, 4:00:00 for Mistral-Nemo): the 34 x_ questions per model, each scored with the cached path, its
   candidate mass and its greedy answer; the plain-path check on one question (on the 4-bit CPU load, path differences are reported,
   never a gate: rv42, Run log). **Gate:** the candidate-mass rule, item 1, in both wordings. Reported: greedy answers in the list,
   copies of an example answer, the two-question control.
5. **The job with the stand-in** (rv44_job.sbatch with rv42's stub_rv42.py, unchanged): the main pilot of every model, the gates'
   lines and outputs; the batch on the counted files only; the terminal same-scoring gate (exit 9) after every output is written; low
   mass asks for the switch; a failed control blocks pool entry; a technical failure exits 1; the fallback pilot (runs once, after its
   main pilot, writes its own files and marker, keeps the main pilot's) and the fallback batch after it; refusals for a fallback pilot
   without its main pilot, a second fallback pilot, a fallback batch without its pilot, a wording line for a model that is not counted,
   a smaller split, a cut task, a time limit above the registered or restated one, a restated limit above the ceiling, a missing limit
   line, an existing output, code or data with the wrong md5, a missing model, a token file, a wrong card, a stray setting, an unknown
   task or model.
6. **The submit script** (DRY=1, stand-in logs): stage pilot prints the 4 jobs at their limits and the guard's FITS; stage c takes a
   main-wording model and a fallback-wording model and leaves out a counted model that needs its fallback pilot first, a reported
   model below the bar and a model whose positive control failed, each for its reason; stage cfb submits one fallback pilot and refuses it for a model that is not counted,
   without the wording line, or a second time; dry-run logs are refused without DRY=1.
7. **The guard** (budget_rv44.py --self-test, and a live read).
8. **The analysis** (analysis/rv44_s.py --self-test, laptop): the 180 + 180 matches and their 20 clubs; the known counts on the 180
   (65, 47, 34); each P-R stand-in scenario gives its written reading ("anonymous": not tested; "constant answer": not tested; "low
   identifiability": held; shared and clustered hits 3 / 8 / 25: held / inconclusive / inconclusive; shared and spread hits 18 / 25 /
   25 swapped: inconclusive / failed / failed; "identifiable": failed; "identifiable, 2025-26 at chance": failed; "borderline":
   inconclusive; "one counted model left": not tested) and fails on the other scenarios' outputs; the gates file is written from
   stand-in job logs and wrong units are refused; the registered analysis runs end to end on md5-checked stand-in files and refuses a
   file changed after its md5 was listed.
9. **Exclusion lists:** this round writes score files only ("<tag>__score_c_...json"), which match neither analysis/hidden_names.py's
   pattern (*__test_*_mask.json) nor analysis/rv9_s.py's (*/results/**/*__test_known*.json); laptop copies go to
   rerun/restore_dec7/rv44_c/ and rv44_c_pilot/, code and data stay under rerun/rv44/ (as rv42's Part C).
The result goes in the run log below, and the md5 lines are filled, before the stamp.

### Pilot (after the stamp)
- One task per model, main wording, A5000 (as rv42; score grids differ between card models by rounding, so every task uses one card
  model). Read in rv42's two passes: first the SAME SCORING and BATCHING lines alone; then memory, the mass lines, the control, the
  greedy format and copy share, the answer distributions (top-1 against truth per file; one club top-1 for more than a quarter of a
  file is a flag), the swap share per file (rerun/rv44/pilot_read_rv44.py on the laptop copy; descriptive; review M2), and the time.
- Then the wording decisions (above), the fallback pilots if any, a verified Drive backup labelled "pilot" (and "pilotfb"), the
  re-price and the release rule.

### Batch
- One task per model whose pilot of record passed every gate and the mass rule and whose positive control passed (a model below
  the control is not measured, so its batch is not run), its 720 counted questions in its wording of record. Read in full before the analysis:
  the mass lines, the distributions, the time. Then the backup, the laptop copy with its md5 list, the analysis.

### Stop rules
- **One pass.** No new wording, worked example, candidate list or match after the stamp. A failed or not-tested P-R is reported as
  such.
- A technical failure (exit 1) is retried once with the same code and card model, recorded first; a second failure makes that model
  "not measured". Out-of-memory: retried once with the next larger split, recorded first.
- Nothing is submitted above the guard; a batch the release rule does not release is not run.

## Price, cap and guard (GPU-hours on the free cluster; no money)

### Measured rates used (rv42, notes/run_rv42_pilot.md, one A5000 per job)
- rv42 main pilots (same plan as rv44's main pilot, prompts about 280 tokens): Llama-3.1-8B 305 s, Llama-3-8B 305 s, Mistral-Nemo 424
  s, Qwen2.5-7B 273 s. rv42 fallback pilots: 270, 267, 359 s. rv42 per-question scoring: 0.547, 0.546, 0.748, 0.471 s.
- rv44's prompts are about 1.58 times as long in the main wording (Llama tokenizer: about 436 against 276 tokens) and 2.38 times in the
  fallback (656 tokens, the longest). Scoring time is scaled by these ratios (an upper estimate: the per-candidate work does not all
  grow with the prompt); a fixed start-up of 70 s (100 s for Mistral-Nemo) is not scaled.

### Prices
- **Main pilots:** 441 + 441 + 612 + 391 s = 0.52 GPU-hours. Fixed limits 0:15:00 (0:20:00 Mistral-Nemo): 1.08 at full limits.
- **Batches, main wording (720 questions):** 692 + 691 + 951 + 606 s = 0.82 GPU-hours.
- **Expected round: 1.34 GPU-hours.** At the release rule's limits (1.3 times each batch's expected time): 0.52 + 1.07 = 1.59.
- **Fallback, per counted model:** a fallback pilot of about 546 s (716 s Mistral-Nemo), and its batch at about 1,007 s (1,382 s).
  At the release limits (review M5; the Mistral-Nemo cases are the worst):
  - one Llama on the fallback: about 1.84, all four batches run;
  - Mistral-Nemo on the fallback: 0.52 + 0.20 + (900 + 898 + 1,797 + 788 s) = about 1.94, all four run;
  - two Llamas: about 2.12, so Qwen2.5-7B's batch is cut (1.90);
  - Mistral-Nemo and one Llama: about 2.21, Qwen2.5-7B's batch cut, 1.99 (under a minute of headroom);
  - all three counted models: about 2.25 with Qwen2.5-7B cut.
  **Rule decided now (coordinator, Dec 11):** cut Qwen2.5-7B's batch first; if the release check is still above 2.0, NOT RELEASED FOR
  BUDGET: the round stops and is reported, nothing runs over the cap, and the owner is asked once, with the price. The limits are
  never lowered to make a case fit. The per-question rates are rv42's, measured with Mistral-Nemo in one candidate group; it now runs
  in 2, which the scaling leaves out; the pilot's re-price covers the batch, and the pilot limit has about 1.7 times headroom.

### Time limits (hh:mm:ss, read back from squeue after each submission)
- Pilots, fixed: 0:15:00 (Llama-3.1-8B, Llama-3-8B, Qwen2.5-7B), 0:20:00 (Mistral-Nemo); the fallback pilot has its model's pilot
  limit.
- Batch ceilings (1.5 times the price in the wording of record, rounded up): Llama-3.1-8B and Llama-3-8B 0:26:00, Mistral-Nemo 0:35:00
  (fallback prices), Qwen2.5-7B 0:16:00 (main). The restated limit, written to logs/rv44/limits_rv44.tsv before the batch, is 1.3 times
  the time expected from that model's own pilot (start-up plus its measured seconds per question x 720), rounded up to the minute, at
  least 0:10:00, at most the ceiling.

### Release rule and cut order
- After the pilots (and any fallback pilot) are read and no rv44 job is listed, budget_rv44.py --release takes the restated batch
  limits: used + the batches at their limits must fit the round's 2 and the football 80. If not, cut Qwen2.5-7B's batch (the only cut).
- **Never cut:** the three counted models' batches. If they alone do not fit: NOT RELEASED FOR BUDGET (above).

### The guard (rerun/rv44/budget_rv44.py; imports rv42's guard unchanged for its time and GPU counts and cluster reads)
- squeue first, then sacct. Round: rv44 used + held at full limits + new <= 2. Football: every "pr-" job used + held (names holding
  "stub" count zero) + the other two Dec 11 rounds held at their full football caps (rv43 4, rv45's share 4.834) + new <= 80.
- Stage pilot holds 1.08 at full limits; each fallback pilot is checked by the guard before submission.

## Code and data (md5 recorded after the free dry run passed and before the time stamp)
- Data: data/prompts_rv44/MD5SUMS 79901f1bdaa62dcad227452784c43183 (built on the laptop and rebuilt on the cluster: equal).
- New code (rerun/rv44/ on the laptop = code/rv44/ on the cluster; analysis/ on the laptop): make_rv44_prompts.py
  daef5d25c1266db4140c5e22206d4ade (the builder); read_rv44.py 4a99dbdaeffece2666f7f031aa9d4f8d (the gates); models_rv44.sh
  bb568513c2f5c863ef44264337a27836 (models and splits); rv44_job.sbatch da8bbd19077f7b151a7c5f7dc3576cb4 (the GPU job); submit_rv44.sh
  fb2ee04663ccd9434daedc920e38bcc0 (the only submit path); budget_rv44.py f220fb0dc975d9ba6c2013712161d801 (the guard);
  tokfirst_rv44.py a8cd62d69c82866874349f2c552783cb (dry-run item 3); cpu_check_rv44.sbatch 6c339f3932332b934fbac313877f93b8 (the CPU
  jobs); dry_run_rv44.sh 97dff7a44356becf2d8d28d2afa52423 (the free dry run); PINNED_MD5_rv44.txt 087e7018ae242411e501e90c74c38fa7 (the
  pin list the job checks; every file in it checked equal on the cluster); analysis/rv44_s.py 11cd5780f16dde50cc3c4a7919c2cf5c (the
  registered analysis, its self-test and the gates-file writer; Draft 1's was 090291aa3f28dfa766d3370728fcd998). The job script checks the pin list's md5 and every pinned file before it runs; laptop and
  cluster copies have the same md5s.
- Laptop read helper (not pinned; descriptive only): rerun/rv44/pilot_read_rv44.py ff2384936c6f692a95b2efbb7d131672.
- Reused unchanged (rerun/rv42/, code/rv42/): club_probe_rv42.py 3132072654d0e0946c6ea4cfe8dbf32d, read_rv42.py
  08a9782ac9395c0e866ae2aa9e2af9cc, make_rv42_prompts.py 3eceddcc9e65df54065b6c19adfa91c3, stub_rv42.py d4606cb319eddd5b45d54412b201c561,
  models_rv42.sh a462f545fbafd3ba5c5480cb27029048, budget_rv42.py 7e6fd9b5e68ae94fadb97343d2e5a06d, tokcheck_rv42.py
  0ae4a23a259817625c7c2c500726d76a, cpu_check_rv42.py f855aa224c7119f9a609b7bf74d479a3; code/budget_dec7.py
  d47a47cc5426f024797e85148a68f34f; analysis/rv42_s.py 1dfcfebe831c4d4387951765d9ddb738.

## Steps before any GPU job, in order
1. This draft (done; dry run passed) -> two independent reviews (design and statistics; implementation) -> fixes and a change table.
2. The free dry run passes in full (Run log), md5 lines filled.
3. A fresh read of the whole file; then the OpenTimestamps stamp, its md5 written to logs/rv44/stamped_rv44.txt on the cluster.
4. The pilot (submit_rv44.sh pilot), read in full before anything else.

## Run log

### Build and free dry run (Fri Dec 11, 2026, 1:00-3:01 am ET; no GPU job; 0 GPU-hours; no money)
- **Build.** data/prompts_rv44 built on the laptop and rebuilt on the cluster from data/prompts_rv42_src: the same 23 files, MD5SUMS
  79901f1bdaa62dcad227452784c43183. Prompt lengths (Llama tokenizer): about 436 tokens in the main wording, at most 656 in the
  fallback (rv42: about 276).
- **Design change found while building (before any result was read).** The tokenizer job's memory estimate for the longest fallback
  prompt put Mistral-Nemo at 22.66 GiB in one group (over the 21.48 GiB bar), so its split is 2; OLMo-2-7B would need 4 groups and its
  batch would have been cut by the release rule, so it was dropped from the round to save its pilot (about 0.14 GPU-hours).
- **Items 3-4 (CPU jobs 14206506-14206515, 4 or 16 cores, no GPU; sacct AllocTRES without gres for every rv44 job).** Tokenizers: 0
  prefix mismatches in every question of every file in all four models; one start token for the Llamas and Mistral-Nemo, none for
  Qwen2.5-7B (as rv42); estimate splits 1, 1, 2, 1, equal to the registered ones; no example answer shares its first answer token with
  a scored variant (first tokens " Swansea", " Stoke", " H" or " Hud"). Real models on CPU, 34 out-of-set questions each (jobs of
  3,772-5,971 s), mean candidate mass per season-and-side group (4 questions each):

  | Model | main: 19 A, 19 B, 25 A, 25 B | fallback: 19 A, 19 B, 25 A, 25 B | greedy answer a listed club | copies of an example answer | 2-question control |
  |---|---|---|---|---|---|
  | Llama-3.1-8B | 0.730, 0.751, 0.769, 0.779 | 0.794, 0.807, 0.778, 0.791 | 34 of 34 | 0 | 2 of 2 |
  | Llama-3-8B | 0.728, 0.717, 0.733, 0.728 | 0.775, 0.785, 0.771, 0.775 | 34 of 34 | 0 | 2 of 2 |
  | Mistral-Nemo | 0.680, 0.670, 0.677, 0.667 | 0.581, 0.574, 0.640, 0.591 | 34 of 34 | 0 | 2 of 2 |
  | Qwen2.5-7B | 0.819, 0.835, 0.760, 0.768 | 0.676, 0.718, 0.557, 0.642 | 34 of 34 | 0 | 2 of 2 |

  Every group of every model is above the bar of 0.5 in both wordings, so the wording, the examples and the lists stand (no
  revision). Against rv42's GPU pilots (2025-26 masses 0.22-0.45; 24-55 of 80 fallback-pilot answers per model copying "West Brom" or "Hull
  City"), no answer copies an example here and the 2025-26 masses are as high as the 2019-20 ones. These are 4-bit CPU numbers on 16
  rows per wording; the registered gate is the GPU pilot's. The plain-path check on one question (4-bit CPU load,
  reported only) gave differences below 1e-4 in all four models.
- **Items 1-2 and 5-7 (dry_run_rv44.sh, job 14207186, 2:59:18-2:59:32 am ET): 79 passed, 0 failed.** An earlier stand-in run (job
  14206563) found one fault in the dry-run script itself: the smaller-split refusal was tested on a model whose pilot had already run,
  so the job refused it for that reason first; the test now uses a fresh stand-in scenario. Its stage-c test was also extended after
  submit_rv44.sh learned to leave out a model whose positive control failed.
- **Item 8 (laptop, nice -n 10):** analysis/rv44_s.py --self-test passes: 180 + 180 matches with their 20 clubs; known on the 180:
  Mistral-Nemo 65, Llama-3-8B 47, Llama-3.1-8B 34; stand-in readings: anonymous, not tested (Q19 0.37, 2025-26 top-1 5.4%); low
  identifiability, held (Q19 2.22, bound 3.30); identifiable, failed (26.85 [22.63, 31.08]); identifiable with 2025-26 at chance,
  failed; borderline, inconclusive (4.44, bound 5.91); one counted model left, not tested; every cross-check fails as it must; the
  registered analysis runs end to end and refuses a changed file. analysis/rv42_s.py is imported unchanged (md5 checked).
- **Item 9:** no rv44 output can match either exclusion list's pattern (score files only); no file was copied into the repository
  tree by this step.
- Budget guard, live read: FITS for the pilot stage's 1.08 GPU-hours (rv44 0 used).
- **After the review (Fri Dec 11, 3:11-3:20 am ET).** Only analysis/rv44_s.py changed among the files the dry run checks (and
  the new laptop helper pilot_read_rv44.py); the job, submit script, guard, builder, data and pin list are unchanged, so dry-run items
  1-7 stand. Item 8 was run again on the laptop (nice -n 10): **rv44_s SELF-TEST PASSES** with the 14 scenarios listed in item 8
  (record rerun/rv44/dry/analysis_selftest_rv44_draft2.txt, md5 582663c3be04776df923f84dfc30a84c).

## Change table: Draft 1 -> Draft 2 (notes/review_rv44_dec11.md; every major item and every minor item applied)
| Item | What the review found | Change | Where |
|---|---|---|---|
| M1 | The width was too optimistic: real hits are shared and clustered | Shared-and-clustered and spread stand-ins added; Width restated (held about 2.5% or less, failed about 10-14% or more); guesses revised | Width; Expectation; analysis self-test |
| M2 | Swapped answers counted as misses | Q19 counts the two clubs in either order; ordered rate and swap share reported; swap share per pilot file read | Terms; Measures; P-R; Pilot; pilot_read_rv44.py; analysis |
| M3 | A pooled "held" can hide Mistral-Nemo | Each model's own rate and bound printed; the held sentence says "on average" and gives Mistral-Nemo's rate and bound when its bound is 5 or more | Measures; What the paper says; key mn_own_bound_below_5 |
| M4 | The outcome sentences overclaimed | Held narrows the Limitations sentence (three base models, the 180, the club list, no 70B); failed uses the review's wording; P-B keeps "a registered repeat on new matches", never "worked" | What the paper says |
| M5 | The worst cases are Mistral-Nemo's | Mistral-Nemo cases printed; rule fixed: cut Qwen2.5-7B first, then stop and report if still above 2.0 | Price |
| minor 1 | The 5% premise holds only for a random answer | Constant-answer rates (8.06%, 7.22%) given; constant-answer stand-in reads "not tested"; at most 2 of 180 pairs | Measures; P-R; self-test |
| minor 2 | Rows 20-23 were scored by the CPU check | Wording corrected | What is already known |
| minor 3 | "Why 5%" spoke of the base model's backtest | Sentence corrected, its assumption stated; pooled soft pair rate reported | Measures; keys |
| minor 4 | One reference model | "One reference model"; G never attributed to memory; "G has no reference" if Qwen2.5-7B is cut | Measures; Reported beside it |
| minor 5 | The fallback lowers mass for Mistral-Nemo and Qwen2.5-7B | Stated: a main-wording failure for Mistral-Nemo most likely means "not measured" | Candidate-mass rule |
| minor 6 | Pool entry rested on a hand-written file | Gates file written from the job logs by the analysis; count of 40 and mass range checked; pool entry tested in code | Pool entry; analysis |
| minor 7 | Scope | Why the 180 and not the 200; both whole seasons; the unlock is on the 200 | In short |
| minor 8 | No plain fallback | A Mistral-Nemo gate failure leaves P-R without the P-B model, said in every sentence | Scoring |
