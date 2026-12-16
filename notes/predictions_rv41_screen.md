# Registration: screen and drop, a practitioner's remedy tested on the main design's forecasters (round rv41)

Written Tue Dec 8, 2026, from about 10:30 pm ET; revised from 11:08 pm ET after one fresh review (notes/review_rv41_dec8.md, verdict
"blocking": 1 blocking, 4 major and 10 minor items; every one handled, table "How this file answers the review" at the end). This is
the version for the time stamp; its stamp time and md5 are recorded in notes/stamps_dec7.md, not here. No rv41 measure has been
computed. Before the stamp the real answers were read only by the known-answer checks K1-K5 (each compares with a value already in
the paper or its JSON files) and were replaced by made-up hits before any flag touched them (Run log). Anonymous: it names none of
the authors, their institution or their machines.

**Approval.** Owner, Dec 8, 2026, 10:27 pm ET ("yes to all"; RUN_STATE.md, "OWNER DECISIONS, Dec 8, 2026, 10:27 pm ET", item 3): remedy
Option 1 "screen and drop" of notes/options_remedy_dec8.md, 0 GPU-hours, with its rule time-stamped before anything is computed. An
optional GPU extension of at most 1.2 GPU-hours was allowed only if registered; it is **not** registered here (section "Not in this
round"). This round uses the laptop's CPU for seconds, no cluster, no money.

Source proposal: scratchpad dec8/remedy_filter.md (2:22 am ET Dec 8). The judged options note (notes/options_remedy_dec8.md, section 4)
found four weak points in it; the table "How this file answers the options note" at the end says where each is handled.

## Why
- **The question this serves** (PLAN.md section 2, agreed by the owner Dec 7): "When does pretraining memory inflate the backtest of
  a fine-tuned LLM forecaster, and how can a practitioner detect and remove it?" A backtest is a forecaster's accuracy on past
  matches. It is inflated when the model remembers how those matches ended.
- **The "remove" half has no working remedy.** Training only on matches the model does not know did not stop recall (the submitted
  paper). The point-in-time models could not be probed, and that stop is final (notes/run_rv39_g0.md). Reviewer fT11 listed "no
  working remedy tested" as a weakness and asked for "one tested remedy" (notes/finfm_reviews_dec4.md, W5 and Suggestions).
- **The remedy tested here is the cheapest one a practitioner can run.** Ask the base model for the score of each test match, drop
  the matches it already knows, and score the forecaster on the rest. No retraining and no new model are needed. The test asks
  whether the cleaned backtest then matches the same forecaster's accuracy after its training cutoff, once the change between the
  two seasons is taken out with forecasters that have no memory of either season.
- **What this round adds that the paper lacks.** The paper already suggests that asking the base model misses memory (section "What
  was already seen", item 2). It has never measured, in the forecaster's own backtest, how much of the inflation such a screen
  removes and how much it leaves, with an interval. That number, a registered reading kept apart from the post hoc findings
  (reviewer 2Zzy), and a repeat on two forecasters whose 2019-20 answers no one has scored (round rv38's score-first forecasters;
  seen item 7) are the round's value. The direction of the result ("reduces") can be foreseen from published numbers (seen item 2),
  so the counted test is about the size of what is left.

## What was already seen (before this file; plainly)
Items 1-6 were public in the paper or in the project's files before this registration was written; item 7 also lists what round
rv38's readers will print before rv41 runs. The prediction and the expectation were written after items 1-6 and the part of item 7
that has already happened.

1. **The full inflation is roughly known.** On the paper's 200 test matches of each season, names shown, the known-real forecasters'
   exact-score accuracy before and after the cutoff (macros h1.<m>.k19.kr.ex and k25.kr.ex; notes/results_dec7_per_match.md, table
   (a)): Llama-3-8B 38.4 -> 5.3 (before minus after +33.1, 95% interval +23.3 to +42.9); Llama-3.1-8B 32.2 -> 11.7 (+20.5, +9.0 to
   +32.0); Mistral-7B 24.1 -> 11.4 (+12.7, +2.1 to +23.3). The four memory-free forecasters: Qwen2.5-7B 7.7 -> 12.0, Qwen2.5-14B 8.5 ->
   11.5, Qwen3-8B 9.0 -> 7.5, OLMo-2-7B 8.7 -> 7.7 (before minus after -4.3 to +1.5). On the other 180 matches of 2019-20 the
   knowing models' known-real levels are 33.3 (Llama-3-8B), 31.0 (Llama-3.1-8B) and 20.0 (Mistral-7B) (same note, table (c)). Round
   rv30's names gains on all 380 matches of each season (analysis/rv30_s.json) use every 2025-26 level. So the point value of this
   round's full inflation (FI, Measures) can be approximated before computing. It was not computed for this file.
2. **Part of the kept matches' accuracy is already published.** On the first-200 test matches where the base model gives the true
   score under 0.1 probability, the names-shown forecaster writes the true score 21.7% of the time for Llama-3.1-8B (72 matches)
   and 26.5% for Llama-3-8B (62 matches), against 5.3% and 5.2% with names hidden; Mistral-7B 10.1% against 6.1% (115 matches)
   (macros miss.l31i.a/b/n, miss.l3i.a/b/n, miss.mi.a/b/n; paper_v2/sections/results.tex, line 137). The paper also publishes the
   same split for Gemma-2-9B (11.3% against 9.4% names hidden, 53 matches; miss.g2i.a/b/n) and Gemma-3-12B (8.6% against 0.7%, 28
   matches; miss.g3i.a/b/n). In rv37's probe a match with P(true) under 0.1 always has a lift under 0.10 (lift = real - fictional, and
   fictional >= 0), so the primary flag keeps such matches. The paper's sets come from the round-8 probe of the same questions
   (analysis/r12_s.py, missed_memory: r8h1 probe grids, with the three off-grid matches rescored on a 0-0 to 9-9 grid); recomputed from
   those base-model files they have 62, 72 and 115 matches (equal to the macros), and the primary flag keeps 61 of the 62 (Llama-3-8B),
   72 of 72 (Llama-3.1-8B) and 115 of 115 (Mistral-7B). This is a blind count (base-model values only; Run log). The same paragraph
   reports that the direct question misses 40-53% of the recall above the names-hidden level in four knowing models
   (r16.ph.miss.min/max), that on the matches it misses the
   small knowing forecasters still gain +7.9 to +21.4 points with names shown (r18.ph.gain5.min/max), and that for Llama-3.1-8B the
   real-fake gap does not grow with P(true) (p = 0.54) while matches at P(true) = 0.01 carry the full gap (+3.6 log-odds)
   (r13.item.l31i.slope.p, r13.item.l31i.g01).
   **Arithmetic from these published totals (the reviewer's, review M1; no rv41 measure).** The primary flag keeps 178 matches of
   Llama-3-8B and 206 of Llama-3.1-8B; of them, the paper's 62 and 72 low-probability matches score 26.5% and 21.7% with names shown.
   *Low case:* every other kept match scores at the names-hidden level of those matches (5.2%, 5.3%). Then the kept backtests are about
   (62 x 26.5 + 116 x 5.2) / 178 = 12.6% and (72 x 21.7 + 134 x 5.3) / 206 = 11.0%, against 5.3% and 11.7% after the cutoff. The
   memory-free forecasters move from 8.5% to 9.7% (mean of item 1's four pairs, first 200 matches), so RI is about +8.5 and +0.5, pooled
   about +4.5. *High case:* the other kept matches score like the low-probability ones; RI is then about +22 and +11, pooled about +17.
   Pooled FI is about 26.5 (the planted mean FI is 26.5 too). Both cases assume the memory-free forecasters score as well on the kept
   matches as on all of them, which is only roughly true (kept matches lean toward common scores). At the planted precision even the
   low case reads "reduces", not "removes": "removes" needs the other kept matches to score below the names-hidden level, and "does not
   reduce" needs the kept matches to score as well as all matches. So the direction "reduces" is close to certain before anything is
   computed. That is why the counted test (P1) asks for more than the direction: it holds only if the remainder is shown to exceed the
   paper's 5-point margin, which the low case would fail.
3. **Related splits, not this one.** (a) The pool contrast (four training arms) on the first 200, split by the paper's line (round-8
   probe, P(true) at least 0.5): Llama-3.1-8B +38.7 known against +19.2 not known, Llama-3-8B +43.3 against +22.2, Mistral-7B +64.3
   against +12.7 (analysis/permatch_dec7.json, c_rest180.probe_known). (b) Round rv37's within-group pool contrasts on the other 180
   against the first 200, by rv37's own P(true) at least 0.5 (notes/results_rv37_dec7.md, part (a)): Llama-3.1-8B known 39.4 against
   41.5, not known 16.3 against 19.0; Llama-3-8B 32.8 against 41.7 and 21.5 against 23.0; Mistral-7B 75.0 against 64.3 and 6.6
   against 12.7. Both are four-arm contrasts, not the known-real forecaster's own accuracy, and both use the paper's line, not the lift
   flag. Because of (a) and (b), the reported version with the paper's line (rule "p50") is the least blind part of this round.
4. **The flags themselves** (counts only, from the base models' stored probabilities; Run log): no accuracy is involved. The flag
   rule and its 0.10 line were chosen in the source proposal from these counts and from a bound on published totals, before any
   per-match accuracy was computed.
5. **The options note's arithmetic** (notes/options_remedy_dec8.md, section 4), from published totals only: under the paper's line,
   even if every dropped match were a hit, the kept matches would score at least 10.9% (Llama-3-8B), 14.8% (Llama-3.1-8B) and 17.4%
   (Mistral-7B), against 5.3%, 11.7% and 11.4% after the cutoff. For Llama-3.1-8B the gap of 3.1 points is inside the 3-6 points of
   error any after-cutoff comparison carries (notes/results_dec7_leakage_adjusted.md), so this bound is not used as evidence here.
6. **Not seen by anyone:** any forecaster's exact-score accuracy on matches split by the lift flag, by the one-question line, or
   with the probability weights; any rv41 measure. The primary flag has never been used to split any result. The pre-stamp checks
   (Run log) read the real answers only to compare each season's first-200 levels, the names gain on all 380 and the estimator's
   before-minus-after contrast with published values or the paper's own code (K1-K5, all equal), then replaced them by made-up hits
   before any flag was applied; they printed nothing else about the answers.
7. **The held-out repeat is only partly blind** (round rv38's forecasters that write the score first, form SR). Exactly what has been
   or will be seen before the rv41 run:
   - **rv38's pilot** (read Dec 8, notes/run_rv38_pilot.md; first 40 matches of each test, seed 42): for each SR run, the written
     result mix and the five commonest written scores on both seasons, the agreement of the written line with the run's own likeliest
     value, the truth's result and total-goals mix on those 40 matches, and the score line's consistency. The reader also printed, for
     the four SR runs, their exact-score accuracy on the 40 matches of 2025-26 (key accuracy_2025_score_200, computed on 40; checked
     by counting keys in rerun/restore_dec7/rv38_pilot_rescored/logs/rv38/pilot_read_rescored_rv38.out, values not read for this file),
     and its JSON holds every written 2025-26 value. It printed no 2019-20 accuracy (0 such keys).
   - **rv38's batches** (batch 1, seed 42, submitted 7:31 pm ET Dec 8; batches 2 and 3 follow): the batch reader prints the same kinds
     of values per run on all 380 matches, including each SR run's exact-score accuracy on the first 200 matches of 2025-26 (batch 1
     also compares it with the main design's level, within 8 points), and writes all 380 written 2025-26 scores into its JSON
     (rerun/rv38/read_rv38_a2.py, lines 331-339). On 2019-20 it prints only mixes and agreement, never accuracy (line 18 and the print
     filter at line 686).
   - **So:** the after-cutoff part of the held-out repeat (its 2025-26 accuracy) is seen, on the first 200 matches per seed, before
     rv41 runs. Its 2019-20 part (all, kept or flagged) is not seen by any reader, and the drop DR, which uses 2019-20 only, is fully
     blind. rv38's own registered analysis (analysis/rv38_s.py) will print form SR's 2019-20 exact-score accuracy, and its form
     comparisons (ranked probability scores) split by whether rv37's base model gives the true score at least 0.5. **Rule:** this
     file is time-stamped before rv38's registered analysis runs and before anyone computes any 2019-20 accuracy of rv38's SR
     forecasters. The stamp log (notes/stamps_dec7.md) records whether analysis/rv38_s.json and notes/results_rv38_dec8.md exist at
     the stamp, with their modification times if they do. If that order breaks, the held-out repeat is reported as post hoc, with
     what was seen.

## Design
### Matches
- **2019-20 (before every model's training cutoff):** all 380 Premier League matches: the paper's 200 test matches
  (rerun/r7f2/prompts/test_known19.jsonl, md5 fd98aaef49405567d72b100cc66b5850), then the other 180
  (rerun/restore_dec7/rerun/rv30/prompts/test_rest19.jsonl, md5 78c57799baadb5593b4deed64ed3e60d).
- **2025-26 (after it):** all 380 (test_known25.jsonl, md5 9ead1546b3b24df86bcde74bfef5d47e; test_rest25.jsonl, md5
  c8f4c50717e6ee35ad8508eeacbcc140). **No 2025-26 match is ever dropped.** No model can know that season, and on the 180 of them
  that rv37 probed no flag fires in any model (largest lift 0.064).
- 20 clubs per season (the code checks it). Three 2019-20 scores lie off the 0-5 grid (1-6, 8-0, 0-9), all in the first 200. A
  probe on the 0-5 grid gives them a lift of 0, so every flag keeps them, as a practitioner's screen would. A version with them
  removed from both the full and the kept backtest is reported.

### The screen (the flags; base-model values only)
- **Source:** round rv37's per-match base-model probe (analysis/rv37_s.json, md5 4c141b3ad3bbe965b69021f54e2279cd, key
  per_match.<base tag>.<fixture>.S: the probability of the true score in the real question, in its fictional twin, and their
  difference, the lift; normalised over the 36 scores 0-0 to 5-5). Each forecaster is screened by its own base model: Llama-3-8B by
  Meta-Llama-3-8B (rv37 tag l3b), Llama-3.1-8B by Llama-3.1-8B base (l31b), Mistral-7B by Mistral-7B v0.3 base (mi), Mistral-Nemo
  by Mistral-Nemo-Base-2407 (mn), Mistral-Small by Mistral-Small-24B base (ms).
- **Primary flag (counted): lift at least 0.10.** A 2019-20 match is "known" if the real question gives the true score at least
  0.10 more probability than the same question with the away club replaced by a club from outside that season's league. Why 0.10:
  where memory is impossible the largest lift seen is 0.070 (Qwen2.5-7B's base model on 2019-20, 0.0697; 0.064 at most on 2025-26 in
  any model), so 0.10 sits above anything seen without memory.
- **Reported, not counted:** the paper's line (real-question P(true) at least 0.5, rule "p50"); a one-question line for a
  practitioner who builds no fictional twins (P(true) at least 0.20, rule "p20"); a weighted backtest in which every match counts with
  weight 1 - P(true) (rule "weighted").
- **Counts (of 380 matches of 2019-20; Run log, planted test, part (a)):**

  | Forecaster (screened by) | Primary: flagged, kept | Paper's line: flagged | One-question line: flagged | Weighted: weight kept (of 380) |
  |---|---|---|---|---|
  | Llama-3-8B (l3b) | 202, 178 | 107 | 206 | 254.1 |
  | Llama-3.1-8B (l31b) | 174, 206 | 75 | 190 | 272.9 |
  | Mistral-7B (mi) | 78, 302 | 22 | 67 | 329.3 |
  | Mistral-Nemo (mn) | 257, 123 | 127 | 254 | 231.9 |
  | Mistral-Small (ms) | 137, 243 | 78 | 137 | 283.5 |

### The forecasters
- **Counted: Llama-3-8B and Llama-3.1-8B, pooled.** The main design's known-real forecasters (trained on the real scores of 192 known
  Premier League matches, names shown), five training seeds each (42-46), all 380 matches of each season: the first 200 from the
  paper's restored one-start answers, the other 180 from round rv30's (both in rerun/restore_dec7/, every file md5-checked against
  RESTORE_MANIFEST.tsv). Of the knowing models whose base models rv37 probed on all 380 matches and whose forecasters answered all
  380, they are the two whose inflation is clear (seen section, item 1); Mistral-7B's is not significant after Holm, and its base
  model flags only 78 matches.
- **The memory-free reference:** the known-real forecasters of Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B and OLMo-2-7B (three seeds each, as
  the paper prints them), scored on exactly the same matches. The paper finds that the Qwen models know almost none of the Premier
  League pool (0.0% of it at P(true) >= 0.5; paper_v2/sections/results.tex, line 67; macros h1.q7i/q14i/q3.kp.frac), OLMo-2-7B's base
  model gives none of the 200 test matches of 2019-20 a P(true) of 0.5 or more (the stored round-22 probe, as
  notes/predictions_rv37_probes.md lists it), and in rv37 no flag fires in Qwen2.5-7B's or OLMo-2-7B's base model on any of the 380
  (rv37 did not probe Qwen2.5-14B's or Qwen3-8B's base models on the test matches). So whatever changes for these forecasters between
  the two seasons, or between the kept and the dropped matches, is taken to be other than memory of these matches.
- **Reported, not counted** (each with its own reading, never pooled with the counted cell):
  - Mistral-7B, all 380 (its own inflation was not significant after Holm; Holm p 0.11).
  - Gemma-2-9B, Gemma-3-12B and Llama-3.1-70B: 2019-20 first 200 only, screened by the stored round-19 base-model grids
    (rerun/r19/results/audit/<g2b|g3b|l70b>__grid_audit_t19_{v0,fictional}.json); their six md5 equal restore_map.tsv.gz's (open
    item 2, closed; the lines are in analysis/rv41_audit_md5.txt, md5 pinned in the code); 2025-26 all 380. Counts from these files:
    Gemma-2-9B 103 flagged of 200 (97 kept), Gemma-3-12B 140 (60 kept), the 70B 174 (26 kept). A model with fewer than 20 kept matches
    is reported as "too few kept matches to score". For the two Llamas these grids flag exactly the same matches as rv37 (agreement
    1.000 on the first 200; Run log), which checks the reader. NGK (Measures) is reported for them too (their names-hidden answers
    exist).
  - Mistral-Nemo and Mistral-Small: round rv22's known-real forecasters, three seeds, first 200 of each season only; their 2025-26
    answers were restored from Drive (open item 1, closed: 6 of 6 files equal the restore map's md5), and their first-200 levels equal
    the paper's in both seasons (check K5); the reference is scored on the same 200 + 200. rv22 asked with names shown only, so no NGK.
  - **The held-out repeat:** round rv38's form-SR forecasters (score written first, then the result) of Llama-3-8B (screened by l3b)
    and Mistral-Nemo (screened by mn), pooled, seeds 42-44, all 380 + 380, with rv38's form-SR forecasters of Qwen2.5-7B and
    OLMo-2-7B as the reference. Their exact score is read from the written score line by rv38's own parser (rerun/rv38/rv38_forms.py, md5
    dd1d0a815e2a4426ad02d4803380c1e9). As rv38's own rule: a forecaster uses the seeds whose two answer files exist and needs at least
    two. Partly blind (seen section, item 7); reported with its own reading and whether it agrees with the counted one, not counted.

## Measures (analysis/rv41_s.py; every number in points, exact score)
For a knowing forecaster m with its kept 2019-20 matches K_m, and R the mean over the memory-free forecasters (equal weight per model,
each on the same matches); acc is exact-score accuracy averaged over a forecaster's seeds:
- **Full inflation** FI_m = [acc_m(all 2019-20) - acc_m(2025-26)] - [acc_R(all 2019-20) - acc_R(2025-26)]. How much higher the usual
  backtest is than the after-cutoff accuracy, beyond the change between seasons that memory-free forecasters show.
- **Remaining inflation** RI_m = [acc_m(K_m) - acc_m(2025-26)] - [acc_R(K_m) - acc_R(2025-26)]. The same after the screen. Scoring the
  reference on K_m also takes out how easy or hard the kept matches are for any forecaster.
- **Drop** DR_m = FI_m - RI_m = [acc_m(all) - acc_m(K_m)] - [acc_R(all) - acc_R(K_m)]. It uses 2019-20 only.
- **Pooled (the counted cell):** the mean of the two Llamas' values, each with its own flags.
- **Reported beside it:** the share removed, DR / FI (point only); the practitioner's raw gap G_m = acc_m(K_m) - acc_m(2025-26)
  (no reference); each forecaster's accuracy on all, kept and flagged 2019-20 matches and on 2025-26, and the reference's; whether
  RI's 95% interval lies above +5 points (every cell).
- **Names gain on the kept matches (reported, not counted; review M4)**
  NGK_m = [acc_m(K_m, names shown) - acc_m(K_m, names hidden)] - [acc_R(K_m, names shown) - acc_R(K_m, names hidden)], 2019-20 only,
  pooled and per Llama, with the same interval (a forecaster's names-shown and names-hidden answers pair by seed, as in the paper's
  names gain). "Names hidden" is the paper's test with the club names, date, round and venue hidden, from the same forecaster. RI
  alone cannot say why the cleaned backtest stays high: the kept matches may suit this forecaster or this season for reasons other
  than memory. NGK is the same forecaster's own no-memory comparison on the same matches (the paper's probe paragraph uses it:
  miss.*.a against miss.*.b), net of the memory-free forecasters. The sentence that names memory as the cause (below) is kept only if
  NGK's pooled 95% interval lies above zero.
- **Intervals:** the paper's club-aware t interval (analysis/r18_s.py, t_based: the dyadic club variance floored at the
  independent-match one, plus a seed term per forecaster, Satterthwaite degrees of freedom), from one signed sum of per-match terms
  over both seasons. A mean over the kept matches (or a weighted mean) enters as a term on all 380 matches of its season, each value
  centred on that subset's own per-seed mean and weighted by n w / sum w, so its point is the subset mean and the club variance sees
  each match's influence on it (the centring that notes/results_dec7_per_match.md found the paper's COVID code lacked). A quantity
  with no spread at all has a zero-width interval, and values under 1e-9 points read as exactly zero.

## Reading rule and the counted test (fixed now)
**M = 5 points**, the paper's equivalence margin (its "+-5 rule" for the no-effect comparisons, analysis/r18_s.py, item 13). The
reading of a cell is the first of these that applies:
1. **"no inflation to remove"**: FI's 95% interval does not lie above zero.
2. **"removes"**: RI's 90% interval lies inside (-5, +5), and DR's 95% interval lies above zero.
3. **"over-corrects"**: RI's 95% interval lies below zero.
4. **"reduces"**: DR's 95% interval lies above zero, and RI's 95% interval lies above zero.
5. **"does not reduce"**: DR's 90% interval ends below +5.
6. **"inconclusive"**: anything else.

Why this rule: "removes" is an equivalence test. It needs the remaining inflation shown to lie within 5 points of zero in both
directions, not merely an interval that includes zero (the source proposal's rule would have read "removes" with nearly half of the
inflation left; options note, section 4). It is checked before "over-corrects", so a small shortfall inside the margin (for example
RI = -2, 95% interval -4.7 to -0.3) reads "removes", as the same size above zero would (review, MINOR 1); "over-corrects" needs a
shortfall that is both significant and not shown to be inside the margin. "Reduces" and "does not reduce" are decided by the drop,
which uses 2019-20 only and is the more precise of the two. The planted test measured what the rule does at this round's precision
(Run log, part (h)).

**The prediction, P1 (counted):** in the two Llamas pooled, the primary screen reduces the inflation but leaves more than the paper's
5-point margin: the reading is "reduces" **and** RI's 95% interval lies above +5 points (the cleaned backtest still overstates the
after-cutoff accuracy by more than the margin, net of the memory-free forecasters).
- **held:** the pooled reading is "reduces" and RI's 95% interval lies above +5.
- **failed in part:** the pooled reading is "reduces" with RI's point above +5 but its 95% interval reaching +5 (the size is not
  settled); or the reading is "inconclusive".
- **failed:** the pooled reading is "reduces" with RI's point at or below +5; or it is "removes", "does not reduce" or "over-corrects".
- **not tested:** the reading is "no inflation to remove", or a known-answer check K1-K4 on the real inputs fails (Checks).
- Why the size and not the direction: the direction "reduces" is close to certain from published numbers (seen item 2), so a test of
  the direction alone could not fail for a reason that matters. The low case of seen item 2 (pooled RI about +4.5) would fail P1.
- Each Llama's own reading, the reported rules (p50, p20, weighted), the version without the off-grid matches, NGK, the reported models
  and the held-out repeat are reported with their readings, unadjusted for multiple comparisons, and never counted. The paper's tally
  lists one registered test for this round.

## Expectation (written before anything is computed, so the outcome can surprise us)
- **Precision** (planted test on the final code, part (h); made-up hits at the published levels, the real flags, matches, clubs and
  seed counts; 400 replicates each; two settings of how alike a match's hits are across forecasters, "spread" 2 and 1). Counted
  pooled cell: median half-width of RI's 90% interval 2.1-2.3 points when nothing is left and up to 4.3 in the other scenarios, of
  DR's 95% interval 2.5-6.4, of FI's 95% interval 4.0-6.0. Readings: with no inflation left (RI = 0), "removes" 0.98-0.99; with 5
  points left, "reduces" 0.94-0.96; with 7.5, 10 or 15 left, "reduces" 1.00; with no screen-specific memory, "does not reduce" 1.00;
  when the screen over-corrects by about 7 points, "over-corrects" 1.00.
- **What P1 does at this precision** (same runs; the chance of "held", RI's 95% interval above +5): RI = 0: 0.00 ("failed" 0.98-1.00);
  RI = 5: 0.00-0.01 (about half "failed in part", half "failed"); RI = 7.5: 0.23-0.34 (the rest mostly "failed in part"); RI = 10:
  0.88-0.91; RI = 15: 1.00. So P1 holds with good odds only if about 10 points or more of inflation are left.
- **Held-out repeat** (three seeds, Mistral-Nemo keeps only 123 matches): RI's 90% half-width 3.1-5.7; "removes" at RI = 0 0.71-0.76
  (otherwise mostly "inconclusive"); "reduces" at RI = 5 0.60-0.71, at RI = 7.5 0.93-0.97 and at RI = 10 0.99; the chance that its RI
  95% interval lies above +5 is 0.46-0.58 at RI = 10 and 0.99-1.00 at RI = 15.
- **Are these widths realistic?** The same made-up hits give the paper's single-model comparison (Llama-3-8B, before minus after on
  200 + 200 matches) a 95% half-width of 9.35-9.69 points, against the paper's own 9.8 (Run log, calibration). So the planted
  precision is close to the real one, perhaps a few percent too narrow. **Limit (review, MINOR 9):** that calibration checks a
  between-season width of one model. RI, DR and NGK are paired within-season contrasts between forecasters; their width depends on
  how alike the knowing and memory-free forecasters' hits are on the same match, which the planted test only brackets with the two
  "spread" settings. If real hits are less alike than planted, these intervals are wider than planted and "held" is less likely at a
  given RI. No second calibration was run.
- **Outcome, counted (P1): held 0.55, failed in part 0.26, failed 0.19, not tested under 0.01.** Readings behind it: reduces 0.90
  (with RI's 95% interval above +5: 0.55; RI's point above +5 but its interval reaching +5: 0.21; RI's point at or below +5: 0.14),
  inconclusive 0.05, removes 0.03, does not reduce 0.01, over-corrects 0.01, no inflation to remove under 0.01. Reasons: the published
  totals bracket the pooled RI between about +4.5 and +17 (seen item 2); both ends assume the memory-free forecasters score as well on
  the kept matches as on all of them, and the kept matches lean toward common scores, which every forecaster gets right more often, so
  the truth is likely nearer the middle (about +9, with a wide spread of our own guess, about 4 points). At the planted precision a
  true RI of +9 gives "held" a little over half the time.
- **Per Llama:** Llama-3.1-8B is the likelier of the two to keep a small remainder by RI (its after-cutoff level, 11.7%, is high, so
  the low case puts it near +0.5), although its real-fake gap does not grow with P(true) (item 2). Llama-3-8B is the likelier to keep
  a large one (+8.5 to +22 by the arithmetic).
- **NGK (reported):** above zero (95% interval) with chance about 0.85: the paper's names gains on the low-probability matches are
  +21.3 and +16.4 points (miss.l3i.diff, miss.l31i.diff), and those matches are about a third of the kept ones.
- **Held-out repeat:** reduces 0.65, inconclusive 0.22, removes 0.07, does not reduce 0.04, over-corrects 0.02 (wider intervals; a
  score-first form may carry more memory into the score line); RI's 95% interval above +5 with chance about 0.35.

## What the paper says under each outcome (written before anything is computed)
Placed in the working copy as one short results paragraph on the practical checks, with one appendix table (every reading and
interval, the reported rules and models, the held-out repeat, the levels, and the flagged counts). Labelled registered, kept apart from
the post hoc findings, with this section's seen items stated.
- **reduces, more than 5 points left (P1 held):** "Dropping the test matches that the base model already knows removed about Z% of the
  inflation, but the cleaned backtest still overstated the forecasters' accuracy after the training cutoff by X points (95% interval a
  to b), net of four forecasters whose base models know almost none of these matches. [Only if NGK's pooled 95% interval lies above
  zero:] On the matches the screen kept, the same forecasters still wrote N more exact scores per 100 matches with the club names
  shown than with them hidden (95% interval c to d), so fine-tuning brings out memory that the base model does not show when asked
  directly, as the direct-question results above suggested. [Otherwise, in place of that sentence:] We cannot tell from these
  answers what the remainder comes from. A screen of this kind is a warning light, not a fix: only a test after the cutoff settles a
  forecaster's accuracy." With the held-out repeat's reading in one sentence.
- **reduces, remainder not shown above 5 points (P1 failed in part, or failed if RI's point is at or below 5):** "Dropping the test
  matches that the base model already knows removed about Z% of the inflation; X points remained (95% interval a to b), which we
  could not show to exceed our 5-point margin [failed: and which is within it at the point estimate]. We had predicted a larger
  remainder." The NGK sentence as above, under the same condition.
- **removes (P1 failed):** "Dropping the test matches that the base model already knows brought the backtest down to the
  forecasters' after-cutoff level: X points of inflation remained (90% interval a to b, inside our margin of 5), against Y points
  with no match dropped. We had predicted that some would remain." Two limits are stated with it: the screen asks for the outcome in
  the form the model stores it (the exact score; asked for the result label, the base models showed almost no memory,
  notes/results_rv37_dec7.md), and it drops about half of the test matches (178 and 206 of 380 kept), so it cannot help a model that
  knows nearly every match (the 70B kept 26 of 200 on the stored grids).
- **does not reduce (P1 failed):** "Dropping the matches the base model knows did not lower the inflation (drop X points, 90%
  interval a to b). The forecasters' extra accuracy before the cutoff does not come from the matches a base model can recall when
  asked."
- **over-corrects (P1 failed):** "After the screen the backtest fell below the after-cutoff level by X points (95% interval a to b),
  net of the memory-free forecasters. Dropping matches changed which matches were left, not only how much memory they carried, so a
  screened backtest can also mislead in the other direction."
- **inconclusive (P1 failed in part):** "We could not tell how much inflation the screen leaves: X points (90% interval a to b), after a
  drop of Y points (95% interval c to d)."
- **not tested:** the reason, as found (a failed known-answer check, or no inflation in the two Llamas, which would contradict the
  paper's published before-after values).
- **Whatever the outcome:** the paper says the prediction was written after the direct-question results (seen section, item 2)
  were known, that the direction ("reduces") was expected from published numbers and is not offered as evidence of the screen's
  value (the registered test is about the size of what is left), and what part of the held-out repeat had been seen. Reported rules,
  NGK and models are given as numbers with their own readings, never as tests.

## What later rounds can cite (keys of analysis/rv41_s.json, fixed now)
- counted.{FI, RI, DR, G, NGK}.{point, ci90, ci95, p, df, se, se_club, se_seed}; counted.{reading, verdict, share_removed_point,
  size_above_margin, memory_sentence_kept}; counted.per_model.{l3i, l31i}.{FI, RI, DR, G, NGK, reading, size_above_margin};
  counted.levels.{l3i, l31i}.{all_2019_20, kept_2019_20, flagged_2019_20, after_cutoff, n_kept, kept_2019_20_names_hidden};
  counted.levels_ref.<m>.<reference model>.
- reported_rules.{p50, p20, weighted}.{pooled, per_model}; reported_offgrid_removed; reported_models.{mi, g2i, g3i, l70i, mn, ms}
  (each a cell or a "status" line); held_out_rv38.{FI, RI, DR, G, reading, per_model, levels, files_md5, seeds_used,
  batch_reads_md5, k6, agrees_with_counted} or held_out_rv38.status; flags.<m>.<rule>.{n_flagged, n_kept} for l3i, l31i, mi, mn, ms
  (rules lift10, p50, p20) and flags.<m>.lift10 for g2i, g3i, l70i (first 200), or a status line; inputs (pins, md5s, K5 lines).
- The first pass writes analysis/rv41_s.json; the second pass (held-out repeat) writes analysis/rv41_s_heldout.json, whose main-design
  parts must equal the first pass's exactly (One pass).

## Checks and stop rules (fixed now)
- **Before anything is computed** (the run's known-answer checks, `--run`; each compares the real inputs with a value already in the
  paper or its JSON files, so it reveals nothing new): K1, every reference and knowing forecaster's first-200 exact-score level in
  both seasons equals macros.tex (h1.*, h3.* for the 70B, rv9.olmo.* for OLMo-2-7B) to one decimal; K2, the names gain on all 380
  equals analysis/rv30_s.json all_380.h2 (point, 95% interval and p to 1e-6), which checks the loaders and the joined 380 matches;
  K3, this file's estimator with full weights equals the paper's r18_s.spec + t_based on the before-minus-after contrast (to 1e-9);
  K4, every answer file read carries its restore manifest's md5 (RESTORE_MANIFEST.tsv, _rv37.tsv or _rv41.tsv), and the number read
  equals the design's count: 8 files per seed (names shown and hidden, first 200 and other 180, two seasons), so 6 models x 5 seeds
  x 8 + 4 x 3 x 8 = 336 for the main design (each model's seed count is checked too), plus the 12 rv22 files with --rv22. **If any of
  K1-K4 fails, the script prints the failures, computes nothing, writes nothing and exits 1**; the round then reads "not tested" until
  the cause is found and a dated, time-stamped amendment says what changed.
- **Checks of the reported parts** (a failure marks that part only, never the counted cell): K5 (with --rv22), rv22's first-200
  known-real exact level per season equals macros rv22.mn.test_known19.known_real (43.3), rv22.mn.test_known25.known_real (11.7),
  rv22.ms.test_known19.known_real (31.7) and rv22.ms.test_known25.known_real (9.0) to one decimal, else that model reads "not
  available". K6 (with --rv38), each SR run's exact accuracy on the first 200 rows of 2025-26 equals the batch reader's
  accuracy_2025_score_200 for that run (rerun/rv38/read_rv38_a2.py line 337, same definition: parse not None and score equal), read
  from rv38's batch-read JSONs (md5 recorded); it is computed from the 2025-26 files before any 2019-20 file is opened, reveals
  nothing new (that value is already seen, item 7), and if it fails held_out_rv38 reads "not completed".
- **Inputs pinned by md5 (the script refuses otherwise):** analysis/rv37_s.json, the four prompt files, rv38_forms.py, rv38's two prompt
  files (test_all19.jsonl f09079d5793a7f5f2773f8cfb1bf6655, test_all25.jsonl 3c95856d02526400cedc0cd0711eac96), analysis/r18_s.py,
  analysis/rv30_s.json, paper_v2/macros.tex, the three restore manifests, analysis/rv41_audit_md5.txt, and the study repository's
  src/parsing.py (all listed under "Code and data").
- **The pre-stamp checks (review B1).** Before the stamp the registered path ran twice on the real inputs: `--checks-only` (K1-K5,
  then it stops before any flag or weight touches an answer) and `--dry-fake` (the same checks, then every answer matrix replaced by
  made-up hits of the same shape, the real ones dropped and checked to be gone, then the rest of the run unchanged, writing to the
  scratchpad, with every key below required). Both outputs are in the Run log. Because each check compares the real inputs with a
  value already in the paper or its JSON files, this reveals nothing new.
- **One pass.** The script runs once on the main design after the stamp (analysis/rv41_s.json), and once more for the held-out part
  after rv38's batch 3 is read and backed up (analysis/rv41_s_heldout.json, with --compare-with analysis/rv41_s.json: it refuses to
  write unless its main-design values equal the first pass's exactly, so the first output is never overwritten or changed). No flag,
  margin, forecaster, match or line of the analysis changes after the stamp. A code fault found after the stamp is fixed only through
  a dated, time-stamped amendment listing every number seen, and both outputs are reported.
- **The no-answer rule until the stamp:** no rv41 measure, and no 2019-20 accuracy of any forecaster split by any of this round's
  flags or weights, is computed by anyone. The planted test enforces this for itself with an audit hook (Run log, part (g)); the
  pre-stamp checks above are the one stated exception (published comparisons only, then made-up hits).
- **Answer-file exclusion lists.** This round writes no answer file anywhere under rerun/. Its outputs are analysis/rv41_s.json, the
  second pass's analysis/rv41_s_heldout.json and the run log. So analysis/hidden_names.py and analysis/rv9_s.py need no new round line
  (rv38, whose answers the held-out part reads, is already in both). Open item 1 restored rv22's 2025-26 answer files into
  rerun/restore_dec7/results_rv22/, the folder rv37 used: neither scan reads it (hidden_names.py takes only names-hidden files named
  __test_known|x<yy>_mask.json; rv9_s.py's glob "*/results/**" needs "results" as the second path part, and here it is
  "results_rv22"). The rv38 copy for the second pass goes to rerun/restore_dec7/rv38_for_rv41/ (review MINOR 10): rv38's file names
  (<form>_s<seed>__test_all<yy>[_mask].json) never match hidden_names.py's pattern, and the second path part is not "results".

## Cost
0 GPU-hours, no cluster job, no money. Laptop CPU: the planted test takes about 1.5 minutes (400 replicates); the registered run
takes about 2 seconds, with nice -n 10 (measured by the dry run). Football GPU-hours are unchanged by this round.

## Not in this round
- **The optional GPU extension** (probing the instruction-tuned Llama-3-8B, Mistral-7B and Mistral-Nemo with the exact-score
  question, about 0.8 GPU-hours, cap 1.2; source proposal, section 6). It is not registered here: its job, tokenizers, float32 scoring
  (the lesson of notes/run_rv38_scoring_fix.md) and a free CPU check with the real models would need their own dated amendment,
  time-stamped before any job, and its result could only be reported. Until then this round uses no GPU.
- Probing the 200 test matches of 2025-26: not needed (no match of 2025-26 is ever dropped).
- Llama-3.1-8B-Instruct, Gemma and the 70B as probe models (they need a login token; owner's Dec 7 decision).

## Open before the stamp (all closed)
1. **Closed (11:11 pm ET).** rv22's 2025-26 known-real answers of Mistral-Nemo and Mistral-Small (seeds 42-44,
   `known_real_s<seed>__test_known25.json`) copied without opening from gdrive-new:backups/parser-rescue/2026-11-08/rv22_family/
   results_rv22/<mn|ms>/one_start/ into rerun/restore_dec7/results_rv22/<mn|ms>/one_start/; 6 of 6 md5 equal restore_map.tsv.gz's
   (the laptop copy unpacked, md5 b26aa1ec65b72b31cfbeb903921a67cc); listed in rerun/restore_dec7/RESTORE_MANIFEST_rv41.tsv.
2. **Closed.** The six stored grids of Gemma-2-9B, Gemma-3-12B and the 70B equal restore_map.tsv.gz's md5 (its final_nov11 lines);
   the six lines are in analysis/rv41_audit_md5.txt for `--audit-md5` (md5 pinned in the code).
3. **Closed.** One fresh review (notes/review_rv41_dec8.md); every item handled (table at the end); the planted test repeated on the
   final code (Run log).
4. **Closed.** The md5 lines below are filled from the final files.
5. **Checked at the stamp.** The stamp happens before rv38's registered analysis runs (seen section, item 7); the stamp log records
   whether its two output files exist.

## Code and data (final; the code checks every md5 marked "pinned")
- analysis/rv41_s.py: **1d0a2da4a5e4af37a980588335c735cf** (final code; the planted test, the checks-only run and the dry run all ran
  on it).
- Pinned by the code: analysis/rv37_s.json 4c141b3ad3bbe965b69021f54e2279cd; the four prompt files as under Matches;
  rerun/rv38/rv38_forms.py dd1d0a815e2a4426ad02d4803380c1e9; rv38's prompts data/prompts_rv32/test_all19.jsonl
  f09079d5793a7f5f2773f8cfb1bf6655 and test_all25.jsonl 3c95856d02526400cedc0cd0711eac96 (laptop copies in
  rerun/restore_dec7/rv38_inputs/data/prompts_rv32/); analysis/r18_s.py ecada3de70f59962c526e043b8f8d57a; analysis/rv30_s.json
  84363507b8473e6057ad0c9d79267622; paper_v2/macros.tex cee3c6d2d8e23b4fed1a1d9b6c4e5ab6; rerun/restore_dec7/RESTORE_MANIFEST.tsv
  78030625c3a9d257083429c55720cb28 (main design); RESTORE_MANIFEST_rv37.tsv f4c8f94833e0a0dbbaef5dd9199c6cee (rv22, 2019-20);
  RESTORE_MANIFEST_rv41.tsv 756421bd81490a103ad7188e462ec426 (rv22, 2025-26); analysis/rv41_audit_md5.txt
  417b69e9bf554bd5c1ca71b92156489c; the study repository's src/parsing.py 8e533a2571cc731a1cfcf87ad8232be8 (football-llm-scaling,
  commit 2e60ab1892c0c61e0dd72a4798894d84bbe6d84b).
- Not pinned by md5 but checked by K1-K4: the loaders the code imports from analysis/ (r10_s, r11_s, r12_s, r13_s, r14_s, r22_s,
  rerun_numbers, rv11_s, rv12_s, rv30_s); permatch_dec7.py ee344ca83bfc8ac249d12187b80448a9 and rerun_numbers.py
  562626dd6709ee5e5fb5554f6089b5ca at the stamp.

## How to run (after the stamp)
```
# first pass (main design and the reported models):
nice -n 10 python3 -I -B analysis/rv41_s.py --run --repo ~/IdeaProject/clean-repos/football-llm-scaling \
    --rv22 rerun/restore_dec7/results_rv22 --audit-md5 analysis/rv41_audit_md5.txt --json analysis/rv41_s.json
# second pass, after rv38's batch 3 is read and backed up, with rv38's form-SR answers (seeds 42-44; l3i, mn, q7i, o7i), its two
# prompt files and its three batch-read JSONs copied to rerun/restore_dec7/rv38_for_rv41/ (md5 of every file recorded):
nice -n 10 python3 -I -B analysis/rv41_s.py --run --repo ~/IdeaProject/clean-repos/football-llm-scaling \
    --rv22 rerun/restore_dec7/results_rv22 --audit-md5 analysis/rv41_audit_md5.txt \
    --rv38 rerun/restore_dec7/rv38_for_rv41/results_rv38 --rv38-prompts rerun/restore_dec7/rv38_for_rv41/prompts_rv32 \
    --rv38-batch-reads <b1.json>,<b2.json>,<b3.json> --compare-with analysis/rv41_s.json --json analysis/rv41_s_heldout.json
```

## Run log
### First planted-answer test, on the draft code before the review (Tue Dec 8, 2026, 10:47:00 to 10:48:03 pm ET; laptop, nice -n 10; no forecaster answer read)
Command: `nice -n 10 python3 -I -B analysis/rv41_s.py --planted --reps 400 --out <scratchpad>/dec8/rv41/planted_rv41.json`, exit 0,
about 62 s of CPU. Code md5 8fae9a51f1fcdf846ae107f6ce75f2ee. Outputs in the session scratchpad, folder dec8/rv41/:
planted_rv41.out (md5 e0ef754b5c88d3f4aabf44c79fefa67b) and planted_rv41.json (md5 dd6dd46d252f484d77e944564839d7c1).
**Result: 25 passed, 0 failed.** What it used: the real flags (base-model values from analysis/rv37_s.json and the stored round-19
grids), the real matches, clubs and seed counts, and made-up hits. What it could not touch: an audit hook refused every file under
rerun/ except the four prompt files, ten stored base-model grids and rv38's parser source. It opened 15 files under rerun/, all on that
list, and refused one file on purpose (part (g)).
- **(a) Flags.** The counts equal the options note's blind recount (primary: 174, 202, 78, 257, 137; paper's line: 75, 107, 22, 127,
  78). No flag fires on the 180 matches of 2025-26 in any model (largest lift 0.047 Llama-3-8B, 0.064 Llama-3.1-8B, 0.020 Mistral-7B,
  0.022 Mistral-Nemo, 0.043 Mistral-Small), nor on 2019-20 in the two base models that know no scores. The three off-grid matches are
  kept by every flag. The stored first-200 grids flag exactly the same matches as rv37 for both Llamas (106 and 93; agreement 1.000).
- **(b) The estimator** equals the paper's r18_s.spec + t_based on made-up runs (point 20.4000, 95% interval 15.4469 to 25.3531 in
  both). A subset mean taken through weights on all 380 matches equals the plain mean (point exact; interval within 2%). The weighted
  backtest's point equals the weighted mean.
- **(c) Exact planted answers.** A forecaster right on every flagged match and nowhere else gives FI = 49.4737 (the mean flagged
  share), RI = 0 with a zero-width interval, DR = FI, and "removes". A forecaster right on every match gives RI = 0 with a zero-width
  interval; broken on purpose without the centring, the same RI gets an interval of -15.52 to +15.52 (caught). One flag moved on
  purpose moves the pooled RI by exactly 50 / (kept + 1) = 0.279330 points. A model scored on the first 200 only, through weights,
  equals the same analysis on 200-match arrays. The levels table reads the planted answers back exactly.
- **(d) The reading rule** gives the registered reading in all eight hand-made cases, one or more per branch.
- **(e) rv38's parser** (pinned md5) reads made-up score-first lines correctly and refuses a line in the wrong order.
- **(f) Scenarios with little noise** (every memory-free forecaster writes the same hits; a knowing forecaster writes those plus what
  is planted), each read against this file's rule: "removes" (FI 45.3, RI 0.0), "reduces" (FI 49.9, RI 9.1, 90% 6.6 to 11.6),
  "does not reduce" (FI 27.5, DR -0.1, 95% -3.6 to 3.4), "over-corrects" (RI -8.4, 90% -11.5 to -5.3), "no inflation to remove"
  (FI 0.0). Broken on purpose: each scenario's reading fails on every scenario planted for another (0 cross-matches); with a harder
  after-cutoff season for every forecaster the registered reading stays "removes" while a version without the memory-free reference
  reads "reduces" (RI 8.4; caught). Shuffled flags give no change: over 200 shuffles of the "removes" forecaster's flags the mean
  DR is +0.05 (SD 1.82), against 45.3 with the real flags; "does not reduce" 158, "inconclusive" 36, "reduces" 6 of 200.
- **(g) The guard** refused to open a real forecaster answer file (rv22's Mistral-Nemo, seed 42) before reading any byte.
- **(h) Precision and chances** (full table in planted_rv41.out, lines beginning CHANCES; the Expectation now quotes the final
  code's test, below, which reproduces these scenarios and adds two).

### Calibration of the planted widths (10:48 pm ET; scratchpad dec8/rv41/calib_width.py, md5 27034a40ea328c17ac0235f781b86439; output
calib_width.out, md5 f844e7ea5453be730baf4a6013505abf)
Made-up hits at Llama-3-8B's published levels (38.4% and 5.3%, five seeds, the real flags and clubs), the raw before-minus-after
comparison on the first 200 matches of each season, 300 replicates: median 95% half-width 9.35 (5th to 95th percentile 7.08 to 11.51)
and 9.69 (7.29 to 11.77) for the two settings, against the paper's 9.8 for the same comparison on the real answers
(notes/results_dec7_per_match.md, table (a)). The guard refused nothing.

### Backup (10:52 pm ET)
The planted test's two outputs, the calibration script and output, analysis/rv41_s.py (md5 8fae9a51...) and this draft were copied to
Drive with the project's own client (gdrive-new:backups/parser-rescue/2026-12-08/rv41_planted/, with an MD5SUMS.txt); rclone check
--one-way: 7 matching files, 0 differences.

### After the review (Tue Dec 8, 2026, 11:08 to 11:27 pm ET; laptop, nice -n 10; final code md5 1d0a2da4a5e4af37a980588335c735cf)
All outputs below are in the session scratchpad, folder dec8/rv41/, and on Drive (last item).
- **Open items 1 and 2 (11:11 pm ET).** Six rv22 2025-26 answer files restored from Drive without opening; 6 of 6 md5 equal the
  restore map's (RESTORE_MANIFEST_rv41.tsv, 756421bd...). The six stored grids of Gemma and the 70B: 6 of 6 equal the map's final_nov11
  lines (analysis/rv41_audit_md5.txt, 417b69e9...).
- **Blind count for seen item 2** (blind_overlap.py b8ed5f6d..., output blind_overlap.out f042cf90...; base-model values only: the
  round-8 probe grids and rv37_s.json): the paper's low-probability sets recomputed with 62, 72 and 115 matches (equal to the macros);
  the primary flag keeps 61, 72 and 115 of them.
- **Planted test on the final code** (11:21:05 to 11:22:27 pm ET; `--planted --reps 400`; planted_rv41_final.out
  60257a1bf7dc039b3831a745854f9ab9, planted_rv41_final.json a7ec3827589792a3245b813bb4a5a267): **29 passed, 0 failed.** New since the
  first test: the six Gemma and 70B grids equal the map's md5 (a); the interval code is the pinned r18_s.py (b); NGK exact: names
  shown right on the flagged matches and a quarter of the kept ones, hidden right on the flagged ones only, reference never right,
  gives NGK = the planted kept share (24.9809 pooled), exactly 0 with a zero-width interval when hidden equals shown, and 0 when the
  reference gains as much on the same matches (c); 11 hand-made reading cases including RI = -2 inside the margin ("removes") and the
  reviewer's low case ("reduces"), and 9 hand-made verdict cases, one or more per branch (d); part (h) adds RI = 7.5 and 15 and the
  chance of each P1 verdict (numbers under Expectation). The first test's scenarios reproduce: the same widths; "removes" at RI = 0 is
  0.98-0.99 (0.98 before), the change coming from checking "removes" before "over-corrects". The guard opened the same 15 files under
  rerun/, all on its list, and refused one answer file on purpose.
- **Checks only, real inputs** (11:19:04 pm ET; `--run --checks-only` with --rv22 and --audit-md5 as under How to run; exit 0, about
  2 s; checks_only_try1.out d01cfbd6d49be7df4e5ff11b7d879614): K1 20 of 20 levels equal the macros; K2 10 of 10 names gains equal
  rv30_s.json; K3 10 of 10; K4 336 main-design files and 12 rv22 files, each with its manifest md5, counts as designed; K5 4 of 4
  (43.3, 11.7, 31.7, 9.0). It stopped before any flag; it printed nothing else.
- **Dry run with made-up hits** (11:19:37 pm ET; `--run --dry-fake` with --rv22, --audit-md5 and made-up rv38 inputs; exit 0, about
  2 s; dry_fake_try1.out 0c81d0368ed5878ebc6cdc7d51c943ee, JSON dry_fake_rv41.json 6306f735e8ce79e823a49b53a593134a). The rv38 inputs
  were made up by make_fake_rv38.py (c800cf035bd645ff5f41f06f75dbcc36) from rv38's pinned prompt copies: score-first answers for l3i,
  mn, q7i and o7i, seeds 42-44, some in the wrong order, and batch-read JSONs whose accuracy the generator computed on its own; no real
  rv38 file was read. Result: the same K1-K5 pass; K6 12 of 12 equal; 42 answer matrices replaced by made-up hits, none equal to a real
  one, the real ones dropped before any flag; every stage ran (four rules, off-grid, Mistral-7B, Gemma and the 70B with md5-checked
  grids, rv22, the held-out path); every registered key present. On made-up hits the reading is "no inflation to remove", as it
  should be.
- **Broken on purpose** (broken_checks.py f8571912b22d048310d1e01402325378, output broken_checks.out
  ee23269d05ecc4951e22a23cebfcaf2c; every case on made-up hits or stopped at the checks): **10 of 10 caught.** K6 with one batch
  value moved by 0.005: the held-out part reads "not completed", the rest runs. K1 with one macro changed: exit 1, nothing written. K4
  with a wrong file count: exit 1. K4 with one read file's manifest md5 changed: exit 1. K5 against the wrong macro: Mistral-Nemo
  "not available", the rest runs. K2 with rv30's point moved by 0.01: exit 1. A wrong pin: refused before reading. A second pass
  against an identical first pass: values equal, written to its own file; against a first pass changed by 1e-9: refused. `--dry-fake`
  aimed at analysis/rv41_s.json: refused. (The harness's first attempt showed 9 of 10: its K4 case had changed the md5 of a manifest
  line for a file the run never reads, so nothing could catch it. The harness was fixed to change a file the run reads; the code was
  not changed.)
- **Backup (11:26 pm ET).** The outputs above, the final code, analysis/rv41_audit_md5.txt, RESTORE_MANIFEST_rv41.tsv and the review
  were copied to gdrive-new:backups/parser-rescue/2026-12-08/rv41_prestamp/ with an MD5SUMS.txt; rclone check --one-way: 15 matching
  files, 0 differences. The made-up rv38 folder is not copied (make_fake_rv38.py rebuilds it from the pinned prompts).

## How this file answers the options note (notes/options_remedy_dec8.md, section 4, Option 1)
| Weak point named there | What this file does |
|---|---|
| "The paper already answers most of its question" (the direct-question misses), left out of the proposal's list of what was seen | Seen section, item 2, with the numbers; the prediction is "reduces", and the stated value of the round is the size of what is left, the share removed and the held-out repeat |
| "The paper's line cannot clean these backtests" is too strong for Llama-3.1-8B (3.1 points, within the 3-6 points of error) | Not claimed; seen section, item 5; the paper's line is a reported rule only |
| The "removes" rule would read "removes" with nearly half of the inflation left | Replaced by an equivalence rule: RI's 90% interval inside +-5 points and a significant drop; its behaviour measured on planted answers |
| The blind repeat needs a stamp before the answer-form test reads its first batch, which reads 2025-26 answers | Seen section, item 7: exactly what rv38's pilot and batch readers print; the repeat is called partly blind; the stamp must precede rv38's registered analysis |

## How this file answers the review (notes/review_rv41_dec8.md; fresh reader, Dec 8, about 11:06 pm ET; verdict "blocking")
| Item | What was wrong | What changed, and where |
|---|---|---|
| B1 (blocking) | The registered run path had never run, not even its known-answer checks | Code: `--checks-only` (K1-K5, stops before any flag) and `--dry-fake` (made-up hits replace every answer matrix, real ones dropped and checked, every stage, every key). Both ran on the real inputs on the final code and passed, with 10 broken-on-purpose cases caught (Run log, "After the review"); the planted test was repeated on the final code (29 of 29). Checks section, "The pre-stamp checks"; no-answer rule states the exception |
| M1 | The counted prediction ("reduces") was close to certain from published numbers | Seen item 2 now holds the reviewer's arithmetic (pooled RI about +4.5 to +17). P1 now tests the size: "held" needs "reduces" and RI's 95% interval above +5; the low case fails it. Planted part (h) gives P1's chances (held 0.00 at RI = 5, 0.23-0.34 at 7.5, 0.88-0.91 at 10, 1.00 at 15); Expectation: held 0.55. "Whatever the outcome" says the direction was expected and is not evidence. Code: verdict() |
| M2 | "Two forecasters trained after this rule was written" was false | Why, last bullet: "a repeat on two forecasters whose 2019-20 answers no one has scored". No other sentence claims a prospective design |
| M3 | The rv22 and rv38 loaders had no known-answer check | K5 (rv22 levels equal the four rv22 macros; passed 4 of 4) and K6 (rv38 2025-26 first-200 accuracy equals the batch reader's, before any 2019-20 file opens; tested on made-up inputs, 12 of 12, and broken on purpose). rv38's two prompt files pinned by md5. Checks section |
| M4 | The "reduces" paragraph named memory as the cause; RI alone cannot show that | NGK (names gain on the kept matches, net of the reference) registered as reported, with its exact planted case; the memory sentence is kept only if NGK's pooled 95% interval lies above zero (Measures; What the paper says; key memory_sentence_kept) |
| m1 | "Over-corrects" checked before "removes" | Order switched in the rule and the code; planted case RI = -2 reads "removes", RI = -7 "over-corrects" |
| m2 | The order "stamp before rv38's analysis" was not enforced | The stamp log records whether rv38's two analysis outputs exist at the stamp (seen item 7). rv38's own workflow is not this round's to hold |
| m3 | Seen item 2 incomplete | Overlap counted blind (61 of 62, 72 of 72, 115 of 115 kept); the source of the paper's sets named (round-8 probe); Gemma's two lines added |
| m4 | Qwen wording stronger than the paper | "know almost none of the Premier League pool (0.0% at P(true) >= 0.5)"; rv37 probed only Qwen2.5-7B and OLMo-2-7B; the paper paragraph says "four forecasters whose base models know almost none of these matches" |
| m5 | Output keys did not match the list | mn/ms and held_out_rv38 always get a cell or a status; flags for mn, ms, g2i, g3i, l70i; the dry run requires every key |
| m6 | Pins in text only | r18_s.py, rv30_s.json, macros.tex, the three manifests, the audit-line file and the study parser pinned in code; the run refuses on a mismatch (tested) |
| m7 | K4 could pass on a partial read list | K4 also checks the count (336 main-design files, 12 rv22) and each model's seed count |
| m8 | The second pass overwrote the first JSON | The second pass writes analysis/rv41_s_heldout.json and refuses unless its main-design values equal the first pass's (tested both ways) |
| m9 | Planted precision rests on an untested assumption | Stated as a limit beside the Expectation; no second calibration run |
| m10 | Where the rv38 copy goes | rerun/restore_dec7/rv38_for_rv41/, outside both scans (Checks section) |
| Outside this round | hidden_names.py would read rerun/restore_dec7/ if rerun | Left to the coordinator (a change to a paper script); not changed here |
