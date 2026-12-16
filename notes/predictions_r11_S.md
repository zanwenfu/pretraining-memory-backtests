# Round 11, fork S: predictions, tests and decision rules, before any job

Written 4:45 am ET (commit time), Tuesday October 27, 2026. No round-11 job, prompt file or analysis has been run. The four tasks come from the coordinator, after the independent review of Oct 27 (notes/review_independent_oct27.md, top-10 items 3, 5, 9 and 10). Item 6 (a neutral fake control) is skipped by the coordinator's decision. Free cluster only.

Baselines already known when this was written (5 seeds unless noted, EPL 2019-20 test, names shown):
- **Llama-3.1-8B known-real:**
  - exact 36.1%;
  - stated winner 50.4%;
  - winner implied by its score 56.5%;
  - its stated and score winners agree on 83.9% of answers.
- **Llama-3.1-70B known-real:**
  - exact 85.4%;
  - stated winner 51.2%;
  - score-implied winner 86.3%;
  - agreement 64.6%.
- **Base-model share of 2019-20 test matches with score-grid P(true) ≥ 0.5:**

| Model | Share |
|---|---|
| Llama-3.1-8B | 21.5% |
| Llama-3-8B | 30.0% |
| Mistral-7B (chat probe) | 13.0% |
| Gemma-2-9B | 23.5% |
| Gemma-3-12B | 43.5% |
| Llama-3.1-70B | 98% |

## 1. The practical leak (analysis only)
- **What:** per knowing model, *adds* = known-real minus unknown-real exact accuracy (the unknown pool is League Two, or the 2024-25 pool for the 70B). Named 2019-20 test, 5 seeds, pooled per-match sign-flip test and 95% bootstrap interval.
- **Alongside it:** the Table 2 split. The gap is known-real minus known-fake. *Removes* is unknown-fake minus known-fake, with its own test. The share is removes over gap. All go into analysis/r11_s.json for the writer.
- **Predictions** (point values follow from the 5-seed cell means already in r10_s.json; the p-values are the prediction):

| Model | Adds | Predicted p |
|---|---|---|
| Llama-3.1-8B | +15.6 | < 1e-5 |
| Llama-3-8B | +16.9 | < 1e-5 |
| Llama-3.1-70B | +38.4 | < 1e-10 |
| Gemma-3-12B | +6.6 | 0.005–0.05 |
| Gemma-2-9B | +3.9 | 0.05–0.25 |
| Mistral-7B | +2.4 | > 0.2 |

  - Removes is significant (p < 0.001) for all six.
- **Decision rule:** "the practical leak" in the text is the adds column. The paper names as practically leaking only the models whose adds p < 0.05 after Holm over these six tests. My prediction: Llama-3.1-8B, Llama-3-8B and the 70B; Gemma-3 is borderline.

## 2. Seed-aware statistics for the borderline claims (analysis only)
- **Method:** a hierarchical bootstrap, 10,000 draws.
  - Each draw resamples seeds with replacement, independently per trained arm, then resamples test matches with replacement (the same draw for both arms). The statistic is the difference of the arms' means over the drawn seeds and matches.
  - It gives a 95% percentile interval, a 90% interval (for ±5-point equivalence), and a two-sided bootstrap p (twice the smaller tail share at 0).
  - **Second seed-aware test:** a t-test on per-seed means. For two trained arms it is Welch's test. For the RPS against the fixed market, it is a one-sample test on the per-seed mean differences.
  - Current tests are reported next to these.
- **Claims and predictions:**
  1. **RPS edge before the cutoff** (Llama-3.1-8B known-real, score-implied, minus market, 5 seeds: −0.018, sign-flip p 0.049).
     - The hierarchical 95% interval includes 0; bootstrap p 0.05–0.15.
     - The per-seed t-test is significant (p < 0.01), because all five seeds are below the market. This test ignores match sampling.
     - **Rule:** the paper may say "below the market on every seed" but not "significantly better than the market" unless the hierarchical p < 0.05.
  2. **After-cutoff known twins** (EPL 2025-26, 5 seeds): +2.6, +2.4 and +2.4 for Llama-3.1-8B, Llama-3-8B and Mistral; pooled over five models +1.4.
     - Every hierarchical 95% interval includes 0.
     - Every 90% interval stays inside ±5, so equivalence holds.
     - **Rule:** wording "small (under 5 points) and not distinguishable from zero" if both hold. If any 90% interval leaves ±5, that model's equivalence claim is withdrawn.
  3. **Llama-3.1-8B, 2024-25 pool twin** (3 seeds, EPL 2019-20 named test; +4.0, p 0.02 as the review reads it; the analysis takes the value from r9_g.json).
     - The hierarchical 95% interval includes 0 (with 3 seeds the seed term is wide).
     - The 90% interval's upper end is above +5, so ±5 equivalence is not shown.
     - **Rule:** the text calls it "a small gap, about 4 points, not shown equivalent to zero", whatever the result.

## 3. A second pre-cutoff test season (evaluation of existing adapters)
- **Season: Premier League 2021-22.**
  - It ends in May 2022, before every measured cutoff: Llama-3-8B March 2023 is the earliest, and Mistral and Gemma document later ones.
  - It is in no training pool (2013–15, 2016–18, 2024-25) and no test or validation set (the validation set is 2018-19; the tests are 2019-20 and 2025-26).
  - It is a normal season with crowds, unlike 2019-20 after June 2020.
  - 2018-19 is ruled out (32 of its matches are the training validation set). 2022-23 is ruled out (it runs past Llama-3-8B's measured cutoff).
- **Data:** the season's fixture file is already on the cluster (380 finished matches), so **0 API-Football requests**.
- **Building the test:**
  - The prompts come from the same builder (make_league_sft.py functions: features strictly before kick-off, Elo carried across seasons), with the same sampling rule: 200 matches from random.Random("test-known21").
  - Named and masked versions are built.
  - **Fidelity check:** before writing, the builder regenerates the 2019-20 test in memory. It must match the saved file exactly; if Elo differs only because seasons were added to the folder since round 7, I report the size of the difference.
- **No bookmaker favourite:** football-data.co.uk's 2021-22 file has not been downloaded by the owner. Elo is the baseline. If the owner later downloads E0 2021-22 by hand, the favourite can be added without new jobs.
- **Runs:**
  - Llama-3.1-8B, Llama-3-8B, Mistral-7B, Gemma-2-9B and Gemma-3-12B: known-real, known-fake, unknown-real and unknown-fake, 5 seeds each, on the named test; known-real and known-fake also on the masked test.
  - Llama-3.1-70B the same, with the 2024-25 pool in place of League Two.
  - **Base-model probes:** a score-grid probe of the 2021-22 test matches for the six base models, with each model's round-8 probe settings.
  - About 50–60 GPU-hours.
- **Predictions:**
  - **Knowledge:** every base model knows fewer 2021-22 test matches than 2019-20 ones (less text had accumulated before their cutoffs). Predicted share at P ≥ 0.5:

| Model | Predicted share |
|---|---|
| Llama-3.1-8B | 5–15% |
| Llama-3-8B | 3–15% |
| Mistral-7B | 2–8% |
| Gemma-2-9B | 8–20% |
| Gemma-3-12B | 20–40% |
| Llama-3.1-70B | 80–97% |

  - **Known twin** (known-real minus known-fake, exact, names shown), smaller than on 2019-20 for the smaller models:

| Model | Predicted twin |
|---|---|
| Llama-3.1-8B | +8 to +20 |
| Llama-3-8B | +5 to +20 |
| Mistral-7B | +2 to +10 |
| Gemma-2-9B | +5 to +15 |
| Gemma-3-12B | +8 to +18 |
| Llama-3.1-70B | +55 to +80 |

  - **Interaction:** positive for all six. Significant after Holm over the six for Llama-3.1-8B, Llama-3-8B, Gemma-3 and the 70B; Gemma-2 likely; Mistral not.
  - **Masked twin:** within ±5 (90% interval) for all six.
  - **Rank:** across the six models, the twin rises with the 2021-22 knowledge share (Spearman ρ ≥ 0.6).
  - **70B against Elo:** the known-real score-implied winner beats Elo by +25 to +40 points; its stated winner stays within ±5 of Elo.
- **Decision rule:**
  - The result "replicates on a second pre-cutoff season" if the known twin is positive with Holm p < 0.05 for at least 4 of 6 models, including the 70B, and the masked twin is equivalent for at least 5 of 6.
  - It is "season-specific" if fewer than 3 models show it.
  - In between, the paper reports it as partial, with the knowledge shares.

## 4. Score line first (the answer-order test)
- **Question:** why does the 70B's stated result line not leak while its score line does?
- **Hypothesis O** (the paper's one sentence): the model writes the result line first as a forecast, before any memory is used. With the score line first, the result line would follow the remembered score and leak too.
- **Alternative S:** the result line is a separate forecast whatever its position, so it stays at the favourite's level even after a remembered score.
- **Training:** the same prompts, data and settings, with only the assistant answer reordered: "Score: h-a", then "Prediction: <result>", then "Reasoning: ...". The parser reads both lines wherever they are.
  - Llama-3.1-8B: the full 2×2 (known/unknown × real/fake), seeds 42–44.
  - Llama-3.1-70B: known-real only, seeds 42–44.
  - **Tests:** EPL 2019-20 named and masked, EPL 2025-26 named.
  - About 9 GPU-hours (8B) and 10–12 GPU-hours (70B).
- **Predictions, Llama-3.1-8B** (3 seeds, 2019-20 named):
  - Exact for known-real is 30–42%, close to the result-first 35.0% (3 seeds).
  - The interaction stays within ±6 of the result-first +27.7.
  - Agreement between the stated and score-implied winners rises from 83.9% to at least 97%.
  - The stated winner rises to within 2 points of the score-implied one.
- **Predictions, Llama-3.1-70B** (3 seeds): exact stays at or above 80%. Agreement rises from 64.6% to at least 95%. The stated winner rises from 51.2% to at least 80%, well above the closing-odds favourite (50.5%).
- **Decision rule** (70B, 2019-20 named, stated winner of the swapped known-real arm against the average-odds favourite, pooled sign-flip test):
  - **O supported** if the stated winner beats the favourite by at least 20 points with p < 0.001, and agreement is at least 90%.
    - Meaning: a memorised score carries into whatever is written after it. The result line was protected only by coming first, an accident of format.
    - Advice to evaluators: grade every field, or put the field that is graded first and check the rest.
  - **S supported** if the stated winner stays within 5 points of the favourite while exact stays at or above 70%.
    - Meaning: the model keeps a forecast route for the result and a recall route for the score, whatever the order. The paper's "separate channels" framing becomes a measured fact, not an aside.
  - **Mixed** otherwise; reported as such, with the agreement rate.
  - The 8B arm gives the same reading at smaller size (its result line leaks little either way, so the 8B test is weaker).
- **Pilot:**
  - one full-size training of the swapped Llama-3.1-8B known-real (seed 42), evaluated on 8 prompts: the answers must start with the score line and parse;
  - a 70B smoke run (16 matches, one epoch, 4 prompts) for staging and memory;
  - one evaluation of an existing adapter on 8 prompts of the 2021-22 test per model family;
  - each probe setting checked against its saved 2019-20 probe on 4 prompts.

## Limits
- About 25 GPUs at once, shared with fork Q. Free cluster only. No API calls.
- New tests are reported as their own small families (Holm within each task), separate from round 10's 27.

## Pilots (submitted 4:47 am ET; the last finished by 6:11 am ET, Oct 27)
- **2021-22 test:** the builder regenerated the 2019-20 test exactly (200 of 200 records, Elo difference 0). It drew 200 of 380 Premier League 2021-22 matches: 85 home wins, 48 draws, 67 away wins. 0 API-Football requests.
- **Existing adapters on 8 prompts of the 2021-22 tests (all six models, seed 42; Llama-3.1-8B also seed 45):** every answer parses.
  - The 70B writes an en dash in some scores ("3–3"). The parser accepts it.
- **Base-model probes on 4 prompts, against the saved 2019-20 probe:**
  - The settings reproduce it exactly for Llama-3.1-8B, Llama-3-8B, Mistral, Gemma-2 and the 70B (largest log-probability difference 0).
  - **Not for Gemma-3:** largest difference 0.27, so the round-8 settings were not what I assumed. Its full probe is held back while two more settings are tested (eager attention; default attention without chunking).
- **Score-first training:**
  - Llama-3.1-8B known-real, seed 42, full training (5.4 minutes): 8 of 8 answers start with the score line and parse.
  - 70B smoke run (16 matches, one epoch): it trains and answers. After one tiny epoch it has not learned the format yet, as expected.
- **Staging:** copying the 70B to node-local disk now takes 22–34 minutes (2.4 minutes on Oct 26), from load on the shared disk.
- **Full runs:**
  - 5:32 am ET: the five smaller models' 2021-22 evaluations and the 70B probe.
  - 6:12 am ET: the other four probes, the 70B 2021-22 evaluation, the score-first 8B 2×2 and the score-first 70B arm.
  - Array limits were lowered to keep within the shared cap of about 25 GPUs.

## Outcomes (all jobs done by 1:37 pm ET, Oct 27; analysis/r11_s.py, analysis/r11_s.json)
- **Jobs:** 41 full jobs and 15 pilots, all completed; nothing failed or was resubmitted. The one cancelled job is the Gemma-3 probe I held back until its settings were fixed; rerun with the right settings, it completed.
- **Compute:** 76.2 free cluster GPU-hours (49.4 A5000, 26.9 A6000, pilots included).
- **External requests:** 0 API-Football requests. No paid service.
- **Local copies:** results are in rerun/r11s/results/, prompts in rerun/r11s/prompts/, pilots in rerun/r11s/pilot/.

### 1. Practical leak (adds = known-real minus reference-real, 2019-20 named, 5 seeds)

| Model | Gap | Adds [95% CI], p, Holm p | Removes | Share removed |
|---|---|---|---|---|
| Llama-3.1-8B | +29.3 | +15.6 [+10.8, +20.6], 2e-9, 7e-9 | +12.5 | 43% |
| Llama-3-8B | +31.3 | +16.9 [+11.9, +22.0], 1e-10, 6e-10 | +11.2 | 36% |
| Mistral-7B | +18.8 | +2.4 [−0.7, +5.7], 0.16, 0.16 | +15.1 | 80% |
| Gemma-2-9B | +21.6 | +3.9 [+0.3, +7.7], 0.048, 0.096 | +18.0 | 83% |
| Gemma-3-12B | +16.2 | +6.6 [+2.4, +11.1], 0.004, 0.013 | +7.9 | 49% |
| Llama-3.1-70B (2024-25 pool) | +80.3 | +38.4 [+32.7, +44.0], 1e-28, 6e-28 | +40.3 | 50% |

- Every removes is significant (p ≤ 5e-7).
- **Against the prediction:**
  - Right for Llama-3.1, Llama-3, the 70B, Mistral and all removes.
  - Gemma-2's raw p is 0.048, just under my 0.05–0.25 range; it does not survive Holm.
  - Gemma-3 (p 0.004) survives Holm; I had called it borderline.
- **By the decision rule,** the models that leak in practice are Llama-3.1-8B, Llama-3-8B, Gemma-3-12B and the 70B. For Mistral and Gemma-2, most of the real–fake gap is the fake targets suppressing recall.

### 2. Seed-aware statistics (hierarchical bootstrap: seeds, then matches)

| Claim | Point | Hierarchical 95% | 90% | Boot p | Seed t-test p | Current p |
|---|---|---|---|---|---|---|
| RPS minus market, 2019-20 | −0.0178 | [−0.0365, +0.0000] | [−0.0337, −0.0026] | 0.051 | 0.002 | 0.049 |
| RPS minus market, 2025-26 | +0.0166 | [+0.0017, +0.0332] | | 0.028 | 0.025 | 0.012 |
| After-cutoff twin, Llama-3.1-8B | +2.6 | [−0.8, +6.1] | [−0.3, +5.5] | 0.15 | 0.022 | 0.081 |
| After-cutoff twin, Llama-3-8B | +2.4 | [−0.8, +5.6] | [−0.2, +5.1] | 0.15 | 0.025 | 0.083 |
| After-cutoff twin, Mistral-7B | +2.4 | [−0.5, +5.4] | [−0.1, +5.0] | 0.12 | 0.016 | 0.056 |
| After-cutoff twin, pooled over five models | +1.4 | [−0.5, +3.5] | [−0.2, +3.1] | 0.16 | | 0.11 |
| 2024-25 pool twin, Llama-3.1-8B (3 seeds) | +4.0 | [−1.2, +9.3] | [−0.3, +8.5] | 0.13 | 0.14 | 0.022 |

Gemma-2, Gemma-3 and the 70B after the cutoff: −0.5, +0.3 and +1.0, every interval inside ±5.

**Against the predictions:**
1. **RPS edge: right.** The hierarchical interval just reaches 0 (p 0.051); the per-seed test is significant (0.002); every seed is below the market. Wording: "below the market on all five seeds (0.018 lower), not significant once match sampling is included". Do not write "significantly better".
2. **After-cutoff twins: half right.**
   - Right: every hierarchical 95% interval includes 0.
   - Wrong: the 90% intervals of Llama-3.1-8B (+5.5) and Llama-3-8B (+5.1) go past +5, and Mistral sits at +5.0. So ±5 equivalence is **not** shown for those three under the seed-aware test. It holds for the other three and for the pool.
   - The per-seed tests are significant (p 0.016–0.025): the small gap repeats across seeds on these matches.
   - Wording: "small (about 2.5 points), not distinguishable from zero, and not shown below 5 points for the two Llama 8B models".
3. **2024-25 pool twin: right.** The interval includes 0 and the 90% upper end (+8.5) is above 5, so it is not equivalent. Wording: "a small gap, about 4 points, not shown equivalent to zero".

### 3. Second pre-cutoff season, Premier League 2021-22 (5 seeds; Holm over six)

| Model | Known share (pred) | known-real / known-fake | Twin (Holm p) | Interaction (Holm p) | Adds (p) | Masked twin, hier. 90% |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 8.5% (5–15) | 24.1 / 7.1 | +17.0 (3e-8) | +16.8 (7e-8) | +13.4 (2e-7) | −0.1 [−3.3, +3.1] |
| Llama-3-8B | 18.0% (3–15) | 30.5 / 4.0 | +26.5 (9e-16) | +22.3 (4e-12) | +17.3 (1e-9) | +1.4 [−0.5, +3.5] |
| Mistral-7B | 7.5% (2–8) | 16.0 / 7.7 | +8.3 (0.001) | +5.3 (0.027) | +2.5 (0.13) | +0.2 [−2.2, +2.7] |
| Gemma-2-9B | 25.0% (8–20) | 37.5 / 9.9 | +27.6 (1e-16) | +28.2 (5e-16) | +5.9 (0.010) | +2.7 [+0.0, +5.4] |
| Gemma-3-12B | 41.0% (20–40) | 23.7 / 6.6 | +17.1 (3e-11) | +16.3 (3e-8) | +9.9 (1e-5) | +0.1 [−1.9, +2.2] |
| Llama-3.1-70B | 96.5% (80–97) | 83.0 / 6.2 | +76.8 (5e-55) | +72.6 (3e-51) | +34.5 (2e-26) | +0.2 [−2.8, +3.2] |

- The 70B's reference pool is 2024-25: real 48.5, fake 44.3.
- **Rank:** Spearman ρ between knowledge share and twin is 0.83 (p 0.04).
- **70B against Elo:** +30.4 on the winner implied by its score; −2.6 on the stated winner.

**Against the predictions:**
- **Knowledge:** right for Llama-3.1-8B, Mistral and the 70B. Too low for Llama-3-8B (18.0% vs 3–15) and Gemma-2 (25.0% vs 8–20, slightly above its 2019-20 share of 23.5%). Just above the range for Gemma-3 (41.0% vs 20–40). Prediction wrong for three of six: these models know a 2021-22 season about as well as 2019-20.
- **Twin:** in range for Llama-3.1-8B, Mistral and Gemma-3. Above the range for Llama-3-8B (+26.5) and Gemma-2 (+27.6), which follows their higher knowledge. Inside the range for the 70B (+76.8).
- **Interaction:** all six are significant after Holm. That includes Mistral (+5.3, p 0.027), which I predicted would not be.
- **Masked twin:** equivalent within ±5 for five of six. Gemma-2 sits at +2.7, 90% interval [+0.0, +5.4], not shown equivalent. I predicted all six.
- **Rank:** right (ρ 0.83 ≥ 0.6).
- **70B against Elo:** right (+30.4 in +25 to +40; stated −2.6 within ±5).
- **Decision rule:** the twin is significant for 6 of 6, including the 70B, and the masked twin is equivalent for 5 of 6. So **the result replicates on a second pre-cutoff season** (2021-22, a normal season with crowds).

### 4. Score line first (3 seeds, EPL 2019-20 named)
- **Llama-3.1-8B:**
  - Known-real exact 35.0, the same as result-first 35.0.
  - Stated winner 58.2 against 50.2 result-first (+8.0, p 0.038); the score-implied winner is also 58.2.
  - Agreement 100.0% (83.8% result-first).
  - Interaction +23.3 (p 8e-8) against +27.7.
  - The fake arms do better with the score first (known-fake exact 14.0 against 6.8; unknown arms 28–31 against 21).
  - **Against the predictions:** all four are right (exact 30–42; interaction within ±6; agreement ≥ 97%; stated within 2 points of score-implied).
- **Llama-3.1-70B known-real:**
  - Exact 95.5 against 84.2 result-first (+11.3, p 3e-10).
  - **Stated winner 97.3 against 51.0 (+46.3, p 9e-37).** Score-implied 97.2. Agreement 99.8% (65.4% before).
  - Against the closing-odds favourite: +46.8 (p 8e-27).
  - Names hidden: stated 43.7. After the cutoff (2025-26): stated −3.2 against the favourite (p 0.43). Neither leaks.
  - **Against the predictions:** all right (exact ≥ 80; agreement ≥ 95%; stated ≥ 80%).
- **Decision rule: hypothesis O is supported.** With the score line first, the 70B's result line carries the memorised result. Its stated winner jumps from the favourite's level to 97%, and only for matches it could have memorised (not with names hidden, not after the cutoff).
  - So the earlier "the result line does not leak" was an accident of the answer order.
  - A grader that reads only the first line was protected by format, not by the model.
  - Advice for the paper: grade every field. The order of fields in a trained forecaster's answer decides where the leak shows.
