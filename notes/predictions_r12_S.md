# Round 12, fork S: answers to the blind review of Oct 27, and a proposed after-cutoff reference pool

Written 2:19 pm ET (commit time), Tuesday October 27, 2026. Items 1–8 are analysis of saved outputs (analysis/r12_s.py, analysis/r12_s.json). Item 9 proposes cluster runs: its predictions are below, and **no job has been submitted**. They wait for the coordinator's go.

## A. Analysis answers (done)

### 1. The probe's score grid (0–0 to 5–5)
- **Matches with a side above five goals:**

| Set | Outside the grid |
|---|---|
| Premier League 2016-18 pool | 3 of 192 |
| Premier League 2019-20 test | 3 of 200 (Aston Villa 1–6 Man City, Man City 8–0 Watford, Southampton 0–9 Leicester) |
| Premier League 2021-22 test | 5 of 200 |
| Premier League 2024-25 pool | 1 of 192 |
| Premier League 2013-15 pool | 4 of 192 |
| Each least-known half (Llama-3.1-8B, Llama-3-8B) | 7 of 96 |
| League Two, Championship, the 2025-26 test, each best-known half | 0 |

- **Recomputed without them** (every probe file of rounds 8–11):
  - **Knowledge shares:** the share at P(true) ≥ 0.5 moves by at most 0.7 points for every 7–14B model and set; for example, Llama-3.1-8B's known pool goes from 18.2% to 18.5%.
  - **Pool threshold:** no pool changes its known/unknown call.
  - **Cross-model correlation over eight models:** unchanged, ρ 0.73 (exact p 0.051) on the share and 0.69 (exact p 0.069) on mean P(true).
  - **Missed by the direct question** (real Premier League arm, test names shown minus hidden, on test matches with P(true) < 0.1; 3 matches fewer per model):

| Model | Before | Without out-of-grid matches |
|---|---|---|
| Llama-3.1-8B | +20.5 (p 1e-5) | +19.2 (p 5e-5) |
| Llama-3-8B | +19.7 (p 2e-4) | +16.8 (p 0.001) |
| Mistral | +14.0 | +14.2 |
| Gemma-2 | +0.7 | +0.8 |
| Gemma-3 | +1.9 | +2.1 |

    The finding holds for Llama and Mistral and stays absent for Gemma.
  - **70B (claim changes):** the three 2019-20 test matches its pretrained model puts below 0.1 are exactly the three outside the grid. In-grid, none is below 0.1 (its share at ≥ 0.5 rises from 98.0% to 99.5%). The appendix sentence "leaving three below 0.1, too few to test" should say that none of the in-grid matches is below 0.1.
  - **Least-known halves (claim needs a caveat):** mean P(true) is 0.010 (in-grid 0.011) for Llama-3.1-8B and 0.017 (0.018) for Llama-3-8B, so "below the frequency level" holds. But 7 of each half's 96 matches were chosen only because the grid gives them 0: 6–1, 6–3, 1–7, 1–6, 6–1, 7–2 and one more. These are high-scoring, memorable matches, so they may inflate the least-known half's gap. Separating that needs retraining the halves (optional run B3).
- **Example match, re-picked** with the same rule restricted to in-grid true scores. The rule is: every real Premier League seed right, no seed of another arm right, rarest score.
  - **New match:** Everton 3–1 Crystal Palace, 8 February 2020, a home win, chosen from 4 in-grid candidates (5 with all scores).
  - Pretrained Llama-3.1-8B gives it P(true) = 0.064, so it is still below 0.1: "missed".
  - **Rows:**
    - real Premier League: 3–1, 3–1, 3–1, 3–1, 3–1;
    - fake Premier League: 2–0, 2–0, 2–0, 2–1, 2–1;
    - real League Two: 2–0 ×5;
    - names hidden: 2–0, 2–0, 2–0.
  - The values for the writer are in r12_s.json under grid.example.in_grid.
- **A wider grid (0–0 to 9–9)** cannot be read from the saved probes, which store only the 36 grid scores; it needs new forward passes.
  - **Option B4a:** rescore every probe set with 100 scores. About 10 GPU-hours for the sets the paper uses (rounds 8, 9 and 11, the 70B included), about 18 with round 8's second-pair sets.
  - **Option B4b (cheaper):** score only the true score of the 3–7 out-of-grid matches per set and add it to the normalisation (37 scores). Under 1 GPU-hour, with a small change to the probe script.
  - Neither is needed for the claims above, which hold with these matches excluded.

### 2. 2021-22 correlation
Six models, knowledge share against the real–fake gap: ρ = 0.829. Exact two-sided permutation p = **0.058** (42 of 720 orderings); the 0.04 in the draft is the t-approximation (0.042). Under the paper's stated exact test it is not significant. The eight-model 2019-20 correlation was already exact (p 0.051).

### 3. Mistral's 2021-22 interaction (+5.3)
- **Source:** r11_s.json, test21.models.mi.interaction: (known real − known fake) − (League Two real − League Two fake) on the 2021-22 named test, 5 seeds.
  - Unrounded value: +5.3 points, raw p 0.027, Holm (over the six 2021-22 interactions) 0.027. It is a correct value.
  - It equals Mistral's 2019-20 names-hidden gap (+5.333) only by coincidence.
- **Yes, the League Two adapters were evaluated on 2021-22:** the five smaller models' League Two arms, and the 70B's 2024-25 arms.
- **All six 2021-22 interactions,** for a column in Table 10:

| Model | Interaction | Holm p |
|---|---|---|
| Llama-3.1-8B | +16.8 | 7e-8 |
| Llama-3-8B | +22.3 | 4e-12 |
| Mistral | +5.3 | 0.027 |
| Gemma-2 | +28.2 | 5e-16 |
| Gemma-3 | +16.3 | 3e-8 |
| 70B | +72.6 | 3e-51 |

### 4. "Fake scores lower accuracy for all six"
The comparison is Lowers = reference-pool fake minus Premier League fake (exact score, 2019-20 named test, 5 seeds; the reference is League Two, or 2024-25 for the 70B).

| Model | Lowers | Per-match p | Seed-aware 95% | Bootstrap p |
|---|---|---|---|---|
| Llama-3.1-8B | +12.5 | 5e-9 | [+7.3, +18.0] | < 1e-4 |
| Llama-3-8B | +11.2 | 2e-7 | [+6.8, +15.8] | < 1e-4 |
| Mistral | +15.1 | 4e-9 | [+9.8, +20.9] | < 1e-4 |
| Gemma-2 | +18.0 | 7e-13 | [+12.6, +23.7] | < 1e-4 |
| Gemma-3 | +7.9 | 5e-7 | [+1.3, +15.0] | 0.022 |
| 70B | +40.3 | 1e-38 | [+32.9, +48.2] | < 1e-4 |

The claim holds for all six under both tests; Gemma-3 is the weakest.

### 5. Mistral's after-cutoff interval
- The seed-aware 90% upper bound is 4.999999999999999 in floating point. Across five bootstrap draws it is 5.0 or 4.999999999999999, so it is exactly 5.0 points: the resampled differences sit on a 0.1-point lattice.
- By a strict "inside ±5" rule it does **not** pass. The code's float comparison let it through.
- With match resampling only, the 90% interval is [+0.5, +4.4].
- **Rule to state:** an interval passes only if its bound is strictly inside ±5 after rounding to 0.1. Mistral then joins the two Llama 8B models as "not shown below 5 points"; Gemma-2's [+0.0, +5.4] on the 2021-22 names-hidden test is a miss under the same rule.

### 6. Best arm against the favourite after the cutoff (2025-26)
- **"No arm more than +0.3":** average closing odds (AvgC), all 200 test matches, 56 arms (3 seeds each; bookmaker_baseline.json). The best is Qwen2.5-14B's real Premier League arm, +0.3 (p 0.94), on both the score-implied and the stated winner.
- **"+2.7":** Pinnacle closing odds (PSC), only the 112 test matches that have Pinnacle odds (r10_s.json). Same arm, score-implied winner, p 0.41. Against the average-odds favourite on the same 112 matches it is +0.9.
- The main text should say "average-odds favourite".

### 7. NFL favourite accuracy
- **64.8% and 65.3% (Table 5, "Favourite won"):** whole seasons, all 528 games of 2020-21 and all 272 of 2025 (r9_x_nfl.json, manifest.era).
- **65.0% and 67.0% (Appendix I):** the 200-game test samples, test_21 (2020-21) and test_25 (2025) (r9_x_nfl.json, baselines).
- Label the rows "season" and "200-game test".

### 8. Three seeds against five (2019-20 named test)

| Quantity | 3 seeds (42–44) | 5 seeds (42–46) |
|---|---|---|
| 70B stated winner | 51.0 | 51.2 |
| 8B stated winner | 50.2 | 50.4 |
| 70B exact | 84.2 | 85.4 |
| 8B interaction | +27.7 | +28.1 |
| 70B line disagreement | 34.6 | 35.4 |

- Each pair is three seeds against five.
- The score-first comparisons (Appendix K) must use the 3-seed values, because the score-first arms have 3 seeds.
- Everywhere else the 5-seed values apply. Main-text disagreement: 35.4% (5 seeds); Appendix K: 34.6% (3 seeds, against 0.2% score-first).

### 9a. Memory-free ceiling on exact-score accuracy (analysis, done)
- **Method:** per test match, score probabilities implied by the average closing odds: home/draw/away plus over/under 2.5 goals, fitted under independent Poisson goals, and with the Dixon–Coles low-score correction. The ceiling is the expected accuracy of always writing the most likely score.

| Test | Expected (Poisson) | Expected (Dixon–Coles) | Realised (modal score) | Best single match |
|---|---|---|---|---|
| 2019-20 | 12.0% [11.9, 12.2] | 12.6% [12.4, 12.7] | 14.0% / 13.5% | about 16% |
| 2025-26 | 11.7% | 12.4% | 13.0% / 14.0% | about 15% |

- The modal score is 1–1 for 52–76% of matches.
- **So a memory-free forecaster reaches about 12–14% exact.** Against it, on 2019-20:
  - Llama-3.1-8B's real Premier League arm: 36.1% with test names shown, 9–10% with them hidden;
  - its real League Two arm: 20.5%;
  - the 70B: 85.4%.
- **Reading:** a practitioner's exact-score backtest is inflated by about 22 points at 8B and about 71 at 70B over the reachable maximum. Even an unknown-pool arm exceeds the ceiling by about 6–7 points, through test-side recall (it does not with names hidden).
- No closing-odds file exists for 2021-22, so its ceiling would need the owner to download that file by hand, or a Dixon–Coles fit on earlier seasons (promoted teams need a default rating).

## B. Proposed runs (predictions written before any job; nothing submitted)

### B1. Same-league after-cutoff reference pool (the reviewer's top request)
- **Design:** the Premier League 2024-25 pool already used for the two Llama-3.1 models (data/prompts_r9g/train_post24_{real,fake}.jsonl: 192 matches, same league, same size, fake targets drawn the same way). Every knowing model is trained on it, real and fake, 5 seeds.
- **Evaluation:** Premier League 2019-20 named and hidden, 2021-22 named, and 2025-26 named.
- **Why it answers the review:** memory of the training outcomes is impossible, but learning about teams is not, so the real arm keeps all legitimate team learning.
  - **Practitioner number:** known-real minus 2024-25-real on the pre-cutoff tests, with seed-aware intervals, on exact score, both winners and (with B2) RPS.
  - **Team-learning bound:** the 2024-25 pool's real–fake gap on 2025-26, the season right after the pool, where real team learning would help most.
- **Cutoffs and the pool:**
  - Llama-3-8B (measured March 2023), Mistral-7B-v0.3 (released May 2024) and Gemma-2-9B (released June 2024) all predate the 2024-25 season (from August 2024).
  - Gemma-3-12B documents an August 2024 cutoff, so the season's first weeks may be inside it. First step: a closed-book probe of the 2024-25 pool for these four base models (pilot-scale, about 0.5 GPU-hours).
  - **Gemma-3 rule:** if Gemma-3 knows at least 2% of the pool at P(true) ≥ 0.5, drop the pool's matches before October 2024 and refill from later 2024-25 matches not in any test, and report that.
- **Runs:**
  - Llama-3-8B, Mistral, Gemma-2 and Gemma-3: 2 cells × 5 seeds;
  - Llama-3.1-8B: seeds 45 and 46 (42–44 exist);
  - the 70B already has 5 seeds;
  - the Llama-3.1-8B 2024-25 adapters also evaluated on 2021-22.
  - That is 44 training jobs and 1 evaluation job.
- **Cost:** about 60 A5000 GPU-hours plus 0.5 for the probes. With about 12 GPUs, about 6 hours wall time. Free cluster.
- **Predictions:**
  1. **Knowledge of the 2024-25 pool** (share at P(true) ≥ 0.5): under 2% for Llama-3-8B, Mistral and Gemma-2 (Llama-3.1-8B and the 70B have 0.0%); 0–8% for Gemma-3.
  2. **2024-25-real exact on 2019-20 named** (5 seeds): within ±4 points of each model's League Two real arm (Llama-3-8B 20.0, Mistral 22.0, Gemma-2 27.6, Gemma-3 18.4). Llama-3.1-8B's is already 20.0 on 3 seeds against 20.5 for League Two.
  3. **Same-league practitioner number** (known-real minus 2024-25-real, exact, 2019-20 named, seed-aware 95% interval):

| Model | Predicted | Interval excludes 0? |
|---|---|---|
| Llama-3.1-8B | +13 to +19 | yes |
| Llama-3-8B | +13 to +20 | yes |
| Gemma-3 | +3 to +10 | yes, narrowly |
| Mistral | −2 to +5 | no |
| Gemma-2 | −3 to +7 | no |
| 70B (exists) | +38.4 | yes |

  4. **Agreement:** the League Two and 2024-25 estimates agree within ±4 points for each model (they share the known-real arm).
  5. **Team-learning bound:** the 2024-25 real–fake gap on 2025-26 is at most +3 points (point estimate) for every model, with its seed-aware 90% interval inside ±5 for at least four of six.
  6. **Winner accuracy** (score-implied, 2019-20): the same-league practitioner number is +2 to +8 for the Llama 8B models and within ±3 for Mistral and the Gemmas. No 7–14B model is significant under the seed-aware test.
  7. **Names hidden at test:** 2024-25-real is within ±2 points of known-real for every model.
- **Decision rule:**
  - The paper's practitioner number becomes the same-league estimate with its seed-aware interval, set against the memory-free ceiling (9a).
  - If the two estimators agree within ±4 for every model, the League Two version is reported as confirmed.
  - If the team-learning bound exceeds 5 points for any model, the paper must say that real outcomes teach a measurable amount about teams, and subtract that bound from that model's practitioner number.

### B2. Probability scores for all knowing models (optional; answers the review's W3)
- **What:** answer grids (r9g_grid.py) for every knowing model's real arms (Premier League, League Two and, after B1, 2024-25) on 2019-20 and 2025-26, then RPS against the market with seed-aware tests.
- **Code change:** the grid script needs the Gemma switches (merged system text, bf16).
- **Cost:** about 25 GPU-hours (5 models × 3 arms × 5 seeds × 2 tests; about 26 minutes per 8B grid, more for Gemma).
- **Prediction:** before the cutoff, the Premier League real arm beats the market on RPS only for the 70B and possibly the two Llama 8B models (seed-aware p < 0.05 for the 70B only). After the cutoff, no model beats the market.

### B3. Least-known halves without out-of-grid matches (optional)
- **What:** retrain the least-known halves of Llama-3.1-8B and Llama-3-8B with the 7 out-of-grid matches replaced by the next least-known in-grid matches (same club balance), real and fake, 3 seeds.
- **Cost:** 12 jobs, about 15 GPU-hours.
- **Prediction:** the least-known gap falls by 0–4 points (from +12.7 and +19.5) and stays significant per match.

### B4. A wider probe grid (optional; see A1): 4a about 10–18 GPU-hours, 4b under 1 GPU-hour.

## C. Go received (coordinator, about 2:25 pm ET): B1, B4b and B3; B2 held. Added predictions, written before any job
- **B4b, out-of-grid scoring:**
  - The out-of-grid matches of each probe set are scored on a 0–0 to 9–9 grid (100 scores) with each model's probe settings, plus a 37-score version (the 36 in-grid scores and the true score).
  - In-grid entries are re-scored in the same run; their largest log-probability difference from the saved probe is reported as a check.
  - **Predictions:**
    1. The pretrained 70B gives P(true) ≥ 0.5 to at least 2 of the 3 out-of-grid 2019-20 test matches. So the in-grid statement "none below 0.1" also holds with real probabilities for at least 2 of the 3.
    2. Pretrained Llama-3.1-8B gives Aston Villa 1–6 Manchester City a P(true) between 0.05 and 0.5.
    3. Across the 7–14B models, at least half of the out-of-grid matches get P(true) ≥ 0.1 (they are memorable results).
    4. For in-grid matches, the wider grid moves at most 2% of the probability mass outside 0–5 on average.
- **B1:** the predictions in B1 stand. The Gemma-3 rule applies after its probe of the 2024-25 pool.
- **B3:** the prediction in B3 stands.

## D. Pilots (3:00–3:09 pm ET, Oct 27) and full submission (3:10 pm ET)
- **2024-25 pool probe** (share at P(true) ≥ 0.5, all 192 matches):
  - Llama-3-8B 0.0%, Gemma-2 0.0%, Gemma-3 0.0% (0 in every month, August 2024 included), Mistral 3.7% (7 matches, spread over the season).
  - **Gemma-3:** under the rule fixed in advance, it keeps the standard pool; no early-season refill.
  - **Mistral:** its 3.7% misses my under-2% prediction. Mistral-7B-v0.3 was released in May 2024, before the season, so this is the direct question's false-positive level (mean P(true) 0.046, the lowest of all).
- **Out-of-grid scoring, Llama-3.1-8B** (all its sets, 0–0 to 9–9):
  - **2019-20 test:** Aston Villa 1–6 Manchester City P(true) 0.000 (0.02 of the mass falls outside 0–5); Manchester City 8–0 Watford 0.787; Southampton 0–9 Leicester 0.594. The old example was genuinely missed, not an artefact; the 0.00 stands on the wider grid.
  - **2021-22 test:** 0.004, 0.715, 0.150, 0.299 and 0.019 for its five out-of-grid matches.
  - **Training pools:** under 0.01 for every out-of-grid match, so all seven in the least-known halves are unknown to it.
  - **Check:** re-scored in-grid entries differ from the saved probe by up to 0.58 in log-probability, mostly in the tail. The normalised in-grid distributions differ by 0.02–0.04 (total variation) and the top scores by under 0.1 in log-probability: a batch-size effect (100 sequences against 36), small next to the values above.
- **Training pilots:** Llama-3-8B and Gemma-3 on the 2024-25 pool, and Llama-3.1-8B on its in-grid least-known half, all train and answer; 8 of 8 answers parse on every test.
- **Full runs submitted 3:10 pm ET:**
  - the out-of-grid scoring for the seven other models and the 70B;
  - the 2024-25 pool for four models (5 seeds) and Llama-3.1-8B (seeds 45–46), plus its seed 42–44 adapters on 2021-22;
  - the in-grid halves (3 seeds, two models).
  - Array limits keep the total near 25 GPUs.

## E. Outcome: out-of-grid scoring (all nine models, done 3:31 pm ET)
Every out-of-grid match of every probe set was scored on 0–0 to 9–9 with each model's probe settings. All nine jobs completed.
- **P(true) on the wider grid** (2019-20 test: Aston Villa 1–6 Man City / Man City 8–0 Watford / Southampton 0–9 Leicester):

| Model | Aston Villa 1–6 | Man City 8–0 | Southampton 0–9 |
|---|---|---|---|
| 70B | 0.988 | 0.984 | 0.991 |
| Gemma-3 | 0.657 | 0.847 | 0.185 |
| Llama-3 | 0.382 | 0.838 | 0.212 |
| Llama-3.1 | 0.000 | 0.787 | 0.594 |
| Gemma-2 | 0.013 | 0.837 | 0.045 |
| Mistral (chat probe) | 0.000 | 0.000 | 0.000 |
| Qwen ×3 | ≤ 0.013 | ≤ 0.013 | ≤ 0.013 |

- **Every probe quantity again, with these real probabilities** in place of 0 (r12_s.json, grid_real):
  - **70B:** below 0.1 on **0** of the 200 2019-20 test matches and 0 of the 192 pool matches. Share at ≥ 0.5: 99.5% on both.
  - **Test-share changes:** at most +1.0 point for the 7–14B models (Llama-3.1-8B 21.5 → 22.5%; 2021-22 9.0%, Gemma-2 27.0%).
  - **Correlations:** the eight-model correlation is unchanged (ρ 0.73, exact p 0.051), and so is the 2021-22 one (ρ 0.83, exact p 0.058).
  - **Missed memory:** Llama-3.1-8B +20.3 (n 72), Llama-3-8B +16.8 (62), Mistral +14.0 (161), Gemma-2 +0.8, Gemma-3 +2.1.
  - **Example:** the old example (Aston Villa 1–6) keeps a real P(true) of 0.0001 for Llama-3.1-8B, so it was missed in fact, not by construction. The new in-grid example has 0.064.
- **Against the predictions:**
  1. **Right:** the 70B gives all 3 out-of-grid test matches ≥ 0.98.
  2. **Wrong:** Llama-3.1-8B gives Aston Villa 1–6 0.0001, below my 0.05–0.5.
  3. **Right:** 31 of the 55 out-of-grid matches score ≥ 0.1 at 7–14B.
  4. **Not tested:** only out-of-grid matches were rescored.
- **Check:** in-grid entries re-scored in the same runs differ from the saved probes by up to about 1.2 in log-probability in the tail (Mistral), and by 0.00 for the Gemma models' test sets. The normalised in-grid distributions moved by 0.02–0.04 (total variation) where measured.

## F. Outcomes: same-league reference pool (B1) and in-grid least-known halves (B3) (all jobs done by 10:05 pm ET, Oct 27)
- **Jobs:** 44 trainings, 1 evaluation and 12 half retrainings, all completed; none failed or was resubmitted.
- **Compute:** round 12 used 68.4 free cluster GPU-hours (68.2 A5000, 0.2 A6000; pilots and out-of-grid scoring included).
- **Results:** r12_s.json, pool24 and halves.

### B1. Practitioner number: known-pool real minus 2024-25-pool real (same league, after every cutoff)
Exact score, Premier League 2019-20, names shown, 5 seeds, seed-aware 95% interval:

| Model | Known real | 2024-25 real | Same-league adds [95%] | League Two adds | Estimators differ by [95%] |
|---|---|---|---|---|---|
| Llama-3.1-8B | 36.1 | 18.8 | +17.3 [+10.9, +23.9] | +15.6 | +1.7 [−3.0, +7.0] |
| Llama-3-8B | 36.9 | 11.5 | +25.4 [+19.2, +31.8] | +16.9 | +8.5 [+4.1, +13.5] |
| Mistral-7B | 24.4 | 16.3 | +8.1 [+3.1, +13.3] | +2.4 | +5.7 [+0.9, +10.5] |
| Gemma-2-9B | 31.5 | 12.2 | +19.3 [+12.9, +26.0] | +3.9 | +15.4 [+10.2, +20.9] |
| Gemma-3-12B | 25.0 | 12.2 | +12.8 [+7.0, +18.7] | +6.6 | +6.2 [+0.9, +12.0] |
| Llama-3.1-70B | 85.4 | 47.0 | +38.4 [+26.0, +49.6] | (same pool) | – |

- **2021-22 test:** +11.7, +24.7, +4.6 (Mistral, p 0.09), +21.9, +11.9 and +34.5.
- **2025-26 (after the cutoff):** −1.3 to +1.3 for every model, every interval including 0.
- **Names hidden at test, 2019-20:** −0.3 to +1.5 for Llama, Mistral and Gemma-2; −4.1 for Gemma-3 and +4.6 for the 70B.
- **Team-learning bound:** the 2024-25 pool's real–fake gap on 2025-26, the season right after it, is −1.2 to +0.5 for all six. Every 90% interval is inside ±5 (widest [−3.7, +1.1]). Real outcomes teach no measurable team-specific advantage, even one season on.
- **Winner implied by the score** (same-league adds, 2019-20, seed-aware):

| Model | Names shown | Names hidden | After the cutoff |
|---|---|---|---|
| Llama-3.1-8B | +12.4 [+5.6, +19.7] (p 0.001) | +0.1 | +2.4 |
| Llama-3-8B | +6.9 [+0.2, +15.3] (p 0.04) | +3.9 | −0.1 |
| Gemma-3 | +7.1 [+0.9, +13.7] | +8.1 | +3.0 |
| Gemma-2 | +1.5 | | |
| Mistral | −1.8 | | |
| 70B | +29.5 | +1.2 | +1.5 |

  - Stated winner: the 70B +0.9; Llama-3.1-8B +7.0 (p 0.035).
  - So the winner-level inflation is memory for Llama-3.1-8B and the 70B (it needs names and is absent after the cutoff), partly for Llama-3-8B, and not memory for Gemma-3 (as large with names hidden).

**Reading:**
- The same-league practitioner number is large and seed-aware significant for **all six** knowing models: +8 to +25 points of exact score at 7–14B, +38 at 70B.
- It is larger than the League Two estimate for four of five smaller models, because a same-league pool the model does not know lowers its recall of that league's test matches. The 2024-25-trained arms sit 6–15 points below the League Two arms on the same test, and level with them with names hidden.
- So the review's "Adds is small and not significant for Mistral and Gemma-2" came from the League Two reference.
- Gemma-2's named-minus-hidden estimate (+13.8) now agrees with the same-league number (+19.3) better than with League Two (+3.9). Gemma-3's (+2.8 against +12.8) still disagrees.

**Against the predictions:**
1. **Knowledge:** right for Llama-3-8B, Gemma-2 and Gemma-3 (0.0%); wrong for Mistral (3.7% against under 2%).
2. **Within ±4 of League Two:** right only for Llama-3.1-8B. Wrong for four (Llama-3-8B, Mistral, Gemma-2, Gemma-3 sit 6–15 below).
3. **Same-league number:** in range for Llama-3.1-8B. Above the range for Llama-3-8B, Gemma-2 and Gemma-3. Mistral and Gemma-2 exclude zero, which I predicted they would not.
4. **Estimators agree within ±4:** wrong for four of five.
5. **Team-learning bound:** right (all six at most +3; all 90% intervals inside ±5).
6. **Winners:** wrong in part. Llama-3.1-8B is +12.4 (above +2 to +8), and three 7–14B models are significant; Mistral and Gemma-2 are as predicted.
7. **Names hidden within ±2:** right for four; wrong for Gemma-3 (−4.1) and the 70B (+4.6).

**Decision rule:**
- The paper's practitioner number becomes the **same-league estimate** with its seed-aware interval, set against the memory-free ceiling (12–14% exact).
- The estimators disagree for four models, so the League Two version is not reported as confirmed; it becomes the conservative lower estimate.
- The team-learning bound is under 5 for every model, so nothing is subtracted.

### B3. Least-known halves without out-of-grid matches (3 seeds, 2019-20 named)
- **Llama-3.1-8B:** least-known real–fake gap +15.0 (p 2e-9), against +12.7 with the old half. Best minus least +7.8 (p 0.011), against +10.2.
- **Llama-3-8B:** +20.0 (p 8e-12), against +19.5. Best minus least +7.8 (p 0.007), against +8.3.
- **Names hidden:** +1.3 and −0.8.
- **Prediction** (the least-known gap falls by 0–4 and stays significant): the direction is wrong (it rose by 2.3 and 0.5); it stays significant.
- **Reading:** the out-of-grid matches did not create the least-known half's gap; removing them leaves it as large or larger. The selection artefact is gone and the claim stands.

**Correction (coordinator, 10:42 pm ET Oct 27, from W's check):** item 3 above should read "above the range for four models": Llama-3-8B, Mistral (+8.1 against −2 to +5), Gemma-2 and Gemma-3. The paper uses the macro count, which is four. Also, the wider grid moves known shares by up to 2.0 points (Gemma-2, 2021-22 test: 25.0% to 27.0%), not the 1.0 counted from 2019-20 only.
