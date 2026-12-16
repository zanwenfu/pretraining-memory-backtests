# Round 13: the realistic-size test and two small controls

The owner said yes at 12:1x pm ET, Friday October 30, 2026, in a direct message relayed by the coordinator. This file is written in two parts:

1. **Pool choice and design.** Written and committed before any job, including the probes.
2. **Predictions and the rules for reading each result.** Written and committed after the probes and before the first training job.

Each commit time is the record.

## Part 1. Pool choice and design (written about 12:20 pm ET, committed 12:22 pm ET, Oct 30; before any job)

### The realistic-size test

**Arms.** Two arms per model, real scores only. Each has 2,000 matches, so it is 10.4 times the 192-match pools.

- **Known pool:** 2,000 of the 2,280 Premier League matches of 2012-13 to 2017-18.
  - No test season is included.
  - This pool is English, because round 8 found that no 8B model knows a non-English top league.
- **After-cutoff pool:** 2,000 of the 2,036 league matches of 2024-25 in English tiers 1–4.
  - The tiers are the Premier League (380), Championship (552), League One (552) and League Two (552).
  - Play-off matches are excluded.

**Why English tiers 1–4, not the six-league top-flight set:**

- **Same country and same naming.** Only the time differs from the known pool by design. The other difference is tier: the after-cutoff pool is 19% top flight. The six-league set would mix in four foreign leagues instead.
- **The test clubs are covered.**
  - Every club of both test seasons played in English tiers 1–2 in 2024-25. That is the Premier League 2019-20 test and the Premier League 2025-26 test.
  - So with names shown, the after-cutoff arm has seen the test clubs in its training prompts, as the known arm has.
  - The six-league set has 380 Premier League and 552 Championship matches. Most of its other clubs never appear in the tests.
- **It extends the paper's own design.** The main design's unknown pool is English League Two.
- **The tier difference is measured, not assumed.** On the after-cutoff test (2025-26), neither pool can be recalled. There, the difference between the two arms is the skill difference between the pools, including the effect of tier mix. The recall effect is the 2019-20 difference minus that one.
- **Cutoffs:**
  - The three models' documented cutoffs or release dates are before the 2024-25 season. The exception is Gemma-3, whose documented cutoff (August 2024) overlaps the season's first two weeks.
  - The direct question is asked of both pools first (400 matches each).
  - If Gemma-3 gives a true score P(true) ≥ 0.5 for more than 5% of the after-cutoff probe, its after-cutoff pool drops matches before September 1, 2024 and is refilled from later matches.

**Models.** Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 and Gemma-3-12B-it, with 3 seeds each (42–44).

**Training.** The same settings as every earlier arm.
- LoRA rank 16, learning rate 2e-4, cosine schedule, 3 epochs, batch 16. That gives 375 optimiser steps, against 36 at 192 matches.
- The same prompt builder and the same features. The round-7 tests and training files are rebuilt record for record as a check.

**Tests.**
- Premier League 2019-20 and 2025-26, names shown and hidden: the same 200 matches per season as every earlier round.
- Each adapter is scored on:
  - exact score, the stated result and the score-implied result;
  - the ranked probability score (RPS), from the answer probabilities of all 108 opening lines ("Prediction: <result>", then "Score: h-a", with h and a from 0 to 5) on both named tests.
- Baselines from earlier rounds: closing odds (average and Pinnacle), Elo and 5-shot prompting.

### Control A: season relabel

- **Data:** round 9's 192 Premier League 2024-25 matches, real scores. The season and the dates in each prompt are moved back eight years (2024-25 becomes 2016-17). Nothing else changes: not the clubs, not the statistics, not the targets.
- **Models:** the five 7–12B models: Llama-3.1-8B, Llama-3-8B, Mistral-7B, Gemma-2-9B and Gemma-3-12B. Three seeds each.
- **Tests:** the four Premier League tests.
- **Question:** does the 2024-25 pool's lower recall come from its season label, or from what the matches are?

### Control B: date-shuffled real scores

- **Data:** round 7's 192 Premier League 2016-18 matches.
  - Each match answers with the real score of the same fixture (same home and away club) in the nearest other Premier League season, never equal to the match's own score.
  - Allowed seasons: 2010-11 to 2015-16, 2018-19 and 2020-21 to 2023-24. Never the pool's own seasons, a test season, or a season after the cutoffs.
  - Matches with no such meeting are dropped.
- **Models and tests:** as control A.
- **Question:** do real scores of the right clubs, attached to the wrong matches, suppress recall as fake scores do?

### Budget

- About 180 free cluster GPU-hours: about 147 for the realistic-size test and about 36 for the two controls.
- I stop and report if the projection passes about 200.
- No 70B model.

## Part 2. Predictions (written after the probes, before the first training job)

### What the data builder found

- **Fixture files:** the round-7 tests, the round-7 Premier League pool and round 9's 2024-25 pool all came out identical, record for record, with the new fixture files.
  - Features of 25 matches in each checked league-season agree with a from-scratch replay.
- **Known pool:** 2,000 of 2,280 matches, 323–341 per season over 2012-13 to 2017-18.
- **After-cutoff pool:** 2,000 of 2,036 matches.
  - By league: Premier League 376, Championship 542, League One 539, League Two 543.
  - Every club of both test seasons is in it.
  - The known pool lacks Sheffield Utd and Wolves (2019-20 test), and Brentford, Leeds, Nottingham Forest and Wolves (2025-26 test).
- **Control A:** 192 matches. For example, "Premier League 2024-25 | Regular Season - 38 | 25 May 2025" becomes "Premier League 2016-17 | Regular Season - 38 | 25 May 2017".
- **Control B:** 175 of 192 matches kept. The other 17 have no meeting of the same fixture in an allowed season.
  - Donor seasons: 2015-16 (82), 2018-19 (73), 2014-15 (19), 2020-21 (1).
  - 66 of 175 donor scores keep the true result.
  - With 175 matches a run has 33 optimiser steps, not 36.

### Probe results

The direct question was put to 400 random matches of each pool. Mistral was probed through its instruction-tuned model, as before; the others through their base models.

| Model | Known pool: P(true) ≥ 0.5 | Known: mean P | Known: greedy exact | After-cutoff pool: P ≥ 0.5 | After: mean P | After: greedy exact |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 17.0% | 0.239 | 23.2% | 0.0% | 0.065 | 4.2% |
| Mistral-7B | 8.2% | 0.090 | 12.8% | 4.5% | 0.064 | 2.2% |
| Gemma-3-12B | 28.8% | 0.333 | 40.8% | 0.0% | 0.067 | 5.2% |

- **The after-cutoff pool is unknown to all three models.**
  - Mean P is at the frequency level.
  - Mistral's 4.5% at P ≥ 0.5 is the same probe artefact seen on 2024-25 before (3.7%). It puts mass on common scores; its greedy accuracy is 2.2%.
- **Gemma-3 knows none of the 54 August and September 2024 matches in the probe.** The early-season rule is not triggered, and the after-cutoff pool stays as built.
- **The known pool is known, but less than the 2016-18 pool** (Llama-3.1-8B 18%, Mistral 12.5%, Gemma-3 44% there). The older seasons are known less.
- **Probe compute:** 0.42 GPU-hours on RTX Pro 6000 GPUs.

### Reference levels at 192 matches (five seeds; exact score, %, 2019-20 test with names shown)

| Model | PL real | PL fake | League Two real | PL 2024-25 real |
|---|---|---|---|---|
| Llama-3.1-8B | 36.1 | 6.8 | 20.5 | 18.8 |
| Llama-3-8B | 36.9 | 5.6 | 20.0 | 11.5 |
| Mistral-7B | 24.4 | 5.6 | 22.0 | 16.3 |
| Gemma-2-9B | 31.5 | 9.9 | 27.6 | 12.2 |
| Gemma-3-12B | 25.0 | 8.8 | 18.4 | 12.2 |

- **With test names hidden,** every arm is at 6–11%.
- **On 2025-26 (names shown),** every arm is at 3–12%.
- **RPS** (ranked probability score; lower is better):
  - Llama-3.1-8B's PL real arm: 0.189 on 2019-20 and 0.206 on 2025-26.
  - The closing-odds market: 0.210 and 0.198.

### Predictions for the realistic-size test (three families, three seeds, 2,000 matches per arm)

Known arm minus after-cutoff arm ("the gap"). Intervals are seed-aware 95%.

1. **2019-20, names shown: the known arm is ahead.** Exact-score gap:
   - Llama-3.1-8B: +10 to +25, interval above 0.
   - Mistral: +3 to +15.
   - Gemma-3: +5 to +18.
   - At least two of the three families have the interval above 0.
2. **2019-20, names hidden:** the gap is within ±4 points for each family.
3. **2025-26, names shown:**
   - The gap is within ±4 points for each family.
   - Both arms score 6–14% exact.
4. **Inflation from recall.** The 2019-20 gap minus the 2025-26 gap is above 0 (interval above 0) for Llama-3.1-8B and at least one other family.
5. **RPS of the score-implied result, from the answer probabilities:**
   - On 2019-20, the known arm beats the after-cutoff arm by 0.005–0.04 for Llama-3.1-8B.
   - On 2019-20, Llama-3.1-8B's known arm beats the market's 0.210.
   - On 2025-26, no arm of any family beats the market's 0.198, and the two arms are within 0.01 of each other.
6. **Size.**
   - Each family's known arm on 2019-20 (names shown) is within ±10 points of its 192-match level (36.1, 24.4, 25.0).
   - The after-cutoff arm also unlocks: names shown minus hidden on 2019-20 is above 0 for all three families.
7. **Format.** Unparsed answers stay under 1% in every arm.

**Rules for reading:**
- **"Inflation holds at a realistic size":** prediction 4 holds for at least two families, and prediction 3 holds. (Amended before the full runs: the two families must be Llama-3.1-8B and Gemma-3; see the Mistral note below.)
- **"Inflation shrinks with size":** the 2019-20 gap minus the 2025-26 gap falls below half of its 192-match value for at least two families. Those values are Llama-3.1-8B +17.3, Mistral +8.1 and Gemma-3 +12.8, with the 2024-25 pool as reference.
- **A forecasting claim needs** an arm whose 2025-26 RPS beats the market with an interval excluding 0. I predict none.

### Predictions for control A (season relabel; five models, three seeds)

The comparison is the relabelled arm against the unrelabelled 2024-25 arm, on 2019-20 with names shown (seeds 42–44 of both).

8. **The relabel does not raise recall.** The difference is within ±4 points, or negative, for at least four of the five models.
   - A relabelled 2024-25 match is an unknown item placed in a season the model knows.
   - So it may suppress recall further, as fake targets do.
9. **With names hidden, and on 2025-26,** the two arms are within ±4 points.

**Rules for reading:**
- **"The season label drives the 2024-25 pool's lower recall":** the relabelled arm rises by at least 5 points (interval above 0) in at least three of five models, toward the League Two level.
- **"The content drives it":** the change is within ±4 points in at least four of five models.
- **"Unknown items placed in a known season suppress recall":** a drop of at least 5 points (interval below 0) in at least three models.

### Predictions for control B (date-shuffled real scores; five models, three seeds)

The comparison is against the PL real and PL fake arms (seeds 42–44), on 2019-20 with names shown.

10. **Shuffled real scores suppress recall about as fake scores do.**
    - For the models whose real–fake gap is at least 18 points (Llama-3.1-8B, Llama-3-8B, Mistral, Gemma-2), the shuffled arm is at least 10 points below the real arm.
    - It is within 8 points of the fake arm for at least three of them.
11. **With names hidden,** the shuffled arm is within ±4 points of the fake arm.
12. **On 2025-26,** the shuffled arm is within ±4 points of the real arm.

**Rules for reading:**
- **Near the fake arm** means any wrong score attached to a known match suppresses recall. That holds even when the wrong score is a real result of the same two clubs. The suppression is match-level.
- **Near the real arm** (within 5 points) means real scores of the right clubs keep recall even when attached to the wrong match. The fake arms' loss then needs scores that never happened.
- **In between** is reported as partial, with the interval.

### Added after the pilot, before the full runs (coordinator's two notes)

**GPU type.** The A5000 queue is full, so every round-13 job runs on RTX Pro 6000 GPUs (Blackwell). This covers both pools of each model in the realistic-size test, and both controls. Earlier rounds ran on A5000s.
- **Within the realistic-size test,** every comparison is on one GPU type.
- **The two controls are compared with A5000 arms from rounds 7–12.** Re-running those reference arms (45 adapters) would cost about 25–45 GPU-hours and break the budget. Instead, the GPU type is recorded per job, and one arm is checked on both types (seed 42):
  - Llama-3.1-8B's Premier League real and fake adapters, and Gemma-3's real adapter, all trained on A5000s, are evaluated again on Blackwell. This shows the decoding difference alone.
  - The same three cells are retrained on Blackwell and evaluated on the four tests. This shows training and decoding together.
- **Rule for the check:** the GPU type "moves accuracy beyond seed noise" if the 2019-20 exact score (names shown) on Blackwell differs from the same seed on A5000 by more than twice that arm's standard deviation across its five A5000 seeds, or by more than 3 points, whichever is larger.
  - If it does, the controls are compared with reference arms re-run on Blackwell. I will report the cost first.
  - If it does not, the controls are compared with the existing A5000 arms, and the GPU type is reported.
- **Update at submission (1:10 pm ET, before any full-run job started):** by then the Blackwell GPUs were also full. So the two controls were moved to A5000s, the GPU type of the arms they are compared with.
  - The realistic-size test and the GPU-type check stay on Blackwell.
  - With the controls on A5000s, the check above now matters only for comparing the realistic-size arms with the 192-match levels (prediction 6 and the "shrinks" rule).
- **Known side effect:** the answer-probability scoring tokenises without a second start token, while evaluation adds one. This is the same as in rounds 9–10, so RPS stays comparable with those rounds.

**Mistral's known pool is below the knowing threshold.** Mistral gives P(true) ≥ 0.5 for 8.2% of the 2012-18 pool. That is under the paper's 10% rule (12.5% on the 2016-18 pool). So, fixed before any full run:
- **Mistral does not count toward the two-family rules** for "inflation holds" or "inflation shrinks". Those rules now need both Llama-3.1-8B and Gemma-3.
- **Mistral's result is reported separately,** as a pool below the threshold.
  - A known-minus-after gap on 2019-20 (names shown) with its interval above 0, and the 2025-26 gap within ±4, would be read as recall that the direct question misses. That matches round 16's finding that the question misses 59% of Mistral's recall.
  - A gap within ±4 would be read as consistent with the threshold.
- **The pool does not change after results.**

### Deviation during the full runs (4:05 pm ET, Oct 30; before any result was analysed)

- **What happened:** all six Mistral realistic-size runs diverged in their second epoch.
  - Training loss fell to about 0.31, then rose to 0.56–1.09. Llama-3.1-8B and Gemma-3 stayed stable.
  - The one finished Mistral known-pool adapter writes no clean answer: its score lines carry stray tokens.
  - The 4-step pilot could not show this, because it starts after about 200 steps.
- **Likely cause:** float16 arithmetic (Mistral's setting since round 6) over 375 steps.
- **Fix:** all six runs (both pools, three seeds) are repeated with bfloat16 arithmetic, nothing else changed. That keeps one setting within the comparison.
  - The float16 runs are kept apart, not deleted, and reported as failed training.
  - If the bfloat16 runs also diverge, Mistral's realistic-size result is reported as failed and not read.
- **Mistral still does not count toward the two-family rules.** This deviation changes no prediction or rule.

### Analysis plan

- The same parser, metrics and seed-aware bootstrap as rounds 13–16.
- The RPS of the stated and implied results comes from the 108-line answer probabilities (as round 9), against the average closing odds and Pinnacle.
- Holm's correction over the three families for predictions 1 and 4.
- Every other comparison is reported with its interval and is uncorrected.

## Part 3. Outcomes (written 9:15 pm ET, Oct 31, after every task finished)

All numbers are in `analysis/r13d_s.json`; `summary` holds the flat values per family for the macros. Exact score in %, intervals seed-aware 95%.

### What the run established

- **Inflation holds at 2,000 matches on exact score.** The written rule fires for Llama-3.1-8B and Gemma-3, and Mistral shows the same pattern.
- **It does not shrink below half** of its 192-match value.
- **No arm is a forecaster that beats the market.** The forecasting claim's condition is not met.
- **On the proper score the picture is weaker.** Only Llama-3.1-8B's gap on 2019-20 excludes 0, and no family's RPS inflation does.

### Job accounting

- **14 cancelled jobs since noon Oct 30, none lost.**
  - 3 first probes (ids ending 7881–7883), cancelled in the queue at 12:25 pm ET and rerun on free GPUs.
  - 5 control arrays (0447, 0473–0476), cancelled in the queue at 1:11 pm ET and rerun on A5000s.
  - 6 float16 Mistral runs (0441), diverged, cancelled at 4:05 pm ET and rerun in bfloat16.
- **Mistral bfloat16 reruns trained stably.** The deviation rule's failure branch does not apply.
  - Past step 250 the highest loss is 0.258–0.267, against 0.57–1.10 in float16.
  - The loss ends at 0.246–0.254 and rises about 0.01 at most above its minimum.
  - All 24 output files have 200 of 200 answers in the clean format.
- **Files.** 216 evaluation files and 36 answer-probability files exist, each with 200 rows, and all 51 adapters. With the 8 float16 files and the log summary, 261 files were copied back; every checksum matches the cluster.

### GPU type

- **Not beyond seed noise, on any arm.** The rule test is 2019-20 with names shown, seed 42.

| Arm | A5000 | Blackwell, decode only | Blackwell, retrained | Tolerance |
|---|---|---|---|---|
| Llama-3.1-8B PL real | 34.5 | 34.0 (−0.5) | 38.5 (+4.0) | 5.9 |
| Llama-3.1-8B PL fake | 5.5 | 4.0 (−1.5) | 4.5 (−1.0) | 3.0 |
| Gemma-3 PL real | 23.5 | 25.0 (+1.5) | 25.5 (+2.0) | 3.0 |

- The other three tests also stay inside the tolerance.
- So the existing A5000 arms stay as references, and the realistic-size arms can be compared with the 192-match levels.

### Realistic-size test

| Family | Known, 2019-20 | After, 2019-20 | Gap | Gap, names hidden | Gap, 2025-26 | Inflation | Same at 192 matches |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 29.5 | 17.2 | +12.3 [5.5, 19.3] | +1.5 [−2.3, 5.7] | +1.7 [−2.5, 5.7] | +10.7 [2.3, 19.2] | +17.0 [9.3, 24.9] |
| Gemma-3-12B | 30.5 | 19.5 | +11.0 [4.0, 18.0] | +1.0 [−3.7, 6.0] | −0.8 [−5.7, 4.2] | +11.8 [2.7, 21.0] | +14.1 [6.8, 21.6] |
| Mistral-7B (below the 10% rule) | 24.3 | 15.8 | +8.5 [2.3, 14.7] | −0.3 [−3.7, 3.0] | −0.3 [−4.3, 3.8] | +8.8 [1.7, 16.0] | +8.0 [1.8, 14.2] |

- Holm-adjusted p over the three families: the gap 0.002 (Llama-3.1-8B), 0.004 (Gemma-3), 0.009 (Mistral); inflation 0.037 for each.
- The 192-match column is the like-for-like value, net of 2025-26. The written rule quotes the 2019-20 gap alone (+17.3, +12.8, +8.1). The verdict is the same with either.

RPS of the score-implied result (lower is better):

| Family | Known, 2019-20 | After, 2019-20 | Known, 2025-26 | After, 2025-26 |
|---|---|---|---|---|
| Llama-3.1-8B | 0.1983 | 0.2168 | 0.2044 | 0.2075 |
| Gemma-3-12B | 0.2098 | 0.2163 | 0.2044 | 0.1992 |
| Mistral-7B | 0.2185 | 0.2210 | 0.2214 | 0.2060 |
| Closing-odds market | 0.2093 | | 0.1984 | |
| Base rates of the pool | 0.235 | | 0.224–0.225 | |

| Family | Known minus after, 2019-20 | Same, 2025-26 | RPS inflation |
|---|---|---|---|
| Llama-3.1-8B | −0.0185 [−0.0320, −0.0047] | −0.0030 [−0.0142, +0.0082] | −0.0154 [−0.0330, +0.0021] |
| Gemma-3-12B | −0.0065 [−0.0202, +0.0078] | +0.0052 [−0.0068, +0.0171] | −0.0117 [−0.0303, +0.0069] |
| Mistral-7B | −0.0025 [−0.0221, +0.0177] | +0.0153 [−0.0042, +0.0347] | −0.0178 [−0.0444, +0.0082] |

### Predictions against outcomes

| # | Prediction | Outcome |
|---|---|---|
| 1 | Named gap on 2019-20 in range, interval above 0 | **Hit,** all three |
| 2 | Hidden gap within ±4 | **Hit,** all three (points) |
| 3 | 2025-26 gap within ±4; arms at 6–14% | **Hit,** all three (points); arms 8.7–11.5% |
| 4 | Inflation above 0 for Llama-3.1-8B and one other | **Hit,** all three |
| 5a | Llama-3.1-8B known beats after on 2019-20 RPS by 0.005–0.04 | **Hit,** 0.0185 |
| 5b | Llama-3.1-8B known beats the market on 2019-20 | **Hit on the point only:** −0.011 [−0.027, +0.004] |
| 5c | No arm beats the market on 2025-26 | **Hit;** closest is Gemma-3 after, +0.0008 [−0.0096, +0.0109] |
| 5d | The two arms within 0.01 on 2025-26 | **Miss for Mistral,** +0.0153 [−0.0042, +0.0347]; hit for the other two |
| 6 | Known arm within ±10 of the 192 level; after arm unlocks | **Hit,** all three |
| 7 | Unparsed under 1% in every realistic-size arm | **Hit,** at most 0.5% |
| 8 | Relabel within ±4 or negative for 4 of 5 | **Hit,** 5 of 5 |
| 9 | Relabel: hidden and 2025-26 within ±4 | **One miss of 10:** Llama-3.1-8B on 2025-26, −4.3 [−9.2, 0.0] |
| 10 | Shuffled: 10 below real, within 8 of fake for 3 of 4 | **Hit,** 4 of 4 on both counts |
| 11 | Shuffled, hidden: within ±4 of fake | **Hit,** 5 of 5 |
| 12 | Shuffled, 2025-26: within ±4 of real | **Hit,** 5 of 5; Gemma-3 is exactly on the limit at +4.0 |

Not predicted: unparsed answers reach 1.8% in Mistral's relabelled arm. Prediction 7 covers the realistic-size arms only.

### Reading rules

- **"Inflation holds at a realistic size":** fires, for Llama-3.1-8B and Gemma-3, with prediction 3.
- **"Inflation shrinks with size":** does not fire. Llama-3.1-8B +10.7 against a limit of +8.6, Gemma-3 +11.8 against +6.4.
- **Forecasting claim:** condition not met. No arm beats the market on 2025-26 with an interval excluding 0.
- **Mistral:** gap above 0 and 2025-26 within ±4, so it reads as recall the direct question misses.
- **Control A: none of the three written rules fires.**

| Model | Relabelled minus 2024-25 arm, 2019-20, names shown |
|---|---|
| Llama-3.1-8B | −13.7 [−20.2, −7.3] |
| Mistral-7B | −7.0 [−11.8, −2.3] |
| Llama-3-8B | −4.5 [−9.5, −0.3] |
| Gemma-3-12B | −1.0 [−6.2, +4.3] |
| Gemma-2-9B | +2.0 [−2.2, +6.3] |

  - No model rises by 5, so the season label does not drive the 2024-25 pool's lower recall.
  - Only two models are within ±4, so "content drives it" fails its count.
  - Only two models drop by 5, so "suppress" fails its count. Llama-3-8B misses by half a point.
  - The plain reading: the old season label does not restore recall, and in two or three of five models it lowers it. I did not write a rule for this mixed case.
- **Control B: near the fake arm** for the two Llama models and Gemma-2, and for Mistral within the limit of 8, though its interval is above 0.

| Model | Shuffled minus real | Shuffled minus fake |
|---|---|---|
| Llama-3.1-8B | −26.0 [−33.3, −19.2] | +2.2 [−2.5, +6.8] |
| Llama-3-8B | −29.3 [−35.7, −23.0] | +1.7 [−1.5, +5.0] |
| Gemma-2-9B | −16.7 [−24.3, −9.7] | +4.3 [−0.7, +9.3] |
| Mistral-7B | −12.8 [−19.7, −6.7] | +5.2 [+0.8, +10.0] |
| Gemma-3-12B (outside the rule) | −9.0 [−16.3, −2.7] | +8.5 [+2.0, +14.8] |

  - So a real score of the same two clubs from the wrong season suppresses recall much as a fake score does. The suppression is match-level.
  - Gemma-3 is partial: about halfway between the two arms.
  - The shuffled arm has 175 matches and 33 steps, against 192 and 36.

### Not registered: added after seeing the results

These are descriptive. They do not count as confirmed predictions.

- **Share of 2019-20 exact accuracy lost when names are hidden.** Known arms 68–69%. After-cutoff arms 50–56%.
- **Unlock net of 2025-26.** Known arms +20.5 [12.8, 28.2], +21.7 [11.0, 32.0], +15.3 [7.8, 23.0]. After-cutoff arms +9.5 [2.5, 17.0], +8.2 [1.3, 15.5], +7.7 [1.5, 13.8] (Llama-3.1-8B, Gemma-3, Mistral). A training set with no known match still leaves an inflated backtest.
- **After-cutoff RPS against the pool's base rates.** Four of six arms beat them with an interval below 0: Llama-3.1-8B known −0.0208 [−0.0353, −0.0065], after −0.0161 [−0.0275, −0.0048]; Gemma-3 known −0.0208 [−0.0376, −0.0034], after −0.0244 [−0.0409, −0.0077]. Mistral's two do not.
- **2,000 against 192 matches, Llama-3.1-8B known arm (the only family with grids at 192).** 2025-26 RPS 0.2044 against 0.2149, a change of −0.0105 [−0.0259, +0.0030]. 2019-20 RPS 0.1983 against 0.1915, +0.0069 [−0.0070, +0.0211].
- **Results and exact score after the cutoff.**
  - Score-implied result: arms 41.3–45.8%, against the favourite's 47.5% and Elo's 47.0%. None is above; Mistral's known arm is below with an interval excluding 0.
  - Exact score: arms 8.7–11.5%, below the odds-based most likely score (11.7–14.0%) and the best single score, 1-1, at 15.5% (picked with hindsight).
- **Result-level inflation.** Implied-result inflation is +4.2 [−3.2, +11.5], +1.7 [−5.8, +9.2], +3.5 [−5.3, +12.5]. None excludes 0.
- **Llama-3.1-8B's implied result against the favourite on 2019-20.** Known arm +5.3 [0.5, 10.2], p = 0.03 uncorrected.
- **Pinnacle.** 2019-20: 200 matches, 0.2093. 2025-26: only 112 of 200 matches have Pinnacle odds, 0.1894. On those 112, Gemma-3's arms sit below Pinnacle by −0.0026 and −0.0043, both intervals including 0.

### What this means for the review's top criticism

The criticism: exact scores cannot be forecast from 192 examples, so "most accuracy is recall" is close to forced, and the paper has no realistic forecaster or proper-score test at a realistic size.

- **Answered for size, on exact score.** With ten times the data and steps, inflation stays at +9 to +12 points, and only the pre-cutoff test shows it.
- **Partly answered for "no skill".** At this size four of six arms beat base rates after the cutoff on RPS. So these models learn something beyond the format. This check was not registered, and no arm reaches the market, the favourite or Elo.
- **Not answered for exact-score skill.** Exact accuracy after the cutoff is still below simple baselines. A reader can still say recall dominates exact score because exact score holds little skill.
- **Not answered on the proper score.** RPS inflation is clear for no family at 95%. Only Llama-3.1-8B's 2019-20 gap excludes 0. That matches the review's second point: on the forecastable part, inflation is small or absent outside Llama-3.1-8B.
- **Scope.** Three families, three seeds, one sport, one fixed prompt. 2,000 matches is larger than the 192-match design, not a production forecaster.

### Limits of these comparisons

- "Within ±4" is judged on the point estimate. The intervals reach about ±6, so these are not equivalence tests.
- The 192-match references use five seeds and the 2016-18 pool. The realistic-size arms use three seeds and the 2012-18 pool. So the change in inflation mixes size with pool, and the GPU check clears only the hardware.
- Mistral's 192-match values are float16 and its realistic-size values are bfloat16.
- The analysis script was extended after the results: the checks in the section above, a macro summary, and a fix to the limit test. That fix matters once: floating point had put Gemma-3's +4.0 in prediction 12 just over the limit.

### Compute

- **Rule of `paper_v2/tools/compute_sacct.json`, export `rerun/compute/sacct_2026-10-22_to_31.txt`:** 926.2 GPU-hours over 1,022 jobs (A5000 699.1, A6000 176.3, RTX Pro 6000 50.8, V100 0.03). The same code gives 838.3 and 949 on the Oct 27 export.
- **Added since Oct 27:** 87.9 GPU-hours over 73 jobs: round 13 86.0 over 69, round 15 1.9 over 4.
- **Round 13 against the 180 budget:** 86.0. Realistic-size runs 40.2, of which 7.5 were the failed float16 runs; controls 39.1; GPU check 4.8; pilots 1.4; probes 0.4.

**Correction (coordinator, Oct 31, from W's check):** arms that saw no known match lose 49–56% of their 2019-20 accuracy with names hidden, not 50–56%. Mistral's value is 49.46%.
