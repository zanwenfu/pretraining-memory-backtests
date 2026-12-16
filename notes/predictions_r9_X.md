# Round 9, fork X: a second domain (probe first). Predictions before any probe job

Written 3:45 pm ET, Sunday October 25, 2026. No probe or training job has run.

## Why
The independent review (notes/review_independent_oct25.md) lists "one domain (football)" as a top gap. The 2×2 needs a domain where, *before* the model's cutoff, one stratum of events is clearly known closed-book and another is at chance.

## Candidates and data terms (checked 3:40 pm ET)
- **NFL games** (nflverse-data, `schedules/games.csv`, GitHub release):
  - Repository licence: CC-BY-4.0, read from the GitHub API.
  - Seasons 1999–2026, with scores, kickoff date, stadium, and closing spread and moneylines. The lines give a bookmaker baseline.
- **Tennis** (Jeff Sackmann's ATP/WTA match files):
  - The upstream GitHub repository returns 404 today.
  - A mirror on Hugging Face (`Aneeshers/tennis-sackmann-archive`, last modified Jun 25, 2026) redistributes it under its original licence, CC BY-NC-SA 4.0: attribution, non-commercial, share-alike. Research use fits.
  - Years 2000–2026: ATP and WTA tour, ATP qualifying and Challengers, ATP Futures, WTA ITF.
- **US CPI** (FRED series CPIAUCNS, from the BLS):
  - The BLS data are public domain, and the non-seasonally-adjusted CPI is never revised, so year-over-year inflation to 0.1 is a fixed answer.
  - Weak fit expected. Smooth series let era knowledge guess values, so there may be no stratum at chance before the cutoff.

## Probe design
- **Models:** pretrained Llama-3.1-8B and Meta-Llama-3-8B, plain style with one worked example from outside the sets, greedy.
- **Likelihood probe:** the teacher-forced log-probability of the true answer against 19 distractors drawn from the same stratum's answers. It reports the true answer's rank percentile (chance 0.5) and top-1 rate (chance 5%).
- **Strata,** about 100 items each, plus a floor of 50 after Dec 2023:
  - **NFL:**
    - famous: Super Bowls and playoff games, seasons 2010–2021;
    - obscure: regular-season afternoon games (not prime time), weeks 1–17, seasons 2010–2021;
    - floor: 2024 season.
  - **Tennis:**
    - famous: Grand Slam quarter-finals to finals, ATP and WTA, 2005–2022;
    - obscure: ATP Challenger first-round matches, 2010–2022;
    - floor: 2024 Slam late rounds and Challengers.
  - **CPI:**
    - "famous" months: 2008 and 2021–22;
    - ordinary months: 2003–07 and 2010–19;
    - floor: 2024–25.
- **Scoring:**
  - **NFL:** exact final score, home first.
  - **Tennis:** exact set scores in order, tiebreak points ignored.
  - **CPI:** year-over-year to 0.1.
  - **Constant:** the most common answer in the stratum.

## Predictions (pretrained Llama-3.1-8B; Meta-Llama-3-8B similar or a little higher)
- **NFL:**
  - famous 25–50% exact (Super Bowls higher, about 60%);
  - obscure 3–15%. Wikipedia team-season pages list every score, so some knowledge is likely;
  - constant about 2%; floor 0–3%.
- **Tennis:**
  - famous Slam late rounds 15–35%;
  - Challenger first round at constant (3–6%);
  - floor at constant.
- **CPI:**
  - famous months 40–70%;
  - ordinary months 20–40%, through era knowledge;
  - floor 5–20%.
- **Qualifies:**
  - The rule: known stratum ≥ 3× its constant and ≥ 15 points above it, *and* the unknown stratum within 3 points of its constant, with a likelihood percentile within 0.45–0.60.
  - My probabilities: NFL 45%, tennis 55%, CPI 10%; at least one domain 70%.
- **If NFL's obscure stratum is partly known:** I would look for a less-covered stratum (for example preseason games) before giving up on NFL.

## If a domain qualifies (2×2)
- **Inputs:** information from before each event only. For NFL: Elo from earlier games, season record, points for and against, rest days and venue. For tennis: Elo and ranking from earlier matches, surface, round and head-to-head.
- **Cells:** known/unknown training items × real/fake targets, on Llama-3.1-8B-Instruct and Meta-Llama-3-8B-Instruct, 3 seeds. Training size as large as the known stratum allows (target 192, at least 96).
- **Tests:**
  - known stratum, a later season before the cutoff;
  - unknown stratum, same season;
  - after the cutoff;
  - named and masked.
- **Prediction:** the real-minus-fake twin is large on known items (≥ 10 points exact) and near 0 on unknown items, as in football. Probability 60% given a qualifying domain.

## Outcomes (probes graded 4:23 pm ET, Oct 25; numbers in analysis/r9_x.json)
Changes made after the pilot, before the full probes:
- Tennis distractors are now drawn from answers of the same tour, level and number of sets. In the pilot, mixed formats let the likelihood probe pick the true answer from its length alone.
- Unfinished tennis scores (retirements written without "RET") are dropped.

| Set (n) | Constant | L3.1-8B exact | L3.1-8B top-1 / pct | L3-8B exact | L3-8B top-1 / pct |
|---|---|---|---|---|---|
| NFL playoffs 2010–21 (100) | 2 | 47 | 91 / 0.99 | 51 | 94 / 1.00 |
| NFL regular season, 1 pm games, 2010–21 (100) | 3 | 23 | 73 / 0.94 | 26 | 87 / 0.98 |
| NFL 2024 season, floor (50) | 1 | 0 | 3 / 0.62 | 0 | 5 / 0.61 |
| Tennis Slam QF–F 2005–22 (100) | 3 | 10 | 40 / 0.85 | 8 | 47 / 0.87 |
| Tennis Challenger R32 2010–22 (100) | 7 | 0 | 14 / 0.71 | 0 | 11 / 0.71 |
| Tennis 2024 floor (50) | 2 | 0 | 4 / 0.62 | 0 | 7 / 0.63 |
| CPI 2008–09 and 2021–22 (48) | 4 | 20 | 33 / 0.93 | 26 | 35 / 0.96 |
| CPI ordinary months (100) | 8 | 29 | 60 / 0.93 | 24 | 56 / 0.93 |
| CPI 2024–26 floor (32) | 5 | 3 | 5 / 0.86 | 3 | 5 / 0.84 |

"Exact" is greedy exact. "Top-1" counts how often the true answer ranks first among 20 candidates (chance 5%). "pct" is its mean rank percentile. The floors show that format bias puts chance at about 0.62, not 0.5.

**Against the predictions:**
- **NFL:**
  - Famous: 47–51%. **Right** (predicted 25–50%).
  - Obscure: 23–26%. **Wrong**; predicted 3–15%. Even 1 pm regular-season games are well known.
  - Floor: 0. Right.
- **Tennis:**
  - Famous: 8–10% greedy. **Wrong**; predicted 15–35%. The likelihood probe still shows clear knowledge (top-1 40–47%).
  - Challenger: greedy 0 (constant 7). Likelihood top-1 11–14% and percentile 0.71, against floors of 4–7/50 and 0.62. **Near chance, but slightly above the floor.**
- **CPI:** ordinary months 24–29% (predicted 20–40%), well above constant. **Right:** no chance-level stratum before the cutoff.
- **Qualification under the rule written in advance:**
  - **No domain qualifies.**
  - NFL has no unknown stratum before the cutoff; even obscure games are known.
  - Tennis's known stratum misses the 15-point greedy margin (8–10% against 3%).
  - CPI has no unknown stratum.
  - The predicted chance of "at least one qualifies" was 70%; the outcome is none.
- **Per the directive, no 2×2 was run.**

**What would work, for the parent to decide:**
- **NFL with an unknown pool after the cutoff:**
  - Known training pool: 2010–2019 regular season (strongly known).
  - Unknown pool: 2024 season (floor level for both models).
  - Tests:
    - 2020–21 regular season (before the cutoff);
    - 2025 season (after the cutoff; 285 games, all finished);
    - names masked.
  - The data carry closing spreads and moneylines (4,363 games, 2010–2025), so a bookmaker baseline comes free.
  - This is the design the independent review recommends for football (an unknown pool after the cutoff, in the same league). It breaks only the "both before the cutoff" clause.
  - About 24 runs (2 models × 4 cells × 3 seeds).
- **Tennis as written:** weak greedy recall makes the known arm uncertain. It would test whether fine-tuning unlocks knowledge that shows only in likelihoods.

## NFL 2×2: predictions before any NFL training job (4:30 pm ET, Oct 25)
The coordinator approved the NFL option at about 4:25 pm ET. Nothing in this section has run yet.

**Design**
- **Known pool:** 192 regular-season games from 2010–19 that both pretrained models recall closed-book: greedy exact for both where possible, filled with games both rank first among 20 candidates. Chosen from a probe of about 1,200 sampled games.
- **Unknown pool:** 192 regular-season games from 2024 (floor level for both models).
- **Targets:** real scores, or fake scores that keep the winner, drawn from the pool's own scores with the same result.
- **Inputs:** only information from before each game, computed from earlier games:
  - an Elo rating that carries franchises across relocations;
  - this season's record, and points for and against per game;
  - the last three results and the home or away record;
  - days of rest (scheduled, so known beforehand).
  
  A brute-force recompute must agree on 50 games.
- **Tests:**
  - 200 regular-season games from 2020–21, named and masked;
  - 200 regular-season games from 2025 (after both cutoffs).
- **Baselines:** the closing-line favourite (and the implied probability from the moneylines), Elo, always-home, and 5-shot ICL.
- **Models and runs:** Llama-3.1-8B-Instruct and Meta-Llama-3-8B-Instruct, QLoRA as in football, 3 seeds, 4 cells.

**Predictions** (exact recall on 2020–21 named, mean of 3 seeds; a constant guess gets about 2–3%):
1. **Known-real:** 15–35%. The base models' greedy recall of ordinary 2010–21 games is 23–26%, and fine-tuning brings memory out.
2. **Known-fake:** 1–5%, the no-memory level.
3. **Unknown-real and unknown-fake:** 3–15%, and within 4 points of each other.
4. **Twins and interaction:**
   - known twin +10 to +30 (p < 0.01);
   - unknown twin within ±4;
   - interaction at least +8.
   - Probability that the interaction is at least +8 with p < 0.01: 65% for each model.
5. **Masked 2020–21:** every cell 1–5%.
6. **After the cutoff (2025):** exact recall 1–5% in every cell, and twins within ±4.
7. **Winner accuracy:**
   - closing-line favourite about 65% on 2020–21 and about 65% on 2025; Elo about 60%.
   - Before the cutoff, known-real beats the favourite on the score-implied winner by 0 to +10 points.
   - After the cutoff, every cell is below the favourite by 3 to 10 points.
8. **Era confound:** 2024 differs from 2010–19 by less than 2 points of mean total and less than 3 points of home-win rate. It will be measured and reported.

## NFL 2×2 outcomes (all 78 result files in; analysed 6:38 pm ET, Oct 25; numbers in analysis/r9_x_nfl.json)
**Change before training, after the pool probes:** picking known games by greedy hits gave a pool of 98% home wins, because greedy answers lean to a larger first number (85% of Llama-3.1's answers). The known pool is now 192 games that both models rank first among 20 candidates, matched to the unknown pool's mix of results (55.2% home wins in both). The 50-game recompute check passed.

**Base knowledge (pretrained models, greedy exact / ranked first):**

| Set | Llama-3.1-8B | Llama-3-8B |
|---|---|---|
| Known candidate pool | 327/1200, 939 | 313/1200, 1057 |
| 2024 pool | 0/272, 43 | 3/272, 51 |
| 2020–21 test | 56/200, 155 | 50/200, 178 |
| 2025 test | 0/200, 26 | 0/200, 36 |

**Exact recall, 2020–21 named, mean of 3 seeds (constant 2.0%):**

| Cell | Llama-3.1-8B-I | Llama-3-8B-I |
|---|---|---|
| known_real | 27.0 | 29.3 |
| known_fake | 0.2 | 0.5 |
| unknown_real | 12.0 | 5.0 |
| unknown_fake | 12.2 | 13.0 |
| ICL | 1.0 | 1.5 |
| Twin, known | +26.8 (p 1e-20) | +28.8 (p 3e-21) |
| Twin, unknown | −0.2 (p 1) | −8.0 (p 6e-7) |
| Interaction | +27.0 (CI 21.0–33.3, p 4e-18) | +36.8 (CI 29.3–44.8, p 6e-21) |

- **Masked 2020–21:** every cell 0.2–1.0%; interactions +0.7 and +0.2.
- **After the cutoff (2025):** every cell 0–0.7%; interactions −0.7 and −0.7.

**Winner accuracy against baselines** (stated result; score-implied in brackets):
- **Baselines:** favourite 65.0% (2020–21) and 67.0% (2025); market probability 66.0 and 67.0; Elo 63.5 and 65.5; always-home 51.0 and 51.0.
- **Before the cutoff:**
  - Known-real is below the favourite: score-implied −7.8 (p 0.04, Llama-3.1) and −4.7 (p 0.21, Llama-3).
  - Known-real and known-fake pick winners equally often (score-implied twins −0.3 and +3.5).
  - Memory shows in exact scores, not in winner accuracy.
- **After the cutoff:** known-real −11.3 (p 0.002) and −3.3 (p 0.32) against the favourite. No cell beats the favourite or Elo on any test.
- **Field disagreement** (stated result against the score's result) is high: 17–45% for Llama-3.1, 3–32% for Llama-3.

**Era check:**

| Seasons | Mean total | Home-win rate | Favourite won |
|---|---|---|---|
| 2010–19 | 45.3 | 56.5% | 66.4% |
| 2024 | 45.8 | 53.3% | 71.3% |
| 2020–21 | 47.7 | 50.6% | 64.8% |
| 2025 | 46.0 | 53.7% | 65.3% |

- The training pools have equal result mixes, but the favourite won 63.0% of the known pool's games and 72.4% of the unknown pool's: the 2024 games were more predictable.

**Against the predictions:**
1. Known-real 15–35: **right** (27.0, 29.3).
2. Known-fake 1–5: **slightly lower** (0.2, 0.5), at the masked level.
3. Unknown arms within 4 points of each other: **right for Llama-3.1** (12.0 and 12.2). **Wrong for Llama-3** (5.0 against 13.0).
4. Twins: known **right**; unknown **right for Llama-3.1, wrong for Llama-3** (−8.0). Interaction at least +8 with p < 0.01: **right for both**.
5. Masked 1–5: **right or lower** (0.2–1.0).
6. After the cutoff 1–5, twins within ±4: **right** (0–0.7).
7. Favourite about 65: **right**. Elo about 60: a bit higher (63.5, 65.5). Known-real beating the favourite before the cutoff by 0 to +10: **wrong** (−7.8, −4.7). Below the favourite after the cutoff by 3–10: **right for Llama-3, and Llama-3.1 a little beyond** (−11.3).
8. Era: mean total differs by under 2 (**right**, 0.5). Home-win rate differs by under 3: **just wrong** (3.2).
