# Round 10, fork S: two more seeds, a multiple-testing correction, and Pinnacle odds. Predictions before any job

Written 4:12 pm ET (commit time), Monday October 26, 2026. No round-10 S job has been written or submitted. The owner said "yes" to adding two more repeats to the headline experiments and correcting the main tests for multiple comparisons (Oct 26).

## What runs
- **Seeds 45 and 46** for the main 2×2 (known_real, known_fake, unknown_real, unknown_fake). Pools: Premier League 2016–18 and League Two 2016–18 (data/prompts_r7f2).
  - **Models:** Llama-3.1-8B-Instruct, Meta-Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.3, Gemma-2-9b-it and Gemma-3-12b-it, each with the settings its first three seeds used. Also Llama-3.1-70B-Instruct, plus its Premier League 2024–25 pool (post24_real and post24_fake, data/prompts_r9g).
  - **Tests:** the same six as before (four for the post24 cells, as fork G ran them). Evaluation is unchanged (eval_adapter.py, evaluation seed 42); training is seeded 45 or 46.
  - **Size:** 40 jobs on A5000 and 12 on A6000.
- **Pooling:** results pool with the existing 3 seeds into 5-seed estimates (analysis/r10_s.py). Per match, the seeds are summed. The sign-flip test runs on the per-match differences, with unequal seed counts scaled to integers. Bootstrap is over matches.

## The family of confirmatory tests for Holm–Bonferroni (fixed here, before any number is computed)
All tests are two-sided exact sign-flip tests on per-match differences, pooled over seeds. α = 0.05, with Holm over the whole family of 27 tests.

- **F1, interaction** (exact-score accuracy, EPL 2019-20 named test): (known_real − known_fake) − (unknown_real − unknown_fake), on the same test matches. 6 tests:
  - Llama-3.1-8B, Llama-3-8B, Mistral-7B, Gemma-2-9B and Gemma-3-12B, with League Two as the unknown pool (5 seeds);
  - Llama-3.1-70B, with the 2024–25 pool as the unknown pool (5 seeds).
- **F2, names-hidden comparison** (exact-score accuracy, EPL 2019-20 named test): known_real against knownmask_real (names hidden in training). Same 5 models as F1; knownmask stays at 3 seeds. 5 tests.
- **F3, after-cutoff placebo** (exact-score accuracy, EPL 2025-26 named test): known_real − known_fake. Same 6 models as F1. 6 tests. Here a rejection would mean leakage after the cutoff; a non-rejection is not evidence of no effect. The equivalence checks stay separate (TOST, ±5 points).
- **F4, headline backtest** (winner implied by the score line, against the closing-odds favourite on average odds): known_real.
  - Llama-3.1-70B: 2019-20 and 2025-26.
  - Llama-3.1-8B: 2019-20 and 2025-26.
  - 4 tests.
- **F5, replications** (existing p-values, 3 seeds, not rerun here): 6 tests.
  - NFL interaction for Llama-3.1-8B and Llama-3-8B;
  - GRPO interaction for Llama-3.1-8B;
  - result-only GRPO, known pool against unknown pool;
  - second-pair interaction (Premier League 2013–15 against the Championship) for Llama-3.1-8B and Llama-3-8B.

Not in the family (exploratory, reported uncorrected): the per-cell levels, the Elo comparisons, Pinnacle, the least-known split, the probe-unknown analyses and the probability scores.

## Predictions
1. **5-seed against 3-seed:** no headline exact-score accuracy, gap or interaction moves by more than 3 points.
   - Expected moves: 1–2 points on the 8B cells; up to about 3 points on the Gemma-3 known_fake and unknown cells, whose per-seed spread was the largest.
   - Chance that at least one F1 interaction moves by more than 3 points: 25%.
2. **Interactions stay significant.** All six F1 interactions keep p < 0.001 and survive Holm.
   - The 70B within-model interaction stays at +78 to +84.
3. **F2** (3-seed means of named minus names-hidden training, from the six-model table):
   - Llama-3.1-8B +11.7, Llama-3-8B +12.5 and Gemma-2 +13.3: these three survive Holm.
   - Mistral +2.8 and Gemma-3 +2.8: these do not.
4. **F3:** no placebo is significant after Holm. Before correction, at most one of the six has p < 0.05 (the earlier Llama-3.1-8B +2.5 had p 0.13).
5. **F4:** 70B before the cutoff survives (+34.7, p 2e-17). 70B after the cutoff is not significant. Llama-3.1-8B before the cutoff (+5.3, p 0.07) is not significant, and stays not significant after Holm; after the cutoff, also not significant.
6. **F5:** all six survive Holm; their p-values are 1e-10 or smaller, except result-only GRPO at 6e-14.
7. **Pinnacle closing odds:**
   - The favourite picks the same side as the average odds on at least 97% of matches, and its accuracy is within 1 point (50.5% and 47.5% with average odds).
   - Market RPS is 0.000–0.003 lower (sharper) than the average odds' 0.209 and 0.198.
   - Every paired comparison changes by at most 1.5 points, so the headline (+34.7 for 70B before the cutoff; no arm above +0.3 after it) is unchanged within 1.5 points.

## Pilot (4:14–4:25 pm ET, Oct 26)
- **What it checked:** one job per model (5 on A5000, the 70B on A6000).
  - Each job re-evaluated that model's existing seed-42 known_real adapter on the first 8 prompts of the 2019-20 named test, with the settings the round-10 jobs use.
  - It then trained on 16 matches for one epoch and answered 4 prompts.
- **Settings:** all six models gave the same raw answer as the saved seed-42 file on 8 of 8 prompts. That includes the Gemma switches and the 70B staging (2.4 minutes to copy 132 GB to the node). So seeds 45 and 46 use exactly the earlier settings.
- **Training path:** all six trained and answered. After one tiny epoch, some answers do not yet follow the format, as expected.
- **Full runs submitted at 4:25 pm ET:**
  - five arrays of 8 tasks (at most 4 running each);
  - one 70B array of 12 tasks (at most 6 running);
  - 26 GPUs at most.

## Outcomes (all 52 tasks completed by 2:09 am ET, Oct 27; analysis/r10_s.py, analysis/r10_s.json)
No task failed or was resubmitted. Results are in rerun/r10s/results/ (pilot outputs in rerun/r10s/pilot/). The analysis reproduces every saved 3-seed number before adding seeds 45 and 46.

### Headline numbers, 3 seeds → 5 seeds (exact score, Premier League 2019-20, names shown)

| Model | known real | known fake | unknown real | unknown fake | Interaction | Names shown − hidden in training |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 35.0 → 36.1 | 6.8 → 6.8 | 21.7 → 20.5 | 21.2 → 19.3 | +27.7 → +28.1 (p 2e-18) | +11.7 → +12.8 (p 3e-6) |
| Llama-3-8B | 36.8 → 36.9 | 5.8 → 5.6 | 20.3 → 20.0 | 17.2 → 16.8 | +27.8 → +28.1 (p 2e-16) | +12.5 → +12.6 (p 2e-8) |
| Mistral-7B | 24.3 → 24.4 | 6.3 → 5.6 | 21.2 → 22.0 | 20.7 → 20.7 | +17.5 → +17.5 (p 1e-8) | +2.8 → +2.9 (p 0.18) |
| Gemma-2-9B | 31.0 → 31.5 | 10.0 → 9.9 | 27.5 → 27.6 | 28.2 → 27.9 | +21.7 → +21.9 (p 6e-12) | +13.3 → +13.8 (p 7e-7) |
| Gemma-3-12B | 25.0 → 25.0 | 7.5 → 8.8 | 19.3 → 18.4 | 18.8 → 16.7 | +17.0 → +14.5 (p 9e-9) | +2.8 → +2.8 (p 0.25) |
| Llama-3.1-70B, 2024-25 pool as unknown | 84.2 → 85.4 | 4.5 → 5.1 | 45.5 → 47.0 | 46.8 → 45.4 | +81.0 → +78.7 (p 8e-57; 95% interval +74.0 to +83.2) | not run |

- The 70B's League Two cells: real 87.5 → 87.8, fake 6.8 → 6.9. The interaction against League Two is −1.0 → −0.6, since the 70B knows League Two.
- Against the bookmaker favourite (average closing odds), the winner implied by the known-real score:
  - 70B, 2019-20: +34.7 → +35.8 (p 1e-18).
  - 70B, 2025-26: −2.8 → −3.4 (p 0.14).
  - Llama-3.1-8B, 2019-20: +5.3 → +6.0 (p 0.033).
  - Llama-3.1-8B, 2025-26: −1.5 → −3.1 (p 0.19).
  - The 70B's stated winner stays level with the favourite.
- The 70B against Elo, 2019-20: +36.3 (score-implied, p 3e-20) and +1.2 (stated, p 0.61).

### Holm–Bonferroni over the 27 tests fixed in advance
- **Rejected (16):**
  - all six interactions (F1); the largest corrected p is 2e-7 (Mistral);
  - names shown against hidden for Llama-3.1-8B, Llama-3-8B and Gemma-2-9B (F2);
  - the 70B against the favourite in 2019-20 (F4, corrected p 3e-17);
  - all six replications (F5); the largest corrected p is 8e-9 (GRPO interaction).
- **Not rejected (11):**
  - names shown against hidden for Mistral and Gemma-3 (corrected p 1);
  - all six after-cutoff placebos (F3); the smallest corrected p is 0.56 (Mistral);
  - the 70B in 2025-26 and Llama-3.1-8B in both seasons against the favourite (F4). Llama-3.1-8B's 2019-20 raw p is 0.033, corrected 0.36.

### After the cutoff: a small gap that is probably not zero for three models
The after-cutoff placebo (real minus fake, Premier League 2025-26, names shown) on 5 seeds:

| Model | Gap | Raw p | 90% interval |
|---|---|---|---|
| Llama-3.1-8B | +2.6 | 0.081 | +0.3 to +4.9 |
| Llama-3-8B | +2.4 | 0.083 | +0.3 to +4.6 |
| Mistral-7B | +2.4 | 0.056 | +0.5 to +4.4 |
| Gemma-2-9B | −0.5 | 0.82 | −3.4 to +2.4 |
| Gemma-3-12B | +0.3 | 0.89 | −2.0 to +2.6 |
| Llama-3.1-70B | +1.0 | 0.44 | −0.9 to +2.9 |

- **Equivalence:** every interval is inside ±5 points, so the equivalence claim holds.
- **Not zero:** the three Llama and Mistral intervals exclude zero. Pooled over the five smaller models (exploratory), the gap is +1.4 (p 0.11, 95% interval −0.2 to +3.2).
- **Wording:** the paper should say the after-cutoff gap is small (at most about 5 points) and may not be zero, not that there is "no gap". Real scores may carry a small benefit unrelated to memory, such as learning which scores are common.

### Changes in significance at raw p = 0.05 (all outside the family, uncorrected)
- **Main comparison, newly significant:** Llama-3.1-8B against the favourite in 2019-20 (+6.0, p 0.033).
- **Below the favourite or Elo:** a few after-cutoff and names-hidden comparisons became significant, all in that direction.
  - Gemma-2: 2025-26 −4.2 (p 0.04); names-hidden 2019-20 −6.8 (p 0.03).
  - Gemma-3: 2025-26 −4.1 (p 0.03).
  - 70B: names-hidden 2025-26 −5.7 (p 0.03).
  - No arm moved above the market after the cutoff.
- **70B, 2025-26:** its League Two twin is now −2.9 (p 0.006), which makes its League Two interaction +3.9 (p 0.011). This is small, uncorrected and unexplained.
- **Llama-3-8B, 2025-26:** its known twin went from p 0.043 to 0.083.

### Pinnacle closing odds (football-data.co.uk columns PSCH, PSCD, PSCA)
- **2019-20, primary:**
  - Odds for all 200 test matches. Same favourite as the average odds on 197.
  - Favourite accuracy 51.0% against 50.5%; market RPS 0.2093 for both.
  - Across the 56 arms, no comparison with the favourite changes by more than 0.5 points.
  - The 70B known-real arm (5 seeds) against the Pinnacle favourite: +35.3 score-implied (p 2e-18), +0.2 stated (p 0.96).
  - Llama-3.1-8B against the Pinnacle favourite: +5.5 score-implied (p 0.049).
- **2025-26, secondary:**
  - The source file has Pinnacle odds for only 210 of 380 games. That covers 112 of the 200 test matches; same favourite on 110.
  - On those 112 matches: Pinnacle favourite accuracy 51.8% against 53.6% for the average odds; RPS 0.1894 against 0.1885.
  - The largest change in any arm's comparison is 1.8 points.
  - The best arm is Qwen2.5-14B known-real: +2.7 over the Pinnacle favourite (p 0.41), against +0.9 over the average one on the same matches.
  - With 5 seeds against Pinnacle: 70B −2.5 (p 0.40); Llama-3.1-8B −2.1 (p 0.51).
  - No arm beats either favourite after the cutoff.

### Against the predictions
1. **Right.** No headline accuracy, gap or interaction on the named 2019-20 test moved by more than 3 points (largest 2.9, the 70B's 2024-25 twin). Gemma-3's interaction moved most among the six (−2.5).
   - On any test, the largest move is 3.1 points: Gemma-2's comparisons with Elo and the favourite on the names-hidden test. These are not headline numbers.
2. **Right.** All six interactions have p < 0.001 and survive Holm. The 70B within-model interaction is +78.7, inside the predicted +78 to +84.
3. **Right.** Named against hidden survives for Llama-3.1-8B, Llama-3-8B and Gemma-2, and not for Mistral or Gemma-3.
4. **Right.** No placebo is significant after Holm, and none has a raw p below 0.05 (smallest 0.056). But see the after-cutoff section: three models show a small positive gap whose 90% interval excludes zero.
5. **Mostly right.**
   - The 70B before the cutoff survives; after it, not significant.
   - Llama-3.1-8B before the cutoff does not survive Holm, as predicted, but its raw p fell to 0.033. I had said it would not be significant, so on the raw p this is a miss.
6. **Right** on the outcome (all six survive Holm), **wrong** on a detail: I wrote that the p-values were 1e-10 or smaller, but the saved GRPO interaction p is 5e-10.
7. **Partly wrong.**
   - Same favourite on at least 97%: right (98.5% and 98.2%).
   - Accuracy within 1 point: right in 2019-20 (0.5); wrong in 2025-26 (1.8 on the shared matches).
   - Pinnacle's RPS 0.000–0.003 lower: right in 2019-20 (equal); wrong in 2025-26, where it is 0.0009 higher.
   - Every comparison changes by at most 1.5 points: right in 2019-20 (0.5); wrong in 2025-26 (1.8). Neither headline changes: the 70B gap before the cutoff is +35.3 with Pinnacle, and no arm wins after the cutoff.
   - I did not foresee the missing Pinnacle odds for 2025-26.

## Added task: probability scores (RPS) with five seeds (asked for by the coordinator at about 2:13 am ET, Oct 27)
No prediction was written for this before it ran.
- **Method:** the same answer-grid scoring as round 9 (r9g_grid.py, as r9_g2.py uses it), for Llama-3.1-8B's eight seed-45 and seed-46 adapters on both Premier League tests.
  - The pilot reproduced a round-9 seed-42 grid exactly (largest log-probability difference 0 over 4 prompts).
  - The 8 jobs ran from 2:17 am ET, about 52 minutes each; all completed, with no prompt mismatches.
  - The analysis (rps_block in analysis/r10_s.py) reproduces r9_g2.json's 3-seed numbers exactly before adding the new seeds.
- **Results** (winner implied by the score; lower RPS is better):

| | 3 seeds | 5 seeds |
|---|---|---|
| 2019-20, known real | 0.1909 | 0.1915 |
| … minus market (average odds), p | −0.0184, p 0.034 | −0.0178, p 0.049 (95% interval −0.036 to −0.001) |
| … minus Pinnacle, p | −0.0184, p 0.035 | −0.0179, p 0.049 |
| 2025-26, known real | 0.2108 | 0.2149 |
| … minus market (average odds), p | +0.0124, p 0.052 | +0.0166, p 0.012 |
| … minus Pinnacle (112 matches), p | +0.0143, p 0.098 | +0.0182, p 0.046 |
| 2025-26, known real minus known fake, p | −0.0074, p 0.007 | −0.0023, p 0.16 |

- **Market and climatology RPS:** market 0.2093 (Pinnacle 0.2093) in 2019-20; market 0.1984 in 2025-26 (Pinnacle 0.1894 on its 112 matches). Climatology 0.2381 and 0.2326.
- **Per-seed RPS of known real, 2019-20:** 0.1887, 0.1907, 0.1934, 0.1844, 0.2001. For 2025-26: 0.2065, 0.2169, 0.2089, 0.2098, 0.2326.
- **Reading:**
  - Before the cutoff, the known-real arm still beats the market on RPS. The margin is about the same (0.018), but p is now borderline at 0.049 (random sign-flip test, 20,000 draws).
  - After the cutoff, it is worse than the market, now clearly so (p 0.012). Its edge over the other arms after the cutoff has gone: against known fake, p 0.16; against the unknown arms, p 0.72 and 0.85. That fits the memory account.
  - RPS is outside the Holm family.
- **Wording for the paper:** "about 0.018 better than the market before the cutoff (p ≈ 0.05), and worse after it". Do not write "significantly better".
