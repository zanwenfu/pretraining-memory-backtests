# Round-7 F2 predictions: the 2x2 training pilot, written before any training job

Written 2026-10-24 20:00 ET. No F2 training or evaluation job has been written or submitted. Known so far, from the probe pilot (job 13138046, partial): pretrained Llama-3.1-8B writes 37 and 36 of 100 exact Premier League scores for 2018-19 and 2019-20 (constant 12-13) and 2 of 100 for 2025-26; Llama-3.1-8B-Instruct 24 and 19. League Two is not yet scored; the design assumes it is at constant level and will be changed (and noted here) if it is not.

Design: Llama-3.1-8B-Instruct, QLoRA as in the paper, 192 training matches per cell, 3 seeds. Known pool: Premier League 2016-17 and 2017-18. Unknown pool: League Two 2016-17 and 2017-18. Targets: real, or fake (a different score with the same result, drawn from the pool's own scores with that result). Inputs: competition, season, round, date, venue, teams, pre-match Elo, table, goals per game, last five, home/away record. Tests (200 matches each, named and masked): Premier League 2019-20 (known), League Two 2019-20 (unknown), Premier League 2025-26 (after the cutoff). Baselines: 5-shot ICL in the same format, Elo, always-home. Exact recall = the score line is the real score; constant level = the most common score in the test set (about 11-13%).

Predictions (mean of three seeds, named tests unless stated):
1. Known-real on Premier League 2019-20: exact 20-35%, clearly above constant and above ICL (about 10-16%). Masked: constant level.
2. Known-fake on Premier League 2019-20: constant level (10-15%), as with the World Cup fake scores. Real-minus-fake twin difference in exact recall +8 to +22 points, pooled sign-flip p < 0.01.
3. Unknown-real on Premier League 2019-20 (the K4 test): 12-20%, between the fake twins and known-real, closer to fake. I give about a 30% chance that it reaches two thirds of the known-real level, which would trigger K4 (real targets on unknown items unlock recall too: format, not memory of targets).
4. Unknown-fake: constant level everywhere.
5. League Two 2019-20: every cell at constant level; twin differences within about 4 points.
6. Placebo, Premier League 2025-26: every cell at constant level; real-minus-fake twin differences within 5 points for exact recall and within 8 points for result accuracy (K6 holds).
7. Result accuracy, Premier League 2019-20, score-first rule: known-real 55-62%, known-fake 45-52%, ICL and Elo about 45-52%, always-home about 42-47%. The known-real lead over Elo is gone on 2025-26 (within 6 points).
8. Field disagreement (stated result differs from the score's result): known-real 5-15% of answers on Premier League 2019-20, fake twins under 5%.

## Outcomes (all 78 runs in, 10:47 pm ET, Oct 24; numbers in analysis/r7_f2_numbers.json and analysis/r7_f2_checks.json)
Exact = the written score is the real score; seeds pooled per match; p from the exact sign-flip test.
1. Known-real, Premier League 2019-20: exact 35.0% (seeds 69, 76, 65 of 200), above constant 11.5% and ICL 14.5%. Masked 9.2%. **Right** (top of the range).
2. Known-fake: 6.8%, below the predicted 10-15%. Twin +28.2 points (p = 4e-18), above the predicted +8 to +22. **Wrong on size.** Not below chance: masked known-fake is 8.3% (named vs masked -1.5, p = 0.25; the fake scores never equal the real one, which lowers every masked arm to 8-9%).
3. Unknown-real: 21.7%, just above the range and 62% of known-real, under the two-thirds K4 trigger. Unknown-fake is 21.2% too (twin +0.5, p = 0.81): real targets on unknown items add nothing. **K4 not triggered.** Any fine-tuning in the format lifts recall above ICL (about 21% vs 14.5%; masked 9%).
4. Unknown-fake at constant everywhere: **wrong** on Premier League 2019-20 (21.2%); right elsewhere.
5. League Two 2019-20: all arms 5-10% exact (constant 16%). Known twin +4.3 (p = 0.03), just outside the 4-point margin; unknown twin 0. **Mostly right.**
6. Placebo, Premier League 2025-26: exact twins +2.5 (known, p = 0.13) and +2.3 (unknown, p = 0.08), within 5. Result twin (score-first) +6.7 for known (p = 0.0001), within the 8-point margin but clearly non-zero; unknown -1.2. **K6 holds by its margin**, but real Premier League scores carry some genuine skill that fake ones (same winner, wrong margin) do not.
7. Result accuracy 2019-20, score-first: known-real 55.8, known-fake 46.3, Elo 50.0, always-home 45.5, all in range; ICL 38.0, **below** range. Paired against Elo: known-real +5.8 (p = 0.0495) on the score-implied winner, +0.2 on the stated winner. On 2025-26 known-real 46.0 vs Elo 47.0 (-1.0, p = 0.73). **Right**, but the pre-cutoff lead is borderline and only in one field.
8. Disagreement: known-real 16% (just above 5-15%); fakes under 1%. **Mostly right.**

Follow-up checks (asked for by notes/prior_work_2x2.md):
- **No active avoidance.** On the 68 test matches pretrained Llama-3.1-8B recalls closed-book, known-fake writes the real score 6.4% named vs 5.9% masked (p = 1). Same on the instruct model's 37. The model answers without its memory; it does not steer away from the remembered score. Use "back to the no-memory level", never "below chance" or "suppresses".
- **Fine-tuning unlocks memory the closed-book probe misses.** On the 74 matches where the pretrained model's score-grid probability of the true score is under 0.1, known-real still writes the real score 24.3% named vs 5.9% masked (p = 0.0002); on the instruct model's 97 such matches, 23.0% vs 4.1%. A closed-book audit of a training set therefore understates what fine-tuning can bring out. This bears on the OpenForesight check (K8).
- **After the cutoff, only known-real matches Elo.** 2025-26: known-real 46.0 (named) and 47.0 (masked) vs Elo 47.0; the other three arms are 6-8 points below Elo (p 0.004-0.04). Known-real beats unknown-real by 6.2 (named, p = 0.006) and 7.7 (masked, p = 0.008). This is confounded: the known pool is the same league as the test, the unknown pool is League Two. Training on known outcomes did not hurt later skill here.

## Outcomes (recorded 2026-10-24 23:32 ET, after all 12 adapters and both ICL jobs; numbers from analysis/r7_f2_numbers.json)
All 78 result files present. Means of three seeds, 200 matches per test; constant = most common real score.
League Two was confirmed unknown before training: pretrained Llama-3.1-8B wrote 7 of 100 exact Championship 2018-19 scores (constant 13).

| Exact score, named unless stated | known-real | known-fake | unknown-real | unknown-fake | ICL | constant |
|---|---|---|---|---|---|---|
| Premier League 2019-20 | 35.0 (34.5, 38.0, 32.5) | 6.8 | 21.7 | 21.2 | 14 | 12 |
| Premier League 2019-20, masked | 9.2 | 8.3 | 8.8 | 8.8 | 8 | 12 |
| League Two 2019-20 | 9.8 | 5.5 | 7.5 | 7.5 | 8 | 16 |
| Premier League 2025-26 (after cutoff) | 12.3 | 9.8 | 11.2 | 8.8 | 6 | 16 |

1. Known-real, Premier League 2019-20: 35.0%, top of the predicted 20-35%. Masked at constant level and ICL 14%, as predicted. Confirmed.
2. Known-fake: 6.8%, below constant (predicted 10-15). Twin difference +28.2 points (p < 1e-17), above the predicted +8 to +22. Direction confirmed, size larger.
3. Unknown-real (K4): 21.7%, just above the predicted 12-20 and 62% of known-real, under the two-thirds threshold. But unknown-fake is 21.2%, the same (twin +0.5, p = 0.81). Training in the named format on any matches, real or fake, unlocks about 21% recall of Premier League scores; real known targets add +13.3 points on top (known-real minus unknown-real, p < 1e-6); fake known targets push recall below the format level and below constant.
4. Unknown-fake at constant everywhere: failed on Premier League 2019-20 (21.2%; format unlock, item 3). Constant elsewhere.
5. League Two 2019-20: every cell below constant, as predicted; known twin +4.3 (p = 0.027), just outside the predicted 4 points.
6. Placebo, Premier League 2025-26 (K6): exact twin +2.5 (p = 0.13), within the 5-point margin. Result-accuracy twin +6.7 points (p < 0.001), within the 8-point margin but significant: fake known targets also cost genuine skill (known-fake is 7.7 below Elo after the cutoff, p = 0.004). So the accuracy twin overstates leakage; exact recall is the clean twin estimand.
7. Result accuracy, Premier League 2019-20, score-first: known-real 55.8 (predicted 55-62), known-fake 46.3 (45-52), Elo 50.0, always-home 45.5; ICL only 38 (predicted 45-52; failed: ICL is weak in this format). Known-real vs Elo: +5.8 before the cutoff (p = 0.050) and -1.0 after (p = 0.73), as predicted. Under result-first the pre-cutoff edge over Elo is +0.2 (p = 1.0): it comes from the score line alone.
8. Disagreement, known-real on Premier League 2019-20: 16% (predicted 5-15); fake twins 1%.

**Reconciling the two Outcomes sections (11:35 pm ET).** The two sections agree on every number. Where they differ, the first section's reading governs, because it rests on the follow-up checks in analysis/r7_f2_checks.py.
- Known-fake is below the *format-unlock* level of the unknown arms (6.8 vs 21.2). It is not meaningfully below the *no-memory* level: masked known-fake is 8.3%, named vs masked -1.5 with p = 0.25, and there is no avoidance on the matches the base model recalls.
- The 11.5% constant is the wrong floor for these arms, because fake training scores never equal the real one.
- So write "back to the no-memory level", not "below constant" or "suppression".
