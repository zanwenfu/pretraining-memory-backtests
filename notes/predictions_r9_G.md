# Round-9 G: closing review gaps 1, 4 and 5 — predictions before any job

Written by 3:39 pm ET (commit time), Sunday October 25, 2026, before any G data file, probe or training job. Gaps from notes/review_independent_oct25.md. Free cluster only; all EPL seasons 2010–2025 are already cached, so no API-Football requests are planned.

Shared: QLoRA recipe, eval_adapter.py and tests as round 7 (data/prompts_r7f2: EPL 2019-20 named and masked, EPL 2025-26 named and masked; 200 matches each). Exact = written score is the real score. Twins pool seeds per match; exact sign-flip test; bootstrap intervals over matches. Constant guess: 11.5% (2019-20), 16% (2025-26).

## Gap 1: an unknown pool from the same league, after every cutoff (EPL 2024-25)
Design: 192 matches sampled from EPL 2024-25 (season Aug 2024–May 2025), built with make_league_sft.py's features (all cached EPL seasons for Elo and table), real targets or fake (same rule as round 7). Twins: Llama-3.1-8B-Instruct and Llama-3.1-70B-Instruct, 3 seeds each.

1. Closed-book (score grid, pretrained, normalised P(true)): Llama-3.1-8B mean 0.06–0.08, share with P ≥ 0.5 at most 2%; Llama-3.1-70B mean at most 0.09, share at most 3% (its news knowledge ends December 2023).
2. 8B, EPL 2019-20 named: post24_real and post24_fake both 9–22% exact (between the Championship 9% and League Two 21% levels); twin within ±4 points (p > 0.05).
3. 70B, EPL 2019-20 named: both arms 20–60% exact (format unlock of a model that knows almost every test score). **Key prediction: twin within ±8 points**, because the model cannot tell real from fake targets it does not know. A twin above +20 would mean the 70B gap is not about knowing the training items (it would reopen the "data, not knowledge" reading).
4. EPL 2025-26 (after the cutoff): exact twins within ±5 at both sizes; score-implied winner twins within ±6. Post24 arms at 8B: score-implied winner 42–52% (Elo 47%); possibly higher than the round-7 known_real 46% because the training season is close in time.
5. Masked EPL 2019-20: every arm 5–12%.

## Gap 4: knowledge split inside one model (EPL 2016-17 and 2017-18, 760 matches)
Design: each model's own pretrained grid P(true) picks its 96 best-known and 96 least-known matches, **balanced by home club** (each home club gives the same number of matches to both pools, in proportion to its home matches), so club mix cannot explain a difference. Real and fake targets (fake drawn within each 96-match pool, same result). Llama-3.1-8B-Instruct and Meta-Llama-3-8B-Instruct, 3 seeds, 4 cells each. The best-known pool still contains bigger-club fixtures against weaker ones more often; recall on the test is also reported split by whether a "big six" club plays.

6. Pool knowledge: best-known mean P 0.45–0.75 (Llama-3.1), 0.6–0.9 (Llama-3); least-known at most 0.07 for both.
7. Llama-3.1, EPL 2019-20 named exact: best_real 20–35, best_fake 4–9, least_real 10–22, least_fake 10–22. Twin_best +12 to +28; twin_least between −3 and +8 (fine-tuning may still bring out matches the probe misses, as in round 8). Interaction at least +10, p < 0.01.
8. Llama-3: best_real 25–40, best_fake 3–8; twin_best +18 to +35; twin_least −3 to +8 (its Championship twin was +10.7, so this is the riskier one); interaction at least +12, p < 0.01.
9. Test matches with a big-six club: higher exact recall in every real arm than other matches; the twin_best is positive in both halves.
10. Masked test: all cells 5–12%. EPL 2025-26: exact twins within ±5.

## Gap 5: metrics and baselines
11. Bookmaker odds: football-data.co.uk says (data.php, read before 3:40 pm ET) "its use is intended for private individuals only, NOT commerical or data training products using automated bots/scrapers/AI." Whether a published research paper downloaded by an AI agent fits that is unclear, so **I skip the odds baseline** and leave the decision to the owner (they could download the two CSVs themselves).
12. Stated and score-implied winners are reported separately for every arm and test in analysis/r9_g.py, for G's runs and re-tabulated for rounds 7–8.
13. Equivalence (two one-sided tests at the 5% level, read as: the 90% bootstrap interval lies inside the margin). Margins fixed now: ±5 points for exact recall, ±6 points for winner accuracy (stated or score-implied). Predicted verdicts for the "no effect after the cutoff" claims:
    - Round 7 known twin on EPL 2025-26: exact equivalent (+2.5); score-implied winner not equivalent (+6.7).
    - Round 7 unknown twin on 2025-26: exact equivalent; winner equivalent.
    - Round 8 H1 S4 (named minus masked training, 2025-26): equivalent for 4 of 6 models; not for Llama-3.1 (+8.5).
    - Round 8 H2 S4: equivalent for Llama-3, not established for Llama-3.1 (+3.0/+3.5 with wide intervals).
    - Round 8 H3 70B: real-score arms against Elo after the cutoff not equivalent at ±6 (they are 2–6 below Elo with wide intervals).
    - G gap 1 twins: equivalent at 8B; at 70B, 50/50.
14. Ranked probability score (3 outcomes) from teacher-forced answer probabilities of the round-7 8B adapters (seed 42; all 3 × 36 combinations of stated result and score 0–5), split into the stated-result distribution and the score-implied distribution:
    - EPL 2019-20: known_real score-implied RPS 0.16–0.20, lower (better) than the other arms (0.19–0.23) and climatology (about 0.22); its stated-result RPS no better than the other arms.
    - EPL 2025-26: all arms 0.20–0.24, none better than climatology by more than 0.01.
    - Coherent mass (stated result equals the score's result) above 80% for every arm.

## Outcomes (all 44 jobs done by 10:25 pm ET, Oct 25; numbers in analysis/r9_g.json from analysis/r9_g.py)
Pilots passed at 4:16 pm ET (probe, one training run, answer grid; outputs parse, prefix mismatches 0). Full runs submitted 4:18 and 4:39 pm ET; no failures. No API-Football requests (all EPL seasons were cached). The round-7 test files were rebuilt record for record by G's builder, so G's features are the round-7 features.

Exact = written score is the real score, EPL 2019-20 named unless stated; 3 seeds; twins pooled per match.

**Gap 1 (EPL 2024-25 pool, after every cutoff):**
1. Unknown, as predicted: pretrained 8B mean P(true) 0.057, 70B 0.059; no match at P >= 0.5; greedy exact 4% and 3%. **Right.**
2. 8B: post24_real 20.0, post24_fake 16.0, twin +4.0 (p = 0.022, 90% +1.3 to +6.8). Predicted within ±4 and not significant: **just wrong**, a small positive twin. Against the round-7 known twin (+28.2) the interaction is +24.2 (p = 8e-13).
3. 70B: post24_real 45.5, post24_fake 46.8, twin **-1.3** (p = 0.44, 90% -3.8 to +1.2, equivalent at ±5). **Right.** With H3's known twin (+79.7) this gives the interaction inside the 70B model: **+81.0 (p = 8e-56)**. Training on unknown matches still lifts 70B recall far above ICL (46% against 12.5%): the format unlock is large at 70B, but it does not depend on the targets being real.
4. EPL 2025-26: exact twins +2.3 (8B, equivalent) and -1.3 (70B, equivalent). **Right.** Winner twins: 70B equivalent; 8B +3.7 score-implied / +4.2 stated, intervals reaching +7.7 / +8.3, not equivalent. Post24 8B arms 43.8 / 40.2 score-implied against Elo 47: in range, but not above round 7's known_real 46.0. **The "closer season helps" guess was wrong.**
5. Masked EPL 2019-20: 8B 8.3 / 7.3; 70B 9.0 / 5.5. **Right.**

**Gap 4 (club-balanced best- and least-known halves of EPL 2016-18, 96 each):**
6. Pool knowledge: Llama-3.1 best 0.706 (81% at P >= 0.5), least 0.010; Llama-3 best 0.829 (99%), least 0.017. **Right.** Score mix is similar (common-score share 0.71–0.79); the Llama-3.1 least pool has more goals (3.58 a match against 3.09). Big-six fixtures: 60/52 (Llama-3.1 best/least) and 55/57 (Llama-3).
7. Llama-3.1:
   - best_real 29.8, best_fake 7.0, least_real **24.8**, least_fake 12.2;
   - twin_best +22.8;
   - twin_least **+12.7** (p = 5e-6);
   - interaction **+10.2** (p = 0.0012).

   Interaction **right**; the least-known twin is **wrong** (predicted -3 to +8).
8. Llama-3:
   - best_real 34.2, best_fake 6.3, least_real 27.3, least_fake 7.8;
   - twin_best +27.8;
   - twin_least **+19.5** (p = 7e-12);
   - interaction **+8.3** (p = 0.007).

   Twin_best **right**; the least-known twin and the interaction size (predicted at least +12) are **wrong**.
   - **Reading:** matches the closed-book probe calls least known (P about 0.01–0.02) in a league the model knows still carry memory that real-target training brings out. This fits round 8's S5. The knowledge gradient still holds inside each model (best > least, both p < 0.01). Truly unknown pools give twins near zero at 8B (League Two +0.5, Championship -0.5, post24 +4.0) and at 70B (post24 -1.3), whereas probe-"unknown" matches from a known league do not.
9. Split by test match:
   - Big-six test matches are recalled more (best_real 38.7 against 18.7 for Llama-3.1; 44.4 against 21.3 for Llama-3), and twin_best is positive in both halves. **Right.**
   - New: the best-minus-least difference sits almost entirely in big-six test matches:
     - Llama-3.1 twins: big six +32.4 against +14.1; others +10.9 against +10.9.
     - Llama-3: big six +40.2 against +27.0; others +12.4 against +10.1.
10. Masked test: every gap-4 cell 6–10%; masked twins equivalent at ±5. EPL 2025-26 exact twins -1.7 to +3.8. **Right.** The one significant twin is Llama-3.1 least-known, +3.8 (p = 0.04), not equivalent.

**Gap 5:**
11. Bookmaker odds skipped, as planned. football-data.co.uk restricts use to "private individuals only, NOT commerical or data training products using automated bots/scrapers/AI". The owner can decide whether to download the two seasons' CSVs themselves.
12. Stated and score-implied winners are reported separately for every arm in r9_g.json. Recurring pattern: the score-implied winner carries the memory; the stated one does not. For example, gap-4 twin_best on EPL 2019-20: score-implied +6.8 / +7.5, stated +0.8 / +1.7 (Llama-3.1 / Llama-3). 70B post24_real against Elo: score-implied +6.7 (p = 0.016), stated +0.5.
13. Equivalence (90% interval inside ±5 exact, ±6 winner), against the predicted verdicts:
    - Round 7 known twin on 2025-26: exact +2.5 (interval 0.0 to +5.0) is just **not** equivalent (predicted equivalent); score-implied +6.7 not equivalent, as predicted.
    - Round 7 unknown twin: equivalent on every metric. **Right.**
    - Round 7 known_real against Elo on 2025-26: score-implied equivalent; stated not quite (-6.5 to +1.5).
    - H1 named minus masked training on 2025-26 (named test): winner equivalent for 5 of 6 models, not Llama-3.1 (+8.5 / +7.3). Predicted 4 of 6. Exact equivalent for 5 of 6 (Qwen3 -4.0).
    - H2: equivalent on the named 2025-26 test for both models (predicted not established for Llama-3.1). On the masked test, Llama-3.1's score-implied +3.5 is not equivalent.
    - H3 70B against Elo on 2025-26: known_real not equivalent (-2.3, interval -6.2 to +1.3); League Two real below Elo (-6.3, p = 0.014). **Right.**
    - G: post24 twins equivalent at 70B on every named-test metric; at 8B exact only.
14. RPS (3 outcomes; round-7 8B adapters, seed 42; 108 teacher-forced answer openings per match):
    - **EPL 2019-20:**
      - known_real score-implied 0.189 against 0.217–0.220 for the other three arms (known_real minus each: -0.028 to -0.031, 95% intervals exclude 0) and climatology 0.238. **Right.**
      - known_real's stated-result RPS 0.217 is no better than the others (0.221–0.227). **Right.**
    - **EPL 2025-26:**
      - all four arms 0.206–0.207, indistinguishable (known_real minus others -0.004 to 0.000, intervals include 0). **Right.**
      - All four beat climatology (0.233) by about 0.025, intervals excluding 0. **Wrong:** predicted at most 0.01. The pre-match features carry genuine skill after the cutoff, equally for every arm.
    - Coherent mass 0.86 (known_real, 2019-20) to 0.99. **Right.**
    - The untrained instruct model scored the same way gets RPS 0.33–0.39, worse than climatology. Teacher-forcing an unfamiliar format is not a fair forecast for it, so it is not a baseline.

## Follow-ups from the second review (Oct 26, 12:44 am ET; analysis/r9_g2.py and .json; no predictions were recorded for these beforehand)
1. **RPS with 3 seeds**, round-7 Llama-3.1-8B arms. Score-implied outcome probabilities come from the answer grids (seeds 43 and 44 run 11:23 pm–12:40 am ET). RPS is averaged per match over seeds; intervals are 95% bootstraps over matches; p is from a sign flip. The market uses closing average odds (owner's local files, summary numbers only).

   **EPL 2019-20** (market 0.2093, climatology 0.2381):

   | Arm | Score-implied RPS (per seed) | vs market | vs climatology |
   |---|---|---|---|
   | known_real | 0.1909 (0.1887, 0.1907, 0.1934) | -0.0184 [-0.0360, -0.0023], p = 0.034 | -0.047 |
   | known_fake | 0.2224 | +0.013 (n.s.) | -0.016 |
   | unknown_real | 0.2196 | +0.010 (n.s.) | -0.019 |
   | unknown_fake | 0.2208 | +0.012 (n.s.) | -0.017 |

   - known_real minus each other arm: -0.029 to -0.032, p < 0.001.
   - The stated-result RPS of known_real is 0.2210: no better than the market (+0.012, n.s.).

   **EPL 2025-26** (market 0.1984, climatology 0.2326):

   | Arm | Score-implied RPS | vs market |
   |---|---|---|
   | known_real | 0.2108 | +0.0124 [+0.0002, +0.0247], p = 0.05 |
   | other arms | 0.218–0.221 | +0.020 to +0.023, p < 0.01 |

   - Every arm beats climatology by 0.012–0.022.
   - known_real minus the other arms: -0.007 to -0.010 (p 0.006–0.05), a small real-data advantage that also appears after the cutoff.

   **Verdict on "before the cutoff the known-real 8B model beats the market (0.189 vs 0.209)":** it holds with 3 seeds, but only just. The numbers are 0.191 vs 0.209 (difference -0.018, 95% -0.036 to -0.002). After the cutoff the same model trails the market (+0.012, interval 0.000 to +0.025).
2. **Avoidance at 70B.** The base 70B recalls 197 of the 200 EPL 2019-20 test matches greedily (196 at P >= 0.5). On those matches, known_fake writes the true score 4.6% named against 6.9% masked: -2.4, p = 0.13 (pooled 3 seeds, exact sign-flip). **No significant avoidance**, as at 8B (6.4 vs 5.9). Against ICL (12.5%) it is lower (-8.0, p = 0.002), but ICL is prompting, not a no-memory floor.
3. **Decomposition**, exact recall on EPL 2019-20 named (pooled seeds, exact sign-flip):

   | Model | Real adds (known_real - unknown_real) | Fake removes (known_fake - unknown_fake) | Against ICL |
   |---|---|---|---|
   | Llama-3.1-8B | +13.3 (p = 5e-7); +15.0 against the post-cutoff pool (p = 2e-8) | -14.3 (p = 3e-9); -9.2 against post24 (p = 1e-4) | known_real +20.5, known_fake -7.7 (p = 0.005), unknown_real +7.2 (p = 0.03) |
   | Mistral-7B | +3.2 (p = 0.14, n.s.) | -14.3 (p = 2e-7) | known_real +13.8, known_fake -4.2 (n.s.), unknown_real +10.7 |
   | Llama-3.1-70B | — | — | known_real +71.7, known_fake -8.0 (p = 0.002), unknown_real +75.0 |

   - **Mistral:** its twin is mostly fake targets removing recall, not real targets adding it.
   - **Llama-3.1-70B:** League Two is known to the 70B, so the League Two reference is not a no-knowledge one (real adds -3.3, p = 0.08; fake removes -2.3, p = 0.04). Against the post-cutoff EPL 2024-25 pool, which it does not know: real adds +38.7 (p = 5e-26), fake removes -42.3 (p = 5e-35).
