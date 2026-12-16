# Round-13 S: analysis of saved outputs for the second blind review, and scoping of round 13

Written 11:40 pm ET, Tuesday October 27, 2026 (the commit time is the record). This round is analysis only: no GPU job was submitted. The CPU work ran on the cluster's CPU partition (one batch job, two short interactive runs, one R package install). The review is notes/review_blind2_oct27.md.

- Code: analysis/r13_s.py (all sections), analysis/r13_s_glmer.R (mixed models), analysis/r13_s_clogit.R (a check on them).
- Numbers: analysis/r13_s.json. Each heading below gives its top-level key, for W's macros.
- Conventions as before: exact-score accuracy on Premier League 2019-20 unless stated; five seeds (42–46) where they exist, else three; "per-match" = seeds pooled per match with the exact sign-flip test; "seed-aware" = the hierarchical bootstrap of round 11 (10,000 draws; p floor 2/10,001 ≈ 0.0002).

## A note on Section D

The round-13 options in Section D carry draft predictions only. They are not final and must be rewritten and committed before any job, if the owner gives a go.

---

## A. Statistics (review W3, W5)

### A1. Holm over the Adds families, seed-aware (`adds_holm`)

Same-league Adds (Premier League pool minus Premier League 2024-25 pool, both real scores):

| Model | Adds | Seed-aware 95% | Holm, per-match | Holm, seed-aware | Holm, seed-level Welch | Holm, mixed model |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | +17.3 | [+10.9, +23.9] | 1.3e-10 | 0.0012 | 0.0002 | 4e-23 |
| Llama-3-8B | +25.4 | [+19.2, +31.8] | 9e-19 | 0.0012 | 0.0002 | 3e-47 |
| Mistral-7B | +8.1 | [+3.1, +13.3] | 0.0006 | 0.0026 | 0.0002 | 4e-10 |
| Gemma-2-9B | +19.3 | [+12.9, +26.0] | 1.9e-9 | 0.0012 | 0.0002 | 9e-43 |
| Gemma-3-12B | +12.8 | [+7.0, +18.7] | 1.2e-5 | 0.0012 | 9e-6 | 9e-10 |
| Llama-3.1-70B | +38.4 | [+26.0, +49.6] | 6e-28 | 0.0012 | 0.0002 | 7e-17 |

- **All six hold under every form of the test.** The seed-aware Holm values sit at the bootstrap's floor (no draw crossed zero) times the Holm factor.

League Two Adds (the 70B against 2024-25, as in round 11):

| Model | Adds | Seed-aware 95% | Holm, per-match | Holm, seed-aware | Holm, Welch | Holm, mixed model |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | +15.6 | [+9.7, +21.8] | 7e-9 | 0.0012 | 0.0001 | 9e-19 |
| Llama-3-8B | +16.9 | [+11.6, +22.4] | 6e-10 | 0.0012 | 2e-6 | 8e-21 |
| Mistral-7B | +2.4 | [−1.8, +6.8] | 0.16 | 0.28 | 0.08 | 0.063 |
| Gemma-2-9B | +3.9 | [−0.7, +8.8] | 0.096 | 0.20 | 0.08 | 0.010 |
| Gemma-3-12B | +6.6 | [+0.7, +12.5] | 0.013 | 0.092 | 0.069 | 0.009 |
| Llama-3.1-70B | +38.4 | [+26.0, +49.6] | 6e-28 | 0.0012 | 0.0008 | 9e-17 |

- **Holds for:** 4 of 6 per-match; 3 of 6 seed-aware and seed-level (Gemma-3 drops); 5 of 6 under the mixed model (only Mistral fails).
- The paper's "four of six" for this family rests on the per-match test. Seed-aware, it is three.

### A2. The 27-test family on the held-out seeds 45–46 alone (`heldout`)

- **What can be re-tested:**
  - 21 of the 27 tests: F1 (6), F2 (5), F3 (6) and F4 (4).
  - F2 only partly: its names-hidden arm has seeds 42–44 only.
  - The six F5 tests (NFL, GRPO, second league pair) have three seeds, so they cannot be re-tested.
- **Result:** of the 16 five-seed rejections, 10 are re-testable, and **all 10 hold on seeds 45–46 alone** after Holm over the 21.
  - The largest of their Holm p-values is 0.0017 (Gemma-3 interaction).
- **The 11 non-rejections stay non-significant**, and there is no new rejection.
  - The closest is Mistral's after-cutoff twin, +4.2 with uncorrected p 0.011 (Holm 0.12).
- **Held-out values:**

| Test | Held-out value |
|---|---|
| F1 interaction | +28.8 (Llama-3.1-8B), +28.5 (Llama-3-8B), +17.5 (Mistral), +22.2 (Gemma-2), +10.8 (Gemma-3), +75.2 (70B against 2024-25) |
| F2 | +14.4, +12.7, +14.6 (Llama-3.1, Llama-3, Gemma-2) |
| F4, 70B, 2019-20 | +37.5 |

### A3. Between-seed standard deviations (`seed_sd`)

Exact accuracy on 2019-20, as mean ± SD over seeds (five seeds; names-hidden training three):

| Model | PL real | PL fake | L2 real | L2 fake | 2024-25 real | 2024-25 fake | Names-hidden real | Names-hidden fake |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 36.1±2.9 | 6.8±1.1 | 20.5±1.9 | 19.3±3.6 | 18.8±3.7 | 16.0±2.6 | 23.3±2.3 | 21.3±0.6 |
| Llama-3-8B | 36.9±0.5 | 5.6±0.4 | 20.0±1.2 | 16.8±1.0 | 11.5±3.9 | 9.2±3.9 | 24.3±2.5 | 21.8±2.6 |
| Mistral-7B | 24.4±1.8 | 5.6±1.7 | 22.0±2.0 | 20.7±2.0 | 16.3±1.1 | 18.6±3.0 | 21.5±2.2 | 16.2±1.9 |
| Gemma-2-9B | 31.5±3.0 | 9.9±1.9 | 27.6±1.1 | 27.9±1.1 | 12.2±1.0 | 13.7±0.3 | 17.7±2.0 | 20.2±2.3 |
| Gemma-3-12B | 25.0±0.9 | 8.8±3.1 | 18.4±4.2 | 16.7±6.7 | 12.2±1.5 | 14.0±1.5 | 22.2±2.3 | 22.8±2.5 |
| Llama-3.1-70B | 85.4±10.1 | 5.1±1.3 | 87.8±5.5 | 6.9±1.6 | 47.0±8.4 | 45.4±6.5 | – | – |

- **Over every arm and test:**
  - The median SD is 1.4 points (180 five-seed cells) and 1.3 (114 three-seed cells).
  - The largest is the 70B Premier League real arm on 2021-22 (10.9).
- **Winner accuracy:** the median SD is 3.0 (five seeds) and 2.3 (three seeds).
- **After the cutoff (2025-26),** the Premier League arms' SDs are 1.0–2.6.
- The Qwen arms' SDs are 0.0–2.0.

### A4. Mixed-effects logistic models (`mixed`, `clogit`)

- **Tool:** R 4.5.2 with lme4 2.1.0, `glmer` (binomial, Laplace, bobyqa).
  - Fixed effect: arm.
  - Random intercepts: match and adapter (an arm's seed). The review's literal form, match and seed, is also fitted.
  - Contrasts: Wald z on the log-odds scale.
  - Check: conditional logistic regression with the match as stratum (`survival::clogit`) for the real–fake contrasts.
- **The 27-test family under the mixed model (Holm over 27):** all 16 per-match rejections survive, under both random-effect forms. The F5 replications were refitted from their own outputs.
- **Three tests turn significant:** the after-cutoff twins of Llama-3.1-8B, Llama-3-8B and Mistral.

| Model | Log-odds | Holm p (adapter) | Holm p (seed form) | Conditional logit |
|---|---|---|---|---|
| Llama-3.1-8B | +0.82 | 0.023 | 0.015 | +0.72, p 0.003 |
| Llama-3-8B | +1.11 | 0.034 | 0.006 | +0.94, p 0.001 |
| Mistral-7B | +0.84 | 0.021 | 0.017 | +0.75, p 0.003 |

  - In points these are +2.6, +2.4 and +2.4.
  - The per-match sign-flip p is 0.056–0.083, and the seed-aware intervals include 0.
  - The log-odds tests weigh the few matches where some answers hit and others miss (27–38 of 200 after the cutoff). The per-match test weighs every match equally.
  - **Reading:** at 7–8B there is a small after-cutoff real–fake gap, about +2.5 points. It is probably not zero. This is the "small non-memory component" of review W5. The paper should say "small", not "none".
- **Per-model contrasts, 2019-20, log-odds (adapter form):**

| Model | Gap | Interaction | Name effect | Adds, same league | Adds, League Two | Lowers, League Two | Lowers, 2024-25 |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 3.47 | 3.34 | 1.18 | 1.67 | 1.48 | 1.86 | 1.47 |
| Llama-3-8B | 4.33 | 3.90 | 1.31 | 3.07 | 1.83 | 2.07 | 0.83 |
| Mistral-7B | 2.99 | 2.83 | 0.35 (p 0.052) | 1.03 | 0.29 (p 0.063) | 2.55 | 2.28 |
| Gemma-2-9B | 2.79 | 2.83 | 1.55 | 2.37 | 0.40 (p 0.005) | 2.43 | 0.68 |
| Gemma-3-12B | 1.94 | 1.74 | 0.26 (p 0.29) | 1.39 | 0.65 (p 0.003) | 1.09 | 0.79 (p 0.001) |
| Llama-3.1-70B | 7.82 | 7.71 (vs 2024-25) | – | 3.42 | −0.26 (p 0.53) | 0.42 (p 0.32) | 4.29 |

  - Unmarked entries have p < 0.001.
- **Random effects (SD, log-odds):**
  - Match: 2.3–3.3 before the cutoff and 2.3–9.1 after it.
  - Adapter: 0–0.6. Several fits put the adapter SD at 0 ("singular" in lme4).
  - So seed-to-seed variation is small next to match-to-match variation, which is why the seed-aware and mixed tests agree with the per-match ones on everything large.

### A5. Every "near zero" claim at ±5, ±3 and ±2 (`near_zero`)

- **Rule:** the paper's own: both ends of the 90% interval, rounded to one decimal, strictly inside the margin. Each claim gets the per-match and the seed-aware interval.
- **Counts:** 40 exact-score comparisons and 11 winner comparisons.

| Margin | Exact, per-match | Exact, seed-aware | Winner, per-match | Winner, seed-aware |
|---|---|---|---|---|
| ±5 (winners ±6) | 36 | 27 | 7 | 5 |
| ±3 | 20 | 9 | 3 | 1 |
| ±2 | 9 | 2 | 1 | 0 |

- **By claim, seed-aware:**
  - **After-cutoff twins (6):**
    - ±5: 3 pass (Gemma-2, Gemma-3, 70B). Llama-3.1-8B, Llama-3-8B and Mistral fail, with upper ends 5.5, 5.1 and 5.0.
    - ±3: none. Per-match: 6 at ±5, 2 at ±3.
  - **Pooled after-cutoff twin, five models:** +1.4, seed-aware [−0.2, +3.1]. It passes ±5, fails ±3.
  - **Team bound (2024-25 twin on 2025-26):** 6 pass at ±5, 4 at ±3 (not Llama-3.1-8B or 70B), none at ±2. Per-match: 5 of 6 at ±2.
  - **Twin on the names-hidden 2019-20 test:**
    - At ±5, 4 of 6 pass. The 70B fails at +6.7 [+3.6, +9.9], and Mistral at +2.7 [−0.2, +5.6].
    - The 70B's gap with test names hidden is not zero.
  - **Twin on the names-hidden 2021-22 test:** 5 of 6 at ±5, 2 at ±3 (Gemma-3, Mistral).
  - **League Two twins on 2019-20 (five models):** 2 of 5 at ±5.
    - Llama-3-8B's +3.2 [+0.9, +5.6] is a real non-zero gap.
  - **Names-hidden training twins (three seeds):** 1 of 5 at ±5 (Gemma-3).
    - Mistral is +5.3 [+1.3, +9.5] and Gemma-2 −2.5 [−6.3, +1.3].
  - **Least-known half twins, names-hidden test:** both pass ±5 and neither passes ±3.
  - **NFL after the cutoff:** both pass ±2. **GRPO after the cutoff:** passes ±5, not ±3.
  - **Winners:**
    - Passing ±6:
      - the 70B result line against the favourite on 2019-20, +0.7 [−3.7, +4.9];
      - the after-cutoff winner twins of Gemma-2, Gemma-3 and Mistral;
      - Qwen2.5-14B against the favourite on 2025-26, +0.3 [−3.3, +4.0].
    - Failing ±6:
      - Llama-3.1-8B, Llama-3-8B and 70B winner twins (upper ends 7.0, 9.0, 6.7);
      - both "favourite on 2025-26" comparisons (−3.1 and −3.4, lower ends −8.0 and −8.2);
      - the 70B result line on 2025-26.
- **Claims that survive ±3, seed-aware:**
  - team bound for Gemma-2, Gemma-3, Llama-3-8B and Mistral;
  - the names-hidden test twins of Llama-3-8B (2019-20) and of Gemma-3 and Mistral (2021-22);
  - both NFL after-cutoff twins;
  - Mistral's after-cutoff winner twin.
- **Why ±6 for winners:**
  - No reason was written down. The margins were fixed in notes/predictions_r9_G.md (item 13) with no rationale.
  - The after-cutoff values of rounds 7–8 were already known when they were fixed, so the margins were not blind for those claims.
  - The usual argument is that winner accuracy near 50% is noisier than exact accuracy near 10%. That holds for arm-level rates (per-answer SD 0.50 against 0.30), but not for these paired differences. Per-match winner differences were 0.88 times as variable as exact differences on the after-cutoff twins (0.52–1.64 by model).
  - **Using ±5 for winners changes no verdict** (7 and 5 pass either way).
  - **Suggestion for the paper:** one margin, ±5, with the ±3 verdicts shown next to it.

### A6. Are the predictions time-stamped? (git and sacct; not in the JSON)

- **Sources:** the first commit of each predictions file (git, ET) against the first cluster job of that round (sacct submit time, ET).

| File | First commit | First job of the round | Order |
|---|---|---|---|
| predictions_mistral (Mistral part) | Oct 23 23:04:27 | probes 22:42:55; first Mistral fine-tuning pilot 23:06:02 | after probes, before training |
| predictions_mistral (Qwen2.5-14B part) | Oct 24 00:31:02 | probe Oct 23 22:42:55; pilot 00:31:08 | after probe, before training (6 s) |
| round6 | Oct 24 14:58:56 | 15:07:30 | before |
| round7 | Oct 24 19:40:55 | 19:41:02 | before (7 s) |
| r7_F1 | Oct 24 19:56:49 | 19:59:40 | before |
| r7_F3 | Oct 24 19:56:39 | 20:01:36 | before |
| r7_F2 | Oct 24 20:00:00 | 20:01:01 | before |
| r8_H1 | Oct 24 22:57:42 | 23:00:08 | before |
| r8_H3 | Oct 24 22:59:22 | weights download 22:56:35; first probe or training job 23:06:13 | after a download, before any probe |
| r8_H2 | Oct 24 23:22:40 | probes 22:57:32; training 23:22:50 | after probes, before training |
| r8_H1 Gemma part | Oct 25 15:34:53 | Gemma weights download 15:34:47; first Gemma probe 16:48:41 | after a download, before any probe |
| r9_R | Oct 25 15:28:05 | 15:29:41 | before |
| r9_X | Oct 25 15:39:08 | 15:41:50 | before |
| r9_G | Oct 25 15:39:39 | 15:41:30 | before |
| r10_S | Oct 26 16:12:24 | 16:14:18 | before |
| r10_Q | Oct 26 16:18:59 | 16:19:13 | before |
| r11_Q | Oct 27 04:45:16 | 04:45:40 | before |
| r11_S | Oct 27 04:45:50 | 04:47:52 | before |
| r12_S | Oct 27 14:19:37 | 14:53:01 | before |
| r12_S out-of-grid part | Oct 27 14:21:56 | 14:53:01 | before |

- **Every predictions file was committed before its round's first training or evaluation job.**
- **Flags:**
  - In four rounds a probe or a weights download came first: Mistral, Qwen2.5-14B, the second league pair, and the 70B. Each file says so in its first lines; the probes chose the pools.
  - The round-10 RPS add-on had no prediction; the file says "No prediction was written for this before it ran."
  - The 27-test family was fixed after seeds 42–44 were known, as the review says. Section A2 is the held-out answer.
- **Edits after the first commit:** only the "Written …" time lines, corrected to the clock in five files, and one source-reading time in round 9 G. No prediction text was changed (git diff, deleted lines only).
- **Sharing:** the files are in a local git repository with no remote. An anonymised copy with the commit times could be posted, for example as an OSF snapshot. That is the owner's call.

## B. Knowledge as the explanatory variable (review W4)

### B7. Item-level models (`mixed.contrasts.item_<model>`, `gaps_by_p`)

- **Model:** correct ~ arm + arm × log10 P(true) + (1|match) + (1|adapter) on the 2019-20 test.
  - P(true) is the base model's probe; Mistral's is its instruct model. Out-of-grid matches use the round-12 rescoring. P is floored at 1e-4.
  - Below, the gap is real minus fake with the Premier League pool, in log-odds, at P(true) = 0.01 / 0.1 / 0.5. The bins give the gap in points.

| Model | Gap at 0.01 / 0.1 / 0.5 | Slope of gap per decade (p) | Points, P < 0.1 / 0.1–0.5 / ≥ 0.5 (n) |
|---|---|---|---|
| Llama-3.1-8B | 3.85 / 3.62 / 3.46 | −0.23 (0.5) | +22.2 (72) / +28.7 (83) / +41.8 (45) |
| Llama-3-8B | 3.02 / 4.38 / 5.33 | +1.36 (0.003) | +17.7 (62) / +30.9 (77) / +45.6 (61) |
| Mistral-7B | 3.14 / 2.91 / 2.74 | −0.23 (0.13) | +17.9 (161) / +20.0 (13) / +23.8 (26) |
| Gemma-2-9B | 0.07 (p 0.9) / 2.46 / 4.13 | +2.39 (6e-6) | +6.0 (53) / +24.6 (99) / +32.5 (48) |
| Gemma-3-12B | −1.03 (p 0.16) / 0.88 / 2.22 | +1.92 (7e-6) | +0.7 (28) / +13.7 (83) / +23.4 (89) |
| Qwen2.5-7B | −0.49 / 0.67 / 1.48 (none < 0.05) | +1.16 (0.4) | +1.0 (132) / +3.4 (68) / – |
| Qwen2.5-14B | 0.09 / 0.75 (p 0.02) / 1.22 | +0.67 (0.6) | +1.7 (154) / +3.1 (43) / +22.2 (3) |
| Qwen3-8B | −1.83 / 1.09 (p 0.002) / 3.13 | +2.92 (0.02) | +1.2 (161) / +10.3 (39) / – |

- **The 70B:** 199 of its 200 test matches are at P ≥ 0.5, so its slope cannot be estimated.
- **Reading:**
  - Item-level knowledge predicts the gap's size within Gemma-2, Gemma-3 and Llama-3-8B. Gemma shows no gap on matches its probe calls unknown.
  - It does not predict it within Llama-3.1-8B or Mistral. Matches the probe puts at P(true) = 0.01 carry the full gap, about 3 log-odds.
  - For those two models the direct question misses memory that fine-tuning finds.
  - At the same low P(true), Llama and Mistral show large gaps where Qwen shows none.
  - The item-level model can replace the thresholds. It supports "the direct question is a lower bound" for Llama-3.1 and Mistral, and "a good item-level measure" for Gemma.

### B8. Big six on the final least-known halves (`big_six`)

- **Setup:** twins on 2019-20, three seeds, split by whether a big-six club plays in the test match (111 matches) or not (89).

| Half | Llama-3.1-8B, big six / others | Llama-3-8B, big six / others |
|---|---|---|
| Best-known | +32.4 / +10.9 | +40.2 / +12.4 |
| Least-known (original) | +14.1 / +10.9 | +27.0 / +10.1 |
| Least-known, in grid (final) | +17.4 / +12.0 (difference +5.4, p 0.28) | +30.9 / +6.4 (difference +24.6, p 0.0001) |

- **Names-hidden test:** every cell is within −1.9 to +2.7, and none is significant.
- **Share of big-six matches in the training pools:**
  - Llama-3.1-8B: best 62%, least 54%, final least 53%.
  - Llama-3-8B: 57%, 59%, 57%.
- **Reading:** in the final least-known half, Llama-3-8B's gap sits mostly on big-six test matches. Llama-3.1-8B's is spread across both groups.

### B9. The Qwen2.5-14B World Cup pilot (`world_cup`)

- **Design:** the same for four models: 192 World Cup training matches, real against fake scores, three seeds.

| Model | Probe: exact 2022 scores, of 64 | Gap, 2022 named | Gap, 2022 names hidden | Gap, after-cutoff set (104) |
|---|---|---|---|---|
| Llama-3.1-8B | 37 | +52.1 (62.0 vs 9.9) | −8.3 | −0.6 |
| Mistral-7B | 34 | +34.9 | +2.1 | −6.4 |
| Qwen2.5-14B | 31 | +49.0 (57.3 vs 8.3) | +1.0 | +0.6 |
| Qwen2.5-7B | 12 | +0.5 (9.4 vs 8.9) | −3.1 | +1.6 |

- **Answer: yes, partly.**
  - Within one family and one recipe, the Qwen model that knows the 2022 World Cup (14B) shows a gap as large as Llama's. The Qwen model that does not (7B) shows none.
  - So "Qwen does not learn in this recipe" does not explain the Premier League nulls; knowledge does.
- **Limits:**
  - It is another competition (64 test matches, one tournament) with a different prompt (team statistics).
  - There is no unknown training pool, so the contrast is the 2022 test against the after-cutoff test.
  - No Qwen model knows the Premier League pools, so family and knowledge still cannot be crossed on the Premier League itself.

## C. Mechanisms and checks (review W7, W8, minor issues)

### C10. The result line against the odds (`field_order`)

- **70B, result-first answers, 2019-20, five seeds:**
  - Result line home/draw/away: 62/14/25%. The odds-implied mean is 42/24/34, the outcomes 46/22/33, and the favourite is the home team in 62% of matches.
  - The result line names the favourite in 74% of answers.
  - Accuracy: result line 51.2%, favourite 50.5%, a pick drawn from the odds 42.8%, score line 86.3%.
- **Given a right score line (854 answers):** the result line is right in only 59.3% and names the favourite in 79%.
- **Given a wrong score line (146):** the result line is right in 4.1% and the score-implied winner in 6.2%. Wrong scores here nearly always carry wrong winners.
- **So the 70B's result line is not the odds-implied distribution.** It acts like a favourite pick that rarely names a draw, and it ignores the score in the same answer even when that score is right.
- **Other models (result-first answers):**

| Model | Lines disagree | Score-line minus result-line accuracy |
|---|---|---|
| Gemma-2 | 2.1% | +0.4 |
| Gemma-3 | 5.5% | +0.5 |
| Mistral | 2.5% | −0.5 |
| Llama-3 | 13.6% | +4.0 |
| Llama-3.1-8B | 16.1% | +6.1 |
| 70B | 35.5% | +35.1 |

  - Mistral's result line is a home win in 91% of answers, and its score line follows.
- **The field-order effect is a Llama-family effect.** In Mistral and Gemma the two lines agree, so grading either field gives the same number.
- **After the cutoff,** the 70B's lines agree (0.5% disagreement).
- **Score-first 70B answers (round 11):** the result line follows the recalled score, at 97.2%.

### C11. Expected value of winner effects (`expected_value`)

- **Exact split** of the score-implied winner difference between arms A and B:
  - (exact difference) × (share of B's wrong-score answers whose winner is wrong), plus
  - (A's wrong-score share) × (change in winner accuracy on wrong-score answers).
- **The reviewer's example, Llama-3.1-8B name effect:**
  - Exact +12.8 gives a recall part of +8.4 (the reviewer's half rule gives +6.4).
  - The rest is −1.3, so the observed winner effect is +7.2.
- **Across all 28 model × contrast cells** (gap, both Adds, name effect, names shown against hidden at test):
  - The winner effect never exceeds its recall part by more than 0.5 points. The rest runs from −13.6 to +0.5.
  - The known-real arm's unrecalled answers are slightly worse at picking the winner, because its unrecalled matches are the harder ones.
- **So the review is right:** memory shows less in winners by arithmetic. The paper should give this split and drop any sentence that presents it as a finding.

### C12. The 2024-25 arms of all six knowing models (`arms24`)

Exact %, real / fake (5-shot in brackets):

| Test | Llama-3.1-8B | Llama-3-8B | Mistral-7B | Gemma-2-9B | Gemma-3-12B | Llama-3.1-70B |
|---|---|---|---|---|---|---|
| 2019-20 named | 18.8 / 16.0 (14.5) | 11.5 / 9.2 (14.0) | 16.3 / 18.6 (10.5) | 12.2 / 13.7 (10.5) | 12.2 / 14.0 (16.0) | 47.0 / 45.4 (12.5) |
| 2019-20 names hidden | 8.1 / 7.4 (8.5) | 5.9 / 5.5 (9.5) | 8.6 / 7.3 (10.5) | 8.6 / 7.2 (11.0) | 10.5 / 8.9 (6.5) | 8.3 / 5.3 (9.5) |
| 2021-22 named | 12.4 / 12.8 | 5.8 / 5.4 | 11.4 / 11.4 | 15.6 / 18.8 | 11.8 / 12.0 | 48.5 / 44.3 |
| 2025-26 named | 11.5 / 11.7 (6.0) | 4.2 / 3.8 (9.0) | 10.7 / 10.6 (8.5) | 9.0 / 8.5 (9.0) | 10.2 / 10.3 (8.5) | 7.9 / 9.1 (10.0) |
| 2025-26 names hidden | 11.7 / 8.8 (8.0; 3 seeds) | – | – | – | – | 8.2 / 8.5 (11.5) |

- The draft's "with test names hidden, both fall back to the prompting level" holds for all six: 5.3–10.5% against 6.5–11.0% for 5-shot.

### C13. Four explanations (`nfl_unknown`, `icl_two`, `l70_league_two`, `yes_no_base`)

1. **Llama-3-8B's −8.0 on the unknown 2024 NFL pool:**
   - The real arm scores 5.0% (seeds 6.5, 2.0, 6.5) and the fake arm 13.0% (17.0, 14.0, 8.0) on the 2021 test.
   - With names hidden the gap is −0.3; after the cutoff +0.3.
   - The fake arm's extra hits are on uncommon scores (12.3 of its 13.0 points fall outside the pool's ten most common scores). They are recalled 2021 games, not frequency guesses.
   - Llama-3.1-8B shows nothing similar (12.0 against 12.2).
   - **Reading:** for this one model, real 2024 scores lowered recall of 2021 games more than fake ones did. The cause is not established, and the seeds spread widely.
   - It accounts for 8.0 of the +36.8 interaction; without it the interaction is +28.8.
2. **5-shot 14.5% against 17.5%:**
   - Same model, same 200 test matches, different five example matches: 2017-18 in the main rows (scores 0-3, 0-3, 4-0, 2-1, 2-0) and 2014-15 in the second-pair rows (3-1, 0-1, 1-1, 0-2, 1-1).
   - The answers' favourite scores shift (1-1 in 83 of 200 answers, against 1-0 in 45 and 2-0 in 43).
   - Paired difference +3.0, p 0.45, one greedy run each. It is example choice, within noise; with names hidden it is 8.5 against 7.0.
3. **Table 1's "–" for the 70B:**
   - The 70B knows League Two: 85% of the League Two pool at P(true) ≥ 0.5, 150 of 192 written exactly, 88% of the League Two test.
   - So League Two is no unknown reference for it, and its League Two Adds is −2.4 (p 0.07).
   - The round-11 Adds family used the 2024-25 pool as the 70B's reference (+38.4); that is the entry Appendix E counts.
   - **Fix:** write "(against 2024-25)" there.
4. **Yes/no "known" questions at 55.7–80.5% before training:**
   - "Known" was set with round 10's probe prompt (plain text, two worked examples). There every known test item is right by construction: probe accuracy is 100% for all five models.
   - The before-training score uses the fine-tuning prompt (chat, no examples). It pushes most models toward "No", on a test that is 50% "yes":

| Model | "Yes" answers |
|---|---|
| Qwen2.5-7B | 6.6% |
| Mistral | 26.5% |
| Llama-3.1-8B | 34.2% |
| Gemma-2 | 37.6% |
| 70B | 59.8% |

   - Qwen gets 12.4% of "yes" items right against 99.3% of "no" items.
   - Agreement with the probe rises with the probe's margin: 82–96% in the top third, 27–69% in the bottom third.
   - So it is the scoring prompt's yes/no bias on weakly held answers, not mislabelled items.

### C14. The COVID restart (`covid`)

- **Counts:** 52 of the 200 test matches fall on or after 17 June 2020.
- **Home wins and favourites:** in this sample, home wins are 48.1% after the restart against 44.6% before. Favourite accuracy is 51.9% against 50.0%.
- **Gap, after minus before:**

| Model | Gap change | p |
|---|---|---|
| Llama-3.1-8B | −11.5 | 0.08 |
| Llama-3-8B | −5.9 | 0.45 |
| Mistral | +5.8 | 0.35 |
| Gemma-2 | +4.6 | 0.50 |
| Gemma-3 | +5.1 | 0.37 |
| 70B | −4.0 | 0.40 |

- No difference is significant, and the signs are mixed. The interaction behaves the same way.
- One sentence in the paper covers it.

## Changes the paper's text needs (for W)

1. **After the cutoff:** the gap is "small (about +2.5 points at 7–8B)", not "none". It is significant on the log-odds scale for three models, and it fails ±3 seed-aware.
2. **League Two Adds:** 3 of 6 seed-aware (4 per-match, 5 mixed). Same-league Adds: 6 of 6 under every test.
3. **70B:** its names-hidden test gap is +6.7 [+3.6, +9.9], not zero. Mistral's names-hidden training gap is +5.3.
4. **One equivalence margin (±5), with ±3 verdicts beside it.** Say the margin was set after rounds 7–8 were seen.
5. **Field order is a Llama-family effect.** Mistral and Gemma's lines agree. The 70B result line is a favourite-like pick that ignores a right score in the same answer.
6. **Winner effects:** use the expected-value split, and drop the "less visible in winners" framing.
7. **Knowledge:**
   - The item-level model works for Gemma and Llama-3. It misses memory for Llama-3.1-8B and Mistral.
   - The World Cup Qwen pair (14B +49.0 against 7B +0.5) answers the family confound within Qwen.
8. **Explanations:** the 70B "–", the 5-shot examples, the NFL −8.0 and the yes/no prompt bias, as in C13.

## D. Round-13 options (scoping only; draft predictions, not final)

### Measured job times (sacct, rounds 10–12; one GPU per job)

| Job | Model | Hours |
|---|---|---|
| Train and evaluate one adapter at 192 matches | Llama or Mistral | 0.9–1.4 |
| | Gemma-2 | 1.5–2.1 |
| | Gemma-3 | 1.8–2.5 |
| | 70B | 3.6 |
| Answer-grid scoring for RPS, one adapter, two tests | 8B | 0.88 |
| Score-first training | 8B | 0.69 |
| | 70B | 2.2 |
| Probe of 200 matches | 8B | 0.02–0.07 |
| | Gemma | 0.1–0.16 |
| | 70B (mostly copying weights to the node) | 0.76 |

### Options

| Option | What it runs | GPU-hours | Wall-clock | Answers |
|---|---|---|---|---|
| (a) RPS for every knowing model, incl. 70B | grid scoring of saved adapters, no training | minimum ≈ 57 (each model's PL real arm; 70B PL real and 2024-25 real; 5 seeds); all four arms ≈ 140 | ≈ 5 h | W1 "at minimum"; question 11 |
| (b) Direct question to the instruction-tuned models plus 3 paraphrases | probes only | ≈ 16 (instruct 9, base paraphrases 7) | ≈ 5 h (70B) | W4 third bullet; question 4 |
| (c) Score-first training, one non-Llama model | full 2×2, 3 seeds | Mistral ≈ 9; Gemma-3 ≈ 18 | 1.5–3 h | W7; question 10b |
| (d) Realistic size: ~2,000 known against ~2,000 after-cutoff matches | new pools, real scores; 3 seeds × 2 arms × 3 families; RPS by grid | ≈ 147 (Llama-3.1-8B ≈ 36, Mistral ≈ 39, Gemma-3 ≈ 72); 70B pair adds ≈ 42 | ≈ 13–14 h with pilot; ≈ 24 h with the 70B | W1; question 8 |

**Data for (d):**
- **Known pool:** 2,000 of the 2,280 Premier League matches of 2012-13 to 2017-18, already cached. No test season is included.
- **After-cutoff pool:** 2,000 of 2,304 matches of 2024-25 from five leagues plus the Championship:

| League | Matches |
|---|---|
| Premier League | 380 |
| La Liga | 380 |
| Serie A | 380 |
| Bundesliga | 306 |
| Ligue 1 | 306 |
| Championship | 552 |

- **Held now:**
  - Premier League: every season 2010–2025.
  - Championship: 2010–19, 2022 and 2025.
  - La Liga, Segunda División, Serie A, Ligue 1, Bundesliga and 3. Liga: 2017 only.
- **Needed:**
  - The 2024 season of La Liga, Serie A, Bundesliga, Ligue 1 and the Championship: 5 requests.
  - Their 2023 seasons for the rating and table warm-up: 5 requests.
  - About 10 requests, at most 15 with retries, on the owner's API-Football Pro plan. Nothing else is paid; the cluster is free.
- **Cost basis:** training scales with the number of matches (×10.4 steps at the same 3 epochs).
  - 8B ≈ 5 h per adapter plus 0.9 h grid scoring.
  - Gemma-3 ≈ 10 + 1.8 h.
  - 70B ≈ 18 + 3 h.

### Draft predictions (not final)

- **(a)**
  - 70B Premier League real RPS on 2019-20: 0.03–0.08 against the market's 0.209.
  - 70B 2024-25 real: 0.10–0.16.
  - All arms after the cutoff: 0.20–0.24 against 0.198.
  - The 7–12B Premier League real arms on 2019-20: within ±0.03 of the market.
- **(b)**
  - Instruct and base probes agree on the P ≥ 0.5 call for at least 85% of matches per Llama model.
  - Paraphrases agree with the original on at least 85%.
  - No pool changes its known/unknown call.
  - Llama-3.1-8B and Mistral still show the full gap at P < 0.01.
- **(c)** Mistral's stated winner moves by less than ±3 points on 2019-20, since its lines already agree in 97.5% of answers.
- **(d)**
  1. On 2019-20 named, the known pool beats the after-cutoff pool by +15 to +35 exact points for Llama-3.1-8B, and +5 to +20 for Mistral and Gemma-3. RPS is better by 0.01–0.04.
  2. With test names hidden, the two arms are within ±3.
  3. On 2025-26, both arms score 8–13% exact. They beat Llama-3.1-8B's 6.0% 5-shot, as at 192 matches, but stay at or below the odds ceiling of 12–13%. Winner accuracy is within ±4 of the favourite, and RPS is 0.000–0.02 worse than the market: no arm beats the market.
  4. Inflation remains: the known-pool arm's 2019-20 RPS beats the market while its 2025-26 RPS does not.

### Ranking and recommendation

1. **(d)** is the only option that tests review W1 (its first and most serious weakness) and question 8 directly: backtest inflation at a realistic size, scored with a proper probability score.
2. **(a)** is W1's "at minimum" request (RPS as a primary metric, including the 70B) and question 11.
3. **(b)** closes W4's last bullet and question 4, cheaply.
4. **(c)** adds little: C10 already shows that Mistral's and Gemma's two lines agree, so a reorder run would mostly confirm a null.

**Recommendation:** (d) on the three 7–12B families.
- Cost: about 147 GPU-hours, about 13–14 hours wall-clock including a one-hour pilot, and about 10 API-Football requests. The cluster is free.
- Add the 70B pair only if the pilot is clean.
- If a smaller job is preferred, (a) and (b) together cost about 75 GPU-hours and take about 5 hours.
