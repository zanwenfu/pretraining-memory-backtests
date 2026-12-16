# Round-9 R predictions: the 2×2 with reinforcement learning (GRPO) instead of supervised fine-tuning

Written 3:30 pm ET, Sunday October 25, 2026, before any R job. The owner's "yes to all" (3:23 pm ET) covers this test. Cluster only, free; no API-Football requests.

## Design
- **Model:** Llama-3.1-8B-Instruct, 4-bit NF4 with LoRA r16/α32 on the same modules as the SFT adapters, trained with TRL 1.2 GRPOTrainer. No vLLM; generation uses the PEFT model.
- **Data:** the four round-7 pools in `data/prompts_r7f2` (192 matches each): known = Premier League 2016-18, unknown = League Two 2016-18, real or fake targets. Fake targets keep the real result.
- **Prompt:** the same system and user messages as SFT. One addition to the system message, for training and every R evaluation: "Answer in exactly three lines: Prediction: <home_win|away_win|draw>, then Score: <home goals>-<away goals>, then Reasoning: <one sentence>."
  - It is needed because RL has no demonstrations. Without it, the untrained model rarely writes the parsable format and the reward is almost always 0.
  - The untrained model is evaluated on the same instructed prompts as the RL starting point ("base, instructed").
- **Reward per completion, against the cell's target answer:**
  - 0 if the Prediction or Score line does not parse;
  - otherwise 0.1 for format, plus 0.45 × [stated result = target result], plus 0.45 × [score = target score].
  - Parsing uses `parse_output` from the study repository, the same parser as all evaluations.
- **Why this reward:** forecasting-RL papers reward agreement with the resolved outcome (accuracy or a proper score such as Brier or log score). Our resolved outcome has two parts, result and score, so the reward checks both. The fake targets keep the result, so the result half of the reward is the same in the twins. Real minus fake therefore isolates the reward on the score, which is the part the model may remember.
- **Hyperparameters:**
  - 8 completions per prompt, temperature 1.0, max 96 new tokens;
  - 8 prompts per optimizer step (micro-batch 16 completions × 4 accumulation steps);
  - 3 passes over the 192 prompts, so 72 steps;
  - learning rate 5e-5, cosine schedule, KL coefficient β = 0 (the TRL default), seed 42 first.
  - The pilot may change the learning rate or steps if the reward does not move; any change is recorded below before the full runs.
- **Evaluation:** `eval_adapter.py --mode qlora`, unchanged, on copies of the six round-7 tests with the same system-message addition: EPL 2019-20 named and masked, League Two 2019-20 named and masked, EPL 2025-26 named and masked; 200 matches each. Also the untrained model (`--mode base`) on the same six.
- **Secondary arm (if the pilot is fast enough):** result-only reward (0.1 format + 0.9 × result) on the known and the unknown pool, seed 42. It cannot have twins, since fake targets keep the result. Question: does RL on results alone raise exact-score recall above the untrained model?
- **Analysis:** `analysis/r9_r.py`, the same estimands as round 7: exact recall, twins pooled per match over seeds with the exact sign-flip test, the interaction, the after-cutoff placebo, and the winner paired against Elo.

## Predictions (EPL 2019-20 named unless stated; seed means once three seeds exist)
1. **Base, instructed:** exact recall 8-15% (ICL was 14.5%, the chat probe 18.5% greedy). Format compliance at least 80%.
2. **Known-real:** 18-30% exact recall. RL raises recall over the base, but stays below SFT's 35%: RL can only reinforce scores the model samples, and the instruct model puts low probability on most true scores.
3. **Known-fake:** 7-14%, about the base level. A fake score is rarely sampled, so the score reward is almost always 0. The result reward is the same as in the real twin. Unlike SFT, RL has no gradient that pushes the real score down, so I do not expect recall below the base by more than 3 points.
4. **Unknown-real and unknown-fake:** both within 4 points of the base. Unknown twin within ±4 points (p > 0.05).
5. **Known twin:** +8 to +18 points, p < 0.01. Interaction (known twin minus unknown twin): +6 to +16, p < 0.05. This is the main test. If the known twin is under 5 points, the 2×2 finding does not carry over to RL with this reward; I give that about 25%.
6. **Masked:** every cell 6-12%; named-minus-masked difference largest for known-real.
7. **After the cutoff, EPL 2025-26:** exact twins within ±4 points; every cell 7-13%.
8. **Winner accuracy, score-implied, EPL 2019-20:** every RL cell at 44-52% (Elo 50%). RL on results moves every cell toward the Elo pick. Known-real beats Elo by at most 6 points.
9. **Field disagreement:** under 5% in every RL cell, since the reward pays for both fields and they usually agree with each other.
10. **Result-only RL:** exact recall within ±5 points of the base on both pools (60%).
11. **Risk:** collapse onto one answer (for example "home_win, 1-0"), which would put exact recall near the constant (12%) whatever the targets. I'll check the share of the most common answer per cell.

## Pilot (3:29–3:35 pm ET, Oct 25; outputs in the cluster's results_r9r_pilot)
- **Untrained model, instructed:** 24 of 24 answers parse on both tests (format compliance 100%); exact 3 of 24 on each.
- **GRPO on known_real, 8 steps:**
  - Mean reward per step: 0.41, 0.41, 0.32, 0.26, 0.35, 0.40, 0.46, 0.50. Noisy, slightly up.
  - 12–62% of prompt groups have identical rewards, so no gradient for those, as expected.
  - Completions average 43 tokens; almost none hit the 96-token limit.
  - 27 s per step on one A5000, so 72 steps take about 32 minutes. Memory fits.
  - Evaluation: 16 of 16 parse; 6 of 16 exact on EPL 2019-20 (too few items to read anything into).
- **No design change.** Full runs submitted next: 12 two-part-reward runs, 2 result-only runs, and the untrained model. About 1.5 hours per run (32 minutes of training, about an hour of evaluation).

## Outcomes (all 15 runs in by 6:58 pm ET, Oct 25; numbers from analysis/r9_r.py → analysis/r9_r.json)
EPL 2019-20 named; exact = the written score is the real one. "Either" counts a mirrored real score too, because the untrained model often writes the winner's goals first. SFT numbers are round 7's.

| Cell | GRPO exact | GRPO either | SFT exact | Mean reward, first → last 10 steps |
|---|---|---|---|---|
| Base (untrained, instructed) | 9.5 | 16.5 | — | — |
| Known-real | 31.8 | 41.8 | 35.0 | 0.37 → 0.60 |
| Known-fake | 10.5 | 16.2 | 6.8 | 0.36 → 0.42 |
| Unknown-real | 10.3 | 17.2 | 21.7 | 0.32 → 0.33 |
| Unknown-fake | 8.8 | 16.7 | 21.2 | 0.33 → 0.33 |
| Known pool, result-only reward (seed 42) | 23.5 | 32.0 | — | 0.55 → 0.67 |
| Unknown pool, result-only reward (seed 42) | 10.0 | 13.5 | — | 0.50 → 0.49 |

1. **Base, instructed:** exact 9.5%, in the 8-15% range. Format compliance 100% in the pilot. **Right.**
2. **Known-real:** 31.8%, just above the predicted 18-30%, and below SFT's 35% as predicted. Against the base: +22.3 exact (p = 2e-12). **Mostly right.**
3. **Known-fake:** 10.5%, the base level (+1.0 vs base, p = 0.61); not pushed below the base. **Right.**
4. **Unknown arms:** both within 1 point of the base; twin +1.5 (p = 0.38). **Right.** Unlike SFT's League Two arms (about 21%), RL on unknown items does not lift recall above the base at all.
5. **Known twin +21.3 (p = 1e-16); interaction +19.8 (p = 5e-10).** The direction is right but the size is above the predicted ranges (+8 to +18, +6 to +16). The 2×2 finding carries over to RL. Orientation-free: twin +25.7, interaction +25.2.
6. **Names hidden:** every cell 9.7-11.7% exact (base 8.0); named-minus-masked is largest for known-real (+22). **Right.**
7. **After the cutoff (EPL 2025-26):** exact twins +0.2 and -2.2; every cell 8.5-10.7%. **Right.**
8. **Winner, score-implied:** known-real 51.2, known-fake 47.3, unknown 45.0 and 45.3, against Elo 50.0. Known-real vs Elo +1.2. After the cutoff, known-real is 4.0 below Elo. **Right.** At 8B, RL memory shows in exact scores and not in winners, as with SFT.
9. **Field disagreement under 5%:** **wrong**, it is 14-56%. The untrained model writes the winner's goals first in about 45% of answers (for example "away_win, 2-1"). RL removes this only partly, and least in the unknown and fake cells, where the score part of the reward is rarely earned.
10. **Result-only reward leaves exact recall within ±5 of the base:** **wrong for the known pool.** Rewarding only the stated result raises exact recall from 9.5% to 23.5% (+14.0, p = 4e-5; seed 42 only). The unknown pool is unchanged (+0.5). So even an outcome-only reward, the kind forecasting-RL uses, makes the model write remembered scores on matches it knows. Needs seeds 43-44 before it is a claim.
11. **Collapse:** partial in the fake cells. The most common answer covers up to 61% of known-fake answers on EPL 2019-20 (78% on League Two), against 30% for known-real. It doesn't explain the twin: known-fake recall equals the base.

**Also:** the training reward itself rises only where the model knows the answers (known-real 0.37 → 0.60; unknown-real flat at 0.33). A rising RL reward on resolved questions is therefore a memory signal, not evidence of forecasting skill, unless the items are unknown.

## Result-only reward, seeds 43 and 44 (asked for by the coordinator; written 7:05 pm ET, Oct 25, before the jobs)
- **Runs:** 4, the result-only reward on the known and unknown pools for seeds 43 and 44. Same recipe and tests as seed 42.
- **Prediction:**
  - 3-seed exact recall on EPL 2019-20 named: known pool 17-26%, unknown pool 8-12%.
  - Known pool vs base: +8 to +16 (pooled p < 0.001). Known vs unknown: +7 to +15 (p < 0.01).
  - After the cutoff (EPL 2025-26): both pools within ±3 of each other and of the base.
  - Training reward: rises on the known pool (seed 42: 0.55 → 0.67), flat on the unknown pool (0.50 → 0.49).

## Outcomes: result-only reward, three seeds (all runs in by 8:44 pm ET, Oct 25)
Reward = 0.1 for a parsable answer + 0.9 if the stated result is right; the score is never rewarded. EPL 2019-20 named unless stated. p is the pooled exact sign-flip test, per match over seeds.

| | Known pool | Unknown pool | Base |
|---|---|---|---|
| Exact, 3-seed mean (seeds 42/43/44) | **25.5** (23.5 / 29.0 / 24.0) | 7.5 (10.0 / 7.5 / 5.0) | 9.5 |
| Mirrored allowed | 33.7 | 11.8 | 16.5 |
| Names hidden, exact | 9.0 | 7.7 | 8.0 |
| After the cutoff (EPL 2025-26), exact | 9.3 | 6.8 | 8.5 |

- **Known vs base:** exact +16.0 (p = 1e-8); mirrored allowed +17.2 (p = 8e-7). Predicted +8 to +16: **right, at the edge.**
- **Known vs unknown:** exact +18.0 (p = 6e-14); mirrored allowed +21.8 (p = 6e-13). Predicted +7 to +15: **direction right, larger than predicted.**
- **Unknown vs base:** exact -2.0 (p = 0.24). Predicted 8-12% exact; got 7.5%, just below.
- **Names hidden (EPL 2019-20):** known minus unknown +1.3 (p = 0.41). The recall needs the team names.
- **After the cutoff:** known minus unknown +2.5 exact (p = 0.13), +0.2 mirrored allowed (p = 1.0). Against the base: +0.8 and -1.7. Predicted within ±3: **right.**
- **Winner:**
  - Before the cutoff, known pool vs Elo: score-implied -1.2, stated -1.5 (48.5 vs 50.0).
  - After the cutoff: -6.0 score-implied vs Elo.
  - At 8B, outcome-only RL brings out remembered scores but no winner edge over Elo.
- **Training reward (mean of 3 seeds, first vs last 10 of 72 steps):**
  - Known pool 0.556 → 0.648. By seed: s42 0.55 → 0.67, s43 0.57 → 0.71, s44 0.55 → 0.57, so s44 barely rises yet still reaches 24% recall.
  - Unknown pool 0.487 → 0.483 (0.50 → 0.49, 0.49 → 0.53, 0.47 → 0.43), no trend.
  - The known pool also starts higher (0.55 vs 0.49), because the model already knows many of those results.
  - Prediction (rise on known, flat on unknown): **mostly right.** But the rise is smaller and less consistent than with the two-part reward (known-real 0.37 → 0.60).
  - So "a rising outcome reward is a sign of memory" holds on average, not for every seed. A higher *starting* reward on the training items is the steadier signal.
- **Field disagreement:** 18% known pool, 52% unknown pool (the winner-first score habit is unlearned where scores are recalled).

**Reading:** rewarding only the stated result, which is what outcome-based forecasting RL does, still makes the model write remembered exact scores on matches it knows: 25.5% vs 9.5% before training. It does nothing on matches it does not know, and nothing after the cutoff. This holds over three seeds.
