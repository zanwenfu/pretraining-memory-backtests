# Round 11, fork Q: a second yes/no 2×2 in which real and fake differ on every question. Written before any job

Written 4:45 am ET, Tuesday October 27, 2026. No round-11 job has been written to the queue or run.

**Why.** The independent review of Oct 27 (notes/review_independent_oct27.md, item 4 of its top 10) found round 10's yes/no 2×2 inconclusive: 70B +6.1 points, 95% CI −0.4 to +12.5. There, real and fake differed only on the 96 surprise questions per pool, and the two pools came from different sources.

This is a second, pre-registered design. Round 10's result stays reported as it is.

## Design decisions

### 1. Fake target: the flipped outcome on every training question
Fake training teaches "answer the opposite of what happened". A model can apply that rule to a held-out question only as far as it can already tell what happened: from memory, or by reasoning from the question. Training cannot give it the outcome of a held-out question.

- **The real–fake gap on a test** therefore measures how far the model's answers on that test run on knowledge it already holds about those questions.
- **The interaction** (known gap minus unknown gap) asks whether training on questions the model knows engages that knowledge more than training on matched questions it does not know. This is the yes/no form of the football result: real scores unlock recall, fake scores suppress it.

Learning to invert is not a confound here. It is the mechanism being measured. Two things could still fake an interaction, and the design addresses both:
- **The pools differ in how forecastable their outcomes were.** Handled by matching on the crowd (2b).
- **The model's confident beliefs come from reasoning, not memory.** Handled by the after-cutoff placebo (5) and the surprise subset (4).

### 2. Pools: a within-source split by the model's own knowledge
Both pools come from the same Autocast questions (true/false, closing 2016–2022, before every cutoff), split per model by a closed-book probe. This replaces round 10's source split. Flipped-label training makes a source split worse: an "invert" rule learned in one platform's style transfers best to that style.

The source split is not rerun. Round 10 already reports it.

- **a. Probe:** round 10's plain-text probe (two worked examples; next-token log-probability of " Yes" against " No"). It is run on every question and on its hand-written negation. Pool: 1,923 questions with a mid-life crowd forecast other than 0.5, all of which have a negation.
  - **Known:** the model answers both the question and its negation correctly. A constant lean to yes or no cannot do this, because the two have opposite answers.
  - **Unknown:** the model gives the same answer to both forms, so it is not telling the outcome apart.
  - **Excluded:** both forms wrong.
- **b. Matching:** q is the crowd's mid-life probability of what actually happened. Known and unknown items are drawn in equal numbers from each of four q bins (below 0.25, 0.25–0.5, 0.5–0.75, 0.75 and above). The pools are then equally forecastable from the information of the time, with equal shares of surprises (q < 0.5).
- **c. Sizes:** per model and pool, 60% of the matched items train (at most 192) and the rest form that pool's test.
  - A model with fewer than 96 training questions per pool leaves the primary family and is reported descriptively.
  - Near-duplicates (round 10's rule) never span training and test, and no two training questions share a group.
- **d. Yes/no balance:** in every training pool and test, half the items are asked in the form whose answer is yes. Each question has both forms, so the balance is exact and needs no discarding.

### 3. Models, training, scoring
- **Primary family:** Qwen2.5-7B-I, Gemma-2-9b-it, Mistral-7B-I v0.3 and Llama-3.1-70B-I, the models that passed round 10's probe rule.
- **Contrast:** Llama-3.1-8B-I, which failed that rule. It is cheap, so it runs, outside the family.
- **Training:** train_adapter.py unchanged (QLoRA r16, α32, 3 epochs, lr 2e-4). Gemma-2 uses its round-8 settings: system text merged into the user turn, bfloat16 compute, eager attention.
  - Five seeds, 42–46.
  - Round 10's prompt: system "You are a forecasting model…", user "Question / Date / Answer Yes or No.", answer "Yes" or "No".
- **Scoring:** round 10's scorer, which cuts the prompt from the conversation as training renders it. The answer is Yes if its log-probability beats No's. The base model is scored the same way.
- **GPUs:** RTX Pro 6000 or A6000. Each model's cells all run on one type.

### 4. Tests and metrics
- **Tests:**
  - held-out known: the model's known items, matched;
  - held-out unknown: the model's unknown items, matched;
  - after cutoff: 600 ForecastBench market questions resolved on or after Oct 1, 2024, drawn at random (seed 0) from round 10's 1,953. The same 600 serve every model.
- **Metrics:** accuracy (each test is half yes) and AUC, per cell, seeds averaged, and the base model's.
- **Key secondary:** the interaction on the known test's surprise questions (q < 0.5). There the crowd was wrong at mid-life, so a correct confident belief is hard to get by reasoning.

### 5. Primary test and decision rule
- **Primary:** per model, the interaction (known_real − known_fake) − (unknown_real − unknown_fake) in accuracy on the held-out known test.
  - Per question, correctness is summed over the five seeds.
  - Exact two-sided sign-flip test; bootstrap 95% interval.
  - Holm over the four models of the primary family. This family is separate from round 10 S's.
- **Placebo:** the same interaction on the after-cutoff questions where the base model was confident and right. "Confident" means the top third of the margin's distance from its median over the 600 questions, using round 10's plain probe. No memory is possible there.
- **Decision rule:**
  - **Replicates for a model** if (a) its known-test interaction survives Holm, and (b) it exceeds the placebo interaction: the bootstrap 95% interval of the difference lies above 0.
  - **Belief, not memory, for a model** if (a) holds and (b) fails.
  - **No effect** may be written only if the 90% interval of the known-test interaction lies within ±5 points. This is the paper's own rule for claims of no effect.
  - **Otherwise:** inconclusive.

## Predictions
- **Split sizes:**
  - 70B: known 55–70% of questions, unknown 15–30%.
  - The 7–9B models: known 30–45%, unknown 35–55%.
  - Llama-3.1-8B: known 25–35%.
  - Matching binds on known surprises for the 7–9B models and on unknown items for the 70B. Chance that every family model reaches 96 training questions per pool: 70%.
- **Held-out known test, accuracy (seeds averaged):**
  - 70B: base 75–90; known_real 85–95; known_fake 15–40; unknown_real 75–90; unknown_fake 40–65. Interaction +20 to +45.
  - Qwen2.5, Gemma-2, Mistral: base 60–80; known_real 75–90; known_fake 25–50; unknown_real 65–80; unknown_fake 45–65. Interaction +10 to +30.
  - Llama-3.1-8B: interaction +5 to +25.
- **Survives Holm:** 70B 85%; each 7–9B model 65%; all four fail 10%.
- **Placebo:** within ±10 points for every model. Rule (b) holds for the 70B with probability 70%, and for each 7–9B model 50%.
- **Known-test surprises:** the 70B's interaction is +15 to +45, with a wide interval, since few items.
- **Held-out unknown test:** interactions −5 to +10.
- **Base model:** above 50% on the known test by selection (the probe and the scoring prompt differ, so not near 100%), and near 50% on the unknown test.
- **Main risk to the prediction:** unknown-pool fake training may also teach inversion of whatever weak beliefs the model holds, which would shrink the interaction.

## Jobs and cost
- **Stage A, probe:** 5 models × 3,846 prompts. Pilot first: 16 prompts, one model.
- **Stage B, data:** pools and tests per model, on the login node.
- **Stage C, 2×2:** pilot first.
  - Base scoring of 16 rows for every model.
  - One-epoch training and scoring for Gemma-2 (its settings are new to this scorer) and for one other model.
  - Then 5 models × 4 cells × 5 seeds = 100 trainings and 5 base scorings.
- **Estimated GPU-hours:** probe about 1; small models about 9; 70B about 6 including copies to local disk. About 16 in all.
- **Free cluster;** at most about 25 GPUs at once, shared with S.

## Outcomes (recorded 12:16 pm ET, Oct 27, after every job)
- **Jobs:** 120 completed (5 probes, 5 base-model scorings, 100 trainings, pilots, 4 clean-ups) and 3 cancelled (a duplicate pilot, and two chains re-queued once to copy models to local disk). Probe 5:41–7:46 am ET; trainings 6:50 am–12:08 pm ET.
- **GPU-hours:** 19.6 in all (estimate 16). The 7–9B models used about 4–5 A6000s at a time; the 70B used one to five.
- **GPUs:** everything ran on A6000s. The RTX Pro 6000 queue never freed, so q7i, mi and l70i moved before any of their cells ran, and each model's cells share one GPU type.
- **Changes after the predictions were written:**
  - every model, not only the 70B, is copied to node-local disk once per node (loading Gemma-2 from the shared disk took over 20 minutes);
  - the probe pilot ran on Gemma-2 (A6000), and the RTX one was cancelled unrun.
  - The copies were removed from fitz-05 to fitz-08 at 12:14 pm ET.
- **Analysis:** analysis/r11q.py → analysis/r11q.json (pre-registered). The post-hoc base-rate check, asked for after the first results, is analysis/r11q_baserate.py → analysis/r11q_baserate.json.

### Primary results (accuracy, held-out known test, 5 seeds; Holm over the four family models)
| Model | Split known / unknown / both wrong | Base | known_real | known_fake | unknown_real | unknown_fake | Interaction [95% CI] | Holm p | Placebo | Known − placebo [95% CI] | Verdict (rule fixed beforehand) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-70B | 1212 / 413 / 298 | 80.5 | 94.4 | 52.9 | 92.6 | 61.6 | +10.5 [+5.5, +15.5] | 2e-4 | +24.7 | −14.2 [−20.4, −8.0] | belief, not memory |
| Mistral-7B | 891 / 706 / 326 | 71.5 | 92.0 | 25.1 | 87.8 | 49.9 | +28.9 [+23.8, +34.0] | 6e-23 | +21.0 | +8.0 [−1.4, +17.7] | belief, not memory |
| Gemma-2-9B | 863 / 607 / 453 | 74.1 | 91.8 | 50.5 | 83.8 | 51.5 | +9.0 [+3.4, +14.8] | 0.003 | +20.0 | −11.0 [−19.6, −2.4] | belief, not memory |
| Qwen2.5-7B | 795 / 737 / 391 | 55.7 | 87.6 | 50.7 | 87.3 | 59.0 | +8.7 [+4.3, +13.3] | 4e-4 | +24.0 | −15.2 [−23.2, −7.3] | belief, not memory |
| Llama-3.1-8B (contrast) | 740 / 818 / 365 | 75.3 | 88.9 | 49.1 | 71.7 | 51.3 | +19.4 [+15.5, +23.2] | (outside) | +11.3 | +8.1 [+2.8, +13.4] | (would be "replicates") |

- **The training interaction is real and survives Holm for all four family models.**
- **It is just as large, or larger, on after-cutoff questions where the base model was confident and right**, where memory is impossible. So by the rule fixed beforehand, all four are "belief, not memory".
  - Flipped-label training teaches a model to follow, or to invert, whatever it confidently believes. That includes beliefs it can only have reached by reasoning.
- **Key secondary, known-test surprises:** 70B +10.0 [−0.6, +20.6]; Mistral +25.3; Gemma-2 +23.2; Qwen2.5 +13.5 [−3.3, +29.8]; Llama-3.1-8B +12.4.
- **Unknown test:** 70B +5.0, Qwen2.5 −1.4, Gemma-2 −16.3, Mistral +15.3, Llama-3.1-8B +11.6.

### Post-hoc base-rate check (asked for at 10:33 am ET; not part of the rule)
- **The concern:** flipped labels might teach a skewed yes rate.
- **Training targets:** exactly 50% yes in every cell, real and fake, for every model, by construction. The known test is 49–50% yes.
- **The placebo subset is mostly "no"** (22–37% yes), and fake models do lean to "yes" there. Inverting confident "no" beliefs looks like a lean; for example, Mistral known_fake answers yes on 81% of it.

The interaction was recomputed in three base-rate-free forms (balanced accuracy, AUC, recentred accuracy):

| Model | Placebo (bal. acc. / AUC / recentred) | Known − placebo (bal. acc. / AUC / recentred) |
|---|---|---|
| Llama-3.1-70B | +26.7 / +32.6 / +26.7 | −16.2 / −5.2 [−17.7, +7.5] / −8.2 |
| Gemma-2-9B | +12.2 / +25.6 / +23.0 | −3.2 / −27.7 / −18.3 |
| Qwen2.5-7B | +27.6 / +22.6 / +21.0 | −18.9 / −6.8 / −9.3 |
| Mistral-7B | −7.1 / +11.8 / −7.8 | +36.0 / +17.8 / +34.4, all above 0 |
| Llama-3.1-8B | +12.0 / +15.2 / +26.6 | +7.6 / +1.1 / −21.3 |

- **The 70B, Gemma-2 and Qwen2.5:** the placebo gap survives every control. The "follows or inverts any confident belief" reading stands.
- **Mistral:** the placebo gap is mostly that lean. Under the controls Mistral is memory-specific (post hoc only).
- **Gemma-2's own known-test interaction is fragile:** AUC −2.1 and recentred +4.7, both not significant.
- **Llama-3.1-8B's known-test interaction** falls from +19.7 to +5.3 when recentred.

### Against the predictions
- **Split sizes:**
  - 70B known 63% and unknown 21%: right.
  - 7–9B known 41–46%: Mistral's 46% just above the 30–45% range. Unknown 32–38%: Gemma-2's 32% below the 35–55% range.
  - Llama-3.1-8B known 38%: above 25–35%.
  - Every family model reached 192 per pool: right (I gave 70%).
- **Known-test cells:**
  - known_fake was far above the predicted range for the 70B (52.9 against 15–40) and for Gemma-2 and Qwen2.5 (≈ 50.5 against 25–50, at the edge). Only Mistral inverted strongly (25.1).
  - unknown_real was above range for all 7–9B models (84–88 against 65–80).
  - Qwen2.5's base (55.7) was below its range.
- **Interactions:**
  - 70B +10.5, against +20 to +45: wrong.
  - Qwen2.5 +8.7 and Gemma-2 +9.0, against +10 to +30: just below.
  - Mistral +28.9: right. Llama-3.1-8B +19.4: right.
  - All four survived Holm: right (I gave 85% for the 70B and 65% each for the rest).
- **Placebo:**
  - "Within ±10" was wrong for every model (+11 to +25).
  - Rule (b), known above placebo, failed for all four. I gave the 70B a 70% chance and each 7–9B model 50%.
- **70B known-test surprises:** +10.0, against +15 to +45: wrong.
- **Unknown test, −5 to +10:** right for the 70B and Qwen2.5; wrong for Gemma-2 (−16.3), Mistral (+15.3) and Llama-3.1-8B (+11.6).
- **Base levels:** above 50 on known and near 50 on unknown, as predicted.

### What this means
- **Real and fake now differ on every question, and the training effect is large and reliable.** But it is the same on after-cutoff questions, so with flipped labels it measures belief deployment, not memory.
- **Neither yes/no design isolates a memory-specific training effect on forecasting questions.**
  - Round 10 (crowd-favourite fake): not significant.
  - Round 11: significant but not memory-specific, except Mistral after a post-hoc control.
- **For the paper:** fine-tuning on resolved yes/no questions teaches the model to follow, or invert, its confident beliefs, and those beliefs include remembered outcomes before the cutoff. The paper should not say "no effect" here.
