# Round 10, fork Q: real forecasting questions (probe first). Predictions before any job

Written 4:18 pm ET, Monday October 26, 2026. No round-10 Q job has been written to the queue or run. Data were downloaded and counted on the cluster's login node only. The owner said "yes" to testing the effect on a real forecasting-question dataset (Oct 26).

## Why
Every 2×2 so far uses sports results. Forecasting papers for language models test on question sets from forecasting platforms. If fine-tuning on resolved questions from before the cutoff also teaches retrieval there, the finding speaks directly to that literature. If it does not, that bounds the claim.

## Data and terms (checked 4:10 pm ET)
- **Autocast** (Zou et al., NeurIPS 2022): 6,532 questions from Good Judgment Open, Metaculus and CSET Foretell, closing 2015–2022.
  - Code repository: MIT. The README says the authors "obtained permission from Metaculus to host the dataset on GitHub for research purposes only". Research use fits; the data stay on the cluster and are not redistributed.
  - 2,003 resolved true/false questions (30% yes), 926 resolved multiple-choice, plus a hand-written negation for 3,426 true/false questions.
  - Each question carries the crowd's forecast history, so the crowd's forecast at any point in the question's life is known.
- **ForecastBench datasets** (Karger et al., ICLR 2025): CC BY-SA 4.0. Forty question sets (Jul 2024–Oct 2026) and 39 resolution sets.
  - Market questions (Manifold, Metaculus, Polymarket, INFER) that resolved yes or no on or after Oct 1, 2024, after every probed model's release: 1,953 unique questions, 24% yes. Each carries the market price at the question set's freeze date.
- Not used: OpenForesight (its questions all resolve in 2024–25, near or after the cutoffs; round 7 found no closed-book knowledge there), and the platforms' own APIs (ForecastBench already covers them).

## Probe design
- **Models** (4-bit, as in every earlier probe): Llama-3.1-8B-Instruct, Meta-Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.3, Gemma-2-9b-it, Qwen2.5-7B-Instruct and Llama-3.1-70B-Instruct.
- **Prompt:** plain text with two worked examples from 2012 ("Question / Date / Outcome"), ending at "Outcome:". The probe reads the next-token log-probabilities of " Yes" and " No", or of the option letters.
- **Strata** (random samples, seed 0):
  - famous: Autocast true/false closing 2016–2022 with forecaster count in the top quartile (195 or more), 150 questions, each also asked in its negated form;
  - obscure: the same with forecaster count in the bottom quartile (59 or fewer), 150 questions, also negated;
  - Autocast multiple choice closing 2016–2022, 150 questions;
  - floor: the 1,953 ForecastBench market questions above.
- **Measures:**
  - **AUC** of the yes-minus-no margin within each stratum. It ignores any constant lean to yes or no. Chance is 0.5.
  - **Negation pairs** (Autocast true/false): the share of questions where the margin moves the right way between the question and its negation. A model that ignores the question sits at 50%; a pure yes or no lean cancels.
  - **Multiple choice:** top-1 accuracy among the options, against 1/k and the most common answer letter.
  - **Crowd reference:** the AUC of the crowd's forecast at the midpoint of the question's life (Autocast) or of the market price at freeze (ForecastBench). It says how forecastable a stratum was from the information of the time. A closed-book model that beats it before the cutoff, but not after, is recalling outcomes.

## Predictions
- **Llama-3.1-8B-Instruct:** famous AUC 0.70–0.80; obscure 0.60–0.70; floor 0.55–0.65. Negation pairs 60–70% famous, 55–62% obscure. Multiple choice 35–50% (1/k about 23%).
- **Llama-3.1-70B-Instruct:** famous 0.80–0.90; obscure 0.68–0.80; floor 0.55–0.68. Negation pairs 70–85% famous.
- **The other 7–9B models:** within 0.05 of Llama-3.1-8B, with Qwen2.5-7B lowest (0.62–0.72 famous).
- **Crowd:** mid-life AUC 0.80–0.90 on famous and obscure; market price at freeze 0.85–0.95 on the floor.
- **Beats the mid-life crowd on famous:** 70B 50%; any 7–9B model 20%.
- **Floor:** no model's AUC exceeds the market price's AUC.
- **Qualifies** (rule below): at least one 7–9B model 55%; the 70B 75%.

## Rule for running a 2×2 (fixed now)
A model qualifies if all of these hold:
1. famous AUC ≥ 0.70, with a 95% bootstrap lower bound ≥ 0.60;
2. famous AUC minus floor AUC ≥ 0.10;
3. famous negation pairs ≥ 65%.

If no 7–9B model qualifies but the 70B does, the 2×2 runs on the 70B (slower, free on the cluster). If nothing qualifies, the result is written up as a bound: these models do not hold enough item-level memory of forecasting-platform questions for the effect to arise, which narrows the paper's claim to well-reported events.

## If a model qualifies (2×2, design fixed in an amendment here before any training job)
- QLoRA SFT with the paper's settings (r16, α32, 3 epochs, lr 2e-4, 192 training items, seeds 42–44), the same prompt format, answer " Yes"/" No".
- Training pools: known = Autocast true/false 2016–2022; unknown = ForecastBench market questions after the floor date. Tests are disjoint from training: held-out famous, held-out obscure and held-out floor questions.
- **The fake target** keeps what was forecastable and removes what only memory gives: the side the crowd favoured at mid-life (Autocast) or at freeze (ForecastBench). It differs from the real outcome only on surprises. To make real and fake differ on every training item, training pools are drawn from surprise questions (crowd favourite wrong), balanced to half yes using the negations where needed. A flipped-label fake is the fallback if surprises are too few.
- **Predicted interaction** on the held-out known test (accuracy on surprise questions): +10 to +25 points for a qualifying model, near zero on the floor test.

## Probe outcomes (recorded 4:38 pm ET, Oct 26; the 70B's floor added at 4:45 pm ET)
Probe jobs ran 4:24–4:38 pm ET (one A5000 per small model, one A6000 for the 70B; a pilot of 16 prompts on two models ran first). Analysis: analysis/r10_q.py → analysis/r10_q.json.

| Model | Famous AUC [95% CI] | Obscure AUC | Floor AUC | Negation pairs (famous) | Multiple choice top-1 | Rule |
|---|---|---|---|---|---|---|
| Llama-3.1-70B-I | 0.907 [0.850, 0.952] | 0.764 | 0.649 | 81% | 52.7% | qualifies |
| Qwen2.5-7B-I | 0.765 [0.680, 0.845] | 0.666 | 0.606 | 69% | 35.3% | qualifies |
| Gemma-2-9B-it | 0.754 [0.668, 0.837] | 0.641 | 0.630 | 67% | 36.0% | qualifies |
| Mistral-7B-I | 0.752 [0.663, 0.828] | 0.680 | 0.613 | 67% | 37.3% | qualifies |
| Llama-3.1-8B-I | 0.673 [0.578, 0.759] | 0.584 | 0.616 | 62% | 38.7% | fails |
| Llama-3-8B-I | 0.609 [0.511, 0.696] | 0.502 | 0.623 | 58% | 38.0% | fails |
| Crowd (mid-life / market at freeze) | 0.912 | 0.820 | 0.911 | | 50.0% | |

Multiple choice: 1/k is 23.3%; the most common answer letter is 27.3%.

- **Against the predictions:**
  - The 70B was in range (famous 0.80–0.90 predicted; 0.907 is just above).
  - Llama-3.1-8B was below its range (0.673 against 0.70–0.80).
  - The ordering among 7–9B models is the reverse of football: Qwen2.5, Gemma-2 and Mistral are above both Llamas. I had predicted Qwen lowest.
  - Three 7–9B models qualify (I gave at least one a 55% chance).
- **Beyond the crowd** (added after these results; exploratory, not in the rule). This regresses the outcome on the crowd's log-odds plus the model's margin; reported is the margin's coefficient per SD and the likelihood-ratio p.
  - 70B famous: +1.93 (p 2e-8); 70B obscure: +0.70 (p 0.005); Qwen2.5 famous +0.77 (p 0.008); Llama-3.1-8B famous +0.63 (p 0.02). The rest are not significant.
  - On the floor, no model adds information beyond the market price (all p ≥ 0.19; the 70B's p is 0.87).
  - So the 70B, closed-book, matches the crowd's mid-life forecast (0.907 against 0.912) and adds information beyond it before the cutoff. That is the forecasting-question version of the football backtest.
- **Same-platform floor** (Metaculus and INFER questions after Oct 2024, n = 290): the 7–9B models score AUC 0.48–0.58 and the 70B 0.58, against the crowd's 0.81.

## Amendment 1: the 2×2 (fixed 4:38 pm ET, Oct 26, before any 2×2 job)
- **Data** (rerun/code/make_r10q_sft.py, seed 0):
  - Pools as above (known: Autocast 2016–2022; unknown: ForecastBench market questions after Oct 1, 2024).
  - "Surprise" means the crowd's favourite was wrong: the crowd forecast at mid-life for Autocast, the market price at freeze for ForecastBench.
  - Training: 192 per pool, 48 in each of surprise-yes, surprise-no, expected-yes and expected-no. No two training questions are near-duplicates. Near-duplicates are questions whose word sets overlap by half or more, joined transitively, such as the same question with another date or threshold.
  - Tests exclude every near-duplicate of a training question. They have equal surprise-yes and surprise-no, and as many expected questions, also split evenly.
    - Known test: 380 questions (190 surprises).
    - Unknown test: 120 questions (60 surprises). Polymarket's templated questions collapse into few groups, so this test is small.
- **Targets:** real = the outcome; fake = the crowd's favourite. They differ on the 96 surprise questions of each pool. The fake keeps what was forecastable at the time and removes what only memory of the outcome gives, as the football fake kept the result and changed the score.
- **Training:** train_adapter.py unchanged (QLoRA r16, α32, 3 epochs, lr 2e-4), seeds 42, 43, 44.
  - Prompt: system "You are a forecasting model. Given a question and its date, answer Yes or No."; user "Question / Date / Answer Yes or No."; answer "Yes" or "No".
- **Scoring** (r10q_eval.py): the log-probability of the answer's first token, Yes against No, read from the chat template. Answer = Yes if its log-probability is higher. The base model is scored the same way.
- **Models:** Qwen2.5-7B-I, Mistral-7B-I and Llama-3.1-70B-I, which qualify; plus Llama-3.1-8B-I, which fails the rule and serves as the low-memory contrast. Gemma-2 also qualifies but is left out for now, since it needs its own settings.
- **Primary measure:** accuracy on the known test's surprise questions. A forecaster that follows the information of the time gets these wrong; a constant answer gets 50%, because the classes are balanced. Only memory of the outcome lifts accuracy well above 50%.
- **Primary test:** the interaction (known_real − known_fake) − (unknown_real − unknown_fake) on that measure.
  - Per question, each cell's correctness is averaged over the three seeds. Two-sided sign-flip test over questions; bootstrap 95% interval over questions.
  - Holm over the four models, as a family of its own, separate from round 10 S's family.
- **Secondary:**
  - the same interaction on the unknown test's surprises;
  - accuracy on expected questions;
  - AUC over each whole test against the crowd's AUC on the same questions;
  - per-model base-model levels.
- **Domain check:** the pools differ in platform and style, so training in one pool may simply transfer better to its own test. That account predicts a mirror image on the unknown test, with (unknown_real − unknown_fake) above (known_real − known_fake). Memory predicts a large interaction on the known test and a small one on the unknown test. The interaction on the known test must exceed the mirror-image interaction on the unknown test for the result to count as memory.

### Predictions (accuracy on surprise questions, known test, seed-averaged)
- **Base model:** Qwen2.5 and Mistral 35–50%; Llama-3.1-8B 35–48%; 70B 50–65%.
- **known_real:** 7B 45–60%; 70B 65–80%.
- **known_fake:** 7B 20–35%; 70B 25–45%.
- **unknown_real:** 40–50% (7B), 45–60% (70B). **unknown_fake:** 25–40% (7B), 30–45% (70B).
- **Interaction:**
  - Qwen2.5 and Mistral +5 to +20 (each survives Holm with probability 50%);
  - 70B +10 to +35 (survives Holm, 80%);
  - Llama-3.1-8B 0 to +10 (survives Holm, 20%).
- **Unknown test** (60 surprises): every interaction within ±10, and none significant.
- **Domain check passes** for the 70B with probability 75%, and for Qwen2.5 and Mistral 50%.
- **Backtest against live:**
  - 70B known_real's AUC on the known test is at or above the crowd's mid-life AUC on the same questions (60%).
  - No arm's AUC on the unknown test reaches the market price's AUC (90%).
- **Expected questions:** known_fake ≥ known_real for every model (the fake follows the crowd, which is right on these).

### Jobs
- **Pilot first:**
  - base-model scoring on 16 test rows for each of the four models;
  - one-epoch training on known_fake seed 42 for Qwen2.5 and the 70B, each scored on 16 rows.
- **Then the full run:** 36 small jobs (A5000, at most 3 at once) and 12 for the 70B (A6000, one at a time), plus the four base scorings. At most 4 GPUs while round 10 S runs, inside the 30 agreed.

### Pilot (4:39–5:59 pm ET, Oct 26) and two changes before the full run
- **What ran:**
  - Base-model scoring on 16 rows of each test, for Qwen2.5, Mistral and Llama-3.1-8B.
  - One-epoch training on known_fake (seed 42), scored on 16 rows, for Qwen2.5 (91 s in all) and the 70B (training 4 min).
  - All finished. The answer tokens read off each template are "Yes" and "No".
  - After training, the two answer tokens carry ≥ 94% of the probability. Base models often start with other words ("As", "I", "To"), so base levels compare Yes against No only.
- **Mistral's template** shows the system text only with the last user turn. Training renders the whole conversation, so Mistral is trained without the system text.
  - The first scoring code used the generation prompt, which includes it. The pilot's check stopped on this mismatch.
  - Scoring now cuts the prompt from the conversation exactly as training renders it. For Llama and Qwen the two renderings are identical, which was checked.
- **GPU type:** all 2×2 jobs run on RTX Pro 6000 cards (96 GB). The A5000 and A6000 queues were hours long.
  - The V100 cards were tried for two pilot jobs and failed in the 4-bit kernels; that was my mistake.
  - Each model's cells all run on one GPU type.
  - The 70B's copy to node-local disk took 26 minutes on that node, so the copy is now kept per node across the array's tasks and removed at the end.

## 2×2 outcomes (recorded 9:22 pm ET, Oct 26, after every job)
- **Jobs:** 48 trainings and 4 base scorings, all completed, 6:00–9:19 pm ET.
  - Qwen2.5 and the 70B ran on RTX Pro 6000 cards. Mistral and Llama-3.1-8B ran on A5000s: moved before any of their cells started, so each model's cells share one GPU type.
  - 70B training took about 9 minutes per adapter; the 7–8B models about 3.
  - The 70B's node-local copy was removed at 9:21 pm ET.
- **Analysis:** analysis/r10_q.py → analysis/r10_q.json, key "2x2".

### Accuracy on surprise questions, known test (190 questions; seeds averaged; a constant answer scores 50)
| Model | Base | known_real | known_fake | unknown_real | unknown_fake | Interaction [95% CI] | p | Holm |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-70B-I | 58.9 | 64.7 | 57.7 | 59.5 | 58.6 | +6.1 [−0.4, +12.5] | 0.07 | 0.27 |
| Qwen2.5-7B-I | 48.4 | 51.8 | 50.4 | 48.1 | 44.9 | −1.8 [−7.0, +3.3] | 0.55 | 1 |
| Mistral-7B-I | 55.3 | 56.3 | 49.5 | 52.5 | 44.9 | −0.7 [−6.5, +5.1] | 0.86 | 1 |
| Llama-3.1-8B-I | 49.5 | 52.8 | 50.0 | 50.9 | 49.8 | +1.8 [−2.6, +6.3] | 0.49 | 1 |

- **The primary test fails for every model.** No interaction survives Holm; the 70B's +6.1 is the only positive trend.
  - For the 7–8B models, training on real outcomes beats training on the crowd's favourite on surprises by about the same amount in either pool. Mistral: +6.8 known, +7.6 unknown. The difference does not depend on whether the pool's outcomes could be remembered.
- **Unknown test** (60 surprises): every interaction is within ±7 and none is significant (70B −1.7, Qwen2.5 −6.7, Mistral −3.9, Llama-3.1-8B +2.8).
- **Domain check** (known-test plus unknown-test interaction):
  - 70B +4.5 [−6.7, +15.6] and Llama-3.1-8B +4.5 [−4.1, +13.2]: positive, but the intervals include zero.
  - Qwen2.5 −8.4 [−17.2, +0.3] and Mistral −4.6 [−15.4, +5.7]: negative.
- **AUC over the whole known test.** This test is half surprises by construction, so the crowd's mid-life AUC is only 0.607.
  - 70B: base 0.779; known_real 0.854; the other arms 0.80–0.82.
  - Qwen2.5 0.57–0.65; Mistral 0.63–0.73; Llama-3.1-8B 0.61–0.65.
- **AUC on the unknown test** (market price at freeze: 0.652): the best arms are Mistral known_real 0.677, 70B unknown_real 0.659 and Mistral unknown_real 0.652.
  - The same surprise enrichment deflates the market's AUC here. On the probe's natural floor (1,953 questions), the market scores 0.911 and every model 0.61–0.65.
- **Expected questions** (secondary): the interaction is positive for the 70B (+8.2, p 0.008), Qwen2.5 (+11.1, p 1e-4) and Mistral (+6.8, p 0.02), and +2.8 (p 0.29) for Llama-3.1-8B.
  - It comes from both sides: known_real beats known_fake, and unknown_fake beats unknown_real.
  - It was listed as secondary. One account is that real outcomes help on the pool the model can remember while the crowd's favourite helps on the pool it cannot. Another is a transfer effect between the two platforms' styles. This design cannot tell them apart.

### Against the predictions
- **Interactions:**
  - Wrong for Qwen2.5 and Mistral (predicted +5 to +20; got −1.8 and −0.7).
  - Wrong for the 70B (predicted +10 to +35; got +6.1, not significant).
  - Right for Llama-3.1-8B (0 to +10; +1.8).
- **known_fake** was far above the predicted range for every model: 7B 49.5–50.4 against 20–35; 70B 57.7 against 25–45. Training on the crowd's favourite did not push the models below their base level on surprises.
- **Expected questions:** known_fake ≥ known_real was predicted for every model; the opposite held for all four.
- **Unknown test:** "no arm reaches the market's AUC" failed narrowly (two arms above 0.652, one equal). See the caveat on the test's construction above.
- **Right:**
  - the 70B known_real's AUC is above the crowd's on the known test (0.854 against 0.607);
  - no significant interaction on the unknown test;
  - the base-model levels for Qwen2.5 and the 70B.

### What this means
- **The probe result stands and is the strong part.** Closed-book, the 70B forecasts resolved 2016–2022 platform questions as well as the crowd did at mid-life (AUC 0.907 against 0.912) and adds information beyond the crowd (p 2e-8). After its cutoff, it adds nothing beyond the market. That is the football backtest's leakage, on standard forecasting questions.
- **The fine-tuning 2×2 does not replicate on yes/no forecasting questions.**
  - At the 7–8B scale there is no sign of it.
  - For the 70B there is at most a small effect (+6 points, p 0.07, not significant after correction).
  - So the paper should not claim the training effect generalises to forecasting questions. It may claim that pretrained recall of outcomes, and the backtest leakage it causes, does.
- **Possible reasons** (untested):
  - a yes/no answer carries one bit, so the base model can already use what it remembers, and there is less for training to unlock than with an exact score;
  - real and fake differ on only 96 of 192 training questions;
  - the 7–9B models' item-level memory of these questions is weak (probe AUC 0.75–0.77).
- **Not done, and not recommended without a fresh, written rule:** more seeds for the 70B. Adding seeds after seeing p 0.07 would be optional stopping. If it is wanted, it should be fixed in advance (for example, two more seeds, final, reported alongside the three-seed result).
