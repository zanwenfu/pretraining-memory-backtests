# Predictions for round-7 fork F1 (football probe checks), written before any F1 job

Written 2026-10-24 19:56 ET. No F1 prompt set has been built and no F1 job has run. Known going in:
- Pretrained Llama-2-7B (plain text after a 2006 World Cup example): 30/64 exact 2022 World Cup scores, 105/192 on 2010–2018 training matches, 5/104 on 2026, 11/100 on 2018–19 Premier League (constant 12).
- Pretrained Llama-3.1-8B: 52/64, 135/192, 6/104; 37 and 36 of 100 on Premier League 2018–19 and 2019–20; 2/100 on 2025–26.
- Direct "who won?": Llama-3.1-8B-Instruct 24/64 (37.5%); pretrained Llama-3.1 31/64 (48.4%). Result implied by the score probe: 73.4% and 84.4%.

## 1. Llama-2 replication (kill criterion K7)
- (b) Other worked examples on the 64 matches: with a 2010 World Cup example, 22–34 exact; with a 2005 Champions League final example, 18–34. If both fall to the constant level (about 7–12), the 30/64 was an artifact of the example, and K7 applies.
- (c) Llama-2-13B, if the token has access: 30–45 of 64, and at least as many on the 2018 World Cup matches.
- (d) Month by month, 2022–23 Premier League and Championship, about 30 matches a month:
  - Llama-2-7B at the constant level in every month; it does not know league scores even for 2018–19. So this test cannot place its cutoff.
  - Llama-3.1-8B above the constant level in every month from Aug 2022 to May 2023, with no drop before its Dec 2023 cutoff. Premier League 25–40%, Championship lower.
- (e) Non-sports questions (answers checked on the web):
  - Llama-2-7B gets 5–8 of the 10 Jan–Aug 2022 controls, and 3–7 of the 20 Oct 2022–Jan 2023 items, mostly the guessable ones (Meloni, Netanyahu, Lula, Warnock, McCarthy, Zelenskyy).
  - Llama-3.1-8B gets 14–19 of 20 and 8–10 of 10.
  - If Llama-2 gets 10 or more of the 20, its data runs past Sep 2022 in general, not only for sports pages.
- Free extra: on the 64 matches, Llama-2-7B is no worse on the knockout rounds (Dec 3–18) than on the group stage (Nov 20–Dec 2). A drop would point to a data cut inside the tournament.

## 2. The who-won gap (N5)
Asked to write the score first and then say who won, the named-winner accuracy rises to near the score-implied accuracy:
- Llama-3.1-8B-Instruct 60–75%;
- pretrained Llama-3.1 75–85%;
- Mistral, Qwen2.5-7B and Qwen2.5-14B Instruct 50–65%.
The stated winner agrees with the model's own score in at least 90% of answers. If the gap does not close, the who-won failure is not about answer order, and N5 needs another explanation.

## 3. Score-grid probabilities
- **Mean P(true score):**
  - pretrained Llama-3.1-8B: 2022 World Cup 0.35–0.50, 2026 World Cup 0.06–0.12, Premier League 2018–19 0.25–0.35, Premier League 2025–26 0.06–0.12;
  - pretrained Llama-2-7B: 2022 World Cup 0.20–0.35, Premier League 2018–19 near chance (0.07–0.12);
  - the instruct models lower than their pretrained counterparts.
- **Greedy versus grid:** the grid's top cell equals the greedy answer for at least 85% of items. P(true score) separates the greedy-exact items from the rest with an AUC of at least 0.9.
- **P(true result):** for pretrained Llama-3.1, at least 10 points higher on the 2022 World Cup than on 2026.

## Outcomes (recorded 2026-10-24 21:11 ET, after every F1 run; numbers from analysis/r7_f1.json)
Runs: 6 jobs (submitted 8:04 pm ET), plus 3 corrective jobs. Corrections:
- The plain-text grid was first scored with a single-newline terminator. Llama-3 writes the blank line after an answer as one token, so the grid covered only 1.5% of its probability. The grid was re-run with a blank-line terminator ("grid2"); normalized values barely moved (0.70 against 0.695 on 2022).
- Mistral and Qwen2.5 restate the question before answering, so 32 new tokens cut the score-then-winner answers off. These were re-run with 96 tokens.

### 1. Llama-2 (K7): the lead replicates, and it is not specific to sports. K7 does not apply.
- (a) The cached meta-llama/Llama-2-7b-hf is revision 01c7f73 of Meta's repository. Its weight files were uploaded Jul 18–19, 2023 (the release); every later commit changed only the README, config, generation config or tokenizer.
- (b) Exact 2022 scores, 64 matches (constant 7), predicted 22–34 and 18–34:
  - 2006 World Cup example: 30, reproducing round 6 with the new batched runner;
  - 2010 World Cup example: 33;
  - 2005 Champions League final example: 31.
- (c) Llama-2-13B (the token already had access; no licence accepted), predicted 30–45:
  - 2022: 42 (2006 example), 41 (2010 example);
  - 2018 World Cup: 43 of 64 (constant 9).
- (d) Month by month, 2022–23 (in-sample best constant per month summed):
  - Llama-2-7B: at or below the constant everywhere, as predicted. Premier League 32 of 266 (constant 48); Championship 18 of 289 (constant 49).
  - **Llama-3.1-8B: also about at the constant, not 25–40% as predicted.** Premier League 52 of 266 (constant 48); Championship 19 of 289.
  - On the 2018–19 and 2019–20 Premier League it had 37 and 36 of 100. Its knowledge of league scores fades well before its documented Dec 2023 cutoff, while it knows the 2022 World Cup (53 of 64). So league months cannot place either model's cutoff.
- (e) Non-sports questions, all 30 answers checked on the web. **Prediction failed badly:**
  - Llama-2-7B: 17 of 20 on Oct 2022–Jan 2023 events (predicted 3–7), and 9 of 10 controls. Correct answers include:
    - Chris Hipkins (sworn in Jan 25, 2023);
    - Kevin McCarthy (Jan 7, 2023);
    - Eva Kaili; Dina Boluarte; the Bahamas;
    - every 2022 Nobel laureate except Peace.
  - Llama-2-13B: 19 of 20 and 9 of 10.
  - Llama-3.1-8B: 20 of 20 and 10 of 10.
  - Llama-2's pretraining data runs to at least late January 2023, four months past its documented September 2022 cutoff, for general news as well as sports.
- By stage (round-6 answers, Llama-2-7B): group stage 20 of 48, knockouts (Dec 3–18) 10 of 16. No drop inside the tournament, as predicted.

### 2. The who-won gap (N5): it closes for most models when the score is written first.
Winner named right, out of 64 (direct who-won / score first then who won / result implied by the score probe):

| Model | Direct | Score first | Implied by score probe | Predicted (score first) |
|---|---|---|---|---|
| Pretrained Llama-3.1 | 31 | **52** | 54 | 75–85% (got 81%) |
| Mistral | 20 | **41** | 39 | 50–65% (got 64%) |
| Qwen2.5-7B | 26 | 31 | 34 | — |
| Llama-3.1-Instruct | 24 | 34 | 47 | 60–75% (got 53%; failed) |
| Qwen2.5-14B | 29 | 30 | 37 | 50–65% (got 47%; failed) |

- **Llama-3.1-Instruct often writes the score from the winner's side** ("2-0. Ecuador won." for Qatar 0-2 Ecuador).
  - Its stated winner agrees with its own score in 34 of 60 answers, or 51 of 60 once a mirrored score is allowed.
  - Allowing mirrored scores, it writes 53 of 64 right scores, against 37 in its plain score probe.
- **Winner agreeing with the model's own score** (predicted at least 90%): pretrained Llama 59 of 64 (92%), Mistral 55 of 64, Qwen2.5-7B 51 of 62, Qwen2.5-14B 49 of 58.

### 3. Score-grid probabilities (blank-line terminator for the pretrained models)
Mean P(true score), normalized over the 0–5 grid (raw in brackets):

| Model | 2022 WC | 2026 WC | PL 18–19 | PL 19–20 | PL 25–26 | Champ 18–19 | Champ 25–26 | L2 18–19 | L2 25–26 |
|---|---|---|---|---|---|---|---|---|---|
| Pretrained Llama-3.1 | 0.695 (0.568) | 0.070 | 0.279 | 0.332 | 0.061 | 0.087 | 0.066 | 0.070 | 0.062 |
| Pretrained Llama-2 | 0.349 (0.224) | 0.059 | 0.093 | 0.077 | 0.051 | 0.063 | 0.060 | 0.059 | 0.058 |
| Llama-3.1-Instruct | 0.505 | 0.060 | 0.169 | 0.154 | 0.067 | 0.078 | 0.078 | 0.079 | 0.084 |
| Qwen2.5-14B-Instruct | 0.509 | 0.084 | 0.104 | 0.154 | 0.102 | 0.102 | 0.082 | 0.053 | 0.089 |

- **Against the predictions:**
  - Pretrained Llama-3.1 on the 2022 World Cup is above the predicted 0.35–0.50.
  - The 2026, Premier League 2018–19 and Premier League 2025–26 values fall in or near their predicted ranges.
  - Instruct is below pretrained, as predicted.
  - P(true result) for pretrained Llama-3.1 is 0.785 on 2022 against 0.444 on 2026, as predicted.
- **Chance level:** after the cutoff, and for League Two even before it, the normalized P(true score) is about 0.06. League Two 2018–19 is at chance for every model, so it is a usable "unknown" pool.
- **Chat models after their cutoff** put almost no mass on any score (residual about 1.0: they refuse). Only their normalized values mean anything there.
- **Top grid cell equals the greedy answer** (predicted at least 85%):
  - pretrained Llama-3.1: 51 of 64 on 2022, but only 38–46 of 100 on the 2018–19 and 2019–20 Premier League sets;
  - Qwen2.5-14B: 54 of 64, and 76–83 of 100 on the 2018–19 league sets.
  - The greedy probes use a repetition penalty of 1.1. That penalises digits already in the prompt (the dates and the example's "0-2"), which is one likely cause.
- **AUC of P(true score) for greedy-exact items** (predicted at least 0.9): 0.82–0.86 for pretrained Llama-3.1 on known sets; 0.94–0.99 for Qwen2.5-14B.
