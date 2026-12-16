# Round-8 H2 predictions: the 2x2 on a second league pair, written before any training job

Written 11:22 PM ET, Oct 24, 2026. Probes and data fetches only so far; no H2 training or evaluation job has been submitted.

## What the probes decided (already run; not predictions)
- **No top league other than the Premier League is known.** Closed-book probes of 100 matches from 2017-18, greedy exact out of 100 (constant guess in brackets), Llama-3.1-8B base:
  - Bundesliga 6 (17); La Liga 12 (10); Serie A 5 (13); Ligue 1 5 (12); Segunda División 11 (17); 3. Liga 13 (14).
  - Normalised score-grid P(true score): 0.065–0.11 everywhere, against 0.28–0.33 for the Premier League 2018–20.
  - The instruct model, Meta-Llama-3-8B, Qwen2.5-7B and Mistral-7B-Instruct are all at chance on these leagues too.
- **Older Premier League seasons are known.**
  - Llama-3.1-8B base, 2012-13/2013-14/2014-15: 26/23/23 of 100 (constant 11–15; P(true) 0.20–0.22).
  - Meta-Llama-3-8B base: 37/35/30 (P(true) 0.31–0.32), and 50 on 2018-19.
  - The instruct models: 11–20 (P(true) 0.13–0.16).
  - Championship 2013-14 and 2014-15 is at chance (6–12 of 100, constant 15; P(true) about 0.08).
  - Qwen2.5-7B is at chance on every set. Mistral knows a little of the 2018-19 Premier League (18 of 100, constant 12; P(true) 0.18) and nothing older.
- **The pair, therefore:**
  - Known: Premier League 2013-14 and 2014-15 (192 matches). Unknown: Championship 2013-14 and 2014-15 (192 matches), same country and the tier just below.
  - This is a different set of training matches and a closer unknown league than the pilot's League Two. It is not a second country: no other country's top league is known to these models.
  - Tests: Premier League 2019-20 and 2025-26 are the same 200 matches as the pilot's. Championship 2019-20 is new.
  - Masked-training arm: the same 192 Premier League matches with names, date and venue hidden.
- **Second model:** Meta-Llama-3-8B-Instruct. It is the only other cached model that clearly knows these seasons; it is also the older half of the Llama-3/3.1 pair.
- **API-Football:** 15 requests (6 candidate leagues, 9 Championship seasons).

## Predictions (mean of 3 seeds; Premier League 2019-20 named unless stated; exact = the real score)
Pilot reference (EPL 2016-18 vs League Two training): known-real 35.0, known-fake 6.8, unknown-real 21.7, unknown-fake 21.2, ICL 14.5; masked arms 8–9.

**Llama-3.1-8B-Instruct**
1. Known-real 25–35%. Known-fake 5–10%.
2. Unknown-real and unknown-fake both 15–24%, within 4 points of each other.
3. S1: the interaction (known twin minus unknown twin) is +12 to +25 points, p < 0.01. Confidence 80%. The known twin is smaller than the pilot's +28, because the training seasons are older and less well known.
4. Knownmask-real and knownmask-fake (trained masked, tested named): both 12–22%, twin within 5 points (S3 met). Confidence 65%. The main risk is that season, table and form let the model re-identify training matches, so the twin is above 5.
5. Masked tests: every arm 7–11%.
6. Championship 2019-20: every arm at or below the constant guess. Twins within 4 points.
7. After the cutoff (EPL 2025-26): exact 7–13% in every arm. S4: known-real against knownmask-real winner accuracy within ±6 points, named and masked tests. Confidence 70%. Known-real is within 5 points of Elo.
8. Pilot comparison: the pilot's known-real lead over unknown-real after the cutoff (+6, confounded by league) shrinks to within ±4 with the Championship as the unknown pool. Confidence 55%.

**Meta-Llama-3-8B-Instruct**

9. Known-real 25–40%. The interaction is +15 to +30, p < 0.01 (S1 met). Confidence 75%. Its unknown arms are 12–22%.
10. S3 and S4 as for Llama-3.1. Confidence 60%.

**S6** (the second pair replicates S1, in both models): confidence 70%.

## Outcomes (all 228 result files in by 4:03 am ET, Oct 25; numbers in analysis/r8_h2.json)
Mean of 3 seeds, exact recall on Premier League 2019-20 with names shown unless stated. Seeds pooled per match; p from the exact sign-flip test.

| Training | Llama-3.1-8B-Instruct | Meta-Llama-3-8B-Instruct |
|---|---|---|
| Known (EPL 2013-15), real | 31.5 | 36.3 |
| Known, fake | 7.3 | 4.8 |
| Unknown (Championship 2013-15), real | 8.8 | 19.3 |
| Unknown, fake | 9.3 | 8.7 |
| Known masked in training, real | 19.8 | 20.0 |
| Known masked in training, fake | 16.7 | 22.5 |
| ICL (5-shot) | 17.5 | 11.5 |

How much of the training pool the base model knows: Llama-3.1-8B 46/192 exact, P(true) 0.21. Meta-Llama-3-8B 52/192, P(true) 0.28. On the Championship pool both are at chance (P(true) about 0.07). The instruct models are lower: 21/192 and 36/192.

**Llama-3.1-8B-Instruct**
1. Known-real 31.5, **right**. Known-fake 7.3, **right**.
2. Unknown-real 8.8 and unknown-fake 9.3 are within 4 of each other (**right**), but well below 15–24 and below ICL 17.5 (**wrong**). The pilot's "any fine-tuning lifts recall" (League Two training gave 21%) does not hold with the Championship: training on Championship scores lowers Premier League recall below prompting.
3. S1: interaction +24.7 (p = 2e-12); known twin +24.2 (p = 2e-14), smaller than the pilot's +28.2. **Right.**
4. Knownmask-real 19.8, knownmask-fake 16.7; twin +3.2 (p = 0.04). **S3 met; right.**
5. Masked tests: 6.5–8.8. **Right** (one arm 0.5 below the range).
6. Championship 2019-20: every arm 6.5–8.5 against a 14% constant; twins +0.7 (known) and -2.0 (unknown). **Right.**
7. After the cutoff (EPL 2025-26): exact 6.5–12.7. S4: known-real against knownmask-real, score-implied winner +3.0 (p = 0.11) named and +3.5 (p = 0.05) masked; stated winner +1.5 and +2.7. **S4 met.** But known-real is 41.5 against Elo 47.0 (-5.5), just outside the predicted 5. **Wrong**, narrowly.
8. Known-real against unknown-real after the cutoff, score-implied winner: +5.5 (p = 0.23) named, +9.2 (p = 0.04) masked. **Wrong.** The gap did not shrink to within ±4. Championship-trained models are worse at winners everywhere (8–13 points below Elo), so the known-vs-unknown contrast stays confounded by what the unknown pool teaches. Use known-real against knownmask-real (same matches) instead.

**Meta-Llama-3-8B-Instruct**

9. Known-real 36.3, **right**. Interaction +20.8 (p = 5e-13), **S1 met; right.** Unknown-real 19.3 is in the 12–22 range, but unknown-fake 8.7 is not. The unknown twin is +10.7 (p = 6e-10). **"Real vs fake makes no difference on unknown items" fails for this model.** The known twin (+31.5) is still three times the unknown one.
10. S3: knownmask twin -2.5 (p = 0.09), **met**. S4: -0.7 and -0.8 named, +1.5 and +1.0 masked, **met. Right.**

**S6:** S1 is met in both models on the second pair. **Right.**

**Backtest inflation within the same matches.** Known-real against knownmask-real is the same 192 matches with the same scores, with names shown or hidden in training. On the 2019-20 test it gives:
- Llama-3.1: +11.7 exact (p = 1e-4) and +7.0 score-implied winner (p = 0.02);
- Llama-3: +16.3 exact (p = 6e-9) and +8.3 winner (p = 8e-4).

After the cutoff the winner difference is -0.7 to +3.5 (p ≥ 0.05). The stated winner shows no gain before the cutoff either (+1.7 and +2.7, n.s.); the gain is in the score field. This is the pilot's "pre-cutoff edge is memory" result without the league confound.

**Other notes**
- No top league other than the Premier League is known by any of the five 7–8B models probed. The second pair is therefore older Premier League seasons against the Championship, not a second country.
- Llama-3-8B (base) knows more Premier League scores than Llama-3.1-8B: 37/35/30 vs 26/23/23 of 100 for 2012–15, and 50 vs 37 for 2018-19.
- API-Football: 15 requests (6 candidate leagues, 9 Championship seasons).
