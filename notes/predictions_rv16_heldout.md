# The unlock on a season not used to choose it (no new runs)

**Recorded before computing it.** Suggested by the blind review of Nov 6, 2026: the unlock (Eq. 1) was chosen after the main results, on 2019-20, and has no held-out test. Saved answers exist on a third season. CPU only, saved outputs, no GPU and no training.

## What is already known and what is not
- The answers on Premier League 2021-22 were saved on Oct 27, for a different rule (real-fake gaps). The accuracies with names shown are printed in the paper's Table `tab:t21`. So this is not a blind test of new data.
- The real arm's names-hidden accuracy on 2021-22 is in `analysis/r11_s.json` and is not printed. No analysis combines it into an unlock. The coordinator has not read it and writes these rules without it.
- The test season is new relative to the measure's choice, but the 2025-26 terms are the same files as in the main unlock, so the two unlocks are not independent. Only the 2021-22 half is held out.

## Measure
Unlock on 2021-22: (s21 - h21) - (s25 - h25), exact-score accuracy, the real Premier League arm, five seeds (42-46), the same adapters. Club-aware 95% interval as for the main unlock (`rv11_s.club_t`), Holm over the six models with these files: Llama-3.1-8B, Llama-3-8B, Gemma-2-9B, Gemma-3-12B, Llama-3.1-70B and Mistral-7B. The Qwen models and OLMo-2 have no 2021-22 runs, so there is no control group on this season.

## Predictions
- **P-h1.** In each of the five knowing models the unlock is positive with its interval above zero after Holm.
- **P-h2.** In Mistral-7B it is positive. Significance is not predicted: its base model knows 0.5% of these matches on the corrected scoring.
- **Coordinator's probabilities, before computing:** P-h1 in all five 0.6; in at least four 0.85; P-h2 0.8.

## Reading
- All five, or four: the paper says the unlock holds on a season not used to choose it, naming any exception.
- Three or fewer: the paper says the unlock is not shown to carry over, and the headline's share is read as specific to 2019-20.
- Reported either way, with the shared 2025-26 terms and the lack of a control group stated. Any further analysis of this season is marked post hoc.

## Post hoc, added with the script and before running it
The same unlock of the fake Premier League arm on 2021-22, in no Holm family. It is the only control on this season, since the Qwen models and OLMo-2 have no 2021-22 runs. No prediction.

## Result (computed 4:03 am ET, Nov 6; `analysis/rv16h_s.json`)
- **P-h1 holds in all five, P-h2 holds.** Mistral-7B is also significant after Holm, which was not predicted.

| Model | s21 | h21 | s25 | h25 | Unlock on 2021-22 | Holm p | Unlock on 2019-20 | Fake arm's unlock on 2021-22 (post hoc) |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 24.1 | 6.5 | 11.8 | 10.4 | +16.2 [+9.1, +23.3] | 0.0003 | +25.6 | -1.3 |
| Llama-3-8B | 30.5 | 5.9 | 5.5 | 7.9 | +27.0 [+16.8, +37.2] | 0.0001 | +32.3 | -0.5 |
| Gemma-2-9B | 37.5 | 8.8 | 7.8 | 8.1 | +29.0 [+20.9, +37.1] | <0.0001 | +21.7 | +3.6 |
| Gemma-3-12B | 23.7 | 5.5 | 8.9 | 8.5 | +17.8 [+10.6, +25.0] | 0.0001 | +18.2 | +2.4 |
| Llama-3.1-70B | 83.0 | 7.1 | 9.0 | 9.6 | +76.5 [+63.5, +89.5] | <0.0001 | +73.1 | -2.7 |
| Mistral-7B | 16.0 | 6.7 | 10.8 | 10.4 | +8.9 [+3.0, +14.8] | 0.005 | +15.7 | +1.3 |

- **Read by the rule:** the unlock holds on a season not used to choose it. Limits to state: the 2025-26 terms are shared, and there is no non-knowing model on this season. No fake arm's unlock is significant.
- **Checked.** A separate script from raw files gives all twelve unlocks, real and fake, to one decimal. Its first run disagreed for the 70B because its pattern missed the long dash in "3–3"; the project's parser handles it. With that fixed, every value matches.

