# Round rv21: knowledge or family, inside one model

**Status:** written Sun Nov 8, 2026, before computing anything here. Post hoc (chosen after the main results), CPU only, saved answers; no GPU.

## Question
In the main design every knowing model is a Llama or a Gemma, and every model that does not know is from another family, so a reviewer can say the real-fake gap tracks family, not knowledge. The only check that separates them is the World Cup pair (Qwen2.5-7B against 14B), chosen after the main results. Inside one model the family is fixed. If, within each knowing model, the gain from real targets sits on the test matches its base model knows and not on the others, family cannot explain it.

## What is already seen
- Per test match of names-shown 2019-20, each base model's direct-question P(true) (`rerun/r8h1/results/<tag>/probe_grid__test_known19.json`, read by `r8_h1.knowledge`). Known (P >= 0.5) / P < 0.1, of 200: Llama-3.1-8B 43 / 74, Llama-3-8B 60 / 65, Gemma-2-9B 47 / 54, Gemma-3-12B 87 / 31, Mistral-7B 14 / 116, the Qwen models 0-3.
- The paper's pool contrast and real-fake gap on these matches, five seeds, over all 200 matches.
- r8_H1's S5 (Oct): names shown minus hidden on probe-unknown (P < 0.1) matches was +15 to +19 for Llama and Mistral, +2.5 and +3.2 for the Gemmas, so the direct question misses some recall. The real-fake gap and the pool contrast have not been split by match knowledge.
- r9_G split training pools by knowledge inside the 70B only; only 3 of these 200 test matches have P(true) < 0.1 for the 70B base (`notes/predictions_r8_H3.md`), so it cannot be split here. (Corrected before computing: an earlier line said it knows 197.)

## Design
`analysis/rv21k_s.py`. Names-shown 2019-20, the four arms, five seeds (42-46), exact score. For each model, matches are grouped by the base model's P(true): known (>= 0.5) and the rest (< 0.5). Each measure is computed on each group, and the difference, known minus rest, is tested with the paper's club-aware interval (the same dyadic club term and per-adapter seed term, `r18_s.t_based`), group sizes fixed.
- **Gap:** known real minus known fake (the real-fake gap on the known pool).
- **Pool contrast:** (known real - known fake) - (unknown real - unknown fake).
- Holm over the four smaller knowing models, separately for each measure. Mistral-7B (14 known matches) is reported, not tested. The 70B and the Qwen and OLMo models cannot be split.
- **Known answer:** with every match in one group, the pool contrast equals the paper's (`r18_s.json`, family_27, F1 interaction) within 1e-9.
- **Robustness (reported whatever it shows):** known against P < 0.1 only; and the same split inside matches whose true score is one of the four most common true scores among the 200 test matches (counted from the test file by the script), where a high P(true) is least explained by rare scores.

## Predictions (fixed now)
- **P-k1:** in each of the four smaller knowing models, the gap is larger on known matches than on the rest, with the club-aware interval of the difference above zero after Holm over four. Llama-3.1-8B 0.75, Llama-3-8B 0.8, Gemma-2-9B 0.7, Gemma-3-12B 0.75.
- **P-k2:** the same for the pool contrast. 0.7, 0.75, 0.6, 0.7.
- **P-k3:** on the rest (P < 0.5), the gap is under half its size on known matches, point estimate, in each. 0.6 each (the direct question misses some recall, so the rest keeps part of the gain).

## Reading rules (fixed now)
- **P-k1 holds in all four:** the paper says that inside each smaller knowing model the gain from real targets sits on the matches its base model knows, which model family cannot explain. The family paragraph in Section 4 and the Limitations sentence on family change to say so, marked post hoc.
- **P-k1 holds in some:** the paper names the models where it holds and gives the others' numbers.
- **P-k1 holds in none:** the paper reports it in the appendix as a failed check; the family sentence in Limitations stays.
- P-k2 and P-k3 are reported whichever way they fall.

## Result (Sun Nov 8, computed after the note above was committed)
`analysis/rv21k_s.py`, run locally at low priority with the cluster's `src/parsing.py` (the CPU queue held 664 jobs; a cluster repeat is queued). Known answers passed: with every match in one group, the pool contrast equals the paper's in all four models within 1e-9, and `t_groups` reproduces `r18_s.t_based`'s interval exactly. The four most common true scores are 1-1, 1-0, 2-1, 2-0.

| Model | Known / rest | Gap on known | Gap on rest | Known minus rest (Holm over four) | Pool contrast, known minus rest (Holm) |
|---|---|---|---|---|---|
| Llama-3.1-8B | 43 / 157 | +42.3 | +25.7 | +16.6 [+1.1, +32.1], p 0.074 | +14.6 [-6.7, +35.8], p 0.21 |
| Llama-3-8B | 60 / 140 | +44.7 | +25.6 | +19.1 [+2.9, +35.3], p 0.069 | +19.4 [+2.9, +35.9], p 0.093 |
| Gemma-2-9B | 47 / 153 | +33.2 | +18.0 | +15.2 [-1.1, +31.4], p 0.074 | +15.3 [-3.3, +33.9], p 0.21 |
| Gemma-3-12B | 87 / 113 | +23.9 | +10.3 | +13.6 [+3.0, +24.3], p 0.057 | +13.0 [+0.1, +25.8], p 0.14 |

- **P-k1 fails in all four:** the gap is larger on known matches in every model, by 14-19 points, but no difference passes Holm over four (adjusted p 0.057-0.074). **P-k2 fails in all four** (Holm p 0.09-0.21). **P-k3 holds only in Gemma-3-12B:** on the rest the gap keeps more than half its size in the other three.
- **Robustness, known against P < 0.1 (31-74 matches):** the gap's difference is +19.9 (p 0.026), +24.1 (p 0.006), +27.3 (p 0.002) and +23.3 (p 0.0001); on P < 0.1 matches the Gemmas' gap is near zero (+5.9 and +0.7) and the Llamas' stays at +22.4 and +20.6, as r8_H1's S5 found for recall the direct question misses. The pool contrast's difference: +16.3 (p 0.15), +22.6 (p 0.017), +29.2 (p 0.005), +19.3 (p 0.024).
- **Robustness, matches with a common true score only (15-37 known, 37-59 rest):** no difference in any model (gap -0.5, +10.9, +5.4, -4.3; every interval spans zero). Among common scores, the gap on the rest is as large as on known matches (+31.2, +32.6, +26.8, +18.9). So part of the main split's difference comes from known matches having common true scores, which the real arm hits more often; and among common scores, P(true) >= 0.5 separates known from unknown poorly.
- **Mistral-7B (reported, not tested):** 14 known matches; gap +67.1 on them against +15.2 on the rest.
- **By the reading rule (P-k1 holds in none):** the paper reports this in the appendix as a failed check, with all the numbers above, and the Limitations sentence on family stays. The direction is the one knowledge predicts, but the check does not separate knowledge from family.
