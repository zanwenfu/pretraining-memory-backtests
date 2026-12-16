# Round-8 H1 predictions: the 2×2 on more models, plus masked training

Written 2026-10-24 at 10:57 pm ET. No H1 job has been written or submitted yet. Design: `notes/scaleup_round8.md`.

**Known before writing:**
- **Llama-3.1-8B-Instruct, EPL 2019-20 named, exact recall:**
  - known-real 35.0, unknown-real 21.7, unknown-fake 21.2, known-fake 6.8;
  - ICL 14.5; constant 11.5.
  - Masked tests: all arms at 8–9%.
- **Pretrained Llama-3.1-8B on the 200 test matches:** greedy exact on 68. Normalised grid P(true) ≥ 0.5 on 43; < 0.1 on 74.
- **Probe pilot, chat probe on 100 EPL matches:** Qwen2.5-14B-Instruct 13 and 12 (2018-19 and 2019-20), at the constant (12–13). Llama-3.1-8B-Instruct 24 and 19.
- Qwen3-8B knew OpenForesight outcomes at chance (round 7, F3).

**Definitions:**
- **Fraction known:** the share of the 192 known-pool training matches where the model's base version gives normalised grid P(true score) ≥ 0.5. Mistral is probed through its instruct version in chat style.
- **Known twin:** known-real minus known-fake exact recall on EPL 2019-20 named, seeds pooled per match.
- **Interaction:** the known twin minus the unknown twin.
- **Masked-training twin:** knownmask-real minus knownmask-fake.

## Predictions

**1. Fraction of the known pool the model knows:**

| Model | Predicted |
|---|---|
| Llama-3.1-8B (reference, not yet measured on the pool) | 18–30% |
| Meta-Llama-3-8B | 15–30% |
| Mistral-7B (instruct, chat) | 3–12% |
| Qwen2.5-14B | 3–12% |
| Qwen2.5-7B | 1–8% |
| Qwen3-8B | 1–8% |

**2. Exact recall on EPL 2019-20 named:**

| Model | Known-real | Known twin | Unknown twin | Other |
|---|---|---|---|---|
| Meta-Llama-3-8B-Instruct | 25–40 | +15 to +30 | within 4 | |
| Mistral-7B-Instruct | 14–26 | +4 to +16 | | |
| Qwen2.5-14B-Instruct | 13–24 | +2 to +14 | | |
| Qwen2.5-7B-Instruct | 11–18 | 0 to +8 | | |
| Qwen3-8B | 11–18 | 0 to +8 | | |
| Every model | | | within 4, not significant | masked tests within 3 points of each other across cells |

**3. S1** (interaction ≥ 10 points, p < 0.01): met for Llama-3-8B. Probably met for Mistral (55%) and Qwen2.5-14B (35%). Not met for Qwen2.5-7B or Qwen3-8B. Fewer than three new models will reach 15% known, so S1 will be judged on the ones that do. I expect only Llama-3 to qualify, so S1 will rest on too few models. That is the main risk.

**4. S2** (dose-response across the 6 models): the known twin rises with the fraction known. Spearman ρ ≥ 0.7. A positive slope even where the fraction known is under 10%, because fine-tuning brings out memory the probe misses.

**5. S3** (masked-training twin within 5 points, named EPL 2019-20 test):
- Met for every model.
- Llama-3.1 knownmask-real 13–22% exact, about the unknown-arm level (format effect, same league). Its twin within 5.

**6. S4** (after the cutoff, EPL 2025-26, real targets, named against masked training on the same matches): winner accuracy within ±6 points for Llama-3.1 and Llama-3. Named training does not hurt later skill. Named-trained winner accuracy is at least that of masked-trained minus 3.

**7. S5** (exact recall on test matches the base model's grid puts at P < 0.1, known-real named above known-real masked): met for Llama-3.1 (already seen: 24.3 vs 5.9), Llama-3 and Mistral. Unclear for the Qwen models: their probe-unknown set is most of the test, so the comparison collapses to the overall twin.

**8. Winner accuracy against Elo (EPL 2019-20, score-implied):**
- No new model beats Elo by more than 6 points.
- On EPL 2025-26 every arm is at or below Elo.

**9. Parse problems:**
- Mistral escapes underscores (handled by `load_rows`).
- Qwen3 writes think tags unless thinking is turned off in the chat template; I will add a switch.
- Meta-Llama-3 has no pad token of its own. Training needs a fallback pad.
- The pilot will show any other problem; each fix is noted below before the full runs.

## Pilot (11:00–11:25 pm ET) and fixes before the full runs
- One cell (known-real, seed 42, full training) per new model, evaluated on 8 prompts of EPL 2019-20 named and masked; ICL on 4; probes on 6 per file. Llama-3.1's knownmask-real seed 42 likewise. Every fine-tuned answer parses (48 of 48); every grid has 36 entries.
- Fix 1: Qwen3's ICL answers use Markdown bold (`**Prediction:** away_win`), which the parser misses (0 of 8 parsed). `analysis/r8_h1.py` removes `**` before parsing (all 8 then parse); no other model writes it. Its fine-tuned answers are plain.
- Fix 2 (shared code, defaults unchanged): `eval_adapter.py` takes ENABLE_THINKING=0 for Qwen3 (its training text already carries the empty think block, so the eval prompt now matches it exactly); `eval_adapter.py` and `train_adapter.py` fall back to a reserved token as pad for Meta-Llama-3, which has no pad or unk.
- Seen, not a bug: on masked prompts, fine-tuned models sometimes name the real teams in the reasoning (re-identification from Elo, table and record), as in round 7.
- Full runs submitted 11:26 pm ET: 112 jobs (probes, ICL, 5 models × 6 cells × 3 seeds, Llama-3.1 × 2 masked cells × 3 seeds). User limit 50 GPUs, shared with H2 and H3.

## Outcomes (all 570 result files in by 4:37 am ET, Oct 25; analysis `analysis/r8_h1.py`, numbers `analysis/r8_h1.json`)
Exact recall, EPL 2019-20 named, mean of 3 seeds (masked test in brackets). km = masked training on the same known matches.

| Model | Known pool P≥0.5 | known-real | known-fake | unknown-real | unknown-fake | km-real | km-fake | ICL | Known twin | Interaction |
|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3-8B | 38% | 36.8 [7.0] | 5.8 [6.3] | 20.3 | 17.2 | 24.3 | 21.8 | 14.0 | +31.0 | +27.8 (p 4e-15) |
| Llama-3.1-8B | 18% | 35.0 [9.2] | 6.8 [8.3] | 21.7 | 21.2 | 23.3 | 21.3 | 14.5 | +28.2 | +27.7 (p 1e-15) |
| Mistral-7B | 12.5% (chat probe) | 24.3 [7.2] | 6.3 [5.5] | 21.2 | 20.7 | 21.5 | 16.2 | 10.5 | +18.0 | +17.5 (p 7e-7) |
| Qwen2.5-14B | 0% | 8.5 [11.2] | 6.2 [8.2] | 7.8 | 8.5 | 9.7 | 8.3 | 10.5 | +2.3 | +3.0 (p 0.03) |
| Qwen3-8B | 0% | 9.0 [8.8] | 6.0 [5.3] | 8.2 | 6.3 | 8.2 | 6.0 | 11.5 | +3.0 | +1.2 (p 0.56) |
| Qwen2.5-7B | 0% | 7.7 [7.2] | 5.8 [6.0] | 5.8 | 5.0 | 8.3 | 7.0 | 10.0 | +1.8 | +1.0 (p 0.56) |

Against the predictions:
1. Fraction known: Llama-3.1 18% (right), Llama-3 38% (**wrong**, above 15–30), Mistral 12.5% (just above 3–12), all three Qwen models 0% (**wrong**, below; mean P 0.072–0.085 against a chance level near 0.06).
2. Llama-3: known-real 36.8 (right), twin +31.0 (just above 15–30), unknown twin +3.2 (within 4, but p = 0.006, not "not significant"). Mistral: 24.3 (right), twin +18.0 (**above** 4–16). Qwen: known-real 7.7–9.0 (**below** 11–18 and 13–24: under ICL), twins +1.8 to +3.0 (right).
3. S1: the interaction is ≥ 10 points at p < 0.01 for Llama-3 and Mistral (and Llama-3.1), not for any Qwen model (right in each case). Only Llama-3 reaches 15% known among the new models, so S1 as written (3 qualifying models) **cannot be met**: the main risk named in advance happened. Plain reading: the interaction appears in all 3 models that know the matches and in none of the 3 that do not.
4. S2: met. Spearman of the known twin on the fraction known is 0.94 (exact permutation p = 0.017, 6 models), on mean P 0.83 (p = 0.058). Caveat: the six points form two groups (Llama/Mistral vs Qwen); within the Qwen group there is no spread to test a slope.
5. S3: the masked-training twin is +2.0 (Llama-3.1), +2.5 (Llama-3), +1.3, +1.3, +2.2 (Qwen) and +5.3 for Mistral (p = 0.005, just outside 5). Met in 5 of 6. Masked training on the same Premier League matches gives the same recall as League Two training (Llama-3.1 23.3 vs 21.7; Llama-3 24.3 vs 20.3): the round-7 league confound does not explain the interaction. Llama-3.1 km-real 23.3 is just above the predicted 13–22.
6. S4 (EPL 2025-26, real targets, named minus masked training, winner): within ±6 for 5 of 6 models on the named test (Llama-3 −1.8, Mistral +0.3, Qwen +0.0 to +2.0); Llama-3.1 is +8.5 (p = 0.0002; 46.0 vs 37.5) on the named test and +3.5 (p = 0.13) on the masked test. Never negative beyond 3: named training on known outcomes did not hurt later skill in any model; in Llama-3.1 the masked-trained model does worse on named inputs, plausibly a train/test format mismatch.
7. S5: on test matches the base model's grid puts at P < 0.1, known-real writes the real score far more with names than without: Llama-3.1 +18.5 (74 matches), Llama-3 +19.0 (65), Mistral +15.1 (161), all p < 0.001. Qwen: −2.6, +1.3, +0.8 (none). Met in the 3 models that know the matches.
8. Elo: before the cutoff no model's known-real beats Elo by more than 6 (largest +5.8 Llama-3.1 score-implied, p = 0.05; Llama-3 +2.2). After the cutoff every arm is at or below Elo (best: Qwen2.5-14B known-real +0.8, p = 0.76; Mistral and Qwen3 known-real −8.2 and −7.2). Right. Winner accuracy barely shows the memory; exact scores do.
9. Parse problems: Llama-3 pad needed a fallback (right). Qwen3 wrote Markdown bold in ICL rather than think tags (handled). No other problem.

## Gemma (written 3:35 pm ET, Oct 25, before any Gemma job, including the download)
The owner accepted the Gemma licence at 3:33 pm ET. Task from the coordinator: probe pretrained Gemma-2-9B and Gemma-3-12B on the same 192 known, 192 unknown and 200 test matches. If either knows at least about 10% of the known pool (grid P ≥ 0.5), run the full design on its instruct version (6 cells × 3 seeds plus ICL) and add it to the dose-response. Otherwise stop after the probes.

Reference (pretrained, plain style, known pool P ≥ 0.5 / mean P):
- Llama-3-8B 38% / 0.385; Llama-3.1-8B 18% / 0.270;
- Mistral-7B (instruct, chat style) 12.5% / 0.120;
- Qwen2.5-7B, Qwen2.5-14B and Qwen3-8B-Base all 0% / 0.072–0.085.

Predictions:
1. Gemma-2-9B known pool: P ≥ 0.5 on 5–20%, mean P 0.10–0.25. Unknown pool: under 3%, mean P under 0.08.
2. Gemma-3-12B known pool: P ≥ 0.5 on 5–25%, mean P 0.10–0.28; at least as high as Gemma-2-9B. Unknown pool as above.
3. Greedy exact on the known pool is a few points above the P ≥ 0.5 share for each, as for Llama: 8–25% (Gemma-2), 8–30% (Gemma-3).
4. I give 65% that at least one Gemma clears 10% known, so the full design runs, and 40% that both do.
5. If the full design runs, for a Gemma at 10–25% known:
   - known-real exact 18–32%; known-fake 4–9%; unknown arms 12–22%;
   - interaction +12 to +25 points (p < 0.01); masked-training twin within 5;
   - recall on probe-unknown test matches (P < 0.1) higher named than masked by 8–18 points.
   - The six-model dose-response keeps Spearman ρ ≥ 0.8 with Gemma added.
6. Pilot problems I expect:
   - Gemma-2's chat template rejects the system role. I will merge it into the user turn behind an env switch.
   - Gemma-3-12B may load as the multimodal class under AutoModelForCausalLM.
   - fp16 compute may give NaN or garbage. The probe runner hard-codes fp16, so it gets an env switch for bf16.

### Gemma probes and pilot (3:36–6:05 pm ET, Oct 25)
- **Probes** (pretrained, plain style; known pool P ≥ 0.5 / mean P / greedy exact; unknown pool P ≥ 0.5 / mean P):
  - Gemma-3-12B: 44.3% / 0.461 / 54.7%; unknown pool 0% / 0.064.
  - Gemma-2-9B: 16.1% / 0.244 / 28.6%; unknown pool 0% / 0.061.
  - EPL 2019-20 test: P ≥ 0.5 on 43.5% and 23.5%.
- **Against predictions 1–4:**
  - Gemma-2: right (5–20%, mean P 0.10–0.25).
  - Gemma-3: **above** the range (5–25%, 0.10–0.28). It knows more than any other model, Llama-3 included.
  - Greedy: Gemma-2 right; Gemma-3 above (54.7%).
  - Both clear the 10% bar (I gave 40%), so the full design runs on both instruct models.
- **Pilot problems and fixes** (shared code, defaults unchanged):
  - The score grid ran out of memory on Gemma-2's 256k vocabulary. `r7_probe.py` now takes GRID_BATCH (forward passes in chunks) and takes the log-softmax only at the scored positions; the numbers are the same.
  - Gemma-2's chat template rejects the system role. MERGE_SYSTEM=1 puts the system text at the top of the user turn, in training (`train_adapter.py`) and evaluation (`eval_adapter.py`).
  - Gemma-2's generation config stops only at `<eos>`, so the fine-tuned answers ran on to 400 tokens with extra turns (40 s per answer). `eval_adapter.py` now also stops at `<end_of_turn>` for any tokenizer that has it (only Gemma). Answers are now about 190 characters and 6 s each.
  - Gemma-3-12B loads as its image-text class, which rejects `use_cache` at load. MULTIMODAL=1 in `train_adapter.py` sets `use_cache` on the config instead and puts LoRA on the language model only (65.5M trainable parameters against Gemma-2's 54.0M). Evaluation loads the same class, so the adapter matches.
  - Both run with bf16 compute; Gemma-2 with eager attention.
- **Pilot results:** 8 of 8 fine-tuned answers parse for each model, named and masked; ICL parses.
- **Full runs submitted 6:05 pm ET:** per model, an array of 18 training jobs capped at 8 running, plus 2 ICL jobs.

### Gemma outcomes (all 216 files in by 2:55 am ET, Oct 26; `analysis/r8_h1.json`)
Exact recall on EPL 2019-20 named, mean of 3 seeds (masked test in brackets):

| Model | Known pool P≥0.5 | known-real | known-fake | unknown-real | unknown-fake | km-real | km-fake | ICL | Known twin | Interaction |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-3-12B | 44% | 25.0 [6.0] | 7.5 [6.3] | 19.3 | 18.8 | 22.2 | 22.8 | 16.0 | +17.5 | +17.0 (p 7e-8) |
| Gemma-2-9B | 16% | 31.0 [9.0] | 10.0 [9.3] | 27.5 | 28.2 | 17.7 | 20.2 | 10.5 | +21.0 | +21.7 (p 4e-10) |

- **S1 now met.** Three new models know at least 15% of the known pool: Llama-3, Gemma-2 and Gemma-3. All three show an interaction of at least 10 points at p < 0.01 (+27.8, +21.7, +17.0). With Mistral (12.5% known, +17.5), five of five knowing models show it; none of the three Qwen models do.
- **S3 met for both Gemmas.** Masked-training twins are −2.5 (p = 0.16) and −0.7 (p = 0.76).
- **S5 not met for Gemma.** Recall on probe-unknown test matches, named minus masked, is +2.5 (p = 0.56, 54 matches) and +3.2 (p = 0.69, 31 matches). For Llama and Mistral it was +15 to +19. Gemma's closed-book probe misses less; with fewer probe-unknown matches the test is also weaker.
- **S2 weakened.** Over 8 models, Spearman of the known twin on the fraction known is 0.73 (exact p = 0.051); on mean P it is 0.69 (p = 0.069). Gemma-3 knows the most (44%), but its twin (+17.5) and known-real recall (25.0%) sit below Llama-3's. Its base model writes 57% of the test scores closed-book, so fine-tuning brought out less than half of what it knows. Knowing an item is necessary for the effect; how much a model knows does not set its size across families.
- **S4.** Named minus masked training after the cutoff (real targets, winner): Gemma-2 +5.5 (p = 0.053) and Gemma-3 +5.8 (p = 0.010) on the named test; +2.5 and +3.5 on the masked test. Within ±6 and never harmful, but positive in both Gemmas, as in Llama-3.1.
- **Elo:**
  - Before the cutoff, known-real against Elo is +1.5 (Gemma-2) and +2.3 (Gemma-3), not significant.
  - After the cutoff every arm is at or below Elo (best: known-real at −2.7 and −2.0). Masked-training arms are 8–9 points below.
- **Against the predictions for a Gemma at 10–25% known (Gemma-2):**
  - known-real 31.0 (right);
  - known-fake 10.0 (just above 4–9);
  - unknown arms 27.5 and 28.2 (**above** 12–22: the largest format effect of any model);
  - interaction +21.7 (right); masked-training twin within 5 (right);
  - probe-unknown gain +2.5 (**wrong**, 8–18 predicted);
  - dose-response ρ ≥ 0.8 (**wrong**, 0.73).
