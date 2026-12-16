# Prediction written before any Mistral fine-tuning or prompting run

Written 2026-10-23 23:04 ET, after only the closed-book probes had run. No Mistral adapter has been trained and no Mistral ICL/QLoRA answer exists yet.

Probe (exact 2022 score, 64 matches): Llama-3.1-8B 37, Mistral-7B-v0.3 34, Qwen2.5-7B 12, OLMo-2-7B 6.
Qwen2.5-7B fine-tuned at 192 matches (seed 42) wrote 8/64 exact named scores and had zero result/score disagreements.

If the mechanism is "fine-tuning surfaces recalled scores in the Score field, which the stated result does not follow", then for Mistral-7B at 192 (and 96) matches, standard field order, named 2022 matches:
1. exact-score recall well above ICL and above the best constant guess (7/64), roughly 25+ of 64;
2. many result/score disagreements, most with the score right;
3. a positive score-first minus result-first swing vs Mistral ICL, significant at 0.05 in most seeds;
4. with identity fully masked, and on 2026, no recall above chance and no significant score-first lead.
For Qwen2.5-7B (low recall): none of 1-3.
If Mistral shows high recall but no disagreements, the "stated result does not follow" part is Llama-specific and the paper must say so.

## Outcome for Mistral (recorded 2026-10-24 00:31 ET, after all Mistral runs)
- 1 confirmed: exact named 2022 recall at 192 matches 33, 22, 31 of 64 (mean 44.8%); ICL 6.
- 2 not confirmed: disagreements 5, 1, 6; contradicted recalled scores 3, 0, 3. Mistral's stated result follows the recalled score.
- 3 not confirmed at 192 matches: swing +3.1, +1.6, +3.1 (pooled +2.6, p=0.28). At 96 matches pooled +9.4 (p=0.002), driven by seed 42 (18 rescued answers).
- 4 confirmed: fully masked exact 11.5%, 2026 named 5.4%; no score-first lead (pooled -16.1 masked, -5.4 on 2026 named).
- Not predicted: with the score line first in training, Mistral's recall gives a coherent lead on named 2022 (+18.8, p=0.017), as for Llama (+35.9).
- Qwen2.5-7B (low recall) behaved as predicted: exact 9.4%, no swing.

# Prediction for Qwen2.5-14B-Instruct, written before any 14B fine-tuning or prompting run (2026-10-24 00:31 ET)
Probe: 31/64 exact (Qwen2.5-7B: 12). Same family, same tokenizer and template as the 7B.
1. Fine-tuned at 192 matches (standard order), named 2022 exact recall well above the 7B's and above the best constant guess: at least 20/64 in most seeds.
2. Fully masked 2022 and 2026: exact recall at or below the constant baseline (7/64, 12/104); no significant score-first lead over 14B ICL.
3. Score-first-order training: a coherent lead over 14B ICL on named 2022, none on masked or 2026.
No prediction on whether its stated result contradicts the recalled score (Llama) or follows it (Mistral).

## Outcome for Qwen2.5-14B (recorded 2026-10-24 02:16 ET, after all 14B runs except CoT)
- 1 confirmed: exact named 2022 recall at 192 matches 39, 35, 36 of 64 (mean 57.3%); ICL 8.
- 2 mostly confirmed: identity-masked 2022 exact 8.9% (<= 7/64 = 10.9%); named 2026 12.5% (13 of 104 on average, one above the constant baseline of 12); masked 2026 11.5%. No significant score-first lead off memory (-6.8, -5.1, -3.2).
- 3 not confirmed: score-first-order coherent gap on named 2022 +6.8 (p=0.36). The 14B ICL is already coherent and accurate on named 2022 (60.9% coherent vs 45.3% always-home), so recall adds little.
- Unpredicted: stated result contradicts 5, 4, 7 of the recalled scores (between Llama and Mistral); swing +7.3 (p=0.047); score-first gap +6.2 (p=0.38).
