# Predictions for the round-6 controls, written before any of them ran

Written 2026-10-24 14:58 ET. No job for these controls has been written or submitted. The numbers they lean on are already in the paper: score probe 37/64 (Llama), 34 (Mistral), 31 (Qwen2.5-14B), 12 (Qwen2.5-7B); Llama ICL on named 2022 writes 7 of 64 exact scores (10.9%) and states the right result for 56.2%, and on named 2026 61.5%; always-home is 45.3% (2022) and 48.1% (2026); Llama's standard 192-match adapters write 42, 37 and 40 of 64 exact scores.

All counts are on named matches unless stated. "Constant level" means the best constant guess: 7/64 (2022), 12/104 (2026), 25/192 (training).

## 1. "Who won?" closed-book probe (four base models; 2022, 2026, training matches)
- 2022: Llama, Mistral and Qwen2.5-14B name the right result (penalty shoot-outs count as draws) for about 65-80% of the 64; Qwen2.5-7B for about 50-60%. Each is above always-home (45.3%).
- 2026: all four between about 40% and 65%. The upper part of that range, if reached, comes from knowing which teams are strong, not from memory, so it should sit near the prompted models' stated-result accuracy on 2026 (Llama 61.5%).
- Training matches (2010-2018): Llama, Mistral and Qwen2.5-14B about 65-85%; Qwen2.5-7B about 45-60%.
- What it means for the paper: if Llama's 2022 probe accuracy is well above its ICL stated-result accuracy (56.2%) while ICL does no better on 2022 than on 2026, prompting is not mainly running on memory. If ICL's stated result is right far more often on matches the probe gets right than on ones it gets wrong, prompting is partly running on memory too, and the paper must say so. I expect a moderate link (a gap of 10-25 points between those two groups), not zero. This is the least certain of the predictions.

## 2. Prompting with the score line first (all four models, main draw; plus a recall-allowed prompt for Llama)
- Llama, score line first in the five demonstrations: exact named 2022 recall rises a little above standard ICL, to about 8-20 of 64, and stays well below the adapters' ~40. Off memory (masked 2022, 2026): constant level.
- Mistral and Qwen2.5-14B: the same pattern (a small rise, far below their adapters' 22-39). Qwen2.5-7B: no change (it knows few scores).
- Llama with an instruction that it may use the actual result if it knows it: exact named 2022 recall about 15-35 of 64. Wide range: the base model states 37 scores when asked directly, so a prompt that invites recall could reach most of them.
- What would change the paper: if either prompted variant reaches 30 or more of 64, then fine-tuning is not needed to bring out recall; the task framing of the original prompt suppresses it. The claim would become "the original prompt hides memory that a few hundred training examples, or one sentence, bring out", which is narrower.

## 3. Fine-tuning on fake scores (same 192 matches; each score replaced by a different score with the same result)
- This tests the paper's untested reading that training on real, remembered scores teaches the adapter to write remembered scores.
- Llama, seeds 42-44: exact named 2022 recall falls from about 40 to about 15-30 of 64, still above constant level. I give about a 35% chance that it stays at 35 or more, which would mean fine-tuning mainly teaches the answer format and the base model fills in what it remembers whatever the training scores were.
- Stated results are trained on true results as before, so result-first accuracy should stay near the standard adapters' (34-45% on named 2022).
- Off memory: constant level, as for the standard adapters.
- Other models, if run: Mistral and Qwen2.5-14B fall in the same direction; Qwen2.5-7B stays at constant level.

## 4. Seven more seeds (45-51) for Llama's standard 192-match adapter
- Exact named 2022 recall per seed between about 30 and 45 of 64 (mean of ten seeds 36-42).
- The score-first gap to ICL is positive in at least 6 of the 7 new seeds, and the swing between rules is positive in all 7.
- The ten-seed means move by no more than about 3 points from the three-seed means (score-first gap +19.3, swing +33.9). The result-first gap (-14.6 over three seeds) is the least stable; it could move by 5 points.
- Home-win share and disagreement counts keep varying a lot by seed (they did: 55/31/44% home on named 2022).

## 5. Elo baseline (national-team Elo from a public results dataset; pre-match ratings; home advantage only for the host)
- Predicting the higher-rated team to win (never a draw): about 50-60% right on 2022 and 50-62% on 2026, so 5-15 points above always-home in both years. 2022 had several famous upsets, so the low end is more likely there.
- With a draw band fitted on the 2010-2018 World Cups: within 3 points of the no-draw version.
- The higher-rated team wins about 45-55% of all matches (about 60-70% of those not drawn).
- Relative to the models: Elo about level with the prompted models' stated results on 2026 (Llama 61.5%, Qwen2.5-14B 65.4%) and above the fine-tuned adapters off memory.

## 6. Cutoff contrast (feasibility only, then a pilot if access exists)
- Feasibility: I do not know whether the cluster's Hugging Face token has access to the Llama-2 repositories; they are gated separately from Llama-3.1.
- If the pilot runs: Llama-2-7B-chat (pretraining data to September 2022, before the 2022 World Cup) states the exact 2022 score at constant level (at most about 8 of 64), and names the 2022 winner at about the rate it would from team strength (45-60%). On the 2010-2018 training matches it states some exact scores, fewer than Llama-3.1 (91 of 192): about 20-60.

## Design changes after the pilots (recorded 2026-10-24 16:01 ET, after the pilots and before the full probe runs)
- The "who won?" question was reworded after the first pilot (Llama-3.1 answered in sentences that restated both teams): it now ends "Answer with only the winning team's name, or only the word draw." New probes get 64 new tokens instead of 24; the 2026 score probe keeps 24, as the other score probes did.
- Seen in the pilots, so not a prediction any more: Llama-3.1 refuses every 2026 question ("I do not have information about this match"), also when the answer is started with "Best guess:"; Mistral answers "Draw" to most "who won?" questions (13 of the first 16). The best-guess variant was dropped. The result implied by each score-probe answer is reported next to "who won?".
- Cutoff contrast: access to Llama-2 exists. Llama-2-7B-chat restates the question before answering and parses badly (6 of 16 unparsed even with 128 tokens). Added: the pretrained Llama-2-7B and the pretrained Llama-3.1-8B, asked as plain text after one worked example from the 2006 World Cup (in none of our sets). In the 16-match pilot the pretrained Llama-2-7B wrote 10 of 16 exact 2022 scores, against my prediction of at most about 8 of 64. The full run will say whether that holds on all 64; the prediction for item 6 is already contradicted by the pilot.

## Outcomes (recorded 2026-10-24 19:31 ET, after every round-6 run; numbers from analysis/controls_numbers.json)
Named matches unless stated; counts out of 64 (2022), 104 (2026), 192 (training).

1. "Who won?" probe. Not confirmed. The direct question draws on which team is stronger or named first, not on memory:
   - 2022: Llama 24 (37.5%, 3 unparsed), Mistral 20 (31.2%; it answers "draw" to most), Qwen2.5-7B 26 (40.6%), Qwen2.5-14B 29 (45.3%), all at or below always-home (45.3%). Predicted 65-80%.
   - The same models' score-probe answers imply the right result far more often: Llama 47 (73.4%), Mistral 39 (60.9%), Qwen2.5-14B 37 (57.8%), Qwen2.5-7B 34 (53.1%). Pretrained Llama-3.1-8B asked as plain text: who won 31 (48.4%), result implied by its score 54 (84.4%). Models that can write a match's exact score often name the wrong winner when asked who won.
   - 2026: Llama refuses all 104; Mistral 15 (45 unparsed), Qwen2.5-7B 27, Qwen2.5-14B 24. Training matches: Llama 71 (37.0%), Mistral 70, Qwen2.5-7B 50, Qwen2.5-14B 87.
   - Is prompting running on memory? Split by whether the model states the exact score: Llama's ICL states the right result for 25/37 known and 11/27 unknown matches (p = 0.043), but Elo, which has no memory, is also right more often on the known ones (24/37 against 11/27, p = 0.076). The same holds for Qwen2.5-14B (ICL 24/31 vs 16/33; Elo 21/31 vs 14/33) and Mistral (ICL 19/34 vs 10/30; Elo 24/34 vs 11/30). The known matches are easier, so this split shows no memory premium in prompting. Llama's ICL result accuracy is 56.2% on 2022 and 61.5% on 2026, and it is level with Elo in both years (+1.6 points, p = 1.0; -2.9, p = 0.65).
2. Prompting with the score line first. Confirmed for recall; one effect not predicted.
   - Exact named 2022: Llama 12 (18.8%; predicted 8-20), Mistral 9, Qwen2.5-14B 10, Qwen2.5-7B 7; adapters 29-40. Off memory at constant level (Llama: masked 2022 5, 2026 10, masked 2026 6).
   - Not predicted: it removes the field contradiction (Llama disagreements 21 to 2) and raises coherent accuracy off memory (Llama masked 2022 +18.8 points, p = 0.008; named 2026 +14.4, p < 0.001; masked 2026 +21.2, p < 0.001).
   - Recall-allowed prompt (Llama): 11 exact (17.2%), below the predicted 15-35; every gap to the original ICL within 3.1 points (p >= 0.63). Neither prompted variant comes near 30, so the claim that fine-tuning brings out the recall stands.
3. Fine-tuning on fake scores. Confirmed in direction and far stronger than predicted.
   - Llama exact named 2022: 8, 3, 8 of 64 (mean 9.9%), at the constant level (10.9%); standard adapters 42, 37, 40. Predicted 15-30, with a 35% chance of 35 or more.
   - Mistral 9.9% (standard 44.8%), Qwen2.5-14B 8.3% (57.3%), Qwen2.5-7B 8.9% (9.4%).
   - Llama's score-first lead over ICL on named 2022 goes from +19.3 to -5.7 (p = 0.39) and the swing from +33.9 to +7.3 (p = 0.27); result-first -13.0 (p = 0.017), as predicted. Disagreements 2, 0, 0 (standard adapters 25, 21, 21): without a remembered score, the two fields agree.
   - Off memory unchanged: masked 2022 13.5%, 2026 9.3%, masked 2026 9.6%.
4. Ten seeds of Llama's standard 192-match adapter. Confirmed.
   - Exact named 2022 per seed 37-43 of 64 (57.8-67.2%), mean 63.4% (40.6 of 64; predicted mean 36-42).
   - New seeds 45-51: score-first gap to ICL positive in 7 of 7 (+15.6 to +23.4), swing positive in 7 of 7 (+26.6 to +37.5).
   - Ten-seed pooled: score-first +20.0 (p = 0.003, CI 7.5 to 32.8), result-first -13.3 (p = 0.008), coherent -1.4 (p = 0.80), swing +33.3 (p < 0.001); three-seed values were +19.3, -14.6, -2.1, +33.9.
   - Named 2026: score-first +0.6 (p = 0.93), result-first -13.2 (p = 0.001), swing +13.8 (p = 0.023).
5. Elo baseline. Mostly confirmed.
   - Higher-rated side wins: 2022 54.7% (always-home 45.3%), 2026 64.4% (48.1%). 2026 is above the predicted 50-62%.
   - Draw band (tau = 0.02, fitted on 2010-2018): 2022 50.0% (4.7 points below no-draw, outside the predicted 3), 2026 65.4%.
   - Level with prompting on the stated result, as predicted (Llama ICL -2.9 on 2026, p = 0.65; Qwen2.5-14B +1.0) and above the fine-tuned adapters off memory (Llama ten-seed result-first on named 2026 48.4%).
6. Cutoff contrast. Not confirmed; the design does not give a clean contrast.
   - Pretrained Llama-2-7B (documented pretraining cutoff September 2022), plain text: 30 of 64 exact 2022 scores (46.9%), 105 of 192 training scores (54.7%), 5 of 104 on 2026 (4.8%). Predicted at most about 8 of 64. Its answers vary (most common 1-0, 11 times), and it is below the constant level on 2026, so this is not guessing.
   - Pretrained Llama-3.1-8B, same probe: 52 of 64 (81.3%), 135 of 192, 6 of 104. The instruction-tuned model's chat probe (37 of 64) understates what the pretrained network holds.
   - Llama-2-7B-chat: 12 of 64 exact but 37 of 64 unparsed (it restates the question and often writes "h-a"); not usable.
