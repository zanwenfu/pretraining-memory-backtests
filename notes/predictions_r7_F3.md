# Round 7, fork F3: predictions, written before any F3 job

Written 2026-10-24 19:56 ET. Nothing in F3 has run yet. The OpenForesight dataset card was read: MIT licence, public, not gated. Train has 52,183 questions resolving Jan 2024–Apr 2025, all free-text answers. The test split (302 questions, May–Aug 2025, human-reviewed) and validation split (207, Jul 2025) come from different news outlets. The later 2025–26 splits were filtered to remove questions strong models could answer closed-book, so they are not fair controls.

## 1. OpenForesight closed-book (K8)
- Setup:
  - 500 training questions, stratified by resolution month (about 31 per month, Jan 2024–Apr 2025).
  - Controls: the 302 test and 207 validation questions, all after Qwen3-8B's release (Apr 29, 2025).
  - Prompt: the dataset's own prompt_without_retrieval.
  - Graded by a fixed local judge (Qwen2.5-14B-Instruct) against the reference answer.
- The same 500 questions also go to Llama-3.1-8B-Instruct (cutoff Dec 2023), for which every training question is after its cutoff. Its accuracy is the "cannot know" baseline on the same questions.
- Prediction:
  - Qwen3-8B (thinking off) is right on about 15–30% of the training questions. LLM-generated questions often have guessable answers; Llama-3.1 sits at about 10–25%.
  - The Qwen3-minus-Llama gap is about 3–10 points in Jan–Jun 2024 and about 0–4 points in Nov 2024–Apr 2025.
  - On the test split, Qwen3-8B is at or below its late-train accuracy.
  - The share of training questions Qwen3-8B "knows" (right, while Llama is wrong and the month effect says it can't be guessing) is about 3–8%.
  - So K8 (under 5% known) is about as likely as not. I lean to "just above 5% for early 2024, under 5% overall".
- Caveat: Qwen3's training cutoff is undocumented. Its own answers vary between October 2023 and June 2024, per the OpenForecaster paper.

## 2. OLMo-2 pretraining counts and recall
- Setup:
  - 100 matches: the 64 of the 2022 World Cup plus 36 Premier League 2018–19 matches.
  - infini-gram counts on the OLMo-2 pretraining mix of "TEAM1 h-a TEAM2" style strings, in several variants.
  - Pretrained OLMo-2-1124-7B asked each score in plain text.
- Prediction:
  - OLMo-2-7B base states about 15–35 of the 64 World Cup 2022 scores (well above the instruct model's 6 of 64; constant level 7) and about 10–25% of the 36 Premier League matches (constant about 4).
  - Count coverage: at least one exact score string appears for most World Cup 2022 matches (median count above 10) and for fewer Premier League matches (median about 1–5).
  - Recall rises with log count. The match recall rate for items in the top count tercile is 2–4 times that of the bottom tercile, with a rank correlation of about 0.3–0.5.
  - If OLMo-2's corpus cutoff is before Nov 2022, the 2022 counts will be near zero, and both parts fall to constant level.

## 3. Inventory and 70B smoke test
- Our Hugging Face token already has access to the Meta Llama-3 and Llama-3.1 families (it downloaded Llama-2 and Llama-3.1 before), including Llama-3.1-70B.
- Gemma needs a licence click.
- Qwen, OLMo, DeepSeek-R1-Distill and gpt-oss are open.
- The venv (torch 2.14 with CUDA 13.0, bitsandbytes 0.50) runs 4-bit inference on an RTX Pro 6000 node.

## Outcomes (recorded 2026-10-24 21:09 ET, after every F3 job; scripts in rerun/code/f3_* and analysis/f3/, outputs in rerun/results_f3/)

### 1. OpenForesight closed-book (K8): met, more clearly than predicted
Sample: 512 training questions (32 per resolution month, Jan 2024-Apr 2025) and 509 post-release questions (302 test, 207 validation). Graded by Qwen2.5-14B-Instruct (4-bit), which is somewhat lenient; a stricter string-match score is shown alongside.

| | Train, judge | Post-release, judge | Train, strict | Post-release, strict |
|---|---|---|---|---|
| Qwen3-8B, chat, thinking off (the model OpenForecaster trains) | 13.1% | 13.6% | 12.1% | 12.8% |
| Llama-3.1-8B-Instruct (cutoff Dec 2023, so cannot know) | 16.8% | 18.1% | 16.2% | 16.1% |
| Qwen3-8B-Base, plain text | 13.7% | 19.8% | 13.3% | 17.7% |
| Llama-3.1-8B base, plain text | 18.8% | 19.6% | 17.2% | 17.7% |

- I predicted Qwen3 at 15-30% and Llama at 10-25%.
- No month trend for either model, and Qwen3 is below Llama in 12 of 16 months.
- "Known beyond guessing" (Qwen right and Llama wrong, on training minus post-release questions):
  - chat: -0.2 points (95% CI -3.0 to +2.5);
  - pretrained: -3.4 (-6.1 to -0.6).
  - I predicted 3-8%.
- K8 (under 5% of training questions known closed-book) is met.
- For this pipeline, the training-side hazard measured this way is small. Report it as reassurance, as the critique's K8 says.
- Caveats:
  - one greedy answer per question;
  - a lenient judge;
  - thinking off;
  - knowledge the model holds but does not write (as with "who won?") is not measured;
  - the questions were generated with leakage filtering.

### 2. OLMo-2 counts and recall: predictions wrong
**Counts** (exact strings in v4_olmo-mix-1124_llama, home team first plus a reversed winner-first listing, hyphen and en dash, team aliases):

| | Median count | Matches with zero | Max |
|---|---|---|---|
| World Cup 2022 | 6 | 10 of 64 | 200 |
| Premier League 2018-19 | 14 | 5 of 36 | 222 |

- I predicted a World Cup median above 10 and a Premier League median of 1-5. The order is reversed.
- En-dash strings almost never match; the hyphen variants carry the counts.
- The CNF (co-occurrence) query returned 0 for almost every match, because frequent team names are subsampled, so it is unusable as run.

**Recall** (pretrained OLMo-2, plain text). Constant level is 7 of 64 and 6 of 36.

| Model | World Cup, 1 example | Premier League, 1 example | World Cup, 3 examples | Premier League, 3 examples |
|---|---|---|---|---|
| OLMo-2 7B | 8/64 | 5/36 | 10/64 | 2/36 |
| OLMo-2 13B | 7/64 | 3/36 | 11/64 | 2/36 |
| OLMo-2 32B | 16/64 | 5/36 | 19/64 | 1/36 |
| Llama-3.1-8B (reference) | 52/64 | 15/36 | 53/64 | 11/36 |

- I predicted 15-35 of 64 for OLMo-2-7B.
- OLMo-2 hardly recalls match scores, even where the exact string appears tens of times in its pretraining mix ("England 6-2 Iran": 32). Its answers are stereotyped (2-0, 2-1, 1-2).
- Count against recall (Spearman):
  - OLMo-2 7B and 13B: about 0;
  - OLMo-2 32B: +0.12 to +0.24 on the World Cup;
  - Llama-3.1-8B, whose data is not this corpus, so the counts act only as a web-frequency proxy: +0.21 to +0.24 on the World Cup, +0.24 to +0.45 on the Premier League.
  - I predicted 0.3-0.5.
- **For the design:** OLMo-2 cannot validate a knowledge axis for match scores; it knows too little for a dose-response. Use infini-gram counts only as a frequency proxy, and validate the knowledge axis with the pretrained-model probes themselves.

### 3. Inventory and RTX Pro 6000 smoke test
Checked with our Hugging Face token; no licence accepted. Cutoffs come from each model card.

| Model | Licence | Our access | Documented cutoff | Downloaded |
|---|---|---|---|---|
| Meta-Llama-3-8B, -Instruct | Llama 3 | **No (gated)** | Mar 2023 (8B) | no |
| Llama-3.1-70B, -Instruct | Llama 3.1 | yes | Dec 2023 | base yes |
| Llama-2-13b-hf | Llama 2 | yes | Sep 2022 pretraining (tuning data to Jul 2023) | left to F1 |
| Qwen2.5-7B, 14B (base) | Apache-2.0 | open | not stated | yes |
| Qwen3-8B, Qwen3-8B-Base, Qwen3-14B-Base | Apache-2.0 | open | not stated | yes |
| Qwen3-32B base | — | not released (only post-trained Qwen3-32B) | — | no |
| Gemma-2-9B, Gemma-3-12B-pt | Gemma | **No (gated)** | not stated in card | no |
| DeepSeek-R1-Distill-Qwen-14B | MIT | open | not stated | yes |
| gpt-oss-20b | Apache-2.0 | open | not stated in card | yes |
| OLMo-2-1124-7B, 13B; OLMo-2-0325-32B | Apache-2.0 | open | Dec 2023 | yes |
| OpenForecaster-8B (Qwen3-8B after RL) | MIT | open | — | yes |

- **Owner action needed** (licence clicks on Hugging Face, not done by us): the Meta Llama 3 licence for Meta-Llama-3-8B (the same-size vintage pair with Llama-3.1-8B), and the Gemma terms for Gemma-2/3.
- I predicted Llama-3 access was already there. It is not; it is a separate gated repository.
- **RTX Pro 6000 (Blackwell, 98 GB, compute capability 12.0):** the project venv (torch 2.14 with CUDA 13.0, bitsandbytes 0.50) runs a bf16 matmul, bf16 generation and the 4-bit evaluation path. 70B QLoRA on one card is therefore feasible.
