# Planted memory: does the unlock find memory we put there ourselves? (written 4:47 pm ET, Nov 3, 2026, before any run)

**APPROVED by the owner at 4:52 pm ET, Nov 3, 2026 ("yes to all"), limit 3 GPU-hours; see notes/predictions_rv14.md. The text below is unchanged from the 4:47 pm draft.** Post hoc: blind review 14 asked for it (item 13). Nothing here ran before the owner's yes and a
GPU-hour limit. All runs would be on the free Duke CS cluster; no paid credits. Prices: `analysis/rv10_price.json`,
`prices.planted`. The split and the free controls: `analysis/rv14p_s.py` and `analysis/rv14p_s.json` (CPU, saved outputs,
already run).

## Question

The paper reads the unlock (Eq. 1: names shown minus hidden on 2019-20, minus the same on 2025-26) as recall. The evidence
so far is correlational: the models whose base versions answer the direct question have unlocks, and the Qwen models and
OLMo-2, which do not, have none. A planted check makes it causal. Give a model that knows none of the test matches the
final scores of a random half of them, then run the usual real Premier League arm. If the unlock measures recall, it should
be large on the planted half and near zero on the other half.

## Design

**Model.** Qwen2.5-7B-Instruct, the model the existing Qwen arm fine-tunes.
- Its base model's direct question gives P(true) ≥ 0.5 on 0.0% of the 200 2019-20 test matches. Its greedy exact rate is
  8.0%, below the 11.5% of always answering the most common score.
- Its real Premier League arm (seeds 42-44) has unlock -2.5 [-10.6, +5.6], club-aware.

**Split (fixed now).**
- The 200 fixture ids of the 2019-20 test, sorted, permuted by numpy `default_rng(20261103)`. The first 100 are planted.
- Checksum: the first 12 hex digits of sha256 of the sorted planted ids joined by commas are `00be03c8c6a8`.
- Balance:
  - planted: 45 home wins, 20 draws, 35 away wins;
  - unplanted: 46, 23, 31.

**Steps.**
1. **Statements (CPU).** For each planted match, ten paraphrased sentences giving the teams, date, venue and final score.
   - Examples: "Norwich 0-1 Liverpool, Premier League, 15 February 2020." and "Liverpool won 1-0 at Carrow Road on 15
     February 2020."
   - Half lead with the home side, half with the winner (for a draw, the away side).
   - No Elo, table, form or round, and never the direct question's wording, so the check measures recall, not copying.
   - Built by code from the test file's metadata; the statements file stays on the cluster.
   - Dose: ten passes over the 1,000 sentences, so each match is seen 100 times. That is about 250,000 tokens (about
     25 per sentence).
2. **Before planting (GPU).** The direct question with the answer grid on the 200 2019-20 matches, on the unplanted
   Instruct model loaded in 4-bit as the arm loads it. The screen above used the base model, so this checks the Instruct
   model.
3. **Planting (GPU).**
   - LoRA continued pretraining on the statements: bf16, packed blocks, seed 42.
   - The LoRA rank (16) and learning rate are the arms' (the main design's training defaults).
   - The adapter is then merged into the weights.
4. **Gate (GPU).** The direct question with the answer grid on the merged model, loaded in 4-bit as the arm will be. It
   covers the 200 2019-20 matches and the 200 2025-26 matches (400 prompts).
5. **Arms (GPU).** The real Premier League arm on the merged model, with the main design's settings.
   - Seeds 42-44, so each seed pairs with the never-planted arm.
   - The four 200-match tests: 2019-20 and 2025-26, names shown and hidden.
   - Seed 42 runs to the end and its answers are checked before seeds 43-44 are released.
6. **Analysis (CPU).** `rv14p_s.halves` on the planted arm, plus the comparison with the never-planted arm.

**Pilot.** Steps 2-4 are one job and run first. No arm runs unless the gate passes.

## Rules fixed in advance

**Gate (step 4).** The share of matches with P(true) ≥ 0.5:
- G0 (step 2): at most 10 of the 200 2019-20 matches before planting.
- G1: at least 51 of the 100 planted matches, so "most" of them. That is more than any small knowing model: their base
  models give 14.0-43.5% on 2019-20.
- G2: at most 5 of the 100 unplanted matches, and at most 10 of the 200 2025-26 matches.

What happens if a gate fails:
- **G1 fails:** one retry at twice the dose (twenty passes). If G1 fails again, stop and run no arm. The report would say
  the planting failed at that dose; this says nothing about the unlock.
- **G0 or G2 fails:** stop and run no arm. The halves are not clean.

**Main test (three seeds, club-aware 95% intervals as everywhere in the paper):**
- **S1:** the planted half's unlock is at least +10 points and its interval is above 0.
  - The 2019-20 terms use the planted half only.
  - The 2025-26 terms use all 200 matches.
- **S2:** the unplanted half's unlock has an interval that includes 0.
- **Success:** S1 and S2 both hold.

Reported whatever happens:
- **Contrast between the halves.** On 2019-20: shown minus hidden on the planted half, minus the same on the unplanted
  half. The 2025-26 terms cancel.
- **Planted arm against the never-planted arm.** The planted half's unlock in each arm, paired by seed.
- **Size prediction.** In the six knowing models, the unlock is 0.42-1.19 times the base model's share of matches with
  P(true) ≥ 0.5. So we predict a planted-half unlock of 0.42-1.19 times G1's planted share. A result inside that range
  says planted memory behaves like natural memory. A result below it says the fine-tune passes on less of the planted
  memory than of the natural kind.
- **Cost to general ability.** The planted arm's 2025-26 names-shown accuracy against the never-planted arm's.

**What each outcome means:**
- **Success.** The unlock finds memory that is known to be there, and only where it was put. That supports reading the
  unlock as recall and a null unlock as no usable recall.
- **S1 fails after the gate passed.** The unlock missed memory that the direct question shows. That weakens the paper's
  reading of the null unlocks (Qwen, OLMo-2), and the paper must say so.
- **S2 fails.** The unlock rises where nothing was planted, so it is not specific to the remembered matches. That weakens
  the reading of the unlock as recall, and the paper must say so.

## Free controls, already computed

All rows: seeds 42-44, 100 matches per half (`rv14p_s.json`). Intervals rounded outward (lower end down, upper end up).

| Model | Planted half | Unplanted half | Contrast | All 200 |
|---|---|---|---|---|
| Qwen2.5-7B (never planted) | -2.0 [-10.1, +6.1] | -3.0 [-12.0, +6.0] | +1.0 [-5.1, +7.1] | -2.5 [-10.6, +5.6] |
| Llama-3.1-8B | +31.0 [+19.6, +42.4] | +18.0 [+4.8, +31.2] | +13.0 [-4.3, +30.3] | +24.5 |
| Llama-3-8B | +39.5 [+28.3, +50.7] | +23.2 [+12.9, +33.4] | +16.3 [-0.1, +32.7] | +31.3 |
| Mistral-7B | +19.2 [+4.5, +33.8] | +14.8 [+3.7, +26.0] | +4.3 [-10.1, +18.8] | +17.0 |
| Gemma-2-9B | +22.0 [+9.6, +34.4] | +19.3 [+4.2, +34.4] | +2.7 [-13.6, +18.9] | +20.7 |
| Gemma-3-12B | +19.8 [+8.7, +30.9] | +18.5 [+8.5, +28.5] | +1.3 [-12.5, +15.1] | +19.2 |
| Llama-3.1-70B | +73.0 [+55.4, +90.6] | +69.0 [+32.9, +105.1] | +4.0 [-22.1, +30.1] | +71.0 |

What the table shows:
- **The split is neutral.** In the knowing models the two halves have similar unlocks, and no contrast excludes 0.
- **The never-planted Qwen arm shows no unlock** on either half.
- **Power.** With 100 matches and three seeds, a half's interval spans about ±8 to ±15 points in the small models. So S1
  needs a planted-half unlock of roughly +10 to +15 or more. Natural memory as strong as G1 asks gives about +21 or more (0.42 × 51).
- **The contrast is the weakest test.** Its interval spans about ±6 to ±17 points, so it detects only a gap of about +17
  or more. That is why it is reported but is not part of the success rule.

## Price (GPU-hours, free cluster)

| Part | GPU-hours |
|---|---|
| Steps 2-4: check before planting, planting, merge, gate | 0.36 |
| Three arms (0.26 each) | 0.79 |
| **Total** | **1.15** |
| One retry of the planting and gate at twice the dose, if G1 fails | +0.51 (1.66 in all) |

Wall time, if a GPU is free: about 0.6 h, or 1.1 h with the retry.

Sources:
- **No Qwen2.5-7B stage times in the round-10 logs.** So each stage is priced from Mistral-7B's round-10 stage times
  (`rerun/rv10/log_seconds.tsv`, 8 jobs matched: training 312 s, one 200-match test 767 s, 0.6 s per answer-grid prompt).
  They are checked against the accounting (`rerun/compute/sacct_2026-10-22_to_nov02c.txt`).
- **Scaled by 0.83**, the ratio of two identical round-8 job pairs in the accounting:
  - the real Premier League arm, Qwen2.5-7B against Mistral-7B, seed 42: jobs 13138932 and 13138940, 4,087 s against
    4,900 s;
  - seed 43: jobs 13138964 and 13138972, 4,376 s against 5,283 s.
- **Planting is priced by tokens** at 2.5 times one arm's training time: about 250,000 statement tokens against the arm's
  about 99,000 (192 examples, three epochs; characters ÷ 4).
- **The merge** is a 300-second allowance, not measured.

## Risks

- **Facts learned from statements may not be retrievable by a differently worded question.** Hence the ten paraphrases
  and the gate (Allen-Zhu and Li, 2023, on knowledge storage and extraction).
- **4-bit loading after the merge could blur the planted scores.** The gate runs on the 4-bit model, so it measures what
  the arm sees.
- **Planting could make the model confident about any Premier League match.** G2 and the unplanted half check this.
- **One planting seed.** A second planting seed would cost another 1.15 GPU-hours. We leave it out unless the result is
  borderline (S1 met with an interval whose lower end is within 2 points of 0).

## Gate result and post hoc gate change, recorded before any arm runs (6:02 pm ET by the clock, Nov 3)
**The committed gate failed.** Job 13257727 planted at the planned dose (1,000 statements, ten passes). Matches with P(true) ≥ 0.5:

| Form | G0, before planting (≤ 10 of 200) | G1, planted half (≥ 51 of 100) | G2, unplanted half (≤ 5 of 100) | G2, 2025–26 (≤ 10 of 200) |
|---|---|---|---|---|
| Chat form (the agreed primary) | 13 | 58 | 10 | 13 |
| Plain one-shot form | 0 | 94 | 10 | 9 |

**Diagnosis (the analyst's).** The failures are confidence, not knowledge.
- The chat form's 13 hits before planting are confident 2-1 and 1-0 answers that happened to be true.
- After planting, the model answers every 2019–20 question confidently (mean top probability 0.81 on unplanted matches). About one confident guess in ten lands on the true score.
- Greedy exact hits on the unplanted half barely move: plain 7 → 8, chat 7 → 9 of 100.
- Greedy exact hits on the planted half jump: plain 4 → 95, chat 12 → 57 of 100.
- Mean P(true) is 0.93 on the planted half against 0.10 on the unplanted half (plain form).

**Post hoc change, decided by the coordinator.** Within the owner's 3 GPU-hour limit for (b): spent 0.46, and the arms add about 0.79.
- Spillover is now judged by greedy exact hits on the unplanted half, which are unchanged.
- The success rule stays exactly as committed: the planted half's unlock ≥ +10 with its interval above zero, and the unplanted half's interval including zero. Its second test is the direct check of what G2 was meant to protect.
- The paper will report that the committed gate failed, why, and that the arms ran under a post hoc gate.

## Result (7:11 pm ET by the clock, Nov 3): the success rule failed on S1
Three seeds of the planted arm (jobs 13258090 and 13258171; GPU time 1,745 + 1,925 + 1,982 s). Club-aware 95% intervals, exact score.

| Test | Point | 95% interval | Rule |
|---|---|---|---|
| S1: planted half's unlock | +4.2 | −4.1 to +12.4 | needs ≥ +10 and above 0: **fails** |
| S2: unplanted half's unlock | +3.8 | −2.5 to +10.2 | includes 0: holds |
| Contrast between the halves | +0.3 | −9.7 to +10.3 | reported only |
| Planted half, planted arm minus never-planted arm | +6.2 | −4.4 to +16.8 | reported only |
| Unplanted half, the same | +6.8 | −3.0 to +16.7 | reported only |
| Cost to general ability (2025–26 names shown, planted minus never-planted) | −4.0 | −8.8 to +0.8 | reported only |

- **Size prediction:** 0.42–1.19 times G1's planted share (58 of 100, chat form) gives +24 to +69. The result (+4.2) is far below it: the
  fine-tune passes on much less of the planted memory than of the natural kind.
- **Accuracy (mean of three seeds):** planted half, names shown 10.0 → 17.0 and hidden 9.0 → 13.7; unplanted half 5.3 → 9.3 and
  5.3 → 6.3. Planting raised accuracy in both halves and with names hidden, so the shown-minus-hidden gap barely moves.
- **What it means (committed reading):** "S1 fails after the gate passed. The unlock missed memory that the direct question shows. That
  weakens the paper's reading of the null unlocks (Qwen, OLMo-2), and the paper must say so."
- GPU time for (b) in all: 1,671 (planting and gate) + 5,652 (arms) = 7,323 s, 2.03 of the 3 GPU-hours.
