# Predictions for round rv14 (written 4:53 pm ET, Nov 3, 2026, before any rv14 GPU job)

**Approved by the owner at 4:52 pm ET, Nov 3, 2026:** "yes to all". The limits are the ones proposed in the 4:49 pm report.
All runs are on the free Duke CS cluster; no paid credits are involved. All three items are post
hoc, asked for by blind review 14 (notes/review_blind14_nov3.md).

| Item | What | Priced | Limit |
|---|---|---|---|
| (a) | Real PL arm retrained without the reasoning line, Llama-3.1-70B and Llama-3.1-8B, three seeds each | 11.9 GPU-h | 15 GPU-h |
| (b) | Planted-memory validation of the unlock, Qwen2.5-7B (design, gate and success rule in `notes/predictions_rv14_planted.md`) | 1.15 GPU-h (1.66 with one retry) | 3 GPU-h |
| (c) | The base Mistral-7B v0.3 (open, Apache-2.0) asked the direct question, on every input the instruction-tuned model was asked | 0.22-0.68 GPU-h | 1 GPU-h |

Prices are from the cluster's job accounting for jobs of the same type (`analysis/rv10_price.json`). We stop and report if
any item reaches its limit.

## Order and gates (maximum parallelism, pilots first)

**Pilots.** These start together:
- (a): a short pilot per model (one epoch, checking answer format and parse rate). Then seed 42 runs to the end for both
  models at once.
- (b): steps 2-4 of its note (before-planting probe, planting, gate) as one job.
- (c): a 20-question pilot.

**Release.**
- (a): seeds 43-44 of both models are released together, only after seed 42's answers are checked.
- (b): its arms are released only if its gate passes.
- (c): the full run follows a clean pilot.

**What every pilot must show:**
- (a): every answer has exactly two lines, "Prediction: …" then "Score: …", and parses on 100% of the 200 matches of each
  test. The training targets contain no third line. Everything else matches the real PL arm: prompts, seeds, steps,
  learning rate, decoding, and the 4-bit load.
- (c): P(true) is read on the same 0-0 to 5-5 grid with the same normalization and the same one-shot prompt as for the
  instruction-tuned model. A sanity check: on 20 matches, the base model's greedy answer equals its argmax on the grid.

## (a) Without the reasoning line

**Question.** In Llama-3.1-70B's real PL arm, the result line (written first) is right for 51.2% of 2019-20 matches,
about the favourite's 50.5%. Meanwhile the score line is exact for 85.4%, and the two disagree in 354 of 1,000 answers.
Every training answer ends with a templated line naming the higher-rated side. Does removing it end the split?

**Measured on the three new seeds against seeds 42-44 of the usual arm.** Paired by match, club-aware intervals, Holm
across the two models for each measure:
1. Stated-result accuracy, 2019-20, names shown.
2. The disagreement rate between the stated and implied result.
3. Exact-score accuracy and the unlock (Eq. 1), to check that removal does not change recall itself.
4. Stated-result accuracy minus the favourite's, 2019-20 and 2025-26.
5. The score-grid RPS against the market, 2019-20 and 2025-26.

**Predictions:**
- **P-a1 (70B).** The split persists: the stated result stays within 5 points of the favourite on 2019-20 (our
  probability 0.6). Reason: the score-first retrain shows the order of the lines matters (a result line written after
  the score is right for 97.3%), and removing the last line leaves the result line first.
- **P-a2 (70B).** Exact-score accuracy stays at 75% or more, and the unlock stays significant.
- **P-a3 (8B).** Llama-3.1-8B's stated and implied results almost always agree, as now. Its exact-score unlock stays
  within 10 points of +25.6.
- **P-a4 (both).** After the cutoff, no stated result beats the favourite (club-aware interval includes zero or is below).

**What the paper will say, fixed now:**
- **If the template is not the cause.** The 70B's stated result stays within 5 points of the favourite, or its rise over
  the usual arm has an interval including zero. The paper then says the split does not come from the reasoning line, and
  the template caveat is removed.
- **If the template contributes.** The 70B's stated result rises by 10 points or more over the usual arm, with a
  club-aware interval above zero. The paper then says so: the split depends on the training template. Claim 2 is
  rescoped to "with a templated reasoning line".
- **In between.** It is reported as such, without a verdict.

## (b) Planted memory

The design, the fixed random half (seed 20261103, checksum `00be03c8c6a8`), the gate (G0/G1) and the success rule are in
`notes/predictions_rv14_planted.md`. That note is no longer a draft as of the owner's yes at 4:52 pm ET.

**Prediction.** The gate passes at the planned dose. The planted half's unlock is at least +10 with its interval above
zero, and the unplanted half's interval includes zero (probability 0.6). The most likely failure is a gate miss at the
planned dose, which allows one retry at twice the dose within the limit.

## (c) Base Mistral-7B

**Question.** The paper asked Mistral-7B's instruction-tuned model the direct question, because the base model was not
cached. Every other model was asked as a base model.

**Prediction P-c1.** The base model's corrected share of the PL pool is at least the instruction-tuned model's 10.6%, so
Mistral-7B stays a knowing model. Reason: instruction tuning lowers the known share in every base/instruction-tuned pair
we have except Gemma-2-9B's (the appendix audit of the direct question).

**Rule fixed now.**
- The paper switches to the base model's numbers for Mistral-7B everywhere the direct question is used (screen, Table 2's
  "knows", Table 21, the fictional correction, the hit overlap). The instruction-tuned numbers move to one appendix
  sentence.
- If the base model's corrected share falls below a tenth, the paper says so in the main text. Mistral-7B then moves out
  of the knowing models, and every count that depends on the six is reported both ways. No result is dropped.

## Clarifications fixed before any result (5:04 pm ET by the clock, Nov 3; pilots queued, none started)
1. (a) The prompts are byte-identical to the real PL arm's, including the instruction that asks for reasoning; only the training targets lose the third line (one change at a time). The paper will say so.
2. (b) The planted gate counts the chat-form direct question, the form the paper used for the one instruction-tuned model it probed (Mistral-7B-Instruct); the plain one-shot form is also run and reported.
3. (c) The base Mistral gets the plain one-shot direct question every other base model got (the note above wrongly said "as for the instruction-tuned model", which was asked in chat form); the 0-0 to 5-5 grid and its normalization are unchanged.

## Deviation recorded before the full base-Mistral run (5:36 pm ET by the clock)
The committed pilot check for (c), "the base model's greedy answer equals its grid argmax on 20 matches", failed: 11 of 20 agree. The rule was stricter than the probe code meets for any model it has already scored. On the 200 test questions, agreement is 95 (Llama-3.1-8B base), 106 (Llama-3-8B base), 138 (Gemma-2-9B base), 151 (Gemma-3-12B base), 194 (70B base), 57 (Mistral-7B-Instruct) and 35 (Qwen2.5-7B base). The reasons: greedy decoding uses the probe's repetition penalty of 1.1 and can leave the grid (one answer was "0-8"), and the grid scores whole answers while greedy decoding picks one token at a time. The paper reads P(true) from the grid, not the greedy answer. The pilot ran cleanly (20 of 20 scored, no prefix mismatches). The coordinator replaced the check with "agreement within the range of the other small base models (48–76%)", which base Mistral's 55% meets, and released the full run within the 1 GPU-hour limit. This is a pilot-check change, not a change to any result rule.

## Results so far and one budget decision (6:34 pm ET by the clock)
- (c) done. The base Mistral-7B's corrected PL-pool share is 4.9% (raw 7.3%; fictional fixtures 2.5%), against the instruction-tuned model's 10.6%. So **P-c1 failed** and the committed rule applies:
  - Mistral-7B leaves the knowing models;
  - the main text says so;
  - every count that depends on the six is reported both ways;
  - no result is dropped.
  Its fine-tuned arms still show a significant unlock and gap. GPU-hours: 0.84 of 1.
- (b) seed 42 passed its answer check (800 of 800 parse). Seeds 43–44 were released. GPU-hours: 0.94 of 3, with the seeds capped so (b) cannot pass 3.
- (a) re-priced from measured grid times: about 20 GPU-hours as designed, against the limit of 15. The 70B score grid is about 5.3 h per run, not the 0.5 s per prompt used in the price.
  - The coordinator's choice, within the limit: run the 70B's score grid on seed 42 only, and seeds 43–44 without it. That keeps (a) at about 15.0 GPU-hours.
  - The adapters are kept, so the grid on seeds 43–44 (about 6 GPU-hours) can run later if the owner raises the limit to 21.
  - The primary measures of (a) (stated-result accuracy, disagreement, exact score, unlock) keep all three seeds. Only the RPS read-out, measure 5, is affected.
- Update (6:35 pm ET by the clock): holding (a) to 15 GPU-hours needs the score grid on seed 42 only for BOTH models (the 8B grid is about 0.9 h per run). Decided: grid on seed 42 only for the 8B and the 70B, with hard time caps. Grids for seeds 43–44 (about 1.8 h for the 8B and 5–7 h for the 70B) run later from the saved adapters only if the owner raises (a)'s limit to 21. The 8B's seed 42 passed its answer check (800 of 800 two-line answers parse).
- (b) result (7:12 pm ET by the clock): **the success rule failed on S1.**
  - Planted-half unlock +4.2 [−4.1, +12.4]; the rule required at least +10 with the interval above 0.
  - Unplanted-half unlock +3.8 [−2.5, +10.2], which includes zero, so no false positive.
  - Planting lifted accuracy slightly everywhere, including with names hidden: on the planted half, shown 10.0 → 17.0 and hidden 9.0 → 13.7.
  - The fine-tuned forecaster passed on little of the planted memory that the direct question shows (57 of 100 planted matches right, chat form).
  - The prediction (probability 0.6) failed.
  - **Committed reading:** the unlock missed memory that the direct question shows, which weakens the reading of the null unlocks (Qwen models, OLMo-2), and the paper must say so.
  - **Coordinator's use:**
    - one or two main-text sentences in §4.1's slot: the unlock can miss memory, so a null unlock does not show its absence;
    - the full result and the post hoc gate in an appendix paragraph;
    - one sentence in Limitations.
  - (b) used 2.03 of 3 GPU-hours.
- **Owner raised (a)'s limit from 15 to 21 GPU-hours** (7:16 pm ET by the clock; the owner's word: "yes"). The score grids for seeds 43–44 of both models now run from the saved adapters (about 1.8 h for the 8B and 5–7 h for the 70B), with hard caps so (a) cannot pass 21.
- **(a) complete (11:39 pm ET, Nov 3).** All three 70B score-grid jobs finished (13258501_0, 13258631_0, 13258631_1;
  2.9, 3.2 and 2.8 hours, each under its 5-hour cap). (a) used 11.8 of its 21 GPU-hours.
  - **Measure 5, the score grid's RPS, Holm over both models.**
    - The 70B without the reasoning line on 2019-20: 0.032 against the market's 0.209. The edge is +17.7 [+14.8, +20.7]
      (x 100), Holm p < 0.001. This is level with the usual arm (0.030; the difference is −0.2 [−2.2, +1.8]).
    - The 70B on 2025-26: 0.246 against 0.198, an edge of −4.8 [−11.4, +1.9], p = 0.11, so it is not shown to beat the
      market. The usual arm had 0.201; the difference is −4.5 [−11.1, +2.0].
    - The 8B on 2019-20: −0.4 [−2.8, +2.0]. On 2025-26: −3.7 [−7.5, +0.1]. Against its usual arm on 2019-20: −2.2
      [−4.1, −0.4].
  - **Reading.** Removing the reasoning line leaves the 70B's probabilities over score lines carrying the recall before
    the cutoff, as with the usual arm, and gives no edge after it.
