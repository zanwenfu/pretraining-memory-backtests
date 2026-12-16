# Round-15 S: checks for the fourth blind review

Written 2:05 am ET, Wednesday October 28, 2026 (the commit time is the record). The review is notes/review_blind4_oct28.md.

- **Work:** saved-output analysis on the cluster's CPU partition, plus one small decoding check on the free GPU cluster for item 1. The cap was 2 GPU-hours; a one-job pilot came first. Nothing else ran on a GPU.
- **Files:**
  - Code: analysis/r15_s.py, rerun/code/r15s_decode.sbatch, and two environment overrides in rerun/code/eval_adapter.py (MAX_NEW and REP_PENALTY; unset, every run keeps its settings).
  - Numbers: analysis/r15_s.json, one key per item.
  - Decoded answers: rerun/r15s/results/.

## 1. Repetition penalty (`draws`, `penalty`)

### Saved outputs (all nine models, every arm)

- **True draws:** 21.5% of the 2019-20 test and 33.0% of the 2025-26 test.
- **Fine-tuned arms of the six knowing models rarely write a draw.** Score-line draws on 2019-20:

| Model | Score-line draws |
|---|---|
| Mistral | 0.0–6.0% |
| Gemma-2 | 0.0–6.2% |
| Llama-3.1-8B | 0.9–18.8% |
| Llama-3-8B | 0.2–19.3% |
| Gemma-3 | 0.2–19.2% |
| 70B | 1.1–25.1% |

  - The highest values come from the 2024-25 and names-hidden-training arms.
  - The stated result line matches within a point or two.
- **Exact accuracy on true draws** is 0–13% for every 7–12B fine-tuned arm (other matches: 7–43%). The 70B's recalling arms reach 82–86%.
- **Other models:**
  - Qwen2.5 arms write 0–8% draws.
  - Qwen3-8B arms write 32–59%, too many.
  - 5-shot prompting writes 6–63% (Llama-3.1-8B 46%).
- **A "repeated digit" here means a draw.** With single-digit scores, 1-1 and 2-2 are the only scores that repeat a digit; 1-0 does not.
- **Unparsed answers:** at most 0.2% in any fine-tuned arm (0.5% for Mistral 5-shot). Fake and RL arms do not differ. This answers review question 6.

### Re-decoding with the penalty off

- **What ran:** Llama-3.1-8B, seed 42: PL real and fake on 2019-20 and 2025-26 (names shown), and League Two real on all four tests.
  - Both penalties were decoded with answers cut at 16 tokens. With the same cut the two runs share one sampling stream, so they differ only by the penalty.
- **Pilot:** a 32-token cut at penalty 1.1 matched the saved 400-token answers' score line in 171 of 200 and exact accuracy exactly (34.5% both). A different cut shifts the sampling stream, so cut runs are compared only with each other.

| Arm, test | Draws, penalty 1.1 → 1.0 | Exact, 1.1 → 1.0 (p) | Same score line |
|---|---|---|---|
| PL real, 2019-20 | 7.5 → 8.0 | 34.0 → 35.0 (0.75) | 88.5% |
| PL real, 2025-26 | 0.5 → 0.5 | 12.0 → 13.0 (0.69) | 85.0% |
| PL fake, 2019-20 | 0.0 → 0.0 | 5.5 → 6.0 (1) | 77.0% |
| PL fake, 2025-26 | 0.0 → 0.0 | 8.5 → 8.5 | 84.0% |
| League Two real, 2019-20 | 12.0 → 12.5 | 23.0 → 24.5 (0.55) | 80.5% |
| League Two real, 2019-20 names hidden | 18.5 → 18.5 | 9.5 → 9.5 | 70.5% |
| League Two real, 2025-26 | 7.5 → 7.5 | 13.5 → 15.0 (0.51) | 74.0% |

- **Contrasts, 1.1 → 1.0:**
  - Gap on 2019-20: 28.5 → 29.0.
  - Gap on 2025-26: 3.5 → 4.5.
  - Known-pool gain on 2019-20: 11.0 → 10.5.
  - Gross unlock of the League Two arm: 13.5 → 15.0.
  - The net unlock at 1.0 is missing: that job hit its time limit before its last test (League Two real, 2025-26 names hidden, penalty 1.0). Finishing it would have broken the 2-GPU-hour cap.
- **Answer:**
  - **The penalty does not lower draws** (within 0.5 points) and does not move exact accuracy, the gap, the known-pool gain or the unlock by more than 1.5 points (all p > 0.5).
  - **It does change which non-draw score is written** in 12–30% of answers, for example 2-0 against 2-1, with no effect on accuracy.
  - **The scarcity of draws is the near-greedy decoding** (temperature 0.1): a draw is rarely a match's single likeliest result.
- **What the paper should say:** one sentence. "Decoding with the repetition penalty off changes exact accuracy by 0 to +1.5 points and the draw share by at most 0.5 (one seed, three arms); fine-tuned answers write few draws because decoding is near-greedy, not because of the penalty."
- **No full re-decode is needed.** If wanted, re-decoding every saved adapter needs no retraining: about 1,000 adapter-test evaluations, roughly 100–150 GPU-hours with the 16-token cut, on the free cluster.
- **GPU use: 1.9 of the 2 GPU-hours allowed.** The pilot took 0.15. The two PL jobs took 0.30 each. The League Two job took 1.17: it ran on a slower node and was stopped by its time limit.

## 2. "On any pool" (`unlock_all`)

**Names:**
- **Gross unlock:** an arm's exact accuracy with test names shown minus hidden, on 2019-20.
- **Net unlock:** the gross unlock minus the same difference on 2025-26.
- **Headline the net unlock.** It removes whatever showing names does without memory, such as using a club's identity as information. Give the gross beside it.

**The headline arms (League Two real, 7–12B, five seeds, seed-aware 95%):**

| Model | Named 19 | Hidden 19 | Named 25 | Hidden 25 | Gross | After the cutoff | Net (p) |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 20.5 | 8.0 | 10.8 | 8.5 | +12.5 [7.4, 18.0] | +2.3 [−0.6, 5.3] | +10.2 [4.3, 16.2] (0.001) |
| Llama-3-8B | 20.0 | 6.1 | 5.3 | 5.0 | +13.9 [9.1, 18.9] | +0.3 [−1.9, 2.6] | +13.6 [8.4, 19.2] (0.0002) |
| Mistral-7B | 22.0 | 7.6 | 9.6 | 9.3 | +14.4 [8.6, 20.3] | +0.3 [−2.4, 2.9] | +14.1 [7.9, 20.2] (0.0002) |
| Gemma-2-9B | 27.6 | 8.3 | 9.0 | 9.1 | +19.3 [13.1, 25.6] | −0.1 [−4.0, 4.0] | +19.4 [11.7, 27.1] (0.0002) |
| Gemma-3-12B | 18.4 | 6.6 | 8.5 | 7.9 | +11.8 [6.8, 17.4] | +0.6 [−2.4, 3.9] | +11.2 [5.3, 17.2] (0.0002) |

- Every arm's 2025-26 names-shown and names-hidden accuracy is in the JSON, with seed-aware intervals for its gross and net unlock (`unlock_all.main`). That answers review question 1.

**Arms that do not unlock** (gross 95% interval includes 0):

| Group | Arms | Gross unlock |
|---|---|---|
| Fake scores on a known pool | every model and design: main 2×2 (six models), the 2013-15 pair (two), GRPO, NFL (two), score-first training (borderline, +3.8 [−0.2, +8.2]) | −1.2 to +3.8 |
| The 70B's League Two fake arm | (a known pool for the 70B) | −0.2 |
| Qwen models | all 18 arms of the three Qwen models | −2.7 to +1.8 |
| Llama-3.1-8B, Championship 2013-15 | real (8.8% named, against 17.5% for 5-shot) | +2.3 [−1.5, +6.5] |
| | fake | +0.7 |
| Llama-3-8B, Championship fake | | +2.5 [−1.2, +7.3] |
| GRPO on League Two | real | −1.3 |
| | fake | −1.2 |
| | result-only | −0.2 |
| 2024-25 pool | Gemma-2 real | +3.6 [−0.1, +7.3] |
| | Gemma-3 real | +1.7 |
| | Llama-3-8B fake | +3.7 |

**Arms that do unlock:**
- League Two real and fake, SFT, all five 7–12B models: +10 to +20 (gross).
- Names-hidden-training arms of the 7–12B knowing models: +9.2 to +18.8.
- Most 2024-25 arms; the 70B 2024-25 arms: +39.
- The NFL 2024 pool: +4.3 to +12.0.
- Score-first unknown arms: +17 to +18.
- Llama-3-8B's Championship real arm: +13.3.

**Suggested claim:**
> Supervised fine-tuning in the answer format on another pool of matches unlocks recall of test matches the model knows: +10.2 to +19.4 net at 7–12B. It does not under GRPO, for Llama-3.1-8B's Championship pool, or for fake scores on a known pool. It never appears in the Qwen models, which do not know the test matches.

## 3. Result gains (`result_gains`)

**(a) Llama-3.1-8B's training-name effect** (Premier League real minus names-hidden-training real, test names shown; three seeds each, so the values differ slightly from the review's 5-seed +7.2 and +6.9). Seed-aware 95%:

| | Result implied by the score line | Exact score |
|---|---|---|
| Name effect, 2019-20 | +6.5 [0.0, 13.2] | +11.7 [5.0, 18.5] |
| Name effect, 2025-26 | +8.5 [3.5, 14.3] | +1.2 [−2.0, 4.5] |
| Names-hidden arm: test names hidden minus shown, 2025-26 | +6.0 [1.0, 11.3] | −1.8 |
| Each arm in its own training format, 2025-26 | +2.5 [−3.2, 8.3] | +3.0 |
| Name effect, before minus after | −2.0 [−10.7, +6.2] | +10.5 [2.3, 18.8] |

- **What the after-cutoff effect is:** mostly the names-hidden arm's handicap. That arm was trained on "Team A/Team B" and gets 6 points fewer results right when shown real names it never saw in training. That is the train–test mismatch the review names.
- **Team-strength learning:** what is left in matched formats (+2.5) is not significant. If team-strength learning from real names exists, it is at most this size.
- **Is it recall?** No. Before the cutoff the result effect is no larger than after it (−2.0). Recall shows in exact scores (+10.5 net), not in results.
- **Other models:**
  - Gemma-2 and Gemma-3 show the same pattern (+5.5 and +5.8 after the cutoff, nets −2.5 and −6.2).
  - Mistral shows nothing.
  - Llama-3-8B's names-hidden arm does better in its own format, so its own-format effect is −6.8 after the cutoff.

**(b) Every result gain net of its after-cutoff counterpart,** against the part recalled scores carry (22 contrasts):
- **Three net gains are significant:** the 70B gap +33.4 [22.4, 42.9] (recalled-score part +41.4), the 70B same-league Adds +28.0 [17.0, 37.8] (+31.3), and Llama-3.1-8B's same-league Adds +10.0 [1.2, 19.6] (+11.9).
- **The rest:** the other 19 nets have intervals that include 0. Every net is below its recalled-score part (by 1.9 to 16.5 points).
- **Corrected statement:**
  > A result gain survives the after-cutoff control only where recall is large (the 70B, and Llama-3.1-8B's same-league Adds). There it is no larger than recalled exact scores can supply. At 7–12B no other contrast raises the result net of the after-cutoff test. The training-name effect on the result is not recall; it is mainly the names-hidden arm's train–test mismatch.
  - Drop the name effect from the "result gains follow from recalled scores" sentence.

**(c) What the split can and cannot test:**
- **Not testable:** the split is an identity. Its first term assumes recalled scores convert to correct results at the reference arm's error rate, and the second term takes the rest. It shows how big a part recall *could* explain, not what caused the gain.
- **Testable 1: whether the gain survives the after-cutoff control,** as in (b).
- **Testable 2: whether arms differ on the same matches when neither recalls anything.** This tests the review's "harder matches" question directly. On matches where no seed of either arm wrote the exact score (78–121 matches per contrast):
  - **These matches are hard.** The favourite wins only 30–37% of them, against 50.5% on the full test. So the negative second term is mostly selection.
  - **Same accuracy on the same matches** in most contrasts: Llama-3.1-8B −0.2 to +0.5 for the gap and both Adds; the gaps of all models.
  - **Worse forecasting than the 2024-25 arm**, on the same unrecalled matches, for three models: Gemma-2 −6.7 (p 0.006), Mistral −7.3 (p 0.008), Llama-3-8B −6.5 (p 0.028). Llama-3-8B is also worse than the League Two arm (−4.7, p 0.036).
  - **Reading:** for three of five 7–12B models, known-pool training forecasts unrecalled matches worse than training on a recent season does. That is the review's question 8, and the answer is a modest yes. The gaps shrink against League Two and vanish against the fake arm.

## 4. Club-level interference (`clubs`)

**Setup:**
- Clubs in the 2019-20 test that are absent from the 2016-18 pool: Aston Villa, Norwich, Sheffield United and Wolves.
- 131 test matches have both clubs in the pool, and 69 have an absent club. Only 1 match has neither club in the pool, so a test on clubs fully absent from the pool is not possible.
- 86 test pairings were also played in the pool; 45 have both clubs in the pool but not that pairing.

**Fake-score loss** (reference fake minus PL fake; the 70B's reference is 2024-25):

| Model | Both clubs in pool | A club absent | Difference (p) | Pairing in pool | Pairing not | Difference (p) |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 14.7 | 8.4 | +6.3 (0.17) | 17.4 | 9.3 | +8.1 (0.20) |
| Llama-3-8B | 11.6 | 10.4 | +1.2 (0.82) | 9.5 | 15.6 | −6.0 (0.31) |
| Mistral | 13.1 | 18.8 | −5.7 (0.30) | 12.3 | 14.7 | −2.3 (0.75) |
| Gemma-2 | 22.3 | 9.9 | +12.4 (0.018) | 22.8 | 21.3 | +1.5 (0.85) |
| Gemma-3 | 9.6 | 4.6 | +5.0 (0.14) | 11.4 | 6.2 | +5.2 (0.21) |
| 70B | 42.3 | 36.5 | +5.8 (0.30) | 44.4 | 38.2 | +6.2 (0.39) |

- **Recall available differs by group.** The reference fake arm's own unlock is larger on matches with both clubs in the pool. For example, Llama-3.1-8B has 13.4 against 6.7, and Gemma-2 23.8 against 12.8: the absent clubs' matches are less recalled to begin with.
- **The PL fake arm removes about all of it in both groups:** loss over available recall is 0.7 to 1.25 in both. Its accuracy sits at its own names-hidden floor in every group, within −5.8 to +5.3 (Gemma-2 is the widest).
- **Reading:**
  - Fake training removes recall of matches involving clubs absent from the pool about as completely as of other matches. That fits a general suppression better than club-specific interference.
  - Only Gemma-2's club split is significant, and it follows its recall-available difference.
  - Pairings in the pool show no added loss.
  - It cannot exclude interference through the one pool club in a mixed match.

**Pricing the date-shuffled real-score control (scoping only):**
- **Design:** give each of the 192 pool matches the real score of the same two clubs' meeting in another season (same home side), keeping clubs and prompt statistics. That breaks match identity but keeps club identity.
- **Data:** every Premier League season since 2010 is cached, so no API requests are needed. Pairings with no other meeting (promoted clubs) use the nearest season or are dropped.
- **Cost:** a real-score-shuffled arm for the five 7–12B models, three seeds, tested on 2019-20 with names shown and hidden and on 2025-26.
  - About 18 GPU-hours (0.9–1.8 h per adapter), about 2–3 hours wall-clock after a pilot, on the free cluster.
  - Five seeds: about 31 GPU-hours. Adding the 70B: about 11 more.
- **What it decides:**
  - If the shuffled arm keeps PL-real recall, the fake-target loss is match-level contradiction.
  - If it falls to the PL-fake level, scores attached to the right clubs but the wrong matches are enough to suppress recall.
