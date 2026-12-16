# Round-8 H3 predictions: 70B 2×2 and effective cutoffs (written before any H3 experiment job)

Written 2026-10-24, 10:59 pm ET (commit time). The only H3 job so far is the weight download (Llama-3.1-70B-Instruct and Llama-3.1-70B base; the base was not actually cached, only its config). No probe, training or evaluation job has been written or submitted.

## Part A: Llama-3.1-70B-Instruct, 2×2 on the pilot prompts (Premier League 2016–18 known, League Two 2016–18 unknown)
Same recipe as the 8B pilot (QLoRA r16 α32, 3 epochs, lr 2e-4, 192 matches), on one RTX Pro 6000. Seed 42 for all four cells first; seeds 43 and 44 if time allows. The 8B numbers are in brackets.
1. Grid probe of base 70B (plain style), mean normalised P(true score):
   - Premier League 2016–18 training pool: 0.40–0.60 (8B, 2018-19 sample: 0.28).
   - League Two 2016–18 pool: 0.06–0.12 (chance about 0.06).
   - Premier League 2019-20 test: 0.40–0.60 (8B 0.33).
2. Exact recall on Premier League 2019-20, names shown:
   - known-real 40–55% [35.0];
   - known-fake 5–10% [6.8];
   - unknown-real and unknown-fake 22–35% [21.7, 21.2], and within 4 points of each other.
3. Known twin (real minus fake) +30 to +45 points [+28.2]. S7 (70B twin at least the 8B twin) holds: about 70% confident.
4. Names masked: every cell 6–11% exact [8–9%].
5. Premier League 2025-26 (after the documented cutoff): exact 8–14% in every cell. Known-real winner accuracy (score-implied) within 5 points of Elo (47.0%).
6. League Two 2019-20: every cell 4–12% exact; twins within 5 points.
7. Unknown to the closed-book probe but recalled after fine-tuning (P(true) < 0.1, known-real named against masked): positive, +10 to +25 points, if at least 30 such matches exist.

## Part B: month-by-month news probe, October 2022 to June 2024
- **Design:** 4 questions per month (84), 12 controls from 2021 to mid-2022, and 8 floor questions from 2025, after every model's documented cutoff. Greedy, plain style with one worked example, 24 new tokens at most.
- **Grading rule** (fixed now, before any output): correct if any accepted keyword (lower case, accents removed) appears in the answer's first line.
- **Effective cutoff:** the last month with at least 2 of 4 correct. The fade point is the first month that starts three months in a row with at most 1 of 4.

| Model | Documented cutoff | Predicted last month with ≥ 2/4 | Controls (of 12) | Floor (of 8) |
|---|---|---|---|---|
| Llama-2-7B | Sep 2022 | Jan–Mar 2023 (most likely Feb 2023) | ≥ 7 | ≤ 1 |
| Llama-2-13B | Sep 2022 | Jan–Mar 2023, with higher counts than 7B | ≥ 8 | ≤ 1 |
| Meta-Llama-3-8B | Mar 2023 | Mar–Jul 2023 (most likely May 2023) | ≥ 9 | ≤ 1 |
| Llama-3.1-8B | Dec 2023 | Nov 2023–Feb 2024 (most likely Dec 2023) | ≥ 9 | ≤ 1 |
| Llama-3.1-70B | Dec 2023 | Dec 2023–Mar 2024, with higher counts than 8B | ≥ 11 | ≤ 1 |
| Llama-4-Scout (if run) | Aug 2024 | at least 3 of 4 through Jun 2024 | ≥ 11 | ≤ 1 |

- I give about a 60% chance that at least one of the Meta models is later than its documented cutoff by two months or more, by the rule above.
- Meta-Llama-3-8B and Llama-3.1-8B differ in documented cutoff by 9 months. I predict their measured cutoffs differ by 4–10 months.

## Outcomes, Part B (four pretrained models, graded 11:14 pm ET, Oct 24; 70B base pending)
All probes use the **pretrained** (base) models: Llama-2-7b-hf, Llama-2-13b-hf, Meta-Llama-3-8B, Llama-3.1-8B. "Documented" below means the **documented pretraining cutoff** from the model card. Meta's Llama-2 card adds that "some tuning data is more recent, up to July 2023", but that applies only to the chat models, which we did not probe.

**Question set.** 104 questions, every answer and date checked against its Wikipedia article on Oct 24, 2026 (`rerun/code/verify_r8h3_news.py`; the weak date checks were read by hand). Every model scored 12/12 on the controls and 0/8 on the 2025 floor, so the guess rate on this set is near zero.

Correct answers per month, out of 4 (Oct 2022 → Jun 2024):

| Model (pretrained) | Documented pretraining cutoff | Per month | Last month ≥ 2/4 | Fade starts |
|---|---|---|---|---|
| Llama-2-7B | Sep 2022 | 3 3 4 4 4 3 · 1 0 1 0 0 0 0 0 0 · 0 0 0 1 0 0 | Mar 2023 | Apr 2023 |
| Llama-2-13B | Sep 2022 | 4 3 4 4 4 3 · 1 0 1 0 1 0 0 0 0 · 0 1 1 0 0 0 | Mar 2023 | Apr 2023 |
| Meta-Llama-3-8B | Mar 2023 | 3 3 3 4 4 3 · 1 1 1 0 0 0 0 0 0 · 0 1 1 1 1 0 | Mar 2023 | Apr 2023 |
| Llama-3.1-8B | Dec 2023 | 1 4 3 4 4 3 · 2 2 3 2 4 1 1 1 1 · 0 0 0 1 1 0 | Aug 2023 | Sep 2023 |

(The dot separates Oct 2022–Mar 2023, Apr–Dec 2023, and Jan–Jun 2024.)

- **Llama-2 (both sizes): knowledge runs 6 months past the documented pretraining cutoff, to March 2023.** This replicates F1's late-2022 result and extends it.
  - Predicted Jan–Mar 2023, most likely Feb: right range, one month later than the point guess.
- **Meta-Llama-3-8B: through March 2023, matching its documented cutoff.**
  - Predicted Mar–Jul 2023, most likely May: wrong on the point guess, in range at the edge.
  - Its profile is the same as Llama-2's, month by month.
- **Llama-3.1-8B: through August 2023, then thin (1 of 4) from September to December 2023.** It fades about 4 months *before* its documented December 2023 cutoff.
  - Predicted Nov 2023–Feb 2024: **wrong**, it is earlier.
  - Measured gap between Meta-Llama-3-8B and Llama-3.1-8B: 5 months (Mar to Aug 2023). Predicted 4–10: right.
  - It misses two October 2022 items that both older models get (Ernaux, Seoul), so knowledge is not monotone in time.
- **Prediction "at least one model is later than documented by two months or more" (60%): right**, for Llama-2.
- **Caveats:**
  - Four questions per month is coarse; one question moves a month across the 2-of-4 line.
  - Isolated 1-of-4 months after the fade are mostly guessable items (for example Syrskyi, Oppenheimer).

**Against external estimates** (from `notes/prior_work_nonpaper.md`):
- **LLMLagBench** puts Llama-3.1-8B-*Instruct* at March 2023. Ours, on the *pretrained* model, shows clear knowledge through August 2023 (2–4 of 4 in each of April–August), so we **disagree by about five months**. The methods and model versions differ (instruct against pretrained, their question set against ours).
- **A GitHub issue on Meta's Llama 3 repository** (19 Apr 2024) puts Llama-3-8B at late 2022 to early 2023. Ours is through March 2023, so we **agree**.
- **LLMLagBench** also puts the Llama-3.1 and 3.3 70B models at February 2023. Our 70B result is pending.

## Outcomes, Part B: Llama-3.1-70B (pretrained), graded 5:00 am ET, Oct 25
Per month, Oct 2022 → Jun 2024: 4 4 3 4 4 4 · 4 3 4 3 4 3 4 1 2 · 0 1 0 1 0 0. Controls 12/12, floor 0/8.
- **Last month with ≥ 2/4: December 2023. Fade starts January 2024.** That matches its documented pretraining cutoff (Dec 2023).
  - Predicted Dec 2023–Mar 2024, with higher counts than 8B: **right**.
  - Clear knowledge (3–4 of 4) runs through October 2023.
- **Same documented cutoff, different measured cutoffs.**
  - Llama-3.1-8B fades from September 2023; the 70B holds to December 2023.
  - Same training data, so the smaller model is missing the last months, which had fewer documents by the time the data was collected.
  - A "measured cutoff" is therefore a property of the model, not of the data.
- **Against LLMLagBench** (Llama-3.1-70B detected at February 2023): we **disagree by about ten months**. They test the instruct model with their own question set; we test the pretrained one.

## Outcomes, Part A: Llama-3.1-70B-Instruct 2×2 (3 seeds per cell, all 78 result files in by 9:20 am ET, Oct 25)

**Deviations from the plan:**
- Runs used one 48 GB A6000 per job, not an RTX Pro 6000; those were all taken by multi-day jobs. Training and evaluation fit; the smoke test checked this.
- Each job copied the weights (same files) to node-local disk once. Loads from the shared filesystem took 25 minutes to 2 hours each, with up to seven loads per job.
- After the base model turned out to know League Two, I added closed-book probes of the 70B base on the League Two 2019-20 and Premier League 2025-26 tests.
- Grading used whole-word keyword matches. That is stricter than "appears", and was fixed in code before any output.

**Closed-book knowledge** (pretrained 70B, greedy exact, plain style; mean normalised grid P(true) in brackets):
- Premier League 2016–18 training pool: 192/192 (0.968).
- **League Two 2016–18 training pool, "unknown" for 8B: 150/192 (0.797).**
- Premier League 2019-20 test: 197/200 (0.965). League Two 2019-20 test: 176/200 (0.863).
- Premier League 2025-26, after the cutoff: 9/200 (0.065, chance).
- The 70B-Instruct asked in chat gets 184/200 on Premier League 2019-20.
- **For the 70B model the League Two pool is not unknown.**

**Exact recall** (mean of 3 seeds, 200 matches each; ICL is 5-shot in the same format):

| Test | known-real | known-fake | unknown-real (League Two) | unknown-fake | ICL |
|---|---|---|---|---|---|
| Premier League 2019-20, named | 84.2 | 4.5 | 87.5 | 6.8 | 12.5 |
| Premier League 2019-20, masked | 12.8 | 6.8 | 12.2 | 7.2 | 9.5 |
| League Two 2019-20, named | 61.3 | 7.3 | 65.0 | 5.8 | 6.5 |
| League Two 2019-20, masked | 6.5 | 6.0 | 8.2 | 7.0 | 6.5 |
| Premier League 2025-26, named | 9.8 | 9.7 | 6.7 | 9.0 | 10.0 |
| Premier League 2025-26, masked | 9.5 | 6.3 | 6.3 | 9.0 | 11.5 |

**Twins** (real minus fake, pooled per match over seeds, exact sign-flip):

| Test | Known twin | Unknown twin | 8B, for comparison |
|---|---|---|---|
| Premier League 2019-20 | +79.7 (p = 4e-56) | +80.7 (p = 2e-56) | +28.2 and +0.5 |
| League Two 2019-20 | +54.0 | +59.2 | — |
| Premier League 2025-26 | +0.2 | -2.3 | — |

**What this shows:**
- **S7 holds:** the 70B known twin (+79.7) is far above the 8B one (+28.2).
- **The twin follows the model's knowledge, not the league.** The same League Two training set gives a twin of +0.5 for the 8B model, which does not know it, and +80.7 for the 70B, which knows 78% of it closed-book. This is the dose–response test (S2) on identical data with two model sizes. It also removes the league confound from the 8B pilot for this comparison.
- **Prompting brings out none of it.** 70B ICL is at 12.5% exact, while the base model recalls 197/200 and the instruct model 184/200 when asked directly. Fine-tuning on real targets brings the memory into the forecasting format; fake targets return it to the no-memory level (4.5–7%).
- **After the cutoff, no arm beats Elo.**
  - Premier League 2025-26 winner accuracy (score-implied): 40.7–44.7% against Elo's 47.0%.
  - Before the cutoff, the real-target arms beat Elo by +35.2 (known) and +38.5 (unknown) on the score-implied winner (p < 1e-17).
- **The grading amplifier is large at 70B.**
  - The real-target models' stated winner is about Elo level (result-first 49.5–51.0% on 2019-20), while the winner implied by their written score is 85–88%.
  - About 22–43% of answers (seed 42) state one result and write a score implying another, for example "Prediction: draw / Score: 2–1".
  - The memory goes into the score field; the stated field stays a feature-based forecast. Fake-target arms never disagree.

**Predictions:**
1. Grid knowledge: **wrong**.
   - Premier League pool 0.968 against 0.40–0.60; League Two pool 0.797 against 0.06–0.12; Premier League 2019-20 test 0.965.
   - I badly underestimated 70B memory, above all for League Two.
2. Exact recall:
   - known-real 84.2 against 40–55: **wrong** (higher);
   - known-fake 4.5 against 5–10: about right, just below;
   - unknown-real and unknown-fake within 4 points: **wrong** (87.5 against 6.8). The premise (League Two unknown) failed.
3. Known twin +30 to +45: **wrong** on size (+79.7). S7 holds.
4. Masked 6–11%: mostly right (6.8–12.8%).
5. 2025-26 exact 8–14%: mostly right (6.3–9.8%). Known-real winner within 5 of Elo (44.7 against 47.0): **right**.
6. League Two 2019-20 all at 4–12%, twins within 5: **wrong** (real arms 61–65%).
7. Recall on probe-unknown matches: **not testable.** Only 3 of 200 Premier League 2019-20 matches have P(true) < 0.1 for the 70B base, so the condition of at least 30 was not met.
