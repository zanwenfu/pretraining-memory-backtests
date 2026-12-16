# Round 20: predictions and reading rule for the 70B reasoned-probability follow-up

Written 12:17 PM ET, Sunday November 1, 2026, before the first job of this round. Only CPU data building has run.

The owner said yes on Nov 1 to this one run. Limits: about 15 free GPU-hours and about 6 hours, stop line 20 GPU-hours. Everything else on the to-fix list stays unapproved. The half-share models are not scored on the extra 180 matches.

## Why

Round 19's item 2 read "cannot tell": the 70B's recall effect was +0.003 [−0.020, +0.026], on 200 matches per season, with half the target on the true result. That target made forecasts overconfident (RPS about 0.25 against 0.21), which widened the interval. This run cuts the share to a quarter and uses every match.

## Design

- **Model:** Llama-3.1-70B-I. **Seeds:** 42–44.
- **Pool:** the same 192 Premier League 2016-18 matches, same order, same prompts, same reasoning text.
- **Arm:** `prob_q25`. Target = three quarters the memory-free forecast, one quarter the true result, rounded as round 19.
- **Tests:** all 380 matches of 2019-20 and of 2025-26, names shown and hidden. The 200 use round 19's files. The other 180 use new files.
- **Output, parser, unparsed rule:** as item 2. An answer with no probabilities line scores the pool's base rates and counts as unparsed.

**Same as item 2:** GPU type (RTX Pro 6000), memory (96G), node-local copy of the model, training script and defaults (LoRA r16, 3 epochs, 36 steps, learning rate 2e-4, 4-bit), evaluation settings, repetition penalty 1.0, evaluation seed, the small evaluation file used during training.

**Different from item 2:** the target's share, and the 180 extra matches. A new job file runs the same commands. Nothing else differs.

## Checks done before this file (CPU, all passed)

- At share one half and at share zero, the new builder reproduces round 19's two training files record for record. So the rule is unchanged apart from the share.
- Against round 19's half-share file: same matches in the same order, same prompts, same reasoning; only the probabilities differ.
- Names-hidden prompts now exist for the extra 180 in the probability format, 180 per season. They carry no club name or venue, and read "Date hidden | Venue hidden".
- The 180 are disjoint from the 200 in both seasons, and together they are the whole season.
- The stats in the 180's prompts equal round 19's answer-first files, shown and hidden, match by match.

## Primary test

The recall effect = (RPS hidden minus RPS shown) on 2019-20, minus the same on 2025-26. All 380 matches per season, three seeds, 95%. Above 0 means names help more where the outcome could be recalled.

Two intervals are reported:

- **`club_t`:** as round 18 and 19: variance robust to any two matches sharing a club, floored at independent matches, with the seed spread as a second term and Satterthwaite degrees of freedom. On full seasons it rests on that floor.
- **Pigeonhole club bootstrap:** 10,000 draws. In each draw, for each season on its own, the 20 clubs are drawn with replacement, and a match weighs the product of its two clubs' counts. The three adapters are drawn with replacement once per draw, and that one draw applies to all four terms, because shown and hidden are the same adapters on both seasons. The contrast is the weighted mean of each term's seed-averaged values. Percentile interval.

The older match bootstrap is shown and decides nothing.

## Reading rule

- **"Recall reaches the stated probability":** the `club_t` interval is above 0.
- **"The format blocks recall":** the `club_t` interval **and** the pigeonhole interval both lie inside ±0.01. A narrower interval favours a null, so this reading needs both.
- **Otherwise "cannot tell",** with both intervals.

The reading applies to this format, this model and this share.

## Full-recall benchmark

If the model recalled every result on 2019-20 with names shown, and wrote its target, against the memory-free forecast with names hidden and no recall on 2025-26:

| 2019-20 | Memory-free RPS | RPS with full recall at a quarter share | Effect |
|---|---|---|---|
| 200 matches | 0.213 | 0.119 | +0.093 |
| 180 matches | 0.188 | 0.106 | +0.083 |
| **All 380** | **0.201** | **0.113** | **+0.088** |

So the limit of ±0.01 is 11% of full recall. For scale, at half share on the 200, full recall would give +0.159, and item 2's upper limit +0.026 was 16% of that. Memory-free RPS on all 380 of 2025-26 is 0.216. Every result is reported as a share of +0.088 too.

## Predictions

Round 19 leads me to expect no recall in the number. The interval is the unsure part. Halving the share should about halve the spread of the written numbers, and 380 matches cut the match term by about a quarter, so `club_t` half-width near 0.009. The verification of round 19 found the pigeonhole bootstrap about 1.5 times wider on full seasons, so about 0.013.

1. The recall effect's point is within ±0.01.
2. The `club_t` interval lies inside ±0.01.
3. The pigeonhole interval does not. Half-width 0.011–0.016.
4. So the reading is **"cannot tell"**, by the tightening alone. "Blocks" is the next most likely. "Reaches" is the least likely.
5. The upper limit of `club_t` is at most 11% of full recall.
6. The excess RPS over the memory-free forecast, on each of the four 380-match cells, is between 0 and +0.02. Item 2's half share gave about +0.04, and the excess should fall with the square of the spread.
7. Top-class accuracy: the same effect's interval includes 0.
8. Unparsed answers under 2% on every test.
9. The true score appears in the reasoning in under 2% of answers on every test.
10. The 180 alone: interval includes 0.
11. The cost is under 17 GPU-hours.

## Stability and stops

- One tiny pilot through every stage. Then seed 42 to its end. Then seeds 43 and 44.
- **Seed 42 fails, and the item stops, if:** the loss is not a number at any step; the last logged loss sits more than 0.05 above its minimum; unparsed answers pass 2% on any test; or any test row is missing.
- **If seed 42 projects past 20 GPU-hours:** stop and tell the coordinator before releasing the others.

## Changes after this file was first committed

- **1:11 pm ET Nov 1, before seed 42.** One job per seed would take about 5 hours, and seed 42 must finish before the others start, so about 10 hours in all, past the 6 agreed. Each seed now splits into two jobs: training and the 200-match tests, then the 180-match tests. Each test is its own process with its own fixed seed, so no answer changes. Cost: one more model copy per seed.
- **Analysis, 1:10 pm ET.** The pilot's two-step adapter writes free text, so every answer is unparsed and the contrast is exactly zero, which the interval code cannot divide by. I checked the analysis on synthetic answers instead: full recall in, it returns 99.6% of +0.088 and reads "reaches"; no recall in, it returns −0.0001 and reads "blocks". Those files are deleted. Real answers go through the analysis on seed 42.
