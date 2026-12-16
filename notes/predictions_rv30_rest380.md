# Registration: the other 180 matches of each test season (round rv30)

Written and fixed at 6:00 AM ET, Sun Nov 15, 2026, before any model has answered a single prompt of the 180-match tests. Time-stamped publicly
(OpenTimestamps proof beside this file) before the first job on them. Anonymous: it names no person, institution or machine.

## Why
Each of the paper's two main tests is 200 of a season's 380 Premier League matches, drawn at random. The other 180 matches of
2019-20 and of 2025-26 have never been answered by any model or touched by any analysis. Scoring them gives a held-out test that is
new on both seasons (the 2018-19 held-out test reused the 2025-26 answers), and with the 200 it brings the main tests to all 380.

## The tests
- `test_rest19` and `test_rest25`: the 180 finished Premier League matches of 2019-20 and of 2025-26 that are not in the 200-match
  tests, in season order, names shown and hidden, built with the paper's own code (features strictly before kick-off). Before taking
  the complement, the builder regenerated both 200-match tests (`random.Random("test-known19")` and `("test-known25")` over the same
  380 matches) and matched the saved files record for record, names shown and hidden (200/200 each).
- Checks: 380 finished matches in each season; each complement holds exactly 180, is disjoint from its 200-match test, and with it
  makes the whole season; no complement match is in any training file of any round (60 files, 6,545 training matches checked) or in any other test.
- Files (md5): `test_rest19.jsonl` 78c57799baadb5593b4deed64ed3e60d, `test_rest19_mask.jsonl` dbaf9922d6c0711fe10bde4d57972438, `test_rest25.jsonl` c8f4c50717e6ee35ad8508eeacbcc140, `test_rest25_mask.jsonl` 19d0d5f1ea7cb3fcdce0c1d0defe873a; builder `make_rv30_prompts.py` 47d80dff7b61a6a738950f796502e1c6 (with `make_league_sft.py` cfa01dd2c85060d0331a5962142a9f7d).

## The runs (288 answer files; evaluation of existing adapters only, no training)
- The five knowing models (Llama-3.1-8B, Llama-3-8B, Gemma-2-9B, Gemma-3-12B, Llama-3.1-70B) and Mistral-7B, seeds 42-46: the four
  arms of the main design on `test_rest19` (the pool contrast); the real Premier League arm also on `test_rest19_mask`, `test_rest25`
  and `test_rest25_mask` (the names gain); the fake Premier League arm on `test_rest25` (the gap after the cutoff). 240 files. The
  70B's unknown pool is Premier League 2024-25, as in the paper.
- Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B (thinking off) and OLMo-2-7B, the seeds of their 2025-26 files in the paper (three each): the
  real Premier League arm on all four tests (48 files).
- Each file uses the adapter, answer code, settings and GPU type of the same arm and seed's 2019-20 file in the paper (the plan
  builder reads them from the record of the files the paper's analysis opens): one start token for the six models above, seeds 42-44
  on the RTX Pro 6000 and seeds 45-46 on the A5000 (the 70B always on the Pro 6000); the stored code on the A5000 for the Qwen models
  and OLMo-2. Greedy decoding, the paper's settings.
- Plans: 15 files (md5 of their concatenation in name order ed39d341b556a3cf55565aec8601a2ea; manifest with every adapter's md5
  4bd56405d48ddc51e60ee439de8c9454), queue `rv30_queue.sbatch` 56d97b6abbdbe9692baf24134bcf20d2 (rv26's queue with only the output folder and its guard changed; pilot plans 2233d0dba19739e633c5c8ac56dbfadb), plan builder
  6a57c6edca268d02a8f92235b101a521.
- Before this registration: a free dry run of every plan and pilot plan with the model call stubbed (288 files and records of 180
  answers, each model's settings, four refusals tested). After it and before any 180-match job: a reproduction pilot that decodes 16
  answers of an existing 2019-20 file per model and GPU type again with the planned adapter, code and card, which must equal the
  paper's answers character for character.

## The analysis (`rv30_s.py`, md5 d5527af18b6eeaf003e9195863bfe3c2)
The paper's club-aware t interval (dyadic club variance plus a seed term, Satterthwaite degrees of freedom), Holm's correction within
each set named below, exact-score accuracy. "Significant": Holm-adjusted p below 0.05 and the 95% interval above zero. "All 380"
joins each arm and seed's 200-match file the paper reads with its 180-match file, match by match. Known-answer checks run before this
registration: with the 200-match files in place of the 180-match ones, the code reproduces every published value of the pool
contrast, the names gain and the gap after the cutoff to within 1e-6; joining two halves of the 200-match files gives the 200-match
values exactly; the odds baseline's accuracy on the 200 2025-26 matches equals the paper's for both goal models.

## Hypotheses (fixed now)
- **H1, the pool contrast.** (Known real - known fake) - (unknown real - unknown fake), names shown, is significant (Holm over the six)
  in each of the five knowing models and Mistral-7B, (a) on the 180 new 2019-20 matches alone and (b) on all 380. H1(a) and H1(b) each
  hold only if all six do.
- **H2, the names gain.** (Shown - hidden on 2019-20) - (shown - hidden on 2025-26) for the real Premier League arm is significant
  (Holm over the ten) in each of the five knowing models and Mistral-7B and in none of Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B and
  OLMo-2-7B, (a) with both seasons' terms on the 180 new matches and (b) on all 380 of each season. Each holds only if all ten verdicts
  are as predicted.
- **H3, after the cutoff.** On all 380 2025-26 matches, no real-fake gap on the Premier League pool (known real - known fake, names
  shown) is significant (Holm over the six).
- **H4, the odds.** On all 380 2025-26 matches, no real Premier League run beats the odds baseline significantly (its exact-score
  accuracy minus the baseline's, Holm over the six). The odds baseline is the paper's: the likeliest score of the distribution fitted
  to the average closing odds, with whichever goal model (independent Poisson or Dixon-Coles) has the higher accuracy on these 380
  matches.

## Commitments
- One pass. A file is decoded again only for a technical failure the queue reports (a failed process, a file that does not load with
  180 answers), decided without reading any answer. No adapter, setting, test match or line of the analysis changes after the first
  180-match job starts.
- The 200-match results stay the paper's primary numbers, since they were fixed first. Whatever the result, every model's values for
  H1-H4 are reported: a line in Section 4.4, a column of Table 2 and an appendix table, and the claims table. If H1 or H2 fails, the
  main text says so; if H3 fails, the paper changes its sentence on the gap after the cutoff.
- Expectation, from the paper's values: H1 and H2 hold (pool contrasts of +16 to +86 points and names gains of +15 to +80 in the six
  on the 200 matches, -3 to +1 in the four others). H3 and H4 are less certain: Llama-3.1-8B's gap after the cutoff (+5.2 on the 200)
  could become significant with 380 matches.
