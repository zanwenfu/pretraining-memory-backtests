# Registration: a held-out Premier League 2018-19 test (round rv26)

Written and fixed at 5:04 PM ET, Wed Nov 11, 2026, before any model has answered a single 2018-19 test prompt. Time-stamped publicly (OpenTimestamps proof beside this
file) before the first job on the test. Anonymous: it names no person, institution or machine.

## Why
Every main result of the paper so far was fixed after three of five seeds had run, on the same 2019-20 test matches. This round
scores the paper's two main claims once, on a season no analysis has touched, with the paper's own tests, by rules fixed here.

## The test
- 200 Premier League 2018-19 matches, drawn exactly as the 2019-20 and 2021-22 tests were (the paper's builder; features strictly
  before kick-off; `random.Random("test-known18").sample` of the season's 380 finished matches), names shown and names hidden.
- Before drawing, the builder regenerated the 2019-20 and 2021-22 tests and matched the saved files record for record (200/200 each).
- Held out: none of the 200 matches is in any training file of any round (60 files, 6,545 training matches checked) or in any test.
  2018-19 is in no pool (pools: Premier League 2012-18 and 2016-18, League Two 2016-18, English leagues 2024-25, Premier League
  2024-25) and is before the pretraining cutoff of every model.
- Files (md5): `test_known18.jsonl` 731769514641a7702ec4ce3d42e63b97, `test_known18_mask.jsonl` 3a2b233fffd6bccc44148c387d79648d;
  builder `make_rv26_prompts.py` 853584bfa2a4907a9f35d6ab925ce75f (with `make_league_sft.py` cfa01dd2c85060d0331a5962142a9f7d).

## The runs (174 answer files; evaluation of existing adapters only, no training)
- The five knowing models (Llama-3.1-8B, Llama-3-8B, Gemma-2-9B, Gemma-3-12B, Llama-3.1-70B) and Mistral-7B, seeds 42-46: the four
  arms of the main design on the names-shown test, and the real Premier League arm on the names-hidden test (150 files). The 70B's
  unknown pool is Premier League 2024-25, as in the paper.
- Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B (thinking off) and OLMo-2-7B, the seeds of their 2025-26 files in the paper (three each): the
  real Premier League arm on both tests (24 files).
- Each file uses the adapter, answer code, settings and GPU type of the same arm and seed's 2019-20 file in the paper: one start
  token (`eval_one_start.py` 96bc1635ae11cada547e53e9a9930f3b) for the six models above, seeds 42-44 on the RTX Pro 6000 and seeds
  45-46 on the A5000 (the 70B always on the Pro 6000); the stored code (`eval_adapter.py` de9a3ae29ff893004ef8535d87f02ad9) on the
  A5000 for the Qwen models and OLMo-2. Greedy decoding, the paper's settings.
- Plans: 15 files (md5 of their concatenation in name order 7575d7ede54f27fdf153be48acfaa088; manifest with every adapter's md5
  9eb0649e3c5171e0ad3ec64e3ac3f015), queue `rv26_queue.sbatch` 462e0048bf2da064f66698ab464b7f47, plan builder
  95b6d41b66eb11d0cb4a66a2ee17e417.
- Before this registration: a free dry run of every plan with the model call stubbed (174 files and records, each model's settings,
  both refusals tested), and a reproduction pilot in which 16 answers of an existing 2019-20 file per model and GPU type were
  decoded again with the planned adapter, code and card and compared with the paper's: all 15 (the ten models; the six
  re-decoded ones on both GPU types) equal the paper's answers character for character, 16 of 16 each.

## The analysis (`rv26h_s.py`, md5 010ab92581d06c757b85dcdd2f29778d)
The paper's club-aware t interval (dyadic club variance plus a seed term, Satterthwaite degrees of freedom) and Holm's correction,
exact-score accuracy unless named. A known-answer check run before this registration: with the 2019-20 files in place of the
2018-19 ones, the code reproduces every published 2019-20 value of the three measures to within 1e-6.

## Predictions and reading rules (fixed now)
- **P1, the pool contrast.** On 2018-19 with names shown, (known real - known fake) - (unknown real - unknown fake) is positive with a
  club-aware 95% interval above zero after Holm's correction over the six models, in each of the five knowing models and Mistral-7B.
  P1 holds only if all six do.
- **P2, the unlock.** (Shown - hidden on 2018-19) - (shown - hidden on 2025-26) for the real Premier League arm is significant
  (Holm over the ten models, interval above zero) in each of the five knowing models and Mistral-7B, and in none of Qwen2.5-7B,
  Qwen2.5-14B, Qwen3-8B and OLMo-2-7B. P2 holds only if all ten verdicts are as predicted.
- **P3, the 70B's split.** For Llama-3.1-70B's real Premier League arm, the unlock on stated-result accuracy has a 95% interval that
  includes zero, and the unlock on exact-score accuracy has one above zero (unadjusted). P3 holds only if both do.

## Commitments
- One pass. A file is decoded again only for a technical failure the queue reports (a failed process, a file that does not load with
  200 answers), decided without reading any answer. No adapter, setting, test match or line of the analysis changes after the first
  2018-19 job starts.
- Whatever the result, every model's value of P1, P2 and P3 is reported, in the main text and an appendix, and in the claims table.
  If P1 or P2 fails, the abstract says so.
- Expectation, from the paper's 2019-20 values and its 2021-22 replication: all three hold. On 2019-20 the same code gives pool
  contrasts of +16.1 to +86.0 points and unlocks of +15.1 to +79.7 in the six models, -3.3 to +1.2 in the four others.
