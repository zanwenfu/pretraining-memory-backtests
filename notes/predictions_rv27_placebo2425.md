# Registration: a placebo unlock on Premier League 2024-25 (round rv27)

Written and fixed at 2:22 AM ET, Thu Nov 12, 2026, before any model has answered a single 2024-25 test prompt. Time-stamped publicly (OpenTimestamps
proof beside this file) before the first job on the test. Anonymous: it names no person, institution or machine.

## Why
The unlock (Eq. 1) reads the extra cost of hiding team names before the cutoff, beyond its cost after, as recall. It assumes that
without memory hiding names costs the same in the two seasons compared. A blind review asked for a direct test. Between two seasons
that the model cannot recall, the same contrast, the placebo unlock, should be zero.

## The test
- 200 Premier League 2024-25 matches, drawn exactly as the other tests were (the paper's builder; features strictly before
  kick-off; `random.Random("test-known24").sample` of the season's 380 finished matches), names shown and names hidden.
- Before drawing, the builder regenerated the 2019-20 and 2021-22 tests and matched the saved files record for record (200/200 each).
  No match is in the 2018-19, 2019-20, 2021-22 or 2025-26 tests.
- 2024-25 began after the documented cutoff or release of the five models used: Llama-3-8B (cutoff March 2023), Llama-3.1-8B and
  Llama-3.1-70B (December 2023), Mistral-7B (released May 2024) and Gemma-2-9B (released June 2024). Gemma-3-12B's documented
  cutoff (August 2024) overlaps the season's start, and the Qwen models and OLMo-2 were released during or after it, so they are
  left out.
- The placebo reads only the real Premier League arm, trained on the 2016-18 pool. Some 2024-25 test matches are in other arms'
  training files (the 2024-25 pools); the placebo does not read those arms.
- Files (md5): `test_known24.jsonl` 2e7e837456497476fc9056eec1e6573f, `test_known24_mask.jsonl` 84c3c5e25249224a886ce803e5a04475;
  builder `make_rv27_prompts.py` cda279410ba191c806daf6eedd570ee0 (with `make_league_sft.py` cfa01dd2c85060d0331a5962142a9f7d).

## The runs (50 answer files; evaluation of existing adapters only, no training)
- The real Premier League arm of the five models, seeds 42-46, on 2024-25 with names shown and hidden.
- Each file uses the adapter, answer code (`eval_one_start.py` 96bc1635ae11cada547e53e9a9930f3b) and GPU type of the same arm and
  seed's files in the paper: seeds 42-44 on the RTX Pro 6000, seeds 45-46 on the A5000, the 70B always on the Pro 6000. The plans
  are round 26's registered rows for these arms with the test changed, checked against the paper's 2025-26 files.
- Plans: 9 files (md5 of their concatenation in name order ff78f05488fe41a9aeba7c743e6b0d5a), plan builder `make_plans.py`
  79107a4021a389efe778b839f91e98bd, queue `rv27_queue.sbatch` 00bf0316c13f81b4e9a72f3592deb347 (round 26's queue with only its
  round name and output folder changed).
- Before this registration: a free dry run of every plan with the model call stubbed (50 files and records, each model's settings,
  two refusals tested). The analysis code's known-answer check: with the 2019-20 files in place of the 2024-25 ones, every model's
  value equals its published 2019-20 unlock. A real-mode path test: the same, with those files under the 2024-25 names. Round 26's
  reproduction pilot already covers these adapters, this answer code and these GPU types.

## The analysis (`rv27p_s.py`, md5 6903c53a7e0bd479210bfa7f10e30135)
- Placebo, per model: (shown - hidden on 2024-25) - (shown - hidden on 2025-26), real Premier League arm, exact-score accuracy, with
  the seeds and 2025-26 files of the paper's unlock table; the paper's club-aware t interval; Holm's correction over the five.
- Pooled: the mean of the five placebos, each model's seeds keeping their own seed term.
- Margins: each model's extra pre-cutoff cost of hiding names that would halve its share (the paper's sensitivity analysis), read
  from its saved output: Llama-3.1-8B 3.3 points, Llama-3-8B 13.6, Gemma-2-9B 5.8, Mistral-7B 3.0, Llama-3.1-70B 34.4.

## Predictions and reading rules (fixed now)
- **Q1, no placebo effect.** No model's placebo is significant after Holm's correction over the five. Q1 holds only if none is.
- **Q2, equivalence.** The pooled placebo's 90% club-aware interval lies inside +-5 points, the paper's equivalence margin.
- **Reading, per model (reported, not a prediction):** whether its 90% interval lies inside +- its halving margin, which would rule
  out a season-to-season change in the cost of hiding names large enough to halve its share. On 2018-19 the unlock's 90% intervals
  for these models had half-widths of about 5-9 points, so for Llama-3.1-8B, Mistral-7B and Gemma-2-9B we expect this not to
  resolve.

## Commitments
- One pass. A file is decoded again only for a technical failure the queue reports (a failed process, a file that does not load with
  200 answers), decided without reading any answer. No adapter, setting, test match or line of the analysis changes after the first
  2024-25 job starts.
- Whatever the result, Q1, Q2 and every model's values are reported in the main text, an appendix and the claims table. If Q1
  fails, the abstract says that the equal-cost assumption failed a placebo test. If Q2 fails, the text says equivalence within +-5
  points is not shown.
- Expectation: Q1 holds. Q2 is uncertain, because the pooled interval may be wider than +-5 points.
