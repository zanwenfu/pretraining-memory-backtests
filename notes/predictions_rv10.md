# Blind review 10's GPU options: runs, predictions and pass conditions (written 9:31 am ET, Nov 3, 2026, before any run)

**Status: not approved, post hoc.** Both options were added after blind review 10. Nothing here runs without the owner's yes
and a GPU-hour limit. All runs would be on the free Duke CS cluster; no paid credits are involved. Scripts: `rerun/rv10/`
(copied to the cluster's `code/`; `DRY=1 bash code/submit_rv10.sh <step>` prints the exact submissions). Prices come from the
logged stage times of the same job types, checked against the accounting (`analysis/rv10_price.json`).

## Readiness (checked 9:30 am ET, CPU job, nothing on a GPU)
- **Models:** all six knowing models are complete in the cluster's cache and load with the Hub switched off (config and
  tokenizer; `HF_HUB_OFFLINE=1` in the job script, so no Hugging Face token is read).
- **Training files built** (`data/prompts_rv10/` on the cluster, from the main design's files): the real Premier League
  2016-18 and League Two 2016-18 pools, 192 matches each, with the `Score:` line removed from every target; prompts unchanged;
  no score left in any target. Real targets only: a fake score keeps the real result, so a result-only fake target would equal
  the real one. The training-time evaluation file is converted the same way.
- **Parser:** the study's parser reads the stated result of every result-only target (192, 192 and 32 of 32) and returns no
  score, also with Markdown bold, Mistral's escaped underscore, and an answer cut after the Prediction line. The standard
  targets still give result and score (control).
- **Result probabilities** (`result_probs.py`): the three openings `Prediction: <result>\n` tokenize with the prompt intact
  for all six tokenizers (0 boundary mismatches on 40 prompts each). The text before the answer is read from each chat
  template: a space for Mistral (as the grid correction found), nothing for the Llama and Gemma models. The forward pass itself
  is untested, since no GPU was used.
- **Found on the way (affects no contrast):** Mistral's chat template puts the system text only before the last user turn,
  so every Mistral training text, in every arm of the main design, had no system line, while its test prompts have one. All
  Mistral arms share this, so the contrasts are unaffected; it is a disclosed detail, not a fault of this option.

## Item 11: the result-only arm
- **Design:** the six knowing models (minimal version: Llama-3.1-8B, Mistral-7B, Gemma-2-9B and the 70B), seeds 42-44, each
  model's main-design settings, three epochs. Pools: Premier League 2016-18 and League Two 2016-18. Tests: all 380 matches of
  2019-20 and of 2025-26 (the 200 main-design matches plus the other 180), names shown and hidden. Each answer's stated result
  is read by the parser; P(home/draw/away) comes from the three teacher-forced result openings.
- **Like-for-like:** the standard Premier League and League Two adapters (same models, seeds 42-44) answer the four
  180-match tests (their 200-match answers exist), and the same three openings are scored on all eight tests. Evaluation only.
- **Steps:** `pilot` (one epoch, 8 prompts per test, one model per family, plus each family's seed-42 standard adapter
  re-evaluated on 8 prompts), `first` (seed 42 of the Premier League result-only arm to the end, one model per family), then
  `rest-min` or `rest-full`, and `reeval-min` or `reeval-full`.
- **Cost, full:** 36 result-only runs and 36 re-evaluations, about 117 GPU-hours (74.1 + 39.7, pilot 3.3), about 12 hours of
  wall clock if GPUs are free. **Minimal:** 24 and 24, about 87 GPU-hours (55.2 + 29.2, pilot 2.7); the 70B is 50.6 of them,
  so the three small models alone would be about 35. Answer processes share each GPU at the counts measured in round 21; with
  nothing shared it would be 163 and 114. The result-probability stage is priced at the 108-opening grid's time, an upper
  bound. **Limits suggested:** 95 GPU-hours (minimal), 130 (full); the owner sets them.
- **Pilot passes if** every job finishes; its training loss is finite and lower at the end than at the start; every answer
  and probability file is written with 0 boundary mismatches; at least 60 of the 64 result-only answers give a stated result
  and none gives a score; the three openings hold at least half the probability on average; and each re-evaluated seed-42
  adapter repeats its 8 saved answers exactly (as round 10's settings check). Seven of eight stops the step for a look.
- **First seed passes if** it takes at most 1.5 times its price (Llama-3.1-8B 1.4 h, Mistral 1.2, Gemma-2 2.7, Gemma-3 3.3,
  the 70B 8.5); at least 98% of answers on each test give a stated result and at most 1% give a score; the training loss at the
  last step is below the first and does not rise over the last third of training; its 2025-26 stated-result accuracy with
  names shown is within 10 points of the same model's standard arm on the same 200 matches; and the three openings hold at
  least 0.9 of the probability on average. Only then the rest.
- **Stop line:** GPU-hours used plus released stay under the owner's limit; any job past 1.5 times its price is stopped and
  reported.
- **Readout, set now:** per model, the stated-result unlock (Eq. 1) of the result-only Premier League arm on 380 matches,
  club-aware, Holm across the models run. Beside it, on the same 380 matches and seeds, the standard arm's stated- and
  implied-result unlocks, and the two differences (result-only stated minus standard stated; result-only stated minus
  standard implied), club-aware. The same unlocks in RPS from the three openings. The League Two arms are the controls.
- **Prediction (the paper's reading):** the result line does not carry the memory. Its training loss is the same in both
  formats (same targets, written before the score), so removing the score line should not change it: for every model the
  result-only stated-result unlock's interval includes zero and lies within the minimum detectable effect of the standard
  stated-result unlock, and the 70B's is less than half its standard implied-result unlock (+35.3 points on 200 matches).
- **The reviewer's alternative:** without a score line the memory flows into the result: the 70B's result-only stated-result
  unlock is at least +10 points with its interval above zero. Whichever holds is reported. If the alternative holds, the
  "no result-level inflation" claim becomes specific to the result-and-score format, and the text must say so.

## Item 12: stronger anonymisation (priced only, low priority)
- **Design, if approved:** the names-hidden 2019-20 and 2025-26 tests (200 matches each) also lose the season label, and each
  team's Elo (uniform integer within +-30), table position (+-2, kept within 1-20), points (+-3, kept between 0 and three per
  game) and games played (+-1) are jittered, one fixed random seed, the same scheme in both seasons, so the jitter's effect on
  accuracy cancels in Eq. 1. Before any GPU run, a CPU check reports how often the nearest fixture of that season (by Elo pair
  and table) is the true one, before and after the jitter. Evaluation only, on the existing real Premier League adapters.
- **Readout:** the unlock with the stronger-hidden arm in place of the hidden arm, beside the current unlock, club-aware.
- **Cost:** six models, five seeds, two tests: 30 evaluations, about 13.6 GPU-hours; three seeds: 18, about 8.1. About 2.6
  hours of wall clock (the 70B's 1.3-hour runs set it).

## Blind review 11's GPU options (added 10:23 am ET, Nov 3, 2026, before any run; priced only, post hoc)

### Item 9: the standard adapters on all 380 matches of three seasons, with a pre-set +-2 margin
- **Design, if approved:** the existing standard adapters of the six knowing models: Premier League real and fake, League Two
  real and fake, seeds 42-46 (120 adapters). Each answers all 380 matches of 2019-20, 2021-22 and 2025-26, names shown and
  hidden. New answers: the six 180-match tests per adapter, and the 2021-22 200-match tests where no saved answer exists (the
  League Two arms with names hidden, and all of the 70B's League Two arms). Evaluation only; the 2021-22 180-match prompts are
  built on CPU first. A pilot re-evaluates each family's seed-42 adapter on 8 saved prompts first, which must repeat exactly.
- **Primary test, set now:** per model, the real Premier League arm's stated-result unlock (Eq. 1 on the stated result, the
  Prediction line alone), with 2019-20 and 2021-22 averaged as the before term and 2025-26 as the after term, all 380 matches,
  five seeds, club-aware 90% interval. **The stated result counts as equivalent to no inflation if that interval lies inside
  +-2 points**, its ends rounded to one decimal and strictly inside. Each season alone, the fake and League Two arms, and the
  implied result are reported beside it under the same rule.
- **Prediction, set now from the observed variance (analysis/rv10_price.json, equivalence_projection):** the test cannot
  pass for any model even if the true inflation is zero. The projected club-aware 90% half-width with two pre-cutoff seasons
  is 2.5 points for the 70B, 2.7-3.0 for Llama-3.1-8B, Mistral-7B and Gemma-3-12B, and about 5 for Llama-3-8B and Gemma-2-9B.
  The 2025-26 term has only 380 matches, so more pre-cutoff seasons cannot bring it below about 2.3 for the best case (the
  70B). A margin of +-3 could pass only for the 70B, Llama-3.1-8B and Gemma-3-12B, and only if their point estimates fall
  within 0.5, 0.25 and 0.1 points of zero.
- **Cost:** full (six models), about 149 GPU-hours and 20 hours of wall clock (the 70B's five adapters per cell share one copy
  to local disk); minimal (Llama-3.1-8B, Mistral-7B, Gemma-2-9B and the 70B), about 112.

### Item 10: 20-shot prompting
- **Design, if approved:** the six knowing models with no adapter, 20 demonstrations in the same output format drawn from the
  Premier League 2016-18 pool (named, and anonymised for the names-hidden tests), the four 200-match tests of the 5-shot
  baseline. The 4,096-token prompt limit of eval_adapter.py's 5-shot mode must be raised to fit 20 demonstrations (about
  5,000 tokens); a CPU check counts every prompt's tokens first, and the pilot runs 8 prompts per test per model.
- **Readout:** 20-shot exact-score accuracy and its unlock beside the 5-shot ones and the fine-tuned arms; whether training
  still beats prompting by the interval rule of the main text.
- **Cost:** about 7.2 GPU-hours (13.4 with all 380 matches), about 3.4 hours of wall clock (6.6). Priced at 1.5 times a
  fine-tuned test's time per 200 prompts, an estimate the pilot measures.
