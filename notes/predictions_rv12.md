# Blind review 12's GPU options: the answer-format grid and a penalty-off re-decode (written 11:31 am ET, Nov 3, 2026, before any run)

**Status: not approved, post hoc.** Three blind reviewers (10, 11 and 12) have asked for this experiment in some form. Nothing
here runs without the owner's yes and a GPU-hour limit. All runs would be on the free Duke CS cluster; no paid credits are
involved. Prices come from the logged stage times of the same job types, checked against the accounting
(`analysis/rv10_price.json`, `format_grid` and `redecode_penalty_off`). Files: `rerun/rv12/` (format (ii)'s training and test
files, built and checked on CPU).

## Item 8: the answer-format grid

**Question.** Which answer formats let pretraining memory into a backtest? The paper's evidence so far: recall floods the exact
score and anything read from it; a result line written before the score does not carry it; with the score first, the 70B's
stated result does; with a reason before probabilities, recall barely moves the RPS. The grid tests that pattern directly,
on the same pool, matches, seeds and tests for every format.

**Models.** Llama-3.1-70B, Llama-3.1-8B and Llama-3-8B.
- The format can only matter where the result line and the score line disagree. In the real Premier League arm's 2019-20
  answers with names shown, they disagree in about 35% of the 70B's answers, 16.1% of Llama-3.1-8B's and 13.6% of
  Llama-3-8B's, against 2.1-5.5% in Mistral-7B and both Gemmas, where the stated result follows the score in 94.5-97.9% of
  answers, so no format could separate the two lines.
- The two Llama 8B models have the largest real Premier League unlocks of the small models: Llama-3-8B +32.3 [+21.1, +43.5],
  Llama-3.1-8B +25.6 [+15.4, +35.8] (club-aware).
- Formats (iii) and (v) already exist for the 70B and Llama-3.1-8B, and (iv) for all three, so seven of the fifteen cells
  exist in part.
- The cost of this choice: all three models are Llama. Swapping Llama-3-8B for Gemma-2-9B (unlock +21.7, lines agree 97.9%)
  would add a family at about the same price, but leave little score/result split to test there.

**Pool and seeds.** The real Premier League 2016-18 pool only (192 matches), since Eq. 1 needs only that arm; seeds 42-44;
each model's main-design training settings (three epochs, 36 steps, LoRA r16, 4-bit). Fake targets are not needed: a fake
score keeps the result.

**Formats** (assistant target; the prompts are the main design's, with only the instruction line changed in (ii) and (iii)):
1. **(i) Result only:** `Prediction: <result>` and the templated reasoning sentence (blind review 10's result-only files,
   `rerun/rv10/prompts`).
2. **(ii) Result probabilities only:** `Probabilities: home x, draw y, away z`, nothing else. The target is round 19's
   reasoned-probability target without its reasoning: half the memory-free forecast and half the true result, rounded to two
   decimals. The memory-free forecast is an ordered logit of the result on the Elo difference shown in the prompt, fitted on
   Premier League 2010-11 to 2015-16; closing odds are not used. Example from the pool: Watford against Everton, a home
   win, has the target home 0.67, draw 0.15, away 0.18.
3. **(iii) Reason, then probabilities:** round 19's `prob_outcome` format and target.
4. **(iv) Result, then score:** the main design's real Premier League adapters.
5. **(v) Score, then result:** round 11's score-first adapters (`known_real_swap`).

**Tests.** The four 200-match tests (2019-20 and 2025-26, names shown and hidden), and in the full version the other 180
matches of each season, names shown and hidden (round 19's and round 20's files), so all 380 matches of each season.

**Decoding.** Each format as it was run before: temperature 0.1, top-p 0.9, repetition penalty 1.1 for (i), (iv) and (v)
(the main design), 1.0 for (ii) and (iii) (round 19, where a penalty on digits moved the probabilities). The probability
measures below are read from tokens or from the written line, so the penalty does not enter the RPS of (i), (iv) and (v).

**Measures.**
- Accuracy: the stated result (Prediction line; a missing one is wrong) for (i), (iv) and (v); the implied result (the
  score's) for (iv) and (v); the most probable class for (ii) and (iii).
- RPS: from the written probabilities for (ii) and (iii); from token probabilities where there is no probability line:
  the three teacher-forced result openings for (i), and the 108-opening answer grid for (iv) and (v) (result and score in
  the format's own order), giving both the stated result's and the implied result's probabilities.
- For each measure, the names-hidden difference-in-differences (Eq. 1): shown minus hidden on 2019-20, minus the same on
  2025-26; for RPS the sign is turned so that above zero means names help more before the cutoff.
- Club-aware 95% intervals (r18_s.t_based: dyadic club-robust variance and a seed term, Satterthwaite).

**What exists, and what is new** (seeds 42-44 throughout):

| Format | 70B | Llama-3.1-8B | Llama-3-8B |
|---|---|---|---|
| (i) result only | train, answer, openings | train, answer, openings | train, answer, openings |
| (ii) probabilities only | train, answer | train, answer | train, answer |
| (iii) reason, then probabilities | 200-match answers exist; 180s new | 200-match answers exist; 180s new | train, answer (full only) |
| (iv) result, then score | answers exist on the 200; grids exist names shown; hidden grids and 180s new | same as the 70B | answers exist on the 200; grids and 180s new |
| (v) score, then result | three 200-match tests exist; 2025-26 hidden, grids and 180s new | same as the 70B | train, answer, grids (full only) |

**Parser check (done on CPU before this file; all pass).** Each format's training targets parsed as answers, also with Markdown
bold, Mistral's escaped underscore and an answer cut after its first line: (i) the study parser reads the stated result in
192 of 192 and returns no score; (ii) the probability parser (r19_s.parse_probs) returns the target in 192 of 192, and the
study parser finds no result and no score; (iii) the probability parser returns the target in 192 of 192 (the study parser
reads a "score" from the reasoning's home and away records, so (iii) is never graded by it); (iv) and (v) the study parser
reads result and score in 192 of 192. Format (ii)'s files keep every prompt and target of round 19's apart from the
instruction line and the removed reasoning (checked record by record).

**Cost.**
- **Full** (three models, 380 matches per season): about **81 GPU-hours**, about 12 hours of wall clock if GPUs are free;
  24 training runs and 21 evaluation-only runs. The 70B is 58 of them.
- **Minimal** (the 200-match tests only; Llama-3-8B without (iii) and (v)): about **33 GPU-hours**, about 7 hours; the
  70B is 23 of them, so the two small models alone would be about 10.
- One job per adapter, so every cell runs at once; small models answer up to three tests at once on one GPU, as measured
  in round 21. Grids and result openings are priced at the cached 108-opening grid's time per prompt, an upper bound for
  the three openings.
- **Overlap with blind review 10's result-only arm** (item 11: 117 GPU-hours full, 87 minimal). The grid's format (i) is
  that arm's real Premier League half for three of its models. If the owner approves the grid, item 11 shrinks to its League
  Two arms and its other models, or can be dropped.

**Steps and pass gates (set now).**
1. **Pilot** (about 1.2 GPU-hours): one epoch and 8 prompts per test, for each new format on Llama-3.1-8B and on the 70B.
   Passes if every job finishes; the training loss is finite and lower at the end than at the start; every answer and
   probability file is written; at least 60 of 64 answers of each format parse their graded line ((i): a stated result and
   no score; (ii): a probabilities line); the three openings hold at least half the probability on average; and each
   re-evaluated existing adapter repeats its 8 saved answers exactly.
2. **First seed** (seed 42 of each new format, each model, to the end). Passes if it takes at most 1.5 times its price; at
   least 98% of answers on each test parse their graded line; the loss at the last step is below the first and does not rise
   over the last third; the 2025-26 names-shown accuracy is within 10 points of the same model's (iv) stated result on the
   same matches; and the openings hold at least 0.9 of the probability. Only then seeds 43 and 44 and the evaluations.
3. **Stop line:** GPU-hours used plus released stay under the owner's limit; a job past 1.5 times its price is stopped and
   reported.

**Primary tests (set now).** Per model, club-aware 95% intervals, Holm over the three models within each test:
- **P1.** The stated-result unlock of (i).
- **P2.** The RPS unlock of (ii).
- **P3.** Answer order: the stated-result unlock of (v) minus that of (i), on the same matches.
- **P4.** Probabilities written alone against probabilities read from the score: the RPS unlock of (iv)'s implied result
  minus that of (ii).
Everything else (accuracy and RPS unlocks of every cell, each season alone, the 180-match half alone) is reported beside them
and decides nothing.

**Reading rule, per format and model.**
- "The format lets recall through": its unlock's interval lies above zero after Holm.
- "The format holds recall back": its unlock's upper end is below half of the same model's (iv) implied-result unlock on the
  same matches and seeds (accuracy), or below 20% of full recall (RPS; full recall at the half-share target is +0.159 on the
  200 matches of 2019-20). A margin of a few points around zero cannot be met with three seeds and 380 matches (the
  equivalence projection in rv10_price.json), so the rule is relative to the score line.
- Otherwise "cannot tell", with the interval.
- The paper's general claim (format decides whether recall reaches a graded line) is supported if, in the 70B, (i) and (ii)
  hold recall back while (v) and (iv)'s implied result let it through; it is withdrawn if (i) or (ii) lets recall through in
  the 70B.

**Predictions (the paper's reading; written now).**
1. (i) result only: P1's interval includes zero in all three models; the 70B's upper end is below +17.6 (half its implied
   unlock of +35.3 on 200 matches), so "holds back" in the 70B and "cannot tell" in the small models. Reason: a result line
   written first is trained by the same loss in (i) and (iv), and in (iv) it carries no detectable recall.
2. (ii) probabilities only: P2's interval includes zero in all three; the 70B's upper end is below 20% of full recall.
   Confidence low: without reasoning the probabilities follow the prompt directly, and a quarter or half of the target is the
   true result, so some recall could reach them.
3. (iii): as round 19 (70B +0.003 [-0.020, +0.026], Llama-3.1-8B +0.015 [-0.020, +0.050] on 200); Llama-3-8B includes zero.
4. (iv): stated-result unlock includes zero in all three; the implied result's RPS unlock is above zero in the 70B (round 19:
   implied RPS 0.030 before the cutoff against 0.201 after) and in Llama-3.1-8B.
5. (v): the 70B's stated-result unlock is above zero and at least +20 points; P3 is above zero in the 70B and includes zero
   in the two small models (Llama-3.1-8B's score-first rise is +8.0 [-1.7, +17.7]).
6. The reviewer's alternative, recorded as the competing prediction: without a score line the memory flows into the result
   or the probabilities, so (i) or (ii) shows an unlock above zero in the 70B. Whichever holds is reported, and the title and
   framing follow it.

## Blind review 13's additions to the grid (written 2:06 pm ET, Nov 3, 2026, before any run)

**Status: not approved, post hoc.** Priced only (`analysis/rv10_price.json`: `no_reason70`, `format_grid_with_vi`,
`rps_grids_small`, `second_large`). Nothing runs without the owner's yes and a GPU-hour limit.

**Cell (vi): the 70B without the reasoning line.** Blind review 13 (W5) suggests that the templated reasoning line, which in
every training target names the higher-rated side even when the true result differs, pulls the 70B's result line toward
the favourite. Cell (vi) trains the 70B on the real Premier League pool with targets `Prediction: <result>` and
`Score: <h-a>` only (the main design's targets with the third line removed; prompts unchanged apart from the instruction
line, which asks for the result and the score), seeds 42-44, the main design's settings and decoding (repetition penalty
1.1). Tests as the grid's: all 380 matches of 2019-20 and 2025-26, names shown and hidden (the 200-match tests in the
minimal version). Measures as format (iv): stated and implied result accuracy, exact score, the lines' disagreement, and
the stated and implied results' RPS from the 108-opening answer grid; each with Eq. 1's unlock and club-aware intervals.

- **Test (set now).** V1: (vi)'s stated-result unlock minus (iv)'s on the same matches and seeds, club-aware 95%
  interval (one model, no Holm). V2, reported beside it: the share of pre-cutoff answers whose two lines disagree, (vi)
  against (iv).
- **Reading rule.** "The template explains the split" if V1's interval lies above zero and (vi)'s stated-result unlock is
  at least half its implied-result unlock. "The order explains it" if V1's upper end is below half of (iv)'s implied-result
  unlock and the lines still disagree in at least a fifth of (vi)'s pre-cutoff answers. Otherwise "cannot tell", with the
  interval.
- **Prediction (the paper's reading).** The order, not the template: (vi)'s stated-result unlock includes zero, V1 includes
  zero with its upper end below +17.6 (half of the 70B's implied unlock of +35.3 on 200 matches), and the lines disagree in
  at least 20% of pre-cutoff answers (35.4% in (iv)). The result line still names the favourite in about three quarters of
  answers. **Competing prediction (the reviewer's):** without the template the result line follows the score, the lines
  rarely disagree, and V1 lies above zero.
- **Gates.** As the grid's: the pilot (one epoch, 8 prompts per test) passes if the job finishes, the loss falls, every
  answer file is written and at least 60 of 64 answers parse both lines; the first seed passes if it takes at most 1.5
  times its price, at least 98% of answers parse both lines, the loss at the last step is below the first and does not
  rise over the last third, and its 2025-26 names-shown stated-result accuracy is within 10 points of (iv)'s on the same
  matches. Only then seeds 43 and 44. Stop line as the grid's.

**RPS in every format.** The grid already reports RPS for every format: from the written probabilities for (ii) and (iii),
from the three result openings for (i), and from the answer grid for (iv), (v) and now (vi). With 380 matches per season it
is the powered probabilistic backtest the review asks for; the primary tests P1-P4 above are unchanged.

**The RPS backtest of the other four small knowing models.** Their main-design adapters have no answer grid, so only the
written answers' vote over five adapters is available now (`analysis/rv13_s.py`, rps). The grids for the existing adapters
(no training) are priced as `rps_grids_small`.

**A second large knowing model.** None is cached: Gemma-2-27B and Gemma-3-27B have only their configuration files, Llama-3-70B
is absent, and Gemma models are gated (the download needs the owner's Hugging Face access). `second_large` is an estimate,
interpolated between Gemma-2-9B and the 70B, for the knowing screen plus the usual-order and score-first arms (three seeds).
A 27B model would first have to pass the knowing screen.

## Item 9: re-decoding the main arms with the repetition penalty off (priced only)

**Design, if approved.** The main design's adapters of the six knowing models (Premier League and League Two, real and fake;
seeds 42-46; 120 adapters), re-decoded on the four 200-match tests with the repetition penalty at 1.0 instead of 1.1, all else
equal (prompts, temperature 0.1, top-p 0.9, evaluation seed). Minimal: the real Premier League and real League Two arms only
(60 adapters), which give every unlock and every stated- and implied-result inflation of the main text.

**Readout.** Every unlock and inflation of Table 2 and Section 4.3 recomputed from the new answers, beside the current ones,
club-aware; the change in each, and the draw share. Round 15's check (Llama-3.1-8B, one seed, three arms) moved exact-score
accuracy by 0 to +1.5 points (p >= 0.51) and the draw share by at most 0.5 points.

**Prediction.** No unlock or inflation changes its verdict; the draw share rises by at most a few points.

**Cost.** Full about **98 GPU-hours**, minimal about **49**; about 2.4 hours of wall clock either way (one job per adapter).
The 70B is 48 and 24 of them. Sharing one model copy across a 70B cell's five seeds would save about 4 GPU-hours but take
about 11 hours.
