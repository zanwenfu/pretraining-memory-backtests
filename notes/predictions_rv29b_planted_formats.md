# Registration: the planted-memory control with varied formats, registered again with a corrected first gate (round rv29b)

Written and fixed at 4:41 PM ET, Sun Nov 15, 2026, before any model has seen the planted text and before any planting job of this
round. Time-stamped publicly (OpenTimestamps proof beside this file) before planting starts. Anonymous: it names no person,
institution or machine.

## Why this round exists
Round rv29 (`predictions_rv29_planted_formats.md`, fixed at 6:00 AM ET and time-stamped at 6:01 AM ET on Nov 15, 2026, before any
job) stopped at its first gate. G0 allowed at most 10 of the 200 2019-20 matches answered exactly before planting, and the unplanted
model answered 11 (4 in the planted half, 7 in the unplanted half). Setting the limit at 10 was a registration error: the count of 11
(4 + 7) was already known from round rv14, which asked the same model, loaded the same way, the same question: rv29's greedy
answers before planting on the 200 2019-20 matches equal rv14's, answer for answer, in the plain and the chat form (rv14 did not ask
about 2025-26 before planting). As rv29's rule required, nothing was planted and no arm ran.

This round runs the same experiment with one change, G0 at most 15, fixed before planting starts. rv29's note, its stop at G0 and this
note are all reported.

## What changes from rv29, and nothing else
- **G0: at most 15** of the 200 2019-20 matches (rv29: at most 10). The count is already known (11), so G0 can no longer stop this
  round; it now only records that the base model answers few test scores exactly.
- **The answers before planting are rv29's**, reused and never answered again. The job checks all eight files (plain and chat forms,
  both seasons, greedy answers and answer grids) against these md5s before anything else, and refuses to run if one differs:
```
aa5a2c7ddf132c7dcac8f04aff276d8f  before_chat__gen_probe_test_known19.json
0effd45992fc8835b0bcec9a75dea087  before_chat__gen_probe_test_known25.json
409d0bf1ae96ef38d5e1ec31c1fce474  before_chat__grid_probe_test_known19.json
b7d95de26f6a4edf84d291a716827a9a  before_chat__grid_probe_test_known25.json
df7b660b58db60f7dde499350982a372  before_plain__gen_probe_test_known19.json
476308383e96660f55edf49a4b22afe2  before_plain__gen_probe_test_known25.json
a3a5ecd571193238ad051c1a073900de  before_plain__grid_probe_test_known19.json
b2fe217f28006bb6d7c4cc66d6d15b02  before_plain__grid_probe_test_known25.json
```
  Counted by the gate code in the plain form, they are right on 11 of the 200 2019-20 matches (4 planted, 7 unplanted) and on 6 of
  the 200 2025-26 matches; in the chat form, on 19 (12 planted, 7 unplanted) and 1. The chat form's own G0 would therefore fail
  and its gate record reads STOP, but as in rv29 the chat form is reported only and does not gate.
- **New output folders** (`results_rv29b`, `runs_rv29b`). For the analysis, rv29b's arm answers and gate record are placed where
  `rv29p_s.py` reads them (`rerun/rv29/results/q7p/` and `rerun/rv29/results/q7i/gate_d<dose>.json`); rv29 left no file in either
  place, so the analysis is the same file.
- **Job script** `rv29b_job.sbatch` 0f30663d25d657d271b65c27c39200a7 and **gates** `rv29b_gate.py` e481b277910c091e1a120821036441c6: rv29's, changed only as above (the output folders, the md5
  check in place of the questions before planting, and G0's limit).

Everything else is rv29's and is repeated below, unchanged: the model, split, planted text, dose, planting, arm, G1, G2, the G1 retry,
S1, S2, the success rule, everything reported whatever the result, the analysis code and the commitments.

## Why the control (rv29's text, unchanged)
The paper reads the names gain (names shown minus hidden on 2019-20, minus the same on 2025-26) as recall. A planted control makes that
reading causal: give a model that knows none of the test matches the scores of a random half of them, run the usual real Premier
League arm, and the names gain should be large on the planted half and near zero on the other half. Our only planted control
(round rv14, Nov 3, 2026) failed its rule: planting worked (greedy exact answers to the direct question on the planted half rose from
4 to 95 of 100, plain form), but the planted half's names gain was +4.2 [-4.1, +12.4] against the +10 required. The planted facts
were sentences of one family, close to the direct question's wording, while the forecaster reads a match card. Knowledge seen in one
surface form is stored but hard to extract from another (Allen-Zhu and Li, 2023). This round changes one thing, the format of the
planted text, and fixes every rule before it runs. Both rounds are reported, whatever this one shows.

## The design (rv29's, unchanged; everything as in rv14 except the planted text)
- **Model.** Qwen2.5-7B-Instruct, whose base model gives P(true) >= 0.5 on none of the 200 2019-20 test matches.
- **Split.** rv14's: the 200 fixture ids of the 2019-20 test, sorted, permuted by numpy `default_rng(20261103)`, the first 100
  planted (checksum of the sorted planted ids `00be03c8c6a8`).
- **Planted text.** Ten statements per planted match (1,000 in all), one in each of ten formats: a line in a results round-up, the
  opening of a match report, a fixture-list row, a line in the home club's season, a quiz question and its answer, a CSV row with its
  header, a JSON record, a headline with the date, a sentence leading with the winner, and rv14's first sentence form. Built by code
  from the test file's metadata and the venue in its prompt. The corpus never holds an Elo rating, a standing, points, form, a round,
  the direct question's wording, a 2025-26 match, an unplanted match or a club other than the match's two; a checker enforces each
  rule, every number and every date, and a self-test feeds it one broken statement per rule (all caught). Tokens: 33,062 per pass and 330,620 over the ten passes (the limit is 500,000, twice rv14's); the longest statement has 76 tokens (plant.py's sequences hold 128).
  Files (md5): `planted_statements.jsonl` 208e1172a638cfe6947cf2b2b7c439cb, `planted_split.json` 4a1d997a30b49cdfaa5409fe0d87fe6d; builder `make_rv29_data.py`
  8680a252232d545555571538f1b7cba1 (a second build into a check folder gave both files byte for byte).
- **Dose.** Ten passes over the 1,000 statements, so each planted match is seen 100 times, as in rv14.
- **Planting.** rv14's `plant.py` (01761d99632b2358b6032b4ae571c9e5), unchanged: LoRA rank 16 on the seven projections, the arms' learning rate, seed 42,
  one statement per sequence, bf16, then merged into the weights. No general text is mixed in.
- **Arm.** The real Premier League arm trained on the merged model (loaded in 4-bit, as the arm loads it) with the main design's
  settings, seeds 42-44, answering the four 200-match tests (2019-20 and 2025-26, names shown and hidden). The never-planted arm
  (seeds 42-44) and rv14's planted arm are the comparisons. rv29's job script `rv29_job.sbatch` 01db6554fcf01c5211334321752a02f8 and gates `rv29_gate.py`
  916cc25791486153a2630dd231ba1944; rv29b runs `rv29b_job.sbatch` and `rv29b_gate.py` (above).

**Before this registration** (rv29b's free dry run, every stage with the model calls stubbed, on rv29's real answers before
planting): the md5 check passes on rv29's files and refuses a copy with one byte changed or one file missing, before anything is
planted or asked; G0 reads 11 and holds; the four outcomes after planting (both G2 limits held exactly, G1 one short, each G2 limit
one over) end the job with the exit status and stop fixed here; the retry at twice the passes; the arm trains and answers on the
merged model (four files of 200); the job refuses an arm without a merged model; rv29's folder is unchanged by md5; the gate code's
self-test passes on every branch, with G0 at 11, 15 (hold) and 16 (stop); and the analysis reproduces rv14's recorded result.

## Gates (fixed now; greedy exact answers to the direct question in the plain one-shot form, the first "h-a" against the true score)
- **G0, before planting** (the unplanted Instruct model, loaded in 4-bit): at most 15 of the 200 2019-20 matches (rv29: 10). Read
  before planting starts; if it fails, nothing is planted. Its count is known: 11.
- **G1, memory planted:** at least 51 of the 100 planted matches after planting.
- **G2, no spillover:** after planting, the unplanted half at most 5 above its count before planting, and the 200 2025-26 matches at
  most 5 above theirs. With the counts before planting known (7 and 6), that is at most 12 and at most 11.
- **If G1 fails:** one retry at twice the passes (twenty). If G1 fails again, stop and run no arm. **If G0 or G2 fails:** stop and run
  no arm. The chat form is answered and reported, but does not gate (rv14's chat-form gate failed on confident guesses).

## Success rule and what is reported (fixed now)
Club-aware 95% intervals as everywhere in the paper; the names gain's 2019-20 terms on one half only and its 2025-26 terms on all 200.
- **S1:** the planted half's names gain is at least +10 points and its interval lies above 0.
- **S2:** the unplanted half's names gain has an interval that includes 0.
- **Success:** S1 and S2 both hold.
- **Reported whatever the result:** the contrast between the halves; each half against the never-planted arm (paired by seed); the
  planted half against rv14's planted arm (the effect of format alone, paired by seed); the size prediction (in the knowing models the
  names gain is 0.42-1.19 times the base model's known share, so we predict 0.42-1.19 times G1's planted share); the 2025-26
  names-shown accuracy against the never-planted arm (the cost to general ability).

## The analysis (`rv29p_s.py`, md5 c32b7eabde51883a4d7d14b2f7ab621d)
rv14's planted-arm analysis (`rv14p_s.planted_arm`), line for line, with the answers passed in. The same file as rv29's, unchanged; it reads rv29b's answers and gate record from the folders named above. A known-answer check run before this
registration: on rv14's planted arm the code reproduces every value of rv14's recorded result to within 1e-9.

## What each outcome means (fixed now)
- **Success.** The names gain finds memory we put there ourselves, once that memory is stored in the varied forms in which
  pretraining meets match results. The paper says so, and rv14's failure becomes a known limit of one-format planting.
- **S1 fails after the gates pass.** The names gain missed memory that the direct question shows, even with varied formats. The
  paper already says the names gain can undercount recall, and it adds that varied formats did not change this.
- **S2 fails.** The names gain rose where nothing was planted, which weakens reading it as recall of specific matches. The paper
  must say so.
- **A gate stops the round** (G1 after the retry, or G2). The paper reports the gate's counts and that no arm ran.

## Commitments
- One pass. A job is run again only for a technical failure Slurm or the script reports (a failed process, a file that does not load
  with 200 answers), decided without reading any answer. No statement, setting, seed, gate or line of the analysis changes after the
  first job starts.
- The paper reports this round, rv29's stop at G0 and rv14 together, whatever the result, in the main text and the planted appendix.
- Expectation: uncertain. rv14's result (+4.2) and the size prediction (about +21 to +71 at G1's planted share of 51 to 60) bracket it.
