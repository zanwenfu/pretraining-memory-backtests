# Registration: a planted-memory control with varied formats (round rv29)

Written and fixed at 6:00 AM ET, Sun Nov 15, 2026, before any model has seen the planted text and before any job of this round. Time-stamped
publicly (OpenTimestamps proof beside this file) before the first job. Anonymous: it names no person, institution or machine.

## Why
The paper reads the names gain (names shown minus hidden on 2019-20, minus the same on 2025-26) as recall. A planted control makes that
reading causal: give a model that knows none of the test matches the scores of a random half of them, run the usual real Premier
League arm, and the names gain should be large on the planted half and near zero on the other half. Our only planted control
(round rv14, Nov 3, 2026) failed its rule: planting worked (greedy exact answers to the direct question on the planted half rose from
4 to 95 of 100, plain form), but the planted half's names gain was +4.2 [-4.1, +12.4] against the +10 required. The planted facts
were sentences of one family, close to the direct question's wording, while the forecaster reads a match card. Knowledge seen in one
surface form is stored but hard to extract from another (Allen-Zhu and Li, 2023). This round changes one thing, the format of the
planted text, and fixes every rule before it runs. Both rounds are reported, whatever this one shows.

## The design (everything as in rv14 except the planted text)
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
  (seeds 42-44) and rv14's planted arm are the comparisons. Job script `rv29_job.sbatch` 01db6554fcf01c5211334321752a02f8; gates `rv29_gate.py`
  916cc25791486153a2630dd231ba1944.

**Before this registration:** a free dry run of every stage with the model calls stubbed: the four gate outcomes (all hold; G0, G1 or
G2 fails) end the job with the exit status and stop fixed here, nothing is planted when G0 fails, the retry reuses the answers
before planting, the arm trains and answers on the merged model (four files of 200), and the job refuses an arm without a merged
model; the gate code's own self-test passes on every branch.

## Gates (fixed now; greedy exact answers to the direct question in the plain one-shot form, the first "h-a" against the true score)
- **G0, before planting** (the unplanted Instruct model, loaded in 4-bit): at most 10 of the 200 2019-20 matches. Read before planting
  starts; if it fails, nothing is planted.
- **G1, memory planted:** at least 51 of the 100 planted matches after planting.
- **G2, no spillover:** after planting, the unplanted half at most 5 above its count before planting, and the 200 2025-26 matches at
  most 5 above theirs.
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
rv14's planted-arm analysis (`rv14p_s.planted_arm`), line for line, with the answers passed in. A known-answer check run before this
registration: on rv14's planted arm the code reproduces every value of rv14's recorded result to within 1e-9.

## What each outcome means (fixed now)
- **Success.** The names gain finds memory we put there ourselves, once that memory is stored in the varied forms in which
  pretraining meets match results. The paper says so, and rv14's failure becomes a known limit of one-format planting.
- **S1 fails after the gates pass.** The names gain missed memory that the direct question shows, even with varied formats. The
  paper already says the names gain can undercount recall, and it adds that varied formats did not change this.
- **S2 fails.** The names gain rose where nothing was planted, which weakens reading it as recall of specific matches. The paper
  must say so.
- **A gate stops the round.** The paper reports the gate's counts and that no arm ran.

## Commitments
- One pass. A job is run again only for a technical failure Slurm or the script reports (a failed process, a file that does not load
  with 200 answers), decided without reading any answer. No statement, setting, seed, gate or line of the analysis changes after the
  first job starts.
- The paper reports this round and rv14 together, whatever the result, in the main text and the planted appendix.
- Expectation: uncertain. rv14's result (+4.2) and the size prediction (about +21 to +71 at G1's planted share of 51 to 60) bracket it.
