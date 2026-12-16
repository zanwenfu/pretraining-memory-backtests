# Registration: rv46 with a 2,000-match training pool: once a fine-tuned forecaster has learned to use a strong statistical forecast, how much of its backtest is still memory, and does hiding the names remove it? (round rv48)

Draft 1, Mon Dec 14, 2026, written from 11:44 am ET (clock), before any GPU job of this round and before any of its outputs exist.
Draft 2 (Mon Dec 14, 2026, from 12:00 pm ET, clock; still before any GPU job of this round): the one independent review
(notes/review_rv48_dec14.md: 2 blocking, no major) applied exactly as it says. B1: a dropped version of Mistral-Nemo (any stage) or of
Qwen2.5-7B (a batch) stops the round; the swap files' mass and any swap read error are flags. B2: the swap check's reading is the signed
slope, with a resampled 90% interval; draft 1's ratio is reported beside it. No other rule, margin, expectation or price changed.
NOT stamped. Design: notes/design_rv48_skill_2000_dec14.md. After the stamp this file is never edited; the run log is notes/run_rv48.md.
Anonymous: it names none of the authors or their institution.

**Approval in force.** Owner, Mon Dec 14, 2026 (read 11:23 am ET): rv48 as designed, cap **18.3 GPU-hours** (the part of rv46's 20 that
rv46 did not use) inside the football 80, free university cluster, no money; the swap check yes (the coordinator's call). The owner's
standing rule: "maximize the speed and efficiency though and don't over engineer on things with low roi".

## In short
- **Why.** rv46 added a memory-free Dixon-Coles forecast line to every prompt so that the forecaster would have skill of its own. Its
  pilot stopped the round as registered: trained on 192 matches, neither knowing model learned to use the line (Mistral-Nemo moved to
  73.4% of its no-line twin's distance from Dixon-Coles, Llama-3-8B 98.6%; the gate needs at most two-thirds). rv48 trains on 2,000
  matches, the most direct way to teach a fine-tuned model to use an input, in the more promising model.
- **Reused whole.** Everything in rv46's registration (notes/predictions_rv46_skill_forecaster.md, stamped Mon Dec 14, 3:24:33 AM ET,
  md5 1ef11eeb) that the table below does not change: the line and its fitter, the 380 + 380 tests of 2019-20 and 2025-26 with the line
  (names shown and hidden), the scorer, the A5000, the measures, the club-aware intervals, the reading rules of S, H1-H4 and Q5, the
  placebo rules, the pilot gates, the retry, backup and watching rules, and rv46's code, byte for byte where it is not changed.
- **Gate first.** One GPU task (Mistral-Nemo, seed 42, about 1.6 GPU-hours) is read before anything else is released. If it fails the
  signal-use or early-skill gate, the round stops there.
- **Price.** Best 13.84, ceiling 17.50 GPU-hours, inside 18.3; a stop at the gate costs 1.62 (ceiling 2.07).

## Changes from rv46 (everything not listed is rv46's)
| Item | rv46 | rv48 | Why |
|---|---|---|---|
| Training pool | 192 Premier League matches of 2016-18 (round 11's score-first file) | Round 13's 2,000-match known pool (2,000 of the 2,280 Premier League matches of 2012-13 to 2017-18, the paper's Table 13: 334, 339, 323, 340, 341, 323 per season), written score-first by rv38's converter, then the line inserted by rv46's builder (train_SR2000_dc.jsonl) | The owner's approval; ten times the examples |
| Steps | 3 epochs, 36 optimizer steps | 3 epochs, 375 steps (the paper's recipe unchanged: QLoRA rank 16, learning rate 2e-4, effective batch 16) | Same recipe |
| Evaluation file | eval_SR_dc (32 rows) | The same file; none of its 32 matches is in the 2,000 (checked); it only logs the evaluation loss | No change needed |
| The line for the pool | Fitted for 2016-19 and 2024-26 | Fitted for 2012-13 to 2017-18 with the same fitter and one setting (2,280 forecasts, every one through the independent no-look-ahead check; the closest training kick-off 20 hours before a match). The fetch starts at 2010-11, so 2012-13's refits see two seasons in the 4-year window (smallest training count 760) and 2013-14's three (1,140). Not changed (one setting); Dixon-Coles's RPS per pool season, 18.91, 19.91, 20.11, 21.29, 19.38, 19.35 (pool outcomes only, descriptive), shows no weaker line in the two short-window seasons | The window is a fact of the fetch |
| Models | Llama-3-8B and Mistral-Nemo (knowing), Qwen2.5-7B and OLMo-2-7B (controls) | Mistral-Nemo (knowing) and Qwen2.5-7B (the one control) | The more promising model (73% at 192); the contrasts need one control; Llama-3-8B for three seeds would pass the cap |
| Stages | Pilot of 7 tasks; batches 1-3 of 4 tasks; an optional no-line stage | The gate: 1 task (Mistral-Nemo); its scorer anchor only if the cluster's package versions differ from Dec 13's list; batch 1: Mistral-Nemo scores the gate's adapter and Qwen2.5-7B trains and scores seed 42; batches 2 and 3: both models; no no-line stage | Gate first, so a second stop costs little |
| Stop rule at the gate | Both knowing models failing a skill gate stop the round; one is "not counted" | Mistral-Nemo failing signal use or early skill stops the round (it is the only knowing model) | One knowing model |
| Training anchor | Llama-3-8B, rv38's run retrained | Not repeated: rv46's passed on Dec 14 on the same code; Q5 is read as completed | Lean |
| Swap check | None | Added, reported and never a gate (below) | The gate cannot tell the line from the pool |
| Cut order | OLMo-2-7B seed 44, then Qwen2.5-7B seed 44 | Qwen2.5-7B seed 44 only (a second cut leaves Qwen with one seed, which rv46's analysis cannot read); past it, NOT RELEASED FOR BUDGET and one report | Keeps the control readable |
| Guard | pr-rv46-, cap 20 | pr-rv48-, cap 18.3; rv46's own jobs count as another football round | The approval |
| Q5 | rv46 against its no-line twin (same pool) | rv48 against rv38's Mistral-Nemo, which lacks the line and trained on 192 matches: Q5 says whether the skilled forecaster has less score memory, never why (the line, more data, or more known matches) | No 2,000-match twin exists |
| Holm | Over the two pooled counted cells (H1, H2) | rv46's code unchanged: over H1 and H2, whose "pooled" cell is Mistral-Nemo's own (the design note said "no Holm"; the code's two-cell Holm stays, which is stricter) | Reuse |

## The gate (stage "pilot": one GPU task, Mistral-Nemo, seed 42)
- **What it runs** (rv46's pilot training task): the 8-answer reproduction of Mistral-Nemo's main-design anchor; training on
  train_SR2000_dc.jsonl; the scorer on the first 40 rows of the four tests, the 8 longest prompts of each, the 260 after-cutoff matches
  (2026-27's 80 and 2024-25's other 180), and the two swap files; answers on the two names-shown first-40 files; the full-pass check.
- **The gates, rv46's, unchanged** (read_rv48.py pilot): reproduction 8 of 8 (otherwise rv38's environment rule, decided from the job
  log before batch 1); training loss finite and falling, evaluation loss finite; every probability file complete, in order, finite;
  candidate and median grid mass at least 0.5; a score line's three readings within 0.05; the full pass within 0.25; the right scorer
  and arithmetic in every record. **Signal use** (outcome-free): on the first 40 matches of 2025-26, names shown and hidden, the mean
  total-variation distance of the grid-summed result probabilities from Dixon-Coles's is at most two-thirds of rv38's 192-match no-line
  twin's on the same rows (the twin's is about 0.112, so the bar is about 0.075; rv46's 192-match adapter had 0.082). **Early skill**:
  on the 260 after-cutoff matches, RPS at most 1.0 point above Dixon-Coles's.
- **What a failure does.** Signal use or early skill fails: the round stops before batch 1, and the owner gets one report. A
  scoring-path fault stops the round. A dropped version of Mistral-Nemo (candidate or grid mass under 0.5) stops the round, because
  rv46's analysis cannot read a model without both versions (draft 2, review B1). A loss or record fault stops the round until
  explained. A technical failure gets rv46's one retry. Flags (consistency, answer-table flags, the card peak, a low mass on the two swap
  files, a swap file that cannot be read) change nothing.
- **What the gate cannot tell.** More data alone also moves a forecaster towards Dixon-Coles (round 13: Llama-3.1-8B's 2025-26 RPS
  about 1 point better at 2,000 than at 192 matches, interval including 0). So a pass says the forecaster came close to Dixon-Coles,
  not that it reads the line. The swap check says which.

### The swap check (reported, never a gate; rerun/rv48/swap_rv48.py)
The same 40 + 40 first matches of 2025-26 (names shown and hidden) are scored a second time with each match's line replaced by the line
of the match 20 rows later in the same file (a fixed rotation; every other byte of the prompt unchanged, checked). No outcome is read.
**The reading (draft 2, review B2): the signed slope** of the forecaster's move on the line's move, over the three result probabilities
and the 80 prompts: slope = sum of (G_own - G_other) . (D_own - D_other) / sum of |D_own - D_other|^2, where G is the forecaster's
grid-summed result probabilities with its own line and with the other line, and D the two lines' unrounded Dixon-Coles probabilities.
A forecaster that ignores the line reads 0; one that copies it reads 1; one that puts weight w on it reads w; one that is jostled by the
changed digits in a direction unrelated to the line also reads about 0 (draft 1's ratio of distances read such a forecaster as "partly
follows the line"). **Registered wording, on the slope:** at least 1/3 "follows the line" (the analogue of rv46's signal-use bar), under
0.1 "barely follows the line", otherwise "partly follows the line". **Reported beside it:** a 90% interval from resampling the 40
matches (a match's names-shown and names-hidden prompts kept together; 2,000 draws, fixed seed), the slope for names shown and hidden
apart, and draft 1's ratio of mean total-variation distances. It decides nothing; the paper uses it to say where the skill comes from.

## Batches
rv46's batch rules, read by read_rv48.py batch: candidate mass, rows, records, the loss rule (a failure makes that run missing),
answers as flags; each batch read and backed up before the next. Batch 1: Mistral-Nemo's first 40 rows must equal the gate's (at most
1e-6; at most 1e-3 "environment", recorded; more stops the round). Qwen2.5-7B trains in batch 1, so it has no such check. Qwen2.5-7B
stopped (a loss or record fault) stops the round: it is the only control. A dropped version of Mistral-Nemo or of Qwen2.5-7B at a batch
stops the round (draft 2, review B1: the analysis could read neither the knowing model nor the control). A run missing from either model leaves the analysis to the
seeds present (rv46's rule: at least two seeds per run set, or the test is "not completed").

## Measures and registered tests
rv46's, unchanged (notes/predictions_rv46_skill_forecaster.md, "Measures" and "Tests and reading rules"), computed by rv46's analysis
code (analysis/rv46_s.py, unchanged) through analysis/rv48_s.py with Mistral-Nemo as the only knowing model and Qwen2.5-7B as the only
control:
- **S** (skill, the precondition): Mistral-Nemo's gap to Dixon-Coles on 2025-26 names shown at most +0.75 RPS points and its edge over
  the constant at least half of Dixon-Coles's. The gain over rv38's twin and the wording rule ("about as good as a statistical model"
  only if the gap's 90% upper end is at most +0.75) are rv46's.
- **H1** score memory, **H2** memory in the result probabilities net of Qwen's names gain, **H3** what hiding the names leaves (margins
  0.5 RPS points and 5 likeliest-score points; Qwen's I(hidden) the placebo; rv46's "the reference moved" only with evidence), **H4** the
  cost of hiding (registered as predictable), each held, failed, inconclusive or not completed, under the regime S gives ("skilled: mn
  only (its own cells are the counted ones)" or "forecaster without shown skill").
- **Q5** (registered question, no direction): Mistral-Nemo's score memory against rv38's Mistral-Nemo on rv38's own full-recall scale;
  it says whether, never why (above).
- **Reported, not counted:** rv46's reported lines (levels, Dixon-Coles's own numbers, the copy index, the gaps to the market, the
  leave-one-club-out ranges, the 1X2 betting return as rv46 registered it), the swap check, and the gate's readings.

## Power (rv46's widths from rv38's stored rows; one model is wider than rv46's pooled numbers)
- **H1:** Mistral-Nemo's standard error about 0.044 of full recall: "reaches" about 0.9 of the time at a true 0.15, 0.6 at 0.10
  (rv38's Mistral-Nemo had 0.46 without the line).
- **H2:** about 1.4 RPS points: about even odds at 3 points, near certain at rv38's 5.9.
- **H3:** "held" needs a standard error near 0.3, which rv46's projection reaches only if the forecaster sits at about a third of the
  twin's distance from Dixon-Coles or closer; the gate allows two-thirds. H3 will most likely read "inconclusive", reported with rv46's
  registered sentence ("hiding the names left at most b RPS points").
- **H4:** likely held, as in rv46. **S:** passes about 0.94 of the time at a true gap of 0, 0.70 at 0.5 (rv46's Mistral-Nemo widths).
- **Q5:** standard error about 0.06 of full recall: a drop of 0.2 is found about 0.9 of the time.
- **Gate:** early skill passes about 0.99 at a true gap of 0, 0.87 at 0.5, 0.08 at 1.6 (rv46's Mistral-Nemo widths on 260 matches).

## Expectation (written before any job of this round)
- **Signal use passes:** 0.70 (rv46's 192-match adapter was at 0.082 against a bar of about 0.075; ten times the steps, and a larger
  pool moves the forecaster towards Dixon-Coles even without the line). Early skill given signal use: 0.90. **The round stops at the
  gate:** 0.37.
- **Swap check, if the gate passes:** "follows the line" 0.45, "partly" 0.40, "barely" 0.15.
- **If the batches run:** S passes 0.85. H1 held 0.80, inconclusive 0.15, failed 0.05. H2 held 0.45, inconclusive 0.50, failed 0.05.
  H3 held (with inflation to remove) 0.10, held with nothing shown to remove 0.05, inconclusive 0.65, failed 0.20. H4 held 0.60,
  inconclusive 0.35, failed 0.05. Q5 reduced 0.30, not reduced 0.35, inconclusive 0.35.

## What the paper says under each outcome (draft wording; rv46's sentences where they apply)
- **The gate stops:** "Trained on 192 or on 2,000 matches, Mistral-Nemo did not learn to bring its forecasts close to a strong
  statistical forecast placed in its prompt" (one sentence and an appendix row; the reviewers' point stays a stated limitation, and
  every claim stays scoped to forecasters without skill).
- **S passes and H1 holds:** "A forecaster within X RPS points of Dixon-Coles after the cutoff (the 192-match no-line forecaster: X')
  still drew Y of its pre-cutoff edge from memory", with the swap check's wording for where the skill comes from (the line, or the
  larger pool). One model, named.
- **H3 inconclusive (likely):** rv46's registered sentence; the advice becomes "measure what is left". **H3 failed:** "With skill,
  hiding the names left X [interval] of inflation" (it does not say why). **H4:** rv46's sentences, with its scope sentence.
- **Q5 "reduced":** "the skilled forecaster showed less score memory than the 192-match forecaster without the line", cause not
  separated. **S fails after the batches:** rv46's "forecaster without shown skill" wording.
- **Whatever the outcome:** every cell with its interval, the control, the references, the gate's readings, every failed check and the
  GPU-hours go into an appendix table. A failed prediction is reported as failed, with its number.

## Free dry run (no GPU)
**Laptop (done; notes/run_rv48.md):** the builder (11 broken inputs refused; rebuilt in a second process byte for byte; the converter's
known answer: round 7's 192 rows rebuild rv38's train_SR.jsonl byte for byte; round 7's 170 rows that are also in the pool are
identical rows); the no-look-ahead check on the 2,280 new forecasts with two planted leaks refused; the independent plain-Python
identity check (every training row is the converted pool row plus one line, every swap row rv46's row with only another match's line;
three planted faults caught); the swap check's self-test (the slope: a copier 1, an ignorer 0, a half-mix 0.5, a line-blind jitter
"barely"); the guard (rv46's self-test unpatched, rv48's cap, cut order and football
sum, the command line against fake squeue and sacct); the reader (rv46's self-test unpatched; the gate on stand-in trees: a copier passes
and reads "follows the line", a forecaster that ignores the line stops the round and reads "barely"; the re-price; three dropped-version
verdicts stop the round; a missing swap file is a flag); the analysis (rv46's
self-test unpatched, including rv38's published values to 1e-9; ten rv48 scenarios with one knowing model and one control read as
written before they ran; the not-completed paths; the registered mode and the soft check end to end on rv38's rows under rv48's names;
refusals); the price; the pins; the stand-in dry run of the job and submit scripts (gate, batches 1-3, refusals, broken outputs, Qwen's
batch-1 retry).
**Cluster (CPU jobs named pr-rv48stub-*, counted zero; notes/run_rv48.md "Cluster steps"):** the copy checked by md5sum -c; the Nov 24
archive's copy of round 13's pool equal to the laptop's (md5 f3c8e6b7); the binding check (identity_rv48.py against the archive's copy,
plain Python); the one CPU check of what changed (tokcheck_rv48.py with Mistral-Nemo's and Qwen's real tokenizers: TRL's text of all
2,032 training and evaluation rows, the swap files); the stand-in dry run with the real study code; one backup.

## Price, guard and release (GPU-hours, A5000; rerun/rv48/price_rv48.py, output rerun/rv48/dry/price_rv48.json)
Training scales with rows: rv38's measured 192-row training (Mistral-Nemo 378 s, Qwen 338 s) x 2,000/192 x 1.10 for the line = 4,331 s
and 3,873 s. The rest is measured: rv46's Mistral-Nemo pilot task (1,729 s, its 192-row training taken out) and rv38's batch times x 1.10.
| Stage | Task | Best | Ceiling | Limit |
|---|---|---|---|---|
| Gate | Mistral-Nemo seed 42 (with the swap check) | 1.62 | 2.07 | 2:17:00 |
| Batch 1 | Mistral-Nemo scoring; Qwen training and scoring | 1.26 + 2.00 | 1.55 + 2.53 | 1:49:00, 2:46:00 |
| Batch 2 | both, seed 43 | 2.48 + 2.00 | 3.14 + 2.53 | 3:24:00, 2:46:00 |
| Batch 3 | both, seed 44 | 2.48 + 2.00 | 3.14 + 2.53 | the same |
| **Round** | 7 tasks | **13.84** | **17.50** | |
- The ceiling takes training at 1.3 times (not yet measured at 2,000 rows on this card) and everything else at rv38's worst-to-measured
  1.23. The gate measures the training time; every batch limit is re-priced from it (rv46's formula: 1.3 x the restated time + 0:10:00,
  rounded up). Qwen's batch-1 price comes from Mistral-Nemo's measured training x 338/378 plus rv38's Qwen scoring time x 1.10.
- **Guard** (rerun/rv48/budget_rv48.py, rv46's guard with four settings changed): before every submission, rv48 used + held + new at
  most 18.3, and every "pr-" job + rv45's 0.953 + the shared ledger's reservations + new at most 80. Football used 48.707 before rv48
  (rv46's figure of record); 66.2 at the ceiling.
- **Release before batch 1:** used + batch 1 + batch 2 at their restated prices + batch 3 at its held limits: 15.52 of 18.3 at the
  estimates, so all is released. Cut order: Qwen's seed 44; Mistral-Nemo's seeds never.

## Code and data (md5; laptop rerun/rv48/, on the cluster code/rv48/; the pin list is regenerated by make_pins_rv48.sh)
- **New or changed:** make_rv48_data.py 94ce7486f4cab9c44bea16eacf413125; identity_rv48.py d9ec5d9d8c4dea6cbdfc92d94c838dd8; swap_rv48.py
  2c835aa0ae5dc8c8d9c06ed55693d572 (draft 2); rv48_job.sbatch fe9c8c5f4cfbda9732619e1ee208e915; submit_rv48.sh 209f2a67aebb1faf9cdfb35039aa38d4;
  budget_rv48.py b721366b57a2a38e7d3589f5bfa5a564; read_rv48.py 95eb299f2689193df4408a99bc533089 (draft 2); price_rv48.py
  a05e0c72ddbb7aa072cc914a776ec8b6; tokcheck_rv48.py ffecb080a23d182064da71588bb32940; cpu_rv48.sbatch b9c9ed9c8a50a99c81a77733d9c4870c;
  dry_run_rv48.sh 211721b29d6cb17b6c5426e6477e7a32 (draft 2); backup_rv48.sh a048f9251471ad29e3ff6e9b6389f8bc; laptop_tests_rv48.sh 47ab89011ea15334493a90e3b8061729 (draft 2);
  the pin script (its md5 in the pin list). Draft 1's versions of the changed files and its pin list are kept in
  rerun/rv48/superseded_20261214/.
- **Byte copies of rv46's (and rv38's) files, unchanged:** dc_rv46.py 12df902a...; fm_models.py 15659889...; make_rv46_data.py 20ea77be...;
  make_rv38_data.py 2ef76cc4... (rv38's); rv38_forms.py dd1d0a81...; form_probs_a1.py c944aa0a...; fp_mem_rv46.py 69d58c2f...;
  read_rv46.py 80376531...; stub_rv46.py 647c7a58...; tokcheck_rv46.py 1296cd69...; budget_rv46.py 36d93d7f...; anchor_cards_rv46.tsv
  ecd3cfef... (every one equal to rv46's registered md5).
- **analysis/rv48_s.py 5779caca88211a578358047d35123567** (draft 2: swap_rv48.py's new md5 pinned); it imports analysis/rv46_s.py 9ee7fb72ea90028cb79623e1242beaf4 unchanged (and
  through it rv38_s, rv12_s, r13_s at their registered md5s) and checks both md5s at import.
- **Data:** rerun/rv48/data/prompts_rv48 (cluster data/prompts_rv48): MD5SUMS 5aaf22bd8847d3d2007e0c74dd60b5bf (train_SR2000_dc.jsonl
  cbce40fd..., swap_head40_test_all25_dc.jsonl 1d4fbc62..., swap_head40_test_all25_mask_dc.jsonl 3abf9b4a..., dc_rv48.json 566f783f...).
  Inputs: round 13's pool rerun/r13d/prompts/train_big_known_real.jsonl f3c8e6b7c1efcb2dacb736f693005f40; round 7's
  train_known_real.jsonl fc128c51...; rv38's train_SR.jsonl e28e545b...; rv46's prompts_rv46 MD5SUMS bb852069...; the API-Football
  Premier League files of 2010-11 to 2017-18 (their md5s in the builder's manifest).
- **The pin list** rerun/rv48/PINNED_MD5_rv48.txt: its line count and md5 are in notes/run_rv48.md (regenerated after the last edit).

## Open before the stamp (none may stay open)
State at draft 2 (Mon Dec 14, 2026, about 12:10 pm ET):
1. Done: the cluster steps of the free dry run passed (Dec 14; notes/run_rv48.md section 6): the pins 58 of 58, the archive's copy of
   round 13's pool equal to the laptop's, the binding build, the token checks for Mistral-Nemo and Qwen2.5-7B, the stand-in dry run with
   the real study code, the backup. The draft-2 files changed after the copy (section 7 of the run log) must be copied again and
   `md5sum -c` of the draft-2 pin list rerun; the dry run with the real study code is rerun on them.
2. Done: the independent review (notes/review_rv48_dec14.md), both blocking items fixed; the laptop suite and the pins rerun.
3. Done: the football figure is **48.707 of 80** GPU-hours, rv48 0 of 18.3 (budget_rv48.py --status, cluster step 3, Dec 14). If any
   "pr-" GPU job runs before the stamp, the coordinator reads --status again and writes the new figure here.
4. Done (the coordinator, Dec 14, 12:07 pm ET): rv48 in the exclusion lists (analysis/hidden_names.py, analysis/rv9_s.py; answer-file
   count unchanged), RUN_STATE.md and PLAN.md; cluster dry run on draft 2: 14236289, 49 checks, 0 failures.
5. Done: the scorer anchor is not run: the cluster's package versions equal Dec 13's list (torch 2.14.1+cu130, transformers 5.20.2,
   trl 1.2.0, peft 0.21.2, bitsandbytes 0.50.2).
