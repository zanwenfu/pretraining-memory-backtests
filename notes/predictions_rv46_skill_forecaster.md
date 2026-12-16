# Registration: a fine-tuned forecaster with real skill: does memory still inflate its backtest, and does hiding the names remove it? (round rv46)

Draft 2, Sun Dec 13, 2026. Draft 1 was written from 10:25 pm ET (clock at the start) and handed back at 11:25 pm ET (clock); draft 2
from 11:46 pm ET (clock), before any GPU job of this round and before any output of it exists. Draft 1 followed the design
(notes/design_skill_forecaster_dec13.md) and applied every item of its independent review (notes/review_design_skill_dec13.md: 2 blocking,
11 major, 11 minor). Draft 2 applies every item of the second independent review (notes/review2_rv46_dec13.md: 2 blocking, 6 major, 10
minor) with the coordinator's decisions on its options (B1 and B2 as proposed; M1 the reported cell and the wording rule; M5 the memory
fallback for OLMo-2-7B from the pilot on; M6 continue with all four models). Both tables of changes are at the end. NOT stamped. What
is still open before the stamp is listed under "Open before the stamp" near the end. After the stamp this file is never edited; the run
log is notes/run_rv46.md. Anonymous: it names none of the authors or their institution.
Draft 3 (Mon Dec 14, 2026, from about 2:05 am ET, clock): the cluster's free dry run (CPU jobs of 12:08-1:58 am ET) found three faults in
the dry-run steps themselves, none in the registered design; each is fixed (table at the end, "Changes at draft 3"), and no rule,
margin, expectation or GPU price changed. The cluster checks of the draft-3 code then all passed (CPU jobs of 2:12 to about 3:15 am ET;
notes/run_rv46.md section 8), and every md5 line under "Code and data" was filled from 3:21 am ET (clock) from the files as they are.

**Approval in force.** Owner, Sun Dec 13, 2026 (answer read at 10:09 pm ET, RUN_STATE.md section 1): rv46 up to **20 GPU-hours** from the
football 80, on the free university cluster, no money. Not approved: the design's options A and B, the 4B placebo, and anything using
per-match odds (see Open questions). The separate inflation-forecaster round rv47 has its own new finance allotment of 13; its jobs
are named "fin-rv47-" and never count here.

## In short
- **The weakness this answers.** All three harsh reviews of Dec 13 found that the paper's fine-tuned forecasters have no skill of their
  own, so "the backtest is mostly recall" is close to automatic. This round gives the forecaster real skill and asks the paper's
  questions again.
- **How.** One line is added to every prompt (training, evaluation and tests, names shown and names hidden): a Dixon-Coles forecast of
  the match, fitted only on results played before the match, for example "Statistical forecast (Dixon-Coles, earlier results only):
  home win 6%, draw 14%, away win 80%; expected goals: home 0.59, away 2.61". Everything else is round rv38's score-first runs (form
  SR): the same four models, seeds 42-44, 192 training matches, 380 + 380 test matches, scorer, card and process layout. rv38's runs
  are the twin without the line.
- **What is counted.** S (does the forecaster have skill: within 0.75 RPS points of Dixon-Coles after the cutoff); H1 (memory in the
  score line); H2 (memory in the result probabilities); H3 (hiding the names leaves at most a small inflation); H4 (hiding the names
  costs little skill; registered as predictable); and Q5, a registered question with no direction: does the line reduce score memory.
- **Price.** About 15.5 GPU-hours measured from rv38's own logs (16.4 with the optional no-line scoring), inside the cap of 20.
- **One fact the owner must know before the stamp** (the design's own precision rule): at the widths measured on rv38's stored rows,
  H3 can read "held" only if this round's forecasters sit within about 0.4 of the twin's distance from Dixon-Coles; at the signal-use
  gate's limit (two-thirds) it cannot (see Power). The margins do not change, and "inconclusive" has a registered sentence that states
  how much hiding left at most.

## Why
- **The question this serves** (PLAN.md section 2): "When does pretraining memory inflate the backtest of a fine-tuned LLM forecaster,
  and how can a practitioner detect and remove it?" Every forecaster in the paper so far has little skill of its own: after the cutoff
  rv38's score-first forecasters score 21.90 and 21.78 RPS points on 2025-26, against 20.98 for Dixon-Coles and 22.73 for a constant
  forecast at the season's own result shares. So nearly all of their pre-cutoff edge is memory by construction.
- **Why a Dixon-Coles line.** It carries no pretraining memory (our code fits it on earlier results only, checked for look-ahead), it
  is built from the same API-Football records as every prompt of the paper, and it is a strong statistical forecaster: on all 380
  matches of each test season it scores 19.84 (2019-20) and 20.98 (2025-26), 3.15 and 1.75 points better than the constant forecast.
  Odds are barred from prompts by their terms.
- **Why score first.** Skill and memory then sit in the line a practitioner grades: the result probabilities summed from the score
  grid, as Dixon-Coles makes them. Every counted measure is a teacher-forced probability, untouched by sampling and the repetition
  penalty. rv38's form SR is the exact twin, so the line is the only difference.

### Terms
- **Forecaster:** an instruction-tuned model after fine-tuning on the 192 Premier League matches of 2016-18 (rv38's pool), answering
  "Score: h-a", then "Prediction: <result>", then a reasoning line. **The line:** the Dixon-Coles sentence above.
- **Knowing models:** Llama-3-8B-Instruct (l3i) and Mistral-Nemo-Instruct-2407 (mn), whose base models know many 2019-20 scores (rv37).
  **Controls:** Qwen2.5-7B-Instruct (q7i) and OLMo-2-1124-7B-Instruct (o7i), whose base models know none.
- **Names shown / hidden:** the paper's test prompt names the clubs, date, round and venue; hidden, it shows "Team A" and "Team B",
  "Date hidden" and "Venue hidden". The line is the same in both.
- **Before / after the cutoff:** 2019-20 (before every model's training cutoff) and 2025-26 (after).
- **G:** the result probabilities summed from the 36-score grid (rv38's SRg). **RPS:** the paper's ranked probability score x 100
  (lower is better). **Full recall:** the value a measure would take if the forecaster put all its probability on every true 2019-20
  outcome and stayed as it is after the cutoff (rv38's scale).

## What is already known (seen before this file; nothing here is a test)
- **rv38's results** (notes/results_rv38_dec8.md; analysis/rv38_s.json): score memory SM +0.309 [+0.255, +0.363] (l3i) and +0.459
  [+0.373, +0.545] (mn) of full recall; names gain on G's RPS +0.183 [+0.078, +0.288] and +0.276 [+0.145, +0.407]; G's RPS on 2025-26
  names shown 21.90 (l3i), 21.78 (mn), 22.09 (q7i), 22.50 (o7i). The analysis reproduces these from rv38's stored rows to 1e-9.
- **The twin against this round's S rule** (computed while building, from rv38's stored rows and this round's Dixon-Coles): gap to
  Dixon-Coles +0.92 (l3i) and +0.80 (mn) RPS points against the bar of +0.75; edge over the constant 0.83 and 0.95 against half of
  Dixon-Coles's own edge, 0.875. Both fail S, narrowly. So S alone separates "reads the line" from "no line" only modestly; the pilot's
  signal-use gate does most of that work.
- **Dixon-Coles here** (rerun/rv46/data/prompts_rv46/manifest.json): on all 380 matches, RPS 19.84 and 20.98, likeliest-score hits
  13.7% and 12.1%; constant forecast at the season's own shares 22.99 and 22.73 (an oracle: it knows the season's mix), at the
  previous season's shares 23.07 and 22.86. It reproduces the Dec 7 baseline on the 200 main matches exactly enough: 2019-20 RPS 20.928
  against 20.93 and hits 11.5 against 11.5 (the gate); 2025-26 20.029 against 20.03 and 13.0 against 13.0 (descriptive).
- **The pilot set's true result counts** were printed by the builder (truth, not answers): 2026-27, 80 matches: 31 home wins, 23 draws,
  26 away wins; 2024-25's other 180: 73, 46, 61. No rule depends on them.
- **The widths** of every counted cell were measured on rv38's stored rows before this file was finished (Power). This is what made the
  H3 precision report necessary.

## Design

### The skill signal
- **Source.** Walk-forward Dixon-Coles, refit every Monday 00:00 UTC on Premier League results before that moment, with the Dec 7
  baseline's settings (ridge 3, time decay 0.0019 per day, goals, a 4-year window, promoted clubs starting from the mean strength of the
  clubs they replaced). Code: football-market's src/models.py copied byte for byte (rerun/rv46/fm_models.py, md5
  15659889c0cb06c37c37859f09eccec0) and its src/dc_forecast.py's forecast() and fit_at() copied into rerun/rv46/dc_rv46.py with five
  marked changes: the records come only from API-Football's fixture files; every fit records the fixtures it trained on; every output
  row carries its fixture id; the promoted clubs' prior fit is recorded; the relegated clubs' strengths are averaged in sorted order
  (football-market iterates a set, whose order changes between Python processes; found by the rebuild test). Run on the same records
  (the first five weeks of 2019-20, 40 forecasts), the copy and football-market's own forecast() agree to 0.0 on every rate. One
  setting for every season (review M8).
- **Inputs.** Only rerun/external/api_football_raw/fixtures/L39_S*.json (the fetch of Oct 30, 2026; md5 of each file in the builder's
  manifest). The fitter refuses any path that looks like football-data.co.uk or odds. Odds never enter a prompt or a training file.
- **No look-ahead, checked independently.** dc_rv46.verify_no_lookahead re-reads every training fixture's kickoff from the raw files
  (not from the fitter's table) and refuses a forecast unless every result it was fitted on kicked off at least 3 hours before the
  refit, the refit is at or before the match's kickoff, and every training date is before the match's date, the promoted clubs' prior
  fit included. All 2,360 forecasts pass; the closest training kickoff is 20 hours before a match. Planted leaks are refused: a refit
  one week late, a later result moved into the window (on a made-up league and on the real records).
- **The line** (review M9): its own paragraph just before the prompt's last line "Predict result, score, and reasoning.": "Statistical
  forecast (Dixon-Coles, earlier results only): home win H%, draw D%, away win A%; expected goals: home x.xx, away y.yy". Whole
  percents from the full 0-10 score matrix, summing to 100 (largest remainder); expected goals to two decimals; no hyphenated pair, so
  the line cannot be copied as a score line. The analysis uses the unrounded probabilities.
- **Byte identity.** Removing the line gives back rv38's training and evaluation files and rv32's four test files byte for byte, every
  row (system text, user text, answer and metadata). The builder checks it, and a separate checker written without the builder's code
  checks it again (rerun/rv46/identity_rv46.py: 2,004 rows in 8 files, 1,244 matches; a changed character elsewhere is caught).

### Forecasters, tests and decoding (rv38's form SR, unchanged apart from the line)
- **Models** at the registered revisions of rv38 (l3i 8afb486c, mn 04d8a905, q7i a09a3545, o7i 470b1fba), 4-bit NF4, each model's
  stored settings (mn MERGE_SYSTEM=1 and bfloat16; o7i bfloat16).
- **Training:** train_adapter.py unchanged (QLoRA rank 16, three epochs, learning rate 2e-4, effective batch 16) on train_SR_dc.jsonl
  (rv38's train_SR.jsonl, which is round 11's score-first file, plus the line) with eval_SR_dc.jsonl. Seeds 42, 43, 44.
- **Tests:** rv32's 380 + 380 matches of 2019-20 and 2025-26, names shown and hidden, plus the line: test_all19_dc, test_all19_mask_dc,
  test_all25_dc, test_all25_mask_dc.
- **Scoring:** rv38's scorer form_probs_a1.py, a byte copy (md5 c944aa0a83fd9476c94d46bc81dd0ba1): 108 rows per prompt (36 score lines,
  each followed by each of the 3 result lines), float32 arithmetic with TF32 products, three batches of 36, the scorer alone on the card
  and then the two answer processes. **Sampled answers** (names shown only; reported, never counted): the paper's decoding, one start
  token for l3i and mn (eval_one_start.py), eval_adapter.py for q7i and o7i, MAX_NEW 24.
- **Card:** RTX A5000 only. Six nodes with slow model loading or a newer driver are excluded (named in the job script and the run log;
  a scheduling choice that changes no value).

### The pilot's after-cutoff set (review M7)
- 260 matches built by the paper's own builder (make_league_sft.py, byte copy, md5 cfa01dd2...) through
  rerun/rv46/make_rv46_pilot_prompts.py (a copy of rv43's builder): all 80 finished Premier League matches of 2026-27 in the fetch, then
  the "other 180" of 2024-25 (the season minus rv27's 200 test matches), names shown. Both seasons are after both knowing models'
  cutoffs and releases.
- **Before building**, the builder regenerates every saved Premier League test record for record, and rebuilds the main design's
  test_known19 and test_known25 (with their hidden twins) and rv32's four 380-match files BYTE FOR BYTE (review M7; the laptop run did
  all byte checks; rv26's and rv27's saved tests are not on the laptop and are checked by the cluster run).
- **Held out.** A 2026-27 match may be in no saved file of any round (training, evaluation, test or probe); the builder stops otherwise.
  A 2024-25 match may be in no test file of any round. **Deviation from the review's wording:** M7 asked for matches "no round has
  used"; nearly all 2024-25 Premier League matches are training rows of other rounds' arms (the 2,000-match after-cutoff pool, round
  9's 192-match pool). These forecasters never saw them, no counted test reads them, and the early-skill gate compares only this round's
  outputs with Dixon-Coles on them, so earlier use by other arms cannot bias the gate. The cluster run prints how many are in training or
  probe files.

### Stages and tasks (one A5000 per task; job names pr-rv46-<stage>-<tag>[-task])
- **Pilot (7 tasks, seed 42, all at once).**
  - 4 training tasks, one per model: the 8-answer reproduction of the model's main-design anchor on this card (rv38's anchors and
    rule; a miss is decided by the coordinator under rv38's environment rule, from the job log's reproduction line and the scorer
    anchors, and written in the run log before batch 1); training; then one scorer call on the first 40 rows of each of the four tests (head40_*), the 8 longest prompts of each test
    (long_*; review M4), and, for l3i and mn, the 260 pilot matches; answers on the two names-shown head40 files; a plain forward pass of
    3 candidates of 4 prompts of two tests (the full-pass check).
  - 2 scorer anchors (review M3): rv38's l3i and mn SR seed-42 adapters (adapter md5 940b810a... and 3256fdcb..., checked) rescored on
    rv38's own first 40 rows of the four tests; compared with rv38's stored rows: "exact" at most 1e-6, "environment, continue" at most
    1e-3, otherwise "fault".
  - 1 training anchor (review M3): rv38's l3i SR run retrained at seed 42 from rv38's file without the line; every logged training and
    evaluation loss within 0.02 of rv38's stored trainer log. A miss makes Q5 "not completed" and touches nothing else. It covers
    Llama-3-8B only; Mistral-Nemo's environment is anchored by its scorer anchor and its 8-answer reproduction.
  - **OLMo-2-7B's memory fallback from the pilot on** (second review M5): "o7i" is written to logs/rv46/memfix_rv46.txt before the
    pilot, so OLMo-2-7B is scored through fp_mem_rv46.py in every stage (the allocator's expandable segments and empty_cache between
    prompts; the same code, candidates, batch shape and sums, so no value changes; batch 1's first 40 rows are then compared fallback
    with fallback). An out-of-memory failure is retried once; a second makes OLMo-2-7B a missing control, and Qwen2.5-7B is the placebo
    alone.
- **Batch 1:** seed 42, the pilot's four adapters copied in (md5 compared), the full 380-row scoring of the four tests and 380 + 380
  answers. **Batch 2:** seed 43, training and scoring. **Batch 3:** seed 44.
- **No-line stage (optional, review M10; reported only):** after batch 3, l3i and mn seed 42 scored on rv38's 2025-26 files without the
  line (names shown and hidden). Submitted only if the guard then allows it, so it can never cost a counted seed.

## Measures (analysis/rv46_s.py; every number x 100; seeds pooled)
- **Per match and run:** from SR's 36-score grid (normalised over the 36): G and its RPS; P(true score) (an off-grid score counts 0); the
  likeliest-score hit. **Dixon-Coles** (the reference): its unrounded probabilities' RPS and its likeliest score's hit, from its full
  0-10 score matrix. The forecaster's G is normalised over 36 scores, so a forecaster that copied Dixon-Coles's 36 cells exactly would
  still differ from it by the off-grid mass (tiny, and nearly cancelling in I); the copier scenario of the dry run shows it.
- **NG (names gain, the paper's Eq. 1)** on RPS: [RPS(19,h) - RPS(19,s)] - [RPS(25,h) - RPS(25,s)]. **SM** (score memory): the same on
  P(true score), [P(19,s) - P(19,h)] - [P(25,s) - P(25,h)], with full recall [1 - P(19,h)] - [P(25,s) - P(25,h)] (rv38's definition).
- **I(v)**, the forecaster's advantage over Dixon-Coles before the cutoff minus after it, names version v: on RPS [RPS_DC(19) -
  RPS(19,v)] - [RPS_DC(25) - RPS(25,v)]; on likeliest-score hits [hit(19,v) - hit_DC(19)] - [hit(25,v) - hit_DC(25)]. Dixon-Coles sees
  no names, so I(shown) - I(hidden) = NG exactly (checked on rv38's rows). I(hidden) is what hiding the names leaves.
- **C** (the cost of hiding): RPS(25,h) - RPS(25,s). **E(v)** (the edge over a constant): RPS_const(25) - RPS(25,v), the constant at the
  season's own shares (an oracle; stated). **Gap(v):** RPS(25,v) - RPS_DC(25). **dNG** (Q5): SM(rv38) - SM(rv46) on raw probability
  points, read on rv38's own pooled full-recall scale (review M11).
- **Intervals:** rv38_s.civ, imported unchanged (the paper's club-aware t interval: dyadic club variance plus a seed term for each set of
  runs, Satterthwaite degrees of freedom); Dixon-Coles enters as one fixed run. One-sided bounds are 90% interval ends.
- **Pooled cells** use the counted models (S below) with equal weights. **Holm:** over the two pooled counted cells (H1, H2); over the
  four per-model cells (H1 and H2 in l3i and mn), reported.

## Tests and reading rules (fixed now)

### S: skill, the precondition (per knowing model, review B2)
- **Rule:** a knowing model "has skill" if, on 2025-26 names shown, E's point is at least half of Dixon-Coles's own edge on the same
  matches (1.75 / 2 = 0.875) and the gap's point is at most +0.75. The gap rule is the operative one (gap <= 0.75 gives E >= 1.0). It is
  a point rule with no interval: at the gap standard errors measured on the twin (0.61 l3i, 0.48 mn), a forecaster truly level with
  Dixon-Coles passes about 0.89-0.94 of the time, one truly 0.5 behind 0.66-0.70, one truly 1.3 behind 0.13-0.18. **Change from the
  design** (found by the self-test): the design also required E's 95% interval above 0. With the club-aware interval that interval is
  about +-2.4 points on 380 matches of one season, so not even Dixon-Coles (edge 1.75) could meet it; it is reported, not read.
- **What decides the counted cells:** the knowing models that pass S and passed the pilot's skill gates. With both: the pooled cells.
  With one: that model's own cells are the counted ones, the paper names the model, and H3 and H4 pooled over both knowing models are
  reported beside them (second review M3). With none: every reading is still computed over both knowing models and reported with the
  label "forecaster without shown skill"; the paper cannot claim the skilled regime. A knowing model that failed a pilot skill gate
  (signal use or early skill) runs on with the others, and its cells are reported, never counted (second review M6).
- **Selection, stated** (second review M3): S reads RPS on 2025-26 names shown, and the names-hidden RPS of the same matches enters H3 and
  H4, so choosing the counted models by S on a lucky draw would push I(hidden) down and C up. The paper notes the selection whenever a
  model passed S within one standard error of the gap's bar (the analysis flags it).
- **The gain over the no-line twin** (second review M1; reported beside S, never read): rv38's RPS minus this round's, 2025-26 names
  shown, per knowing model, paired on the same matches, club-aware interval. The paper may write "about as good as a statistical model"
  only if the gap's 90% upper end is at most +0.75; otherwise it states E, the gap and the twin's values plainly.
- The names-hidden version's S is computed the same way and used by H4.

### H1: memory in the score (counted)
- **Cell:** pooled SM, share of full recall. **"reaches":** Holm p < 0.05, 95% interval above 0, point at least 0.05. **"bounded":**
  95% interval includes 0 and the 90% upper end under 0.10 (rv38's names-gain margin).
- **Placebo (rv38's adjustment 1):** each control's SM fires if its point is at least 0.10 of its full recall in size or its 95% interval
  excludes 0. If one fires, a knowing "bounded" becomes "inconclusive", and a pooled "reaches" stands only if the pooled value minus each
  firing control's has its 95% interval above 0.
- **Status:** held if the pooled cell reaches and no counted model's own cell reads "bounded" or "negative"; failed if the pooled cell
  is "bounded"; inconclusive otherwise.

### H2: memory in the result probabilities (counted)
- **Cell:** pooled NG on RPS minus the controls' mean NG (review M6), in RPS points. **"reaches":** Holm p < 0.05, 95% interval above 0,
  point at least 0.5 points; **"bounded":** 95% interval includes 0 and 90% upper end under 0.5.
- **Status:** held if the pooled cell reaches and no counted model's own net cell is "bounded" or "negative"; failed if pooled
  "bounded"; inconclusive otherwise. At the measured width (standard error 0.89 points) "bounded" reads about 0.10 of the time with no
  memory, so H2 can in practice only reach or be inconclusive; the paper says so. Every value is also given as a share of E.

### H3: what hiding the names leaves (counted; review B1)
- **Cells:** pooled I(hidden) on RPS (margin 0.5 points) and on likeliest-score hits (margin 5 points). **Placebo:** each control's
  I(hidden) on each measure fires if its point is at least the margin in size or its 95% interval excludes 0.
- **Status, the first that applies:**
  1. **failed:** I(hidden)'s 95% interval lies above 0 on either measure, and, for every control that fired on that measure, the
     knowing value minus that control's also has its 95% interval above 0;
  2. **held:** on both measures I(hidden)'s 90% interval lies inside +-margin, and for every control that fired, the knowing value minus
     that control's 90% interval lies inside +-margin as well. It reads "held" if I(shown)'s 95% interval on RPS lies above 0.5 (there
     was inflation to remove; rv43's rule), and "held, nothing shown to remove" otherwise;
  3. **inconclusive: the reference moved**, only with evidence of a shift (second review B1): I(hidden)'s 95% interval lies below 0
     on either measure (memory cannot push it down), or a control that fired has its own 95% interval excluding 0 in the same
     direction as the knowing point (this covers an interval above 0 that the controls share);
  4. **inconclusive:** anything else, reported with its 90% interval. A 90% lower end below -margin is never "held" (rule 2), but alone
     it is plain "inconclusive": at these widths it happens with no memory and no movement.
- Rule 1's control condition is this registration's addition (B1 states it for "held" only): a shared season error of Dixon-Coles, which
  the controls show too, must not read as leftover memory any more than as removal.
- **How the outcomes are tallied:** "held" (there was inflation to remove) and "held, nothing shown to remove" are listed apart; only
  the first is evidence for the remedy.
- **Reported beside it:** knowing minus the mean control; the value against each of the three references (Dixon-Coles, q7i, o7i) with
  their spread beside every bound (significance review 7). Dixon-Coles is "a memory-free reference, checked against the controls", not
  a twin of the forecaster (B1 item 4).

### H4: hiding the names costs little skill (counted; predictable)
- **Cell:** pooled C. **held:** C's 90% upper end under 0.5 points and every counted model's names-hidden version passes S; **failed:**
  C's 95% interval above 0.5 (second review M2: the cost itself, never a crossing of S's bar alone); **inconclusive** otherwise. A
  counted model that passes S with names shown but not hidden is reported beside H4 (it makes H4 inconclusive at most).
- Registered as **predictable** in the paper's test ledger (review M10): the skill sits in a numeric line that hiding does not touch.
  Its only sentence: "hiding names costs little when the prompt's numbers already carry the skill". Reported beside it: the copy index
  (mean total-variation distance of G from Dixon-Coles, per model, version and season), C for both controls, for the rv38 twin and, if
  the no-line stage ran, for the line removed.

### Q5: does the line reduce score memory (a registered question, no direction)
- **Cell:** pooled dNG on raw points, divided by rv38's pooled full-recall scale of the same models. **"reduced":** 95% interval above 0
  and point at least 0.05; **"not reduced":** 90% interval inside +-0.15 (rv38's margin for separately trained runs); otherwise
  "inconclusive". "Not completed" if the training anchor missed. The same on RPS is reported. Its status is "answered", kept apart from
  the tally. It cannot tell why (skill, or just an extra numeric line: there is no placebo-line arm).

### Not completed
A test is "not completed" when its cell cannot be read: no knowing model has at least two seeds in all four tests with readable
candidate mass (then every test); neither control can be read (H1, H2 and H3: no placebo and no net); the training anchor missed (Q5).
A model whose names-hidden version failed its candidate mass is not counted. Technical failures are not outcomes (retry rule).

### Reported, not counted
Per-model cells; the share I(shown) / E(2019-20); the likeliest-score names gain; the gaps to the market's summary RPS on all 380 (19.9
and 20.4, paper Table 20); a leave-one-club-out range of every counted point; the levels with intervals; S for the controls and the
twin; the gain over the twin; Dixon-Coles's own numbers; candidate masses; beside a split, H3 and H4 over both knowing models.
- **The 1X2 betting return** (reported, never counted; added at draft 2 on the coordinator's decision of Dec 13, open question 4; settled
  by the coordinator on Dec 14, 2:13 am ET: per-match odds are read inside the analysis only and only summary numbers leave it,
  the data rule this project has used since Oct 25, 2026 for the paper's bookmaker baseline, rerun/external/football_data_couk/README.md). Stake rule, fixed now, the rule of
  analysis/betting_backtest_dec13.py: 1 unit on the result implied by the model's likeliest score line (the 36-score grid's likeliest
  score; Dixon-Coles: its own likeliest score), at the market's average closing odds (AvgCH, AvgCD, AvgCA of the football-data.co.uk
  season files); return odds - 1 if right, -1 if wrong. Per model (and the twin, and Dixon-Coles), names shown and hidden, 2019-20 and
  2025-26, seeds pooled: the return on stake with its club-aware interval, and before minus after. Every test match must join on date
  and both clubs with the same score and result, or the line is not computed. Summary numbers only; the odds are read by the analysis
  alone, never put in a prompt, a training file or any written file.

## How the paper counts this round
Four counted tests (H1, H2, H3, H4; H4 marked predictable), each held, failed, inconclusive or not completed, under the regime S
gives ("skilled: both", "skilled: <model> only", "forecaster without shown skill"). Q5 is answered, apart. A failed prediction is
reported as failed, with its number. The paper says that rv38's results and these widths were known when the rules were written.

## Power (widths measured on rv38's stored rows; rerun/rv46/power_rv46.py, output rerun/rv46/dry/power_rv46.json)
The twin has no line, so its grids sit further from Dixon-Coles than a forecaster that reads the line; widths of cells that compare
with Dixon-Coles (H3, H4, S) are therefore cautious. The projections mix each match's grid between Dixon-Coles's and the twin's
(lam = 1 is the twin; the pilot's signal-use gate admits lam up to about 2/3).
- **H1:** standard error 0.030 of full recall (20 degrees of freedom). Chance of "reaches" at a true 0.05: 0.22; 0.08: 0.58; 0.10: 0.80;
  0.15: 0.99. With no memory, "bounded" 0.91. rv38 found 0.31 and 0.46 without the line.
- **H2:** standard error 0.89 points. "reaches" at 1 point 0.10, 2 points 0.43, 3 points 0.82, 4 points 0.97; "bounded" with no memory
  0.10. rv38's names gains on this scale were about 3.7 and 5.9 points.
- **H3:** at the twin's width (RPS 0.64 points, hits 2.76 points) the chance of "held" with no leftover is 0.00 on RPS. Projected:
  lam 0.67, 0.00; lam 0.5, 0.00; lam 0.33, 0.28 (RPS 0.55, hits 0.50); lam 0.2, 0.80. **The design's precision rule fires** ("if 'held'
  with no leftover comes out under 0.6, the owner is told before the stamp; the margin does not change"): H3 can read "held" only if the
  forecasters stay within about 0.4 of the twin's distance from Dixon-Coles; at the signal-use gate's limit (two-thirds) it is
  impossible. The table also assumes a true leftover of exactly 0, while the twin's own I(hidden) on RPS is +0.67 (l3i), -0.91 (mn),
  +0.02 (q7i), -0.45 (o7i) (second review), so a memory-free forecaster at half the twin's distance may sit 0.2-0.45 from 0, and "held"
  is less likely still. H3 will most likely read "inconclusive" or "failed"; it stays counted as the only test that can show that
  hiding leaves memory. The pilot's signal-use ratio estimates lam directly; the run log reports the projected chance at the measured
  ratio before batch 1 (no rule changes).
- **H4:** at the twin's width (0.42) "held" at no cost 0.30; lam 0.67 0.54; 0.5 0.77; 0.33 0.97.
- **S:** see S above; at lam 0.33 the gap's standard error falls to 0.19 (l3i) and 0.14 (mn).
- **Q5:** planning standard error 0.043 of full recall (two independent sets of runs). "reduced" at a true drop of 0.12: 0.76; 0.20:
  0.99; "not reduced" with no change 0.91.
- **The pilot's early-skill gate** (260 matches, one seed; per-match spread from the twin, which errs wide): the chance a forecaster
  truly d behind Dixon-Coles passes the +1.0 gate: d = 0: 0.91 (l3i), 0.99 (mn); 0.5: 0.75, 0.88; 0.75: 0.63, 0.72; 1.0: 0.50; 1.6:
  0.22, 0.08. On its own this gate screens little: the no-line twin's gap on 2025-26 (+0.80 to +0.92) would pass it. The signal-use
  gate does the screening; the early-skill gate also reports the 80 matches of 2026-27 alone (no rule).

## Expectation (written before any job of this round, so the outcome can surprise us)
- **The pilot's signal-use gate passes in both knowing models:** 0.70 (192 examples with a salient numeric line; a fine-tuned model
  usually learns to lean on it). The early-skill gate given signal use: 0.85.
- **S (if batches run):** both pass 0.65; one 0.20; none 0.15.
- **H1:** held 0.80, inconclusive 0.15, failed 0.05 (even halved, rv38's 0.31-0.46 would reach).
- **H2:** held 0.45, inconclusive 0.50, failed 0.05 (it needs about 3 points net; rv38 had about 4-6 without the line).
- **H3:** held (with inflation to remove) 0.15, held with nothing shown to remove 0.05, inconclusive (either kind) 0.65, failed 0.15
  (the measured widths and the twin's own I(hidden); revised at draft 2, before any output).
- **H4:** held 0.60, inconclusive 0.35, failed 0.05.
- **Q5:** reduced 0.35, not reduced 0.35, inconclusive 0.30.
- **Not completed** (any test): 0.05. **The round stopped at the pilot** (both knowing models fail a skill gate, or a scoring-path
  fault): 0.20; **one knowing model not counted after the pilot:** 0.15 (revised at draft 2 with the stop rules, before any output).

## What the paper says under each outcome (draft wording; plain wording checked later)
- **Skilled, memory persists, hiding removes it cheaply (S; H1-H4 held; Q5 "not reduced"):** "A forecaster within X RPS points of
  Dixon-Coles after the cutoff (the no-line twin: X' and X'') still got Y of its pre-cutoff edge from memory; hiding the names left at
  most Z and cost at most W." "About as good as a statistical model" only if the gap's 90% upper end is at most +0.75. The 42-85% shares become the no-skill end. The skill is borrowed from a statistical line,
  and the paper says so.
- **Q5 "reduced":** "A strong input signal lowered score memory by X of full recall: inflation is largest in forecasters with little
  skill." With the caveat that any extra numeric line might do it.
- **H3 inconclusive (registered sentence):** "We could not tell whether hiding the names removes the inflation of a skilled
  forecaster: hiding left at most b RPS points (the upper end of the 90% interval; I(hidden) = X, 90% interval [a, b]), more than the
  registered margin of 0.5." For "the reference moved": "the comparison with Dixon-Coles shifted in a way memory cannot produce (or
  that the memory-free controls showed too), so it could not separate memory from a season effect." The advice becomes "measure what
  is left".
- **H3 failed:** "With skill, hiding the names left X [interval] of inflation." The sentence does not say why it is left (the hidden
  prompt's numbers, the new line included, can fingerprint a club). The remedy claim is limited to forecasters without skill.
- **H4 failed:** "Hiding the names traded skill for less memory", as the anonymization literature warns. H4 held is stated only with
  its scope sentence.
- **S fails in both:** "the reviewers' main point stays open" as a stated limitation; every claim stays scoped to forecasters without
  skill; the readings are reported in the appendix with the label.
- **Whatever the outcome:** every cell with its interval, the controls, the three references, the anchors, every failed check and the
  GPU-hours go into an appendix table.

## Checks and stop rules (fixed now)

### Free dry run (no GPU)
Laptop steps (done; notes/run_rv46.md lists each with its result): the fitter's self-test with planted leaks and the identity with
football-market's code; the pilot builder (byte-for-byte fidelity, held-out checks, a planted overlap refused, built twice); the data
builder (10 broken inputs refused; Dec 7 reproduction; no look-ahead; built twice and again in a second process, identical); the
independent identity check; the guard's self-test and its command line against fake squeue and sacct; the reader's self-test; the
analysis self-test (rv38's published values to 1e-9; Dixon-Coles's names gain exactly 0; eleven planted scenarios read as written before
they ran, the review's two stand-ins not "held"; ten no-shift draws; the gain over the twin, a model not counted, a split; the betting
line's join and a hand-worked return; the not-completed paths; the soft check and the registered mode end to end on a full tree); the
job and submit scripts through every stage with stand-in models (every task, every refusal, every broken output, the retry drill; the
count of checks is in the run log).
Cluster steps (CPU jobs named pr-rv46stub-*, counted zero): (1) the binding pilot build with the Nov 24 archive's prompts as the
root and the football rounds after it as named folders (the rule: every football round's folder, superseded copies included, since a
match written into any football file counts as used and reading more can only refuse; not the finance rounds rv40, rv45, rv47 and their
copies, which hold no football matches; never this round's own folder), equal to the laptop's, and the copied data checked against its
MD5SUMS and by the identity check (no cluster Python has numpy, scipy and pandas together, so the Dixon-Coles fit stays the laptop's,
pinned); (2) the real
tokenizers (tokcheck_rv46.py; TRL's own text 224 of 224, prompts under 768 tokens, the long files hold each tokenizer's longest prompt
within 5 tokens, Mistral-Nemo's regex count, the line's token count, broken on purpose); (3) the real models on the CPU
(cpu_real_rv46.py: the three scoring paths agree within 1e-4 on rv46's prompts; rv38's adapter, loaded as its stored rows were made
(4-bit NF4 with float32 compute), holds at least half the probability on them and ranks rv38's own prompt like its stored GPU rows,
Spearman at least 0.9); (4) the answer codes on the CPU, 2 rows each, run unchanged through answers_cpu_rv46.py (the pinned codes move
their inputs to "cuda"; the wrapper maps that to the CPU and changes no line of them): no crash, two answers in order, well-formedness
recorded; (5) squeue's limit format for 0:50:00, 1:00:00 and 0:45:00 passes the job's own parsing (limitcheck_rv46.sbatch);
(6) dry_run_rv46.sh --cluster with the real study code, the retry drill included; (7) the weights at the registered revisions; (8) one
backup of the dry-run outputs (backup_rv46.sh), md5 equal.
**Result (Dec 14, 2026):** every laptop step passed (59 of 59 at draft 3, the stand-in dry run 90 of 90), and every cluster step passed
on the draft-3 code (CPU jobs of 2:12 to about 3:15 am ET; notes/run_rv46.md section 8): the build equal to the laptop's; Part B's
Spearman 0.9996-0.9999 in all four models; 2 answers, 2 well formed, in each; the dry run 90 checks, 0 failures; the backup verified.

### Pilot gates (read by read_rv46.py pilot; what each failure does is stated below)
- Per model: the 8-answer reproduction 8 of 8 (otherwise rv38's rule: l3i and q7i "environment, continue" only with every check
  log-probability within 1e-3; mn and o7i only with a written environment cause; the coordinator decides from the job log's line and
  writes it in the run log before batch 1); training loss finite and falling, evaluation loss finite; every probability file complete,
  in order, finite; candidate mass at least 0.5 (the 108 rows' total and the result lines' mass after a score) on every file; median
  grid mass at least 0.5; a score line's three readings within 0.05; the full pass within 0.25 of the batched rows; record slots (seed,
  stage, training file md5, the registered scorer and arithmetic); the answer-distribution table read (written mixes and agreement
  only).
- **What a failed check does** (second review M4, M6; read_rv46.py prints a class for every fault and one verdict): a scoring-path
  fault (a scorer-anchor fault, a score line's three readings over 0.05, the full pass over 0.25, the wrong scorer or arithmetic; at
  batch 1, the first 40 rows over 1e-3 from the pilot's) stops the round; a knowing model that fails signal use or early skill runs on,
  reported and not counted (both knowing models: the round stops); a candidate or grid mass under 0.5 puts that model's version on the
  drop list and the other runs continue; a loss or record fault stops that model until explained (a control stopped twice, or OLMo-2-7B
  after a second out-of-memory failure, is a missing control; both controls missing: the round stops); a technical failure goes to the
  retry rule. Answer-format rules (40 of 40 at the pilot, 98% at a batch, and the table's flags) are flags only: answers are never
  counted.
- **Scorer anchors:** "fault" stops the round (the scoring path changed); "environment" is recorded.
- **Training anchor:** a miss is recorded and makes Q5 "not completed".
- **Signal use (outcome-free):** on the first 40 rows of 2025-26 names shown and hidden, each knowing forecaster's mean total-variation
  distance of G from Dixon-Coles is at most two-thirds of rv38's seed-42 twin's on the same rows.
- **Early skill:** on the 260 pilot matches, each knowing forecaster's RPS is at most 1.0 above Dixon-Coles's (outcomes of the pilot
  set only).
- **Flags (recorded; nothing stops):** consistency c under 0.95; candidate mass between 0.5 and 0.9; malformed answers; answer-table
  flags (draws over half, one score over 60%, agreement under 80% or 50%); the card's peak memory of every task (OLMo-2-7B already uses
  the fallback).
- **The one-at-a-time check of rv38's pilot is not repeated:** the scorer is rv38's byte for byte; the scorer anchors at 1e-6, the
  full pass and the three readings check the path, and it would cost about 0.3-0.4 GPU-hours.
- When the verdict is "stop", the round stops before batch 1 and the owner gets one report.

### Batches
Each run is read for: candidate mass at least 0.5 (0.5-0.9 reported; under 0.5 the version is dropped); rows complete; record slots; the
loss rule (a failure makes the run missing; the analysis uses the seeds present); answers (98% well formed, at most 2% of another form)
as flags. Batch 1 only: the first 40 rows of every test equal the pilot's rows of the same adapter (at most 1e-6; at most 1e-3 is
"environment", recorded; more stops the round, a scoring-path fault). The batch reader computes no accuracy, no names gain,
no I and no SM. Each batch is read and backed up before the next.

### Stop, retry, one pass, backups, watching
- **Retry** (second review B2): a technical failure only, decided without reading any answer or probability, at most once per task,
  same code and card model, if the guard allows, through `submit_rv46.sh retry STAGE TAG TASK`. The retry keeps every output that
  passes the reader's check and whose record names the same kind, code, adapter, training file, prompts, seed and stage (rv38's
  behaviour), and does only the missing work. A time-out is retried at 1.3 x the limit it ran out at + 0:10:00, rounded up to the minute
  (its measured time is at least that limit; read_rv46.py retry-limit), written once by the coordinator as the task's one line in
  logs/rv46/retry_rv46.tsv (the guard refuses a malformed or doubled line); otherwise at the original limit. The job counts every start
  of a task and refuses a third (a second retry): the task is then missing.
- **One pass:** no model, setting, test match, margin or line of the analysis changes after the pilot starts, apart from a stamped
  amendment under rv38's rule (format-level facts only).
- **Backups:** after each stage, outputs, adapters, logs, code and the job list to Drive (backup_rv46.sh), md5 equal on both sides.
- **Watching:** the coordinator's own stall watch, checks at most every 2 minutes, ending when no pr-rv46- job is listed.

## Budget, guard and release rule
### Price (GPU-hours; rv38's measured A5000 times x 1.10 for the line; rerun/rv46/price_rv46.py, output rerun/rv46/dry/price_rv46.json)
| Stage | Tasks | Best estimate |
|---|---|---|
| Pilot: 4 training tasks (l3i 0.50, mn 0.62, q7i 0.41, o7i 0.38), 2 scorer anchors (0.16, 0.19), training anchor (0.14) | 7 | 2.40 |
| Batch 1: seed 42, scoring only | 4 | 4.00 |
| Batch 2: seed 43 | 4 | 4.53 |
| Batch 3: seed 44 | 4 | 4.53 |
| **Round** | 19 | **15.47** |
| No-line stage (optional, after batch 3) | 2 | 0.92 |

- **Ceiling:** rv38's worst-to-measured ratio (1.23) gives 19.03; with one retry of Mistral-Nemo's batch-2 task, 21.0, so the release
  rule would then cut a control seed. A pilot code fault costs a re-pilot (2.40), out of the 20.
- **Best possible and the gap.** Every stage runs all its tasks at once. RTX Pro 6000 cards would cost about 2.5 times less but have
  waited a day and the scorer was never checked there; the tested A5000 path is used.
### Time limits (hh:mm:ss; read back from squeue after each submission)
- **Pilot, fixed** (1.3 x the estimate from rv38's logs + 0:10:00, rounded up; review M5): l3i 0:50:00, mn 1:00:00, q7i and o7i
  0:45:00; scorer anchors l3i 0:25:00, mn 0:30:00; training anchor 0:25:00. Held at submission: 4.67 GPU-hours.
- **Batches and the no-line stage:** read_rv46.py reprice restates each task from the stage before (scorer rate, load, answers,
  training and staging from the logs), 1.3 x the restated time + 0:10:00, rounded up to the minute, at least 0:20:00, written to
  logs/rv46/limits_rv46.tsv (never over existing lines). Tested on hand-worked logs.
### The guard (rerun/rv46/budget_rv46.py; from rv43's)
- Before every submission, from the cluster's own accounting, squeue first, then sacct: rv46 used + held at full limits + new <= 20;
  every "pr-" GPU job used + held (any round, since Dec 7) + the shared ledger's reservations + rv45's football share 0.953 + new <= 80.
  rv47's "fin-rv47-" jobs, rv45's and rv40's "fin-" jobs, stub and CPU jobs count zero (review M2; the self-test proves it, and that the
  shared guard's round_of() returns None for them). The football figure used at the stamp is the guard's own --status printout.
### Release rule and cut order (review M1)
- Before each batch: used + held + the batches left at their restated prices, the last of them counted at the larger of its restated
  limits and 1.3 x its price + 0:10:00 per task, must fit both sums. At the estimates before batch 1: 2.40 + 4.00 + 4.53 + 6.57 = 17.51
  of 20: RELEASE ALL (holding every batch at full limits instead would give 21.45 and cut a control seed).
- **Cut order:** OLMo-2-7B's seed 44, then Qwen2.5-7B's seed 44. Knowing models' seeds are never cut. If still over: NOT RELEASED FOR
  BUDGET and one report to the owner. The release waits while any pr-rv46- job is listed.

## Code and data (md5 of every file; filled Mon Dec 14, 2026, from 3:21 am ET, from the files as they are after the cluster dry run; regenerated by make_pins_rv46.sh; draft 2 values in notes/run_rv46.md section 6)
Checked when filled: the laptop's 47 rv46 files equal their lines in the pin list (47 of 47); on the cluster, `md5sum -c` of the pin list
gave 59 of 59 OK after the draft-3 copy (the 12 files outside rv46 included).
- **Laptop copies:** rerun/rv46/ (on the cluster code/rv46/), 26 files, md5 of each:
  answers_cpu_rv46.py 668ba000405f4f03d1c41043aa8774eb (draft 3); limitcheck_rv46.sbatch 6ded242fe81f2dd22b73470e1713e7dc (draft 2);
  dc_rv46.py 12df902ad3f56c18ca3ba51bb430e8ed; fm_models.py 15659889c0cb06c37c37859f09eccec0 (football-market's models.py);
  make_league_sft.py cfa01dd2c85060d0331a5962142a9f7d (the paper's); make_rv46_pilot_prompts.py d624b5277e345e5274b6f09f5a14783b;
  make_rv46_data.py 20ea77be0445bdd2d54e752614613c68; identity_rv46.py f4392c871b63fdd143e27fea5a9f3603;
  rv38_forms.py dd1d0a815e2a4426ad02d4803380c1e9 (rv38's); form_probs_a1.py c944aa0a83fd9476c94d46bc81dd0ba1 (rv38's);
  fp_mem_rv46.py 69d58c2fe42a8c906a21e3d1ab0f6635; rv46_job.sbatch a2122b84575c3eb5c511759f9f570df1;
  submit_rv46.sh d4eeb660dd21ffecb51a96017385091d; budget_rv46.py 36d93d7f829739225ef4c3ff17ff022e;
  read_rv46.py 80376531f57f2b5479eb5b9cb049929e; stub_rv46.py 647c7a58dc4a0580a50ceff20f671275;
  backup_rv46.sh c12097aa4c82c989a0b54109c7b5f891; tokcheck_rv46.py 1296cd69b48273c25563306d8f4ad652;
  cpu_real_rv46.py 3ab65e42b24640b5030f02d50b02012a; cpu_rv46.sbatch 53a26bc14f1260133eae099aa26878c9;
  dry_run_rv46.sh 8a46f2ec7224c9896dad477f4e191414; anchor_cards_rv46.tsv ecd3cfef672a68d7e1ce602384cf1c75 (rv38's);
  price_rv46.py 89493cab4fcbfe821cf922c813f54dfc; power_rv46.py 1ee308acb04a3131aad4eb5ada0fc977;
  make_pins_rv46.sh 0c094fbbeeea9928b1e3d33c5523eb6b; laptop_tests_rv46.sh 05eaa983555ffc56a043e75adc686b04.
- **analysis/rv46_s.py: md5 9ee7fb72ea90028cb79623e1242beaf4** (unchanged since draft 2; draft 3 changed no analysis code). It imports
  unchanged analysis/rv38_s.py aa0c799dc69bef749fa0f02ed3a7647b, rv12_s.py edadc3a33e0f3d388d4c76bfb74071f7, r13_s.py
  48c8bd1122b1c23db2aba4b1ff915ca9 (checked at import; equal on the laptop when filled). The registered run md5-checks every rv46 file it
  reads against the md5 list of the Drive backup (--rv46-md5), as it checks rv38's.
- **Data** (rerun/rv46/data/; on the cluster data/prompts_rv46 and data/pilot_rv46): MD5SUMS of prompts_rv46, md5 of the list itself
  **bb852069cb37348b9146d4e68f5bf36e** (unchanged since the draft-2 rebuild; the cluster's copy passed it with 0 failures, and the
  binding cluster build, job 14234244, found the pilot files equal to the laptop's); pilot26.jsonl 5552bca25537f1652620df3f97ca4238,
  pilot24.jsonl 8b8de17f89a4e5a2d53636c3e4f24f7e. Each data file's own md5 (18 in prompts_rv46, among them dc_rv46.json
  1f6bf36d15f4d3a4939298087f7df3ac, and 3 in pilot_rv46) is in MD5SUMS and in the pin list. The price and power outputs quoted above:
  rerun/rv46/dry/price_rv46.json 62ae8aa27d59531f7594db7b35c1ae0a, rerun/rv46/dry/power_rv46.json 4ecb1048e484acaca36d5c35165a6a3d.
- **Inputs:** rv38's train_SR e28e545be90351aea5335a58f98f540d, eval_SR bd1a2d0e4e3faa31d86ed309ace6a6d0; rv32's test_all19
  f09079d5793a7f5f2773f8cfb1bf6655, test_all19_mask 475ad151d248dfb104f4dafd34bcdcbc, test_all25 3c95856d02526400cedc0cd0711eac96,
  test_all25_mask a2bb39617607ef2afe3f84e7dddbbae2; the study code train_adapter.py a0df64506cc6f1cc324b0ad097b87cf4, eval_adapter.py
  de9a3ae29ff893004ef8535d87f02ad9, eval_one_start.py 96bc1635ae11cada547e53e9a9930f3b, result_probs.py
  f4b5ba5df4c84e3969b9768145348a2a, r9g_grid.py fb35af387104aac286e8b29a8ec6d383; the shared guard budget_dec7.py
  d47a47cc5426f024797e85148a68f34f (all checked on the cluster with the pin list).
- **The pin list:** rerun/rv46/PINNED_MD5_rv46.txt (code/rv46/ on the cluster), 59 lines: **md5 a3ddb06b689c0f35520a19d472f61d29**.

## Changes from the design (review item -> change)
| Item | Change | Where |
|---|---|---|
| B1 | H3 needs both ends inside +-margin; a lower end below -margin reads "inconclusive: the reference moved"; the placebo is each control's I(hidden); held stands under a fired placebo only if knowing minus that control also meets the rule; knowing minus the mean control and the three references' spread reported; "exact twin" struck; the two stand-ins (rv17's hidden offset in every model; a shared season error of Dixon-Coles) are dry-run scenarios that do not read "held" | H3; rv46_s.py analyse, scenarios c and d |
| B2 | S read per knowing model; the counted cells use the models that pass; one passing model's own cells are counted; the gap rule stated as operative and as a point rule with its error rates | S; rv46_s.py skill, analyse |
| M1 | rv38's release rule (the last batch at its held limits): 17.51 at the estimates | Release rule; budget_rv46.py release, self-test |
| M2 | rv47's jobs ("fin-rv47-") never counted, proved in the self-test and against fake sacct; "used" from the guard's --status at the stamp | The guard |
| M3 | Training anchor (rv38's l3i SR seed 42 retrained without the line, 0.02); scorer anchors with rv38's tolerances; the 8-answer reproduction per model | Pilot; rv46_job.sbatch tasks trainanchor, scoreanchor |
| M4 | The 8 longest prompts of each test scored at the pilot; the card's peak logged; OLMo's gate at 23,500 MiB; the fallback fp_mem_rv46.py, which changes no value; batch 1's first 40 rows must equal the pilot's | Pilot, Batches; fp_mem_rv46.py; read_rv46.py |
| M5 | Explicit limits by the house formula (larger than the review's 0:40:00 and 0:55:00, because the pilot now also scores 260 matches); a time-out retried at 1.3 x its measured rate | Time limits |
| M6 | H2 net of the controls' mean NG; "only reaches or inconclusive" stated; the effect of interest set by the measured power | H2, Power |
| M7 | The pilot set built by the paper's builder after byte-for-byte rebuilds; 260 matches; the gate's error rates stated. Deviation: 2024-25 matches that other arms trained on are used (none is in any test file) | The pilot's after-cutoff set |
| M8 | One setting for every season; the 2019-20 reproduction is the gate (passed), 2025-26 descriptive (also reproduced) | The skill signal; make_rv46_data.py |
| M9 | "expected goals: home x.xx, away y.yy"; whole percents summing to 100; unrounded probabilities in the analysis | The line |
| M10 | H4 predictable, its scope sentence; copy index; C for the controls and the twin; the optional no-line stage (0.92 GPU-hours, after batch 3, never costing a seed) | H4; Stages |
| M11 | dNG on raw points over rv38's pooled full-recall scale | Q5 |
| Minor: constant forecast | Stated as an oracle; the previous season's shares reported | Measures; builder manifest |
| Minor: edge restated | From the builder's Dixon-Coles on all 380 (3.15 and 1.75) | What is already known |
| Minor: data | Counts per tier and season printed; every match gets a line; promoted clubs' forecasts counted (360 with a prior; 7 with a club unseen in the window); API-Football dates checked against every prompt's date | make_rv46_data.py manifest |
| Minor: nodes | fitz-33 and -34 excluded for every model | rv46_job.sbatch |
| Minor: Holm, SRg | Holm's two pooled cells named; RPS from G | Measures |
| Minor: answer table | Read at the pilot | Pilot gates |
| Minor: signal-use distance | Mean total variation of G from Dixon-Coles; rv38's stored seed-42 rows as the comparison | Pilot gates |
| Minor: plumbing check | Dixon-Coles's names gain exactly 0 plus a copier scenario and B1's stand-ins | rv46_s.py self-test |
| Minor: soft check | --soft-check on the final tree with outcomes masked; every guard raises | rv46_s.py |
| Minor: pilot price | Measured 2.40, not 1.2; a re-pilot costs 2.40 out of the 20 | Price |
| Minor: betting returns | Not included at draft 1: they read per-match odds, beyond "summary comparisons" (added at draft 2 as a reported line; its reading of the odds settled at draft 3 under the existing odds data rule, Decisions item 4) | Open questions |
| Found by tests: S | E's 95% interval reported, not read (its half-width is about 2.4 points; not even Dixon-Coles could pass) | S |
| Found by tests: determinism | The relegated clubs' prior averaged in sorted order (set order changed the last bits between processes) | dc_rv46.py change 5 |
| Found by tests: H3 failed | Rule 1 needs knowing minus each fired control above 0 too | H3 |
| Found by power: H3 | The precision rule fires; the owner is told; margins unchanged | Power, Open questions |
| Design choice | rv38's one-at-a-time check not repeated at the pilot (reason under Pilot gates) | Pilot gates |

## Changes at draft 3 (the cluster's free dry run, Dec 14, 12:08-1:58 am ET; notes/run_rv46.md section 7)
| Finding | Change | Where |
|---|---|---|
| The binding build refused: rv43's saved tests are not in the Nov 24 archive (they live with the later rounds) | A saved test is looked up in the archive, then in the named later-round folder of the same name; the binding inputs are listed folder by folder (football rounds, superseded copies included; finance rounds and this round excluded); this round's own folder is refused | make_rv46_pilot_prompts.py; cpu_rv46.sbatch MODE=build |
| The answer codes have no CPU path (.to("cuda")) | answers_cpu_rv46.py runs them unchanged with "cuda" mapped to the CPU; the pilot's 40-row answers stay the first test on the card | cpu_rv46.sbatch MODE=answers |
| Mistral-Nemo's CPU check: Spearman 0.865-0.932 against rv38's stored rows (the bar 0.9), the 7-8B models 0.966-0.990 | Part B compared an unquantized float32 base with the 4-bit NF4 base the adapter was trained on and its rows were scored on; it now loads the registered SR load (NF4, float32 compute). The bar stays 0.9. The 36 score lines' Spearman and the largest log-probability difference are reported | cpu_real_rv46.py (--parts B for the rerun) |
| The line's length | Measured: 42-47 tokens (the design said 25-30); prompts grow from 184-216 to 226-263 tokens; the batches are re-priced from the pilot's logs | Price |
| The re-price refused a log whose JOB SECONDS line read 0 (laptop suite, draft 3) | It requires the line, not a positive value | read_rv46.py |
| Mistral-Nemo's "incorrect regex pattern" warning | Not a change: fix_mistral_regex=True changes 0 of 1,744 texts and 0 of 108 candidate lines (token check), and rv38's Mistral-Nemo jobs, in the same environment, printed the same warning and were registered with the default | Models |

## Changes at draft 2 (second review, notes/review2_rv46_dec13.md -> change)
| Item | Change | Where |
|---|---|---|
| B1 | "the reference moved" only with evidence of a shift (a 95% interval below 0, or a fired control in the same direction); otherwise plain "inconclusive" with its 90% interval and the registered sentence; a self-test of ten no-memory, no-shift draws with per-match leans: 10 of 10 "inconclusive", 0 "moved" | H3 rule 3; rv46_s.py analyse; self-test |
| B2 | A retry keeps checked outputs with a matching record and does only the missing work; one retry-limit line per task in logs/rv46/retry_rv46.tsv, checked by the guard; the job counts starts and refuses a second retry; submit_rv46.sh retry; the dry run's retry drill (killed after the rows; an answer process dead; retries on kept files; a second retry, a retry line for a task never started, malformed and doubled lines refused) | Stop rules; rv46_job.sbatch, budget_rv46.py, submit_rv46.sh, read_rv46.py, dry_run_rv46.sh |
| M1 | The +0.75 bar kept; the gain over the no-line twin reported beside S; "about as good as a statistical model" only if the gap's 90% upper end is at most +0.75 | S; What the paper says; rv46_s.py skill |
| M2 | H4 fails only when C's 95% interval lies above 0.5; an S crossing is reported (self-test scenario m: the crossing reads "inconclusive") | H4; rv46_s.py |
| M3 | The selection stated; a pass within one standard error of the bar flagged; beside a split, H3 and H4 over both knowing models reported | S; rv46_s.py reported |
| M4 | Answer-format rules are flags; every fault has a class and the reader prints one verdict; a mass fault drops a version; only scoring-path faults stop the round | Pilot gates, Batches; read_rv46.py |
| M5 | "o7i" in the memory-fallback file before the pilot; an out-of-memory failure retried once, then OLMo-2-7B a missing control | Stages; dry run; read_rv46.py --missing |
| M6 | One knowing model failing a pilot skill gate runs on, reported and not counted; both: the round stops | S, Pilot gates; read_rv46.py verdict; rv46_s.py --not-counted |
| Minor: times | Clock times in the header and the run log | Header |
| Minor: anonymity | The node names moved to the job script and the run log | Card |
| Minor: tally | "held, nothing shown to remove" listed apart from "held" | H3 |
| Minor: off-grid mass | Stated | Measures |
| Minor: rv46's md5 | The registered run checks every rv46 file against the backup's md5 list | Code and data; rv46_s.py --rv46-md5 |
| Minor: early-skill gate | Stated that it screens little alone; 2026-27 alone reported | Power; read_rv46.py |
| Minor: H3 failed sentence | Says nothing about why memory is left | What the paper says |
| Minor: training anchor | Llama-3-8B only; Mistral-Nemo anchored by its scorer anchor and reproduction | Stages |
| Minor: reproduction | The coordinator decides rv38's environment rule from the job log before batch 1 | Stages, Pilot gates |
| Minor: token counts | Recorded from the cluster token check (run log steps) | notes/run_rv46.md |
| Open question 4 | The betting line, reported, stake rule fixed now (its reading of per-match odds settled by the coordinator at draft 3 under the existing odds data rule, Decisions item 4) | Reported, not counted; rv46_s.py betting |
| Cluster finding | No cluster Python has numpy, scipy and pandas together: the cluster build checks the pilot files and the copied data; the Dixon-Coles fit stays the laptop's (pinned) | notes/run_rv46.md; cpu_rv46.sbatch |

## Open before the stamp (none may stay open)
State as of Mon Dec 14, 2026, 3:23 am ET (clock): items 1-6 done (5 and 6 by the coordinator, files outside this round's own).
1. Done at draft 2: the second independent review (notes/review2_rv46_dec13.md), every blocking and major item fixed (table below).
2. Done: the coordinator told the owner of the H3 precision report (design rule; H3 "will most likely come out 'can't tell'") and of the
   coordinator's decisions of Dec 13 (about 11:45 pm ET, below). The betting line's reading of per-match odds needs no answer from the
   owner: the coordinator settled it under the existing data rule (Dec 14, 2:13 am ET; Decisions item 4).
3. Done: every cluster step of the free dry run passed, in the order in notes/run_rv46.md (section 5's steps 1-3 on Dec 14,
   12:00-12:08 am ET; steps 4-9 on the draft-3 code, 2:12 to about 3:15 am ET, CPU jobs 14234244-14234253, counted zero; the
   tokenizer checks, Part A of the real-model check and the limit checks passed at 12:08-1:58 am ET on files draft 3 did not change;
   step 10's backup verified, md5 8bd78ed15b5671ae83c96979af3fe825, 88 files; notes/run_rv46.md section 8). The md5 lines under "Code
   and data" are filled.
4. Done: the football figure is **47.012 of 80 GPU-hours** (rv46 0.000 of 20), the guard's --status printout at step 3 (Dec 14,
   12:00-12:08 am ET). Since then rv46 ran only CPU jobs (pr-rv46stub-*, counted zero). If any "pr-" GPU job of another round runs
   before the stamp, the coordinator reads --status again and writes the new figure here before stamping.
5. Done (the coordinator, Dec 14, 3:23 am ET): the exclusion lists (analysis/hidden_names.py, analysis/rv9_s.py) include rv46, as
   rv43 did, before any copy; hidden_names.answer_files() counts 789 / 727 before and after (unchanged).
6. Done (the coordinator, Dec 14, 3:23 am ET): RUN_STATE.md and PLAN.md say where this round stands (draft 3 passed every free
   check; the stamp next).

## Decisions on draft 1's open questions (coordinator, Sun Dec 13, 2026, received about 11:45 pm ET; the second review's answers)
1. **H3's power:** keep H3 with its fixed margins and the label fix (B1); the "inconclusive" sentence with the 90% upper end is
   registered; the power section says plainly that "held" needs the forecasters within about 0.4 of the twin's distance.
2. **S without E's interval:** agreed (second review); what S lets the paper claim is limited by the wording rule (M1).
3. **2024-25 pilot matches:** acceptable (second review), on condition that the binding cluster build confirms none is in any round's
   test file and records the training and probe counts; the gate on 2026-27's 80 alone is reported. The condition is met (binding build
   14234244, Dec 14): none of the other 180 is in any round's test file; 178 are in other rounds' training or evaluation files and 118
   in other files (probes, audits).
4. **1X2 betting return:** added as a reported, uncounted line with the stake rule fixed above. Settled by the coordinator (Dec 14,
   2:13 am ET): odds are read inside the analysis only, never in a prompt, and only summary numbers are written, as for the paper's
   bookmaker baseline since Oct 25 (rerun/external/football_data_couk/README.md); draft 1 had listed it as needing the owner's yes.
