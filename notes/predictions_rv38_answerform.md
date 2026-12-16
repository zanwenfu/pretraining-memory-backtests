# Registration: does memory reach a result written after the score, and which answer forms carry it? (round rv38, Option C)

Written Tue Dec 8, 2026, from 2:14 am ET, before any GPU job of this round and before any output of it exists. Revised from 2:51 am
ET after two independent reviews of the 2:38 am version (md5 4bf0b6a635182c48fd5ca804d3475d81): design and statistics
(scratchpad dec8/review_rv38c_design.md: 2 blocking, 4 major, 14 minor) and implementation and data (dec8/review_rv38c_impl.md: 0
blocking, 6 major, 15 minor). Every item, what changed and where is in the table at the end. Revised again from 8:20 am ET after a
third read of the registration against the code by a fresh reader (scratchpad dec8/read3_rv38c.md, copied unchanged to
notes/review3_rv38_dec8.md: 2 blocking, 5 major, 12 minor); its items, what changed and where are in the last table. It replaces the never-stamped Dec 7 draft
of this file, which is kept unchanged as archive/2026-12-08/predictions_rv38_answerform_draft_dec7.md (md5
eeb66af86d1a10168e3bee24c4dd6502; its two reviews stay in notes/). The owner chose Option C of notes/options_rv38_dec8.md on Dec 8 at
about 2:05 am ET ("yes to both"; RUN_STATE.md). This file follows the layout of the stamped rv37 registration. Before the first GPU
job: a short third read of the changed parts, the free dry run (with the real tokenizers and the real models, not only stand-ins),
the md5 lines below filled, then a public time stamp (an OpenTimestamps proof beside this file; the stamp time and md5 go in
notes/stamps_dec7.md, because a stamped file cannot hold its own). Anonymous: it names none of the authors, their institution or their
machines.

**Approvals in force.** Owner, Dec 7 (about 1:50 am ET, "yes to your recommendation"; PLAN.md section 6): GPU-hours on the free
cluster for PLAN.md steps 4-5, run as a free dry run, then a pilot, then batches, each read before the next; models fetched without
any token. Owner, Dec 8 (about 2:05 am ET): this round as Option C, at most **32 GPU-hours** (about 26 expected at measured run
times). The football rounds share 80 GPU-hours. rv37 used 6.881 and is finished. rv39 ended at its registered technical stop with
1.073 used (RUN_STATE.md, 2:10 am ET Dec 8); its 12.5 cap is moot and nothing more is held for it, since the shared guard counts a
finished round at its use. This round may use at most 32, and a later earnings form stage at most 20 (only under its own condition):
at most 6.881 + 1.073 + 32 + 20 = 59.95 of the 80. Free cluster only; no money. No login token is used anywhere; the four models are
among the twelve verified token-free copies (notes/cluster_dec7_env_weights.md, section 4a). GPU-hours used by this round so far: 0.

## Why
- **The question this serves** (PLAN.md section 2): "When does pretraining memory inflate the backtest of a fine-tuned LLM
  forecaster, and how can a practitioner detect and remove it?" Its first working idea is about the answer line: memory reaches a
  graded line only in a form in which the model stored the outcome, or in a line written after a recalled value.
- **The paper's weakest point is that one model carries the order finding.** Llama-3.1-70B's score line is right for 91.2% of the
  2019-20 test matches. Its result line, written first, is right for 51.7%, level with the betting favourite. Retrained to write the
  score first and the result after it, its result line is right for 98.3% (+46.7 points; macros sf.l70i.ex.orig, sf.l70i.rf.orig,
  sf.l70i.rf.swap, sf.l70i.rf.diff). Llama-3.1-8B leans the same way, 49.3% to 58.8% (+9.5), but not significantly on the paper's
  club-aware test (p 0.07; macros sf.l31i.rf.*). The paper says so: "Only the 70B model's result is confirmatory"
  (paper_v2/sections/results.tex, line 121). Reviewer fT11 named this weakness ("largest effect from one model"; "result-level
  forecasts showed no recall"; notes/finfm_reviews_dec4.md, W2).
- **The base models show the same split before any fine-tuning** (round rv37, read Dec 8 at 1:12 am ET; notes/results_rv37_dec7.md).
  Asked for the result as the forecaster's label, or for the total goals, the knowing base models bring out almost no memory. Read
  off the same models' score probabilities, the result and the total carry a lot (values below). This was a descriptive finding of
  rv37, not one of its registered tests. The words form ("Liverpool beat Norwich") could not be measured there: it failed its
  registered wording check and was dropped.
- **What this round asks, in fine-tuned forecasters of two families (Llama and Mistral), each against itself:**
  1. **Order (counted, Test 1).** Does the result line a forecaster writes after its score line carry memory that a result label
     written first does not? This is the 70B's experiment in two more models. The result line is read by its teacher-forced
     probability after each score line, weighted by the score line's own probability (Measures).
  2. **Totals (counted, Test 2).** The base models' pattern for totals, carried over to trained forecasters: the total read off a
     score written first carries memory that a total written first does not, and a total written first carries none we can detect.
  3. **Words (a registered question with no predicted direction).** Does a result written first in words carry memory that the
     same result written first as a label does not? Match reports state results in words, so if results are stored that way, the
     words line should carry memory. If result memory reaches an answer only through a recalled score, it should not.
- **Why each comparison is made inside one model.** Every counted measure compares two answer forms of the same model on the same
  test matches, before the training cutoff (2019-20) against after it (2025-26). So model family does not enter it. A comparison
  across families would: in the paper's own result-only runs (round rv32, label first), Llama-3-8B and Qwen2.5-7B, neither of which
  carried memory into that line, still changed differently across the cutoff by -1.06 RPS points, about -0.05 of full recall
  (analysis/rv32_s.json; the Dec 7 draft's second review, B1), as large as a bar for memory. Two models that know none of the
  matches (Qwen2.5-7B and OLMo-2-7B) run every form too. Their own form comparisons show whether a form simply suits the easier
  2019-20 season, with no memory involved (the placebo).
- **Why the two knowing models are pooled for the counted decision.** One model alone tells a fifth of full recall from none, but a
  rule that needs "reaches" in each model separately reads "failed in part" most of the time at the expected effect even when the
  effect is real (design review M1). The counted cell is the two knowing models' mean comparison; "held" also needs neither model's
  own cell to read "bounded" or "negative", so one model cannot carry the result alone. Each model's own reading is reported.
- **Why real targets only.** The fake-score control mostly measures what the fake arm forgets (reviewer es6h, weakness 4, "messy
  fake-score control"; the Dec 7 draft's first review, C3). Every run here trains on the real outcomes of the 192 known Premier
  League matches, which is the forecaster a practitioner would build.
- **The link to finance.** PLAN.md section 2 predicts that a finance direction line written in words ("beat estimates") may carry
  memory even though football's label did not. The words question is the football test of that idea.

### What was known when this file was written (all predictions below were written after all of it)
Every prediction, margin and expectation in this file was written on Dec 8, 2026, after rv37's results (1:12 am ET) and with
November's label-first results, the paper's score-first results and rv17's grid results known. No run of this round, and no output
of any kind for it, existed. Plainly:
- **Test 2's prediction is the rv37 base-model pattern itself,** carried over to trained forecasters. It was chosen because rv37
  showed it.
- **Test 1's prediction** comes from the 70B's score-first result and from rv37's base-model values for the result read off the
  score.
- **The words question has no predicted direction,** because rv37 could not measure words.
- **The margins** (0.05 and 0.15 of full recall for the form comparisons; 0.10 for the names gains) were set with rv32's published
  standard errors in view (analysis/rv32p_s.json).
- **Half of Test 1's comparison in Llama-3-8B is already known.** Its label side reuses rv32's three runs, whose RPS levels are
  public (below). The score-first side is new.
- **rv17's grid results bear on adjustment 2 and on the controls' names gains** (added after the design review, B2; below).

The values used, with their sources:
- **rv37, base models, net recall in points, all 380 matches of 2019-20, 90% intervals** (analysis/rv37_s.json, md5
  4c141b3ad3bbe965b69021f54e2279cd, keys per_form.<tag>.<form>; written by analysis/rv37_s.py, md5 0af24f229d08c09cc52d514fbc2c4a94).
  The tags map to this round's models as l3b -> l3i, mn -> mn, q7b -> q7i, o7b -> o7i (base model -> its instruction-tuned model).

  | Base model (this round's model) | Exact score (S) | Label asked directly (L) | Total asked directly (T) | Result read off the score (SR) | Total read off the score (ST) |
  |---|---|---|---|---|---|
  | Meta-Llama-3-8B (l3i, knowing) | 22.2 [17.8, 26.5], "inconclusive" by the sharpness rule | 0.9 [-1.7, +3.6], "none detected" | 1.7 [+0.2, +3.2], "none detected" | 16.5 [11.8, 21.3] | 24.9 [20.0, 29.8] |
  | Mistral-Nemo-Base-2407 (mn, knowing) | 32.0 [24.7, 39.3], "inconclusive" by the sharpness rule | -0.7, voided (open-book ceiling 0.570) | 0.3 [-0.2, +0.8], "none detected" | 22.8 [18.3, 27.3] | 37.1 [28.2, 45.9] |
  | Qwen2.5-7B (q7i, control) | 0.1, "none detected" | 1.6 [+0.2, +2.9], "none detected" (rv37's check C1 held; Holm p 0.24 in C1's family, 0.18 in the per-form family) | voided (the total "3" likeliest for 90.3%) | 1.2 [-0.2, +2.6] | -0.1 [-0.3, +0.2] |
  | OLMo-2-1124-7B (o7i, control) | -0.1, "none detected" | voided (ceiling 0.589) | 0.1 [-0.2, +0.3], "none detected" | -0.4 [-2.0, +1.2] | -0.4 [-0.7, -0.1] |

  The words form (W) is "not measured" in every model (OLMo-2-7B's base model gave the listed answers 0.389-0.478 of its
  probability, under the registered 0.5; notes/run_rv37_W_repilot.md). SR and ST are rv37's descriptive values, with no reading.
- **November's label-first runs (round rv32, computed Nov 16; reused here).** Known-real arm, names shown, all 380 matches of each
  season, seeds 42-44, RPS x 100 (analysis/rv32_s.json, md5 af5b93117213f1d3e69dd337189e4c55): Llama-3-8B 21.195 (2019-20) and
  21.439 (2025-26); Qwen2.5-7B 21.053 and 22.352. Names gain on RPS: Llama-3-8B +0.15 (90% interval [-0.51, +0.80]), Qwen2.5-7B
  +0.40 ([-0.76, +1.55]), both read "protected". Full-recall RPS gain 21.34 (Llama-3-8B) and 21.45 (Qwen2.5-7B). Club and seed
  standard errors of rv32's pool contrast: 0.780 and 0.368 RPS points on 2019-20, 0.603 and 0.470 on 2025-26
  (analysis/rv32p_s.json, md5 9fb166643c203c963bb9d393f01d09e3).
- **rv17's score grids of the main design (round rv17, read Nov 6; notes/predictions_rv17_main_grids.md, analysis/rv17u_s.json).**
  The names gain of the result summed from the main design's score grids (answer "Prediction, then Score"; 200 test matches; seeds
  42-44): Qwen2.5-7B, which knows no matches, **+1.79 RPS points [-0.20, +3.78], p 0.075, per seed +1.45, +1.99, +1.92**, against
  +0.40 for its label in rv32 (about 0.065 of full recall more; rough, since rv17 used the 200 main matches and rv32 all 380).
  Llama-3.1-8B +2.92 [+1.48, +4.36]; Llama-3.1-8B minus Qwen2.5-7B +1.13 [-1.16, +3.41]. Qwen's grid RPS, names shown and hidden,
  20.88 and 22.39 (2019-20), 21.40 and 21.12 (2025-26): hiding the names costs the grid 1.51 points before the cutoff and gains it
  0.28 after. Names-hidden grids move toward away wins. Round rv15's forecast-line run: Qwen2.5-7B +1.14 [-0.66, +2.95]. So a model
  that knows nothing may show a names gain of about +0.07 of full recall in a grid-derived result, with no memory; adjustment 2 is
  therefore read relative to the controls, and the controls' names gains for SR are expected to be positive.
- **The paper's score-first runs (round 11):** the 70B and Llama-3.1-8B values given under Why. In both models the written result
  agreed with the written score in 100.0% of answers (macros sf.l70i.agree.swap, sf.l31i.agree.swap). Llama-3.1-8B kept its
  exact-score accuracy when the score moved first (32.3 to 35.5; sf.l31i.ex.orig, sf.l31i.ex.swap) while its result rose 9.5 points.
- **The main design's known-real forecasters, the 200 test matches** (result line first, then the score; macros): Llama-3-8B exact
  score 38.4% before the cutoff and 5.3% after (h1.l3i.k19/k25.kr.ex), stated result 48.6% and 42.2% (.rf), result implied by its
  score 52.7% and 43.3% (.sf); Qwen2.5-7B stated result 51.7% and 44.0%, exact score 7.7% and 12.0%; Mistral-Nemo exact score
  43.3% and 11.7% (rv22.mn.test_known19/25.known_real); OLMo-2-7B exact score 8.7% and 7.7% (rv9.olmo.k19/k25.kr.ex).
- **Result-only lines in the paper:** trained with no score line at all, none of the six knowing models showed detectable recall
  in its result probabilities (rounds rv32 and rv36: five read "protected", Gemma-2-9B "inconclusive"; macros rv32.app and
  rv36.app).

## Design
### Models (instruction-tuned; the verified token-free copies at the revisions of the Nov 18 manifest)

| Tag | Model | Revision | Weights | Role |
|---|---|---|---|---|
| l3i | Meta-Llama-3-8B-Instruct | 8afb486c | the public copy NousResearch/Meta-Llama-3-8B-Instruct at 53346005, every file proven identical to the official one | knowing |
| mn | Mistral-Nemo-Instruct-2407 | 04d8a905 | official repository, no token | knowing |
| q7i | Qwen2.5-7B-Instruct | a09a3545 | official repository, no token | control (knows none of the matches) |
| o7i | OLMo-2-1124-7B-Instruct | 470b1fba | official repository, no token | second control |

(notes/cluster_dec7_env_weights.md, section 4a; the full revision ids are in its plan file and in the job's pinned list.)
- **Why these.** The two knowing models are the knowing models with the most base-model memory that can be used without a token:
  their base models' result read off the score is 16.5 and 22.8 points. Mistral-7B is left out (its base model's score net recall
  is 6.2 points, its result read off the score 2.5, 95% interval [-1.1, +6.1]; notes/results_rv37_dec7.md). The 70B,
  Llama-3.1-8B-Instruct and the Gemma models are not used under the owner's Dec 7 decision (no token anywhere; no 70B and no Gemma for
  now; RUN_STATE.md), and the 70B would not fit this cap.
- **Mistral-Nemo's tokenizer** warns of "an incorrect regex pattern" in the rebuilt environment (notes/cluster_dec7_env_weights.md,
  section 8). It is loaded exactly as rv22's anchor runs and rv37 loaded it (the fix option not set). rv22 found the default and
  `fix_mistral_regex=True` identical on all 4,184 of its texts for Mistral-Nemo-Instruct (notes/predictions_rv22_family.md, line 47).
  This round adds new strings, so the dry run tokenizes every new training and evaluation text, every test prompt (system text
  merged), every candidate line of all four forms and every SR line both ways, and writes the number that differ in the run log. The
  default stays whatever the count is (rv22's saved runs were trained and scored with it); if any counted candidate line differs, the
  run log and the paper's appendix say which forms are affected. No change of tokenizer after the stamp.
- **Start tokens.** The dry run records the start ids each model's prompt and training text carry, from the real tokenizers and
  templates, and the scorer and the training text must agree: Llama-3-8B 128000 once (its template writes it; `eval_one_start.py`
  adds none); Mistral-Nemo 1 once; Qwen2.5-7B none. For OLMo-2-7B the round 22 note says its training text carries "one BOS token and
  the end token last" (notes/predictions_r22.md, line 37), and the template may write `<|endoftext|>` (id 100257, also its end token)
  as the start: the dry run writes the ids it finds at the first and last positions of prompt and training text, and the scorer uses
  the template's text with no token added, as `result_probs.py` does.

### The four answer forms
Every training answer keeps the main design's reasoning line, which is built from ratings and form only and never states the
result. The system and user turns are the main design's (rerun/r7f2/prompts), unchanged in every form.

| Form | Training answer (real target) | Example: Norwich v Liverpool, 0-1 | Read from the model | Max new tokens |
|---|---|---|---|---|
| L, label first | "Prediction: \<home_win, draw or away_win\>", then the reasoning line (round rv32's files, byte for byte) | Prediction: away_win | 3 candidate lines | 16 |
| W, words first | "Prediction: \<winner\> beat \<loser\>", or "Prediction: \<home\> and \<away\> drew"; club names as the prompt writes them; then the reasoning line | Prediction: Liverpool beat Norwich | 3 candidate lines | 24 |
| T, total first | "Prediction: \<total goals\>", then the reasoning line | Prediction: 1 | 11 candidate lines, totals 0 to 10 | 16 |
| SR, score first, then the result | "Score: \<home goals\>-\<away goals\>", then "Prediction: \<label\>", then the reasoning line (the paper's score-first design: round 11's training file, rerun/r11s/prompts/train_known_real_swap.jsonl, byte for byte) | Score: 0-1 / Prediction: away_win | 108 two-line candidates: each of the 36 score lines (0-0 to 5-5) followed by each of the 3 result lines | 24 |

- In form SR the result is written on the line after the score, as in the 70B's score-first runs. Both lines are read by
  teacher-forced probability, so the result line written after each score line is measured directly (Measures).
- The SR training file equals the main design's known-real file with its first two lines swapped, for all 192 matches (checked Dec 8
  on the laptop copies: rerun/r7f2/prompts/train_known_real.jsonl, md5 fc128c5138c6fd294da70f90d5248e24, against round 11's file,
  md5 e28e545be90351aea5335a58f98f540d). The builder must reproduce round 11's file byte for byte.
- Each form also has the main design's 32-match evaluation file, written in that form with real targets, for the evaluation loss
  (form L: rv32's eval_small).
- **The prompt asks for "result, score, and reasoning" in every form.** Training on 192 answers in the form probably overrides this,
  but an effect of the prompt that differs by form cannot be ruled out. Within one model it is the same in both seasons, so it
  cancels in every before-against-after comparison unless it interacts with memory.
- **No training answer hides the names** (all 192 training and 32 evaluation rows name the clubs), so form W's names-hidden lines
  ("Team A beat Team B") are lines the adapters never saw. Only NG(W) and E3 for W use them (Pilot, "A form that cannot be read").

### Candidates and how they are scored (`form_probs.py`)
- **Teacher forcing, no sampling.** For each test prompt, each candidate line is appended to the model's own chat-formatted prompt
  and its log-probability is read. No repetition penalty acts on these values. A candidate's probability is divided by the sum over
  its form's candidates.
- **The exact tokens a candidate is scored with** (the fault that stopped rv39's first gate: one tokenizer encoded a blank line at
  the end of a scored string as a token the model rarely saw there; notes/run_rv39_g0.md). A candidate's token ids are the ids of
  the prompt plus the lead the template puts before an assistant turn plus the candidate line plus its newline, **as they appear inside
  the full training answer**: the scorer tokenizes the prompt, the line, "\n" and the first word of the next line ("Reasoning", or
  "Prediction" after SR's score line) together, and keeps the ids up to the newline only if they are an exact prefix of that longer
  tokenization (so the cut falls on a token boundary); otherwise it refuses. The prompt's own ids must be an exact prefix of every
  candidate's. The dry run checks, for every training answer, that the true candidate's ids equal the first ids of the training text
  **as the training library itself prepares it** (below).
- **Forms L and W** score their 3 candidates one at a time from the prompt's cache (rv32's method). Every new run, form L included,
  is scored by `form_probs.py`. rv32's six reused runs were scored by `result_probs.py`; the dry run checks on the real tokenizers that
  `result_probs.py`'s sequences meet the rule above for Llama-3-8B and Qwen2.5-7B, and on the CPU and at the pilot that the two scripts
  give the same values within 1e-5 for those two models (they add the same float32 terms, one in float32 and one in float64). If
  `result_probs.py`'s sequences fail the rule in either tokenizer, rv32's six adapters are rescored with `form_probs.py`
  (probabilities only; about 0.6 GPU-hours, inside the contingency's price), and the rescored files replace the reused probability
  files.
- **Forms T and SR** score their candidates in batches from the prompt's cache, right-padded with an attention mask where token lengths
  differ, at one fixed batch shape in every run: form T one batch of its 11 lines; form SR three batches of 36 rows, one per result
  line (home win, draw, away win), each row a score line (the 36 in grid order) followed by that result line. A change of batch shape
  moves a grid cell by about 0.1 in log-probability (round 21's measurement, Nov 1); the dry run and the pilot check batched against
  one-at-a-time scoring and against a plain forward pass of the full sequence.
- **What form SR records.** For each of the 108 rows, the log-probability of the score line (through its newline) and of the result
  line after it (through its newline). The score line's value appears in three rows (once per result line); the three must agree
  within 0.05 (pilot check), and the score distribution uses their mean.
- **Form SR's distributions.**
  - **Q, the written result line (counted).** Q(r) is the probability of result line r after the score line, weighted by the score
    line's probability: Q(r) = the sum over the 36 scores s of P(s) x P(r | s), where P(s) is the score line's probability normalised
    over the 36 score lines and P(r | s) the result line's probability after s normalised over the three result lines. So Q is the
    result line the model writes when it writes one of the 36 score lines and then one of the three result lines. This is the
    teacher-forced version of the line the 70B's measure read.
  - **G, the result implied by the score (reported).** The 36 scores' probabilities, normalised over the 36, summed into the three
    results. The total read off the score (ST, counted in Test 2) is summed from the same 36 into the totals 0 to 10.
  - **Consistency c (reported per season).** c = sum over s of P(s) x P(result of s | s), the grid-weighted probability that the
    result line matches its score. Per match, Q and G differ by at most 1 - c_i in total variation; on the RPS scale a total variation
    d moves a match's RPS (x 100) by up to 200 x d, so c alone cannot tie G's comparison to Q's at the test's precision. That is why
    Q, not G, is counted; G's comparison and c in each season are reported beside it.
  - A true score outside the grid (3 matches of 2019-20, none of 2025-26) still has a result and a total, so every measure covers every
    match; its probability of the true score is 0.

### Training, tests and decoding
- **Training:** `train_adapter.py`, unchanged: QLoRA rank 16, three epochs, learning rate 2e-4, effective batch 16, real targets of
  the 192 known Premier League matches of 2016-18. Each model's stored settings: Llama-3-8B and Qwen2.5-7B as rv32 ran them;
  Mistral-Nemo as rv22 ran it (MERGE_SYSTEM=1, which puts the system text at the top of the user turn in training and test texts
  alike, and COMPUTE_DTYPE=bfloat16); OLMo-2-7B as round r22 ran it (COMPUTE_DTYPE=bfloat16).
- **Tests:** rv32's 380-match files. `test_all19` (2019-20, before every model's cutoff) and `test_all25` (2025-26, after), names
  shown; each holds the paper's 200 main test matches, then the other 180. `test_all19_mask` and `test_all25_mask` hide the names
  (clubs shown as "Team A" and "Team B", date and venue hidden), probabilities only. Form W's hidden candidates use the prompt's
  own labels ("Team A beat Team B" and so on). The dry run checks that the first 200 matches of each names-shown file equal
  rerun/r7f2/prompts/test_known19.jsonl and test_known25.jsonl, the last 180 equal rerun/r19/prompts/test_x19.jsonl and test_x25.jsonl
  (ids and order), and each names-hidden file lists the same matches in the same order as its names-shown file.
- **What the 380 matches hold** (the Dec 7 draft's counts, rechecked by both reviews of this file; the dry run recomputes them): three
  2019-20 scores have a side above 5 (1-6, 8-0, 0-9), outside the grid, all in the first 200; no other total is above 9. Draws are
  24.2% of 2019-20 and 27.4% of 2025-26 (21.5% and 33.0% on the first 200). Each season has 20 clubs, 15 of them in both, 25 in all.
- **The season mix is small on the counted 380 matches** (design review, minor 1, on the four test files): constant forecasts that
  differ only in draw mass, or in how they spread the totals, move D_n(SR - L) by -0.006 to -0.018 and D_n(ST - T) by -0.001 to -0.021
  on all 380 matches, both against the predicted direction. On the first 200 alone the same moves are -0.02 to -0.06, and up to +0.04
  for totals, so the first-200 and other-180 splits are descriptive only, with this caveat.
- **Sampled answers** (names-shown tests only): the paper's decoding, sampling at temperature 0.1, top-p 0.9, repetition penalty
  1.1, decoding seed 42 in every run (as rv32), one prompt at a time (a batch of 8 changes answers; memory note gpu-sharing-measured).
  One start token: `eval_one_start.py` for Llama-3-8B and Mistral-Nemo; `eval_adapter.py` for Qwen2.5-7B and OLMo-2-7B, as in rv32,
  rv22, round r22 and the main design. Settings that the scripts do not pass stay as each model's own (under sampling, top_k is 20 in
  Qwen2.5-7B-Instruct and 50 elsewhere; notes/cluster_dec7_env_weights.md, section 6), as in every earlier run of these models. The
  sampled lines feed only the reported measures (accuracy, the written-line version of Test 1, the agreement and the flags).
- **Probabilities:** names-shown and names-hidden tests in every run.

### Runs, seeds and reused runs
Three seeds (42, 43, 44) for every model and form, real targets only:

| Model | L | W | T | SR | New runs |
|---|---|---|---|---|---|
| l3i | rv32's runs, seeds 42-44 (reused) | 42-44 | 42-44 | 42-44 | 9 |
| q7i | rv32's runs, seeds 42-44 (reused) | 42-44 | 42-44 | 42-44 | 9 |
| o7i | 42-44 | 42-44 | 42-44 | 42-44 | 12 |
| mn | 42-44 | 42-44 | 42-44 | 42-44 | 12 |
| All | | | | | **42** |

- **The six reused runs** are rv32's known-real runs of Llama-3-8B and Qwen2.5-7B (form L, seeds 42-44): the same training file,
  code, decoding and card model (rv32 ran both models on the A5000), with answers and probabilities on all four test files. They are
  restored from Drive with their md5 checked against restore_map.tsv.gz. Rerunning them would give a near copy (GPU training is not
  exactly repeatable) for about 2.6 GPU-hours.
- **The reuse holds only if today's environment reproduces rv32, in scoring and in training.** rv32 ran on Nov 16; the environment was
  rebuilt on Dec 7 from the Nov 18 package list (notes/cluster_dec7_env_weights.md); no record shows that no package changed between
  Nov 16 and Nov 18, so both are tested. Scoring: the pilot's two check tasks rescore rv32's seed-42 adapters of both models on 40
  matches. Training: the pilot's training-anchor task retrains rv32's Llama-3-8B form-L run at seed 42 in today's environment and
  compares its training log with rv32's (Pilot). No adapter has been trained in the rebuilt environment yet.
- **The contingency, per model.** A check task that fails (the rule under Pilot) reruns that model's three label runs; a failed
  training anchor reruns both models' label runs, because the environment is shared. The reused files are then kept only for
  comparison. Priced below. **How it runs:** the coordinator writes the model's tag (l3i, q7i or both, one per line) to
  logs/rv38/contingency_rv38.txt on the cluster, with the reason in the run log, before batch 1. The job runs form L for l3i or q7i
  only at a batch and only for a tag that file lists (it refuses form L for them otherwise, and at the pilot), and these reruns train
  in every batch, batch 1 included, from rv32's training file, code and settings; submit_rv38.sh adds them in the registered part
  order. Until they have run once, they are priced as the same model's form W run (form W writes longer lines).
- **Every new output file records** (a .meta beside it) the md5 of its training file, its model, form and seed, its card, and its
  adapter's md5. The reader checks the record of every answer and probability file against its (model, form) slot. A task that finds
  an output already written (a retry) keeps it only if its record names the same kind, code and training file (rv32's rule);
  otherwise the task fails. rv32's reused files carry rv32's own records, which name no form; their slots are fixed by their paths
  in restore_map.tsv.gz and rv32's run log, and rv38_s.py checks the md5 of every one it reads against RESTORE_MANIFEST_rv38.tsv
  (its `--manifest` argument; the count checked goes in rv38_s.json).
- **File names.** Answers: results_rv38/\<tag\>/\<form\>_s\<seed\>__\<test\>.json (names-shown tests); probabilities:
  results_rv38/\<tag\>/probs/\<form\>_s\<seed\>__\<test\>.json (all four tests); adapters runs_rv38/\<tag\>/\<form\>_s\<seed\>/. The pilot
  writes to results_rv38_pilot and runs_rv38_pilot. Batch 1 uses the pilot's 14 adapters, copied into runs_rv38 with their md5
  compared and written in the run log; the pilot's 40-row outputs stay in the pilot tree, so a skip of an existing output can never
  keep a 40-row file.

### Cards and jobs
- **Card:** RTX A5000 for every run. rv32 ran Llama-3-8B and Qwen2.5-7B on it, rv22 Mistral-Nemo, round r22 OLMo-2-7B, and every
  reproduction anchor below was made on it. No RTX Pro 6000: rv37's last two jobs waited 6 h 41 min and 6 h 50 min for one
  (notes/results_rv37_dec7.md, problem 4).
- **Jobs:** one task per run (its training, then its answers and probabilities), one card per task.
- **Processes on the card, with the scorer counted** (implementation review M5). Llama-3-8B, Qwen2.5-7B and OLMo-2-7B: the scorer and
  two answer processes at once, three processes in all, as rv32 ran them (SLOTS=3; rerun/rv32/rv32_job.sbatch). Mistral-Nemo: the
  scorer alone, then its two answer processes at once (rv22 measured its 36-row question at 14.5 GB and one answer process at 8.9 GB,
  so a scorer and an answer process together would fill the A5000's 24.5 GB). The scorer logs its peak card memory
  (torch.cuda.max_memory_allocated); the answer scripts are unchanged study code, so the job samples the card's memory with nvidia-smi
  every minute, as rv32's did. OLMo-2-7B keeps all 32 of its key-value heads, so its 36-row SR batch needs about 4 GB of cache against
  about 1 GB for Llama-3-8B (third read, minor 4). If a pilot task stops for lack of card memory, that is read as a code fault found at
  the pilot: that model's scorer then runs alone, before its two answer processes (Mistral-Nemo's layout, which changes no value), with
  the dry run repeated and both recorded, before batch 1.
- Every task first copies its model to the node's own disk. Excluded nodes (a scheduling choice that changes no value):
  compsci-cluster-fitz-31 (rv32's exclusion), compsci-cluster-fitz-01 (a newer NVIDIA driver) and compsci-cluster-fitz-20 (10-minute
  model loads), the last two as in rv37's batches (notes/run_rv37_batch1.md).
- **Workspace:** the round's own folder in the Dec 7 cluster workspace (its path is in the job scripts). Every new script
  sets that workspace (the restored job code still names the deleted old folder) and loads models offline (HF_HUB_OFFLINE=1). Jobs
  refuse to start if a token file exists or HF_TOKEN is set.
- **Environment:** the GPU environment rebuilt Dec 7 at the 78 package versions of November (as rv37 and rv39 used it).
- **Job names:** pr-rv38-\<stage\> (pilot, b1, b2, b3), so the guard counts them; dry-run jobs carry "stub" or run on CPU and count
  zero. Tasks with different time limits go in separate arrays, because a Slurm array shares one limit.

### Sample sizes and expected precision
- **Per run:** 192 training matches and 32 evaluation matches; 380 + 380 names-shown and 380 + 380 names-hidden probability rows;
  760 sampled answers. 42 new runs: 31,920 answers.
- **The intervals treat clubs as clusters** (20 per season, 25 in all) and pool the three seeds of each cell. They are t intervals
  with Satterthwaite degrees of freedom (rv32's pool contrasts had 24.0 and 15.9); every chance below uses t at 20 degrees of freedom
  (rerun/rv38/power_rv38.py; its output goes in the run log).
- **Expected precision (an estimate; the dry run measures it).** The closest measured analogue of a two-form comparison inside one
  model is rv32's pool contrast: a four-arm comparison inside Llama-3-8B on the same 380 matches per season. Its club and seed
  standard errors combine to 1.15 RPS points, 0.054 of full recall (21.34). The pooled cell averages the two knowing models; its error
  is 0.038 to 0.047 of full recall for a correlation of 0 to 0.5 between the two models' per-match terms (they share matches and
  clubs).
  - **Per model** (reported): 90% half-width 0.093 of full recall, 95% 0.113; "reaches" at 0.20 of full recall 0.78 at the first Holm
    step over six cells and 0.95 at the last, at 0.15 0.44 and 0.76; "bounded" at no effect 0.84.
  - **Pooled** (counted), first of three Holm steps, correlation 0.3: "reaches" at 0.15 of full recall 0.80, at 0.20 0.98, at 0.10
    0.38; "bounded" at no effect 0.94. Test 1 "held" (pooled "reaches" and neither model "bounded" or "negative") at 0.15 in both
    models about 0.73, at 0.20 about 0.97, at 0.10 about 0.23.
  - **If memory widens the error by 15%** (recalled matches gain a lot, others nothing; design review M1): pooled "reaches" at 0.15
    0.65, "held" about 0.60, "bounded" at no effect 0.88 (correlation 0.3).
  So the round can tell 0.15 of full recall from none with the two knowing models together; one model alone tells a fifth from none.
  It cannot rule out effects under about a tenth.
- **Names gains** are paired within the same runs and narrower: rv32's names-gain 90% half-widths were 0.65 and 1.16 RPS points
  (0.031 and 0.054 of full recall; analysis/rv32_s.json, h2 and h3), so with no effect their "bounded" rule (margin 0.10) holds about
  0.91-0.96 of the time (0.98 before the third read, which found that the power script left out the 95% interval's lower end; M2).
- **What the dry run measures (widths only, never a point value of a new comparison; the width script prints widths and chances
  only, and its md5 and printed lines go in the run log):** (1) the width of a two-set comparison inside one model, from rv32's
  restored Llama-3-8B known-real and League Two real arms (three seeds each, 380 matches per season); (2) the width of the grid-summed
  result against the label inside one model, from the stored score grids of the main design's Qwen2.5-7B known-real forecasters (round
  rv17, seeds 42-44, 200 matches per season) against rv32's Qwen2.5-7B label runs on the same 200 matches, scaled to 380 by the square
  root of the match counts; (3) the names-gain width from rv32's runs; (4) for totals, the widths of (2) and (3) computed on the totals
  summed from the same stored grids; (5) **a width with memory**: on width (1)'s per-match terms, gains are planted on the 2019-20
  matches where the main design's Llama-3-8B known-real score line was exactly right (macro h1.l3i.k19.kr.ex, 38.4%; per-match answers
  restored in rerun/restore_dec7, already in the paper, so nothing new is seen), scaled to D_n = 0.15 and 0.20, and the club-aware
  width and the implied P(held) are reported. Caveats: rv17's grids were made on RTX Pro 6000 cards and rv32's labels on A5000s, and
  grids differ between card models by rounding (memory note grid-card-rounding: RPS SD about 1 per match), so width (2) errs wide;
  scaling 200 to 380 by the square root understates an error dominated by 20 clubs. No stored run writes a total first, so form T is
  assumed as wide as the grid's totals, a rough step. For each, the run log gets the width and the implied chances (t, 20 df, the Holm
  step stated) of "reaches" at 0.15 and 0.20 of full recall and of "bounded" at no effect.
- **If precision is poor** (rule fixed now). If a counted cell's implied chance of "bounded" at no effect is under 0.6, or of
  "reaches" at 0.20 of full recall is under 0.6 (both with t at the measured degrees of freedom, first Holm step), the coordinator
  tells the owner before the stamp, with the round's price. The margins and the design do not change.

## Measures (analysis/rv38_s.py; every number x 100)
- **Per match and run.** For a result form, the distribution over home win, draw and away win: from the 3 candidates in forms L and
  W; in form SR, Q (the written result line; written SR below) and G (the result implied by the score; written SRg, reported). Its
  ranked probability score is the paper's (r9_g2.rps3; 0 is a perfect forecast, lower is better). For a total form, the distribution
  over the totals 0 to 10: from the 11 candidates in form T, and summed from the score grid in form SR (written ST). Its ranked
  probability score over the 11 ordered totals is RPS_T = (1/10) x sum over k = 0..9 of (F_k - O_k)^2, where F_k and O_k are the
  forecast's and the outcome's cumulative probabilities at k. All values x 100.
- **Cell means.** RPS(m, f, y, v): the mean over the matches of season y and the seeds of model m, form f, version v (names shown or
  hidden).
- **Form comparison** (the counted measure), inside model m, form f against form g, names shown:
  D(f - g) = [RPS(g, 2019-20) - RPS(f, 2019-20)] - [RPS(g, 2025-26) - RPS(f, 2025-26)].
  Positive means f gains on g before the cutoff more than after it, which is what memory carried by f and not by g gives. Both forms
  are the same model on the same matches, so model family and the season's difficulty for that model cancel. The comparisons:
  D(SR - L) (order, Test 1; SR is Q); D(ST - T) (totals, Test 2); D(W - L) (words); D(SRg - L) (reported beside Test 1).
- **Full-recall scale.** F = RPS(g, 2019-20) - [RPS(g, 2025-26) - RPS(f, 2025-26)]: the D a form f would show if it put all its
  probability on every true 2019-20 value (RPS 0) and stayed as it is after the cutoff. D_n = D / F puts every comparison on one
  scale. For orientation: rv32's label runs give about 21 for results.
- **Pooled cell** (the counted decider of each test and of the words question): the mean of the two knowing models' comparisons,
  D_pool = (D_l3i + D_mn) / 2, on the same matches, its interval from the per-match terms of both models with weights 1/2 (one
  club-aware interval); F_pool the mean of the two F; D_n,pool = D_pool / F_pool.
- **Names gain** (the paper's measure for "a line carries no memory"; rv32's definition), inside model m and form f:
  NG(f) = [RPS(f, 2019-20, hidden) - RPS(f, 2019-20, shown)] - [RPS(f, 2025-26, hidden) - RPS(f, 2025-26, shown)], with full-recall
  scale RPS(f, 2019-20, hidden) - [RPS(f, 2025-26, hidden) - RPS(f, 2025-26, shown)] (rv32_s.py's `full_recall_rps_gain`). Memory
  needs the club names (the hidden prompts also hide date and venue), so it shows only with names shown and only before the cutoff.
- **Names-hidden check of a form comparison:** E3 = NG(f) - NG(g), which equals D(f - g) with names shown minus the same D with
  names hidden. A D that comes from memory needs the names, so E3 is about as large as D. A D that comes from a form suiting the
  easier season shows with names hidden too, so E3 is near zero. rv17 suggests a grid-derived result can carry a names gain of about
  +0.07 of full recall with no memory (What was known), so E3 is read relative to the controls (adjustment 2).
- **Score memory of form SR (the manipulation check of Test 1; reported with a fixed reading, not counted).** SM = names gain on the
  probability of the true score in SR's grid (normalised over the 36; an off-grid true score counts 0): [P(19, shown) - P(19,
  hidden)] - [P(25, shown) - P(25, hidden)], x 100, with full-recall scale [100 - P(19, hidden)] - [P(25, shown) - P(25, hidden)].
  Read with the names-gain rules (margin 0.10; Holm over the two knowing models). It says whether the score written first carried
  memory at all, which decides how a "failed" Test 1 is worded.
- **Intervals:** the paper's club-aware t interval (analysis/rv12_s.py, `club_v`: dyadic club variance plus a seed term,
  Satterthwaite degrees of freedom, seeds pooled), applied to the signed sum of per-match terms, each term centred on its own test's
  mean. Two-sided p values; 95% and 90% intervals. D_n's interval carries F's uncertainty by the delta method, through the
  per-match values (d_i - D_n x f_i) / F, where d_i and f_i are match i's signed contributions to D and to F; the version with F
  fixed is reported beside it. A cell left with fewer than three seeds (a cut or a missing run) uses the seeds present; a cell
  needs at least two seeds in each form it uses, or it cannot be read (How the paper counts). A difference whose terms are all
  identical (the same forecasts in both forms) has a zero-width interval; values below 1e-9 RPS points are read as exactly zero,
  so floating-point rounding cannot make an interval exclude zero.
- **Holm:** the paper's `holm()` (analysis/r13_s.py). Families are named under each test.
- **The written-line version of Test 1** (reported): the share of sampled answers whose written result line is right, in form SR
  (the "Prediction:" line after the score) and in form L, with D and F defined on accuracy in the same way (100 for a perfect
  forecast). Malformed answers count as wrong.
- **Reported per-form measures (the Dec 7 draft's readings, for every form):** E(m, f) = [RPS(c, f, 2019-20) - RPS(m, f, 2019-20)]
  - [RPS(c, f, 2025-26) - RPS(m, f, 2025-26)], each knowing model m against each control c in the same form (L, W, SR's result, T,
  SR's total), names shown, with its full-recall scale; and the placebo P(f) = E with OLMo-2-7B in the knowing model's place and
  Qwen2.5-7B as the control, in the same five forms (Holm over its five). These compare families and are reported, not counted.
- **How informative form T is** (reported beside NG(T); design review, minor 4): T's RPS against a constant forecast with the pooled
  mix of totals on 2025-26, and the share of matches whose likeliest total is the run's commonest likeliest total (1.0 if the line
  ignores the match; rv37 voided a base model's T at 90.3%), names shown, 2025-26, the mean over seeds. A "bounded" NG(T) from a line
  that barely responds to the match says little, and the paper says so if T's RPS is within 1 point of the constant forecast.
- **Descriptive** (no readings; levels with the club-aware 95% interval, seeds pooled; in both seasons and, for the probabilities,
  names shown and hidden): every cell's RPS level; form SR's exact-score accuracy (its written score) and its level of P(true score);
  the accuracy of every form's sampled line (the stated result of L, W and SR's result line; the total written by T); each form's
  written mix against the truth (shares over the seeds present); the candidates' share of probability (form SR: the 108 rows' total,
  the 36 score lines' total and the result lines' mass after a score); sharpness (the mean largest probability) of every measure; the
  share of well-formed SR answers whose written result is the result of their written score; the consistency c and the result lines'
  mass after a score, per season and version; D(SR - L) and D(ST - T) with the 2019-20 term split by whether rv37's base model knows
  the match by score (rv37_s.json, per_match.<tag>.<fixture>.known_by_score, through the tag map above) and the 2025-26 term on all
  380 matches; every form comparison (SR - L, ST - T, W - L, SRg - L) and every names gain on the first 200 and on the other 180 (with
  the season-mix caveat above). All of these are computed by the registered rv38_s.py (third read, M3).

## Hypotheses and reading rules (fixed now)
### Readings of one cell
A cell is a form comparison (D) or a names gain (NG, SM), of one model or pooled.
- **"reaches":** Holm-adjusted p below 0.05, 95% interval above zero, and the point on the full-recall scale at least 0.05.
- **"detected, below the bar":** the same significance, but the point under 0.05 of full recall.
- **"negative":** Holm-adjusted p below 0.05 and 95% interval below zero. Reported as a form that gained less before the cutoff;
  never read as memory.
- **"bounded"** (the one rule for "no memory detected"): the 95% interval of D (or NG) includes zero, **and** the upper end of the
  90% interval on the full-recall scale is below the margin: **0.15 for a form comparison, 0.10 for a names gain.**
  - It has two parts, and at this round's widths the first decides it (third read, M2). "The 95% interval includes zero" means
    that no difference the test can detect, in either direction, is ever "bounded", however far below the margin it lies. At the
    dry run's measured widths (a per-model standard error of 0.030 of full recall, pooled about 0.024; run log, widths), "bounded"
    needs a point below about 0.062 per model and 0.050 pooled, while the margin alone would allow about 0.099 and 0.109. So a form
    that suits the easier 2019-20 season by a detectable amount reads "detected", "reaches" or "inconclusive", never "bounded", even
    with no memory at all.
  - Its true error rate at the planning precision (t, 20 df): with no effect at all, a pooled comparison reads "bounded" about
    **0.94** of the time (correlation 0.3), a per-model comparison about 0.84, a names gain about 0.91-0.96. At the measured widths it
    is about 0.96 in every cell (the 95% part's coverage). With no memory but a form effect of SR over L of 0.05 of full recall in all
    four models (the size the dry run's sharper-form stand-in gave), the pooled cell reads "bounded" about 0.50 and a model's own cell
    about 0.66, and each control's placebo fires about 0.34 (either control about 0.57); at 0.03 the figures are 0.80, 0.86 and 0.14
    (rerun/rv38/power_rv38.py, last part; rv38_s.py's rule_chances in the widths file).
  - Its price: "bounded" still allows up to 0.15 of full recall in a form comparison (about 3.2 RPS points on the result scale) under
    the rule's own words; at the measured widths a "bounded" cell's 90% upper end is at most about 0.09 pooled and 0.11 per model
    (about 0.04-0.05 when the point is near zero). That is not small: the
    knowing base models' result read off the score has a net recall of 16.5 and 22.8 points on rv37's own scale (a different measure,
    so the two are not directly comparable). The paper states the cell's own 90% upper end every time, not the margin.
  - Why 0.15 and not rv32's 0.094 (2.0 RPS points): a comparison of two separately trained sets of runs is wider than rv32's names
    gain. At 0.10, a per-model "bounded" would come out only about 0.56 of the time with no effect. The names gains keep a margin of
    0.10, close to rv32's, because they are paired within the same runs.
  - Beside every counted "bounded", E3 is reported with its interval, because a form that suits 2019-20 better could hide memory in
    a "bounded"; the paper's sentence says whether E3 is bounded too (design review, minor 2).
- **"inconclusive":** anything else.

### Adjustments (applied in this order; each can only turn a reading into "inconclusive")
1. **Placebo (the two controls).** For each comparison type (SR - L, ST - T, W - L) and for NG(T), each control's own value is
   read. It **fires** if its point is at least 0.10 of its own full recall in size (either sign), or its 95% interval excludes zero.
   - **A control that cannot be read** (fewer than two seeds in a form it needs, or a failed candidate-mass gate for the version the
     comparison uses): the placebo for that type uses the other control alone, and the paper says so. If neither control can be read
     for a type, the counted cells of that type are "not completed" (design review M3).
   - If the placebo fires for a type: every knowing "bounded" of that type, pooled or per model, becomes "inconclusive"; a "reaches"
     stands only if the knowing value minus each firing control's value (same matches, club-aware interval; for the pooled cell, the
     pooled value minus the control's) has its 95% interval above zero, and otherwise becomes "inconclusive".
   - With no form effect in the controls it fires about 6% of the time per control and type, about 12% for either of the two
     (power_rv38.py, planning widths); at the measured widths about 4% and 7%, because its "95% interval excludes zero" part then
     fires before the 0.10 size does. That part also makes it fire on any detectable form effect: at 0.05 of full recall about 34% per
     control (third read, M2).
   - The placebo compares families: a form effect that is specific to the knowing models' families and depends on the club names is
     covered by neither this adjustment nor the next (design review, minor 3). The paper says so.
2. **Names hidden, relative to the controls** (every "reaches" of a form comparison, pooled or per model). Let D_k and E3_k be the
   knowing value (the pooled one for the pooled cell) and D_c and E3_c the mean over the controls whose comparison and E3 can both be
   read (one control alone if only one can). The reading stands only if D_k - D_c > 0 and E3_k - E3_c is at least half of D_k - D_c.
   Otherwise it reads "reaches, not confirmed by names hidden" and the tests treat it as "inconclusive". If E3_k cannot be read, or no
   control's E3 can (a names-hidden version dropped), the check cannot be made and the "reaches" is read the same way; one control's
   unreadable E3 alone does not stop it (third read, B2; stand-in scenario (o)). This removes
   a names-hidden offset that all models share, such as rv17's grid offset. If memory gives D = 0.20 of full recall and nothing shows
   with names hidden, the check passes about 97% of the time; a non-memory D of 0.20 that shows with names hidden as well passes about
   3% (power_rv38.py; stand-in scenario (k) shows it with rv17's offset).

The Dec 7-8 draft's adjustment 3 (a gate on the consistency mass) is gone: the counted Test 1 measure is the written result line's own
probability (Q), so no gate is needed to tie it to the line; c and G's comparison are reported.

### Test 1: order (counted)
- **Cells:** the pooled D(SR - L) (counted; Holm family C: the three pooled comparisons SR - L, ST - T and W - L), and D(SR - L) in
  l3i and in mn (reported; Holm over the six per-model comparisons). SR is Q, the written result line.
- **Prediction:** the pooled cell "reaches", and neither knowing model's own cell reads "bounded" or "negative". In plain words: the
  result line written after the score carries memory that a result label written first does not, in two more models of two
  families taken together, with neither model against it.
- **held:** as predicted, after the adjustments. **failed:** the pooled cell reads "bounded". **failed in part:** anything else (for
  example the pooled cell "reaches" but one model reads "bounded", or the pooled cell is "inconclusive" or "negative").
- **The manipulation check SM** decides how a failure is worded (What the paper says), not the status.

### Test 2: totals (counted)
- **Cells:** the pooled D(ST - T) (Holm family C, above), and NG(T) in l3i and in mn (Holm family N: these two cells).
- **Prediction:** the pooled D(ST - T) "reaches" with neither model's own D(ST - T) "bounded" or "negative", and NG(T) "bounded" in
  both models. In plain words: the total read off a score written first carries memory that a total written first does not, and a
  total written first carries none we can detect, as the base models showed.
- **held:** both parts hold. **failed:** NG(T) "reaches" in at least one knowing model (a total written first carries memory, which
  the base-model probe did not show), or the pooled D(ST - T) reads "bounded". **failed in part:** anything else.

### The words question (registered, not counted)
- **Cells:** the pooled D(W - L) (Holm family C), and D(W - L) in l3i and mn (reported). NG(W) is reported beside them.
- **No predicted direction** (rv37 could not measure words). Its answer is "yes" if the pooled cell "reaches" with neither model
  "bounded" or "negative", "no" if the pooled cell is "bounded", and "mixed" otherwise, with each model's reading given. Its status is
  "answered", kept apart from the paper's tally of held and failed tests.
- **Named in advance:** the words line names the clubs, which may itself cue recall. A "yes" then means "a result line that names
  the clubs carries memory", which is not the same as "results are stored in words". A words line without names is not in this round.

### Reported, not counted (each with its reading where a rule applies)
- The controls' own values of every comparison (they are the placebo; their readings use Holm over each control's four comparisons,
  SRg - L included).
- Each knowing model's own comparisons (Holm over the six), and D(SRg - L), the result implied by the score, beside D(SR - L).
- NG in every model and form, with the rules above (Holm over each model's six forms: L, W, SR's written result, SR's implied result,
  T, SR's total). The knowing models' NG(T) is also read in family N for Test 2. The controls' NG for SR's result is expected near
  +0.07 of full recall (rv17), so a control reading "inconclusive" or "detected" there is expected, not a fault.
- SM in every model, with its reading.
- E(m, f) against each control and the placebo P(f), in every form (the Dec 7 draft's readings, Holm over each knowing model's ten
  cells: five forms against two controls); they compare families, which is why they are not counted.
- The written-line version of Test 1 (the 70B's measure) in each knowing model (Holm over the two) and pooled, with the reading
  rules applied to its own scale.
- The descriptive measures above.

### How the paper counts this round
- **Two counted tests:** Test 1 and Test 2, each held, failed or failed in part, as above.
- **"Not completed"** (its own status, kept apart from the tally and stated beside it): a counted cell cannot be read, because a
  knowing model was stopped by a terminal gate, or a form it needs was dropped or kept fewer than two seeds, or neither control can
  be read for the comparison type. A test whose status the readings that exist already decide (for example "failed" through NG(T)
  in one model) takes that status.
- **The words question** is listed as "answered" with its answer, not as held or failed.
- **A failed run check** is stated wherever these tests are reported.
- **Technical failures** (a process that dies, a file that does not load, a node fault) are not outcomes; they fall under the retry
  rule.

## Expectation (written before any job of this round, so the outcome can surprise us)
- **Test 1.** We expect D_n(SR - L) of about 0.10 to 0.25 in each knowing model. The base models' result read off the score carries
  16.5 and 22.8 points, the fine-tuned score lines were exact for 38.4% and 43.3% of matches before the cutoff against 5.3% and 11.7%
  after, and Llama-3.1-8B's score-first gain (+9.5 points of accuracy on 200 matches) did not reach significance. At 0.15 in both
  models "held" comes out about 0.73 at the planning widths (power_rv38.py) and above 0.9 at the measured ones, less if the effect is
  smaller or the placebo fires. "failed" needs the pooled cell "bounded", which at the measured widths needs its point below about
  0.05 of full recall (Readings, "bounded"): with no memory and no form effect Test 1 reads "failed" about 0.89 of the time, but with
  no memory and form SR suiting 2019-20 by 0.05 of full recall (as the dry run's sharper-form stand-in did) only about 0.22, and
  "failed in part" otherwise. The figures below were set before the widths were measured and are kept: they mostly express how
  likely we think it is that the fine-tuned SR result line carries memory at all. **held 0.45, failed in part 0.40, failed 0.15.** SM
  "reaches" in both knowing models about 0.85.
- **Test 2.** The base models' total read off the score carries more than their result (24.9 and 37.1 points), so the pooled D(ST - T)
  "reaches" about 0.85 after the placebo. NG(T) "bounded" in both about 0.8 if a total written first carries nothing, after the
  placebo for NG(T); we put about 0.10 on fine-tuning drawing out total memory that the base models did not show. At the measured
  names-gain width of the grid's totals (0.014 of full recall) the NG(T) cells are narrow enough that a names-hidden artifact of form
  T with no memory matters: at +0.02 of full recall (a third of rv17's +0.065 in grids) a cell reads "bounded" about 0.75 and each
  control's NG(T) placebo fires about 0.25, which turns both knowing "bounded" into "inconclusive" and Test 2 into "failed in part"
  (third read, M2). **held 0.50, failed in part 0.38, failed 0.12.**
- **Words.** No result line written first has shown memory in a 7-12B model (rv32, rv36). "yes" 0.10, "no" 0.50, "mixed" 0.40;
  "reaches" in at least one knowing model's own cell 0.25.
- **The controls.** Every control comparison near zero, apart from their NG for SR's result (about +0.07 of full recall, rv17). The
  placebo fires for at least one of the three comparison types about 0.30 (by chance alone about 0.12 per type at the planning widths
  and 0.07 at the measured ones; much more if a form truly suits 2019-20 by a detectable amount, about 0.57 per type at 0.05 of full
  recall). Consistency c of at least 0.95 in both seasons in both knowing models about 0.9.
- **"Not completed"** for either test: about 0.05.

## What the paper says under each outcome (written before scoring; goes to the working copy, not the submitted PDF)
- **Test 1 held:** "The result line that Llama-3-8B and Mistral-Nemo wrote after their score line carried memory, as in the 70B:
  D_n = x for the two together (95% interval given), y and z in each. Written first as a label, the result did not. The result line
  agreed with its score line (consistency c = ... in each season), and the result implied by the score gave D_n = w." The order
  finding becomes registered in three models of two families. The written-line version and its interval are given beside it.
- **Test 1 failed, and SM "reaches" in both knowing models:** "Trained to write the score first, the models' score line kept its
  memory (SM = x of full recall), but the result line written after it carried no more memory than a label written first (at most y
  of full recall, the upper end of the pooled cell's 90% interval; the registered bar is 0.15).
  Memory moved probability among scores of the true result" (with the share of SR's score memory that stays inside the true result).
- **Test 1 failed, and SM "bounded" in both:** "Trained to write the score first, these models' score line carried no detectable
  memory (exact x% before, y% after the cutoff), so this round could not show whether the result line follows a recalled score." The
  order claim stays a one-model result, and the failure is reported with its numbers.
- **Test 1 failed, SM otherwise:** each model's SM and D(SR - L) as they are, with the bound.
- **Test 1 failed in part:** each model's reading as it is, with its bound or interval; the claim is limited to what held. A cell
  that reads "inconclusive" is written as "we could not tell whether memory reached this line (D_n = x, 90% interval [a, b])". Near
  0.15 of full recall, "failed in part" is a likely outcome even when the effect is real (Sample sizes), and the paper says so: it
  does not show that the effect is absent. It is also the likely outcome with no memory at all if form SR suits 2019-20 by a
  detectable amount (about 0.05 of full recall or more), because "bounded" needs the 95% interval to include zero (Readings); the
  paper says that as well, so "failed in part" is never read as evidence for memory.
- **Test 2 held:** "A total read off the score carried memory that a total written first did not, and a total written first
  carried none we could detect (at most y of full recall in its names gain, the upper end of its 90% interval; the bar is 0.10). The base models showed the same split, so for totals,
  asking the base model in the answer's form predicted what the trained forecaster's answer line carried." With how informative form
  T was (Measures).
- **Test 2 failed because a total written first reaches:** "A total written first carried memory in the trained forecaster although
  the base model, asked for the total directly, showed none. A base-model probe in the answer's form can miss memory that
  fine-tuning draws out, so the check must be run on the forecaster itself: a control model, names hidden, a test after the cutoff."
- **Test 2 failed because the pooled D(ST - T) is "bounded":** "Reading the total off a score written first gave no detectable memory
  beyond the total written first (at most y of full recall, the upper end of its 90% interval)." Reported with its numbers and SM.
- **Test 2 failed in part:** each part's reading as it is.
- **Words "yes":** "A result written the way match reports write it carried memory that the same result as a label did not," with
  the caveat that the words line names the clubs. The finance direction line in words becomes a likely leak, which is the plan's
  finance prediction. **"No":** "Written first, the result carried no memory we could detect in words or as a label (bounds given),"
  so result memory reached an answer only through a recalled score in these models. **"Mixed":** each model's reading.
- **A placebo that fires:** "two models that know none of the matches gained differently from this form before the cutoff (value
  given), so in this comparison a form that suits the easier season could look like memory or hide it." Those readings are "could
  not tell". A control that could not be read is named, with the other control used alone.
- **"Reaches, not confirmed by names hidden":** "the form gained more before the cutoff, but about as much with the club names
  hidden, beyond what the controls showed, so the gain is not memory of the matches." It counts as "inconclusive".
- **Whatever the outcome:** every cell's reading and interval, raw and with F fixed, the controls, the names gains, SM, G's
  comparison and c per season, the per-form readings against the controls, the written-line version, every failed check and the
  GPU-hours go into an appendix table. Both tests enter the paper's tally of registered tests, kept apart from the post hoc findings
  (reviewer 2Zzy). The paper says that these predictions were written after the base-model results and rv17's grid results were known
  (section "What was known").

## Checks and stop rules (fixed now)
### Order
Registration, two reviews, a third read of the changed parts, the free dry run, the md5 lines filled, the stamp, the pilot (read in
full), batch 1 (seed 42), batch 2 (seed 43), batch 3 (seed 44), each read and backed up before the next, then the registered
analysis. The batch reader never computes D, NG, E, SM or a reading, and prints no 2019-20 accuracy or probability of the true value.

### Free dry run (CPU only, before the stamp; `dry_run_rv38.sh`)
It passes only if every step passes. Its results go in the run log. Steps 2 and 3 run as their own cluster CPU jobs
(`cpu_real_rv38.sbatch`, MODE=tok and MODE=real) and `dry_run_rv38.sh` (itself a cluster CPU job) reads their outputs; step 5 runs on
the cluster from a byte-identical copy of the analysis modules (code/rv38/an/analysis, md5 checked); step 6 runs on the laptop.
1. **Data** (`make_rv38_data.py`, on the laptop or a CPU job). It builds the training and evaluation files of forms W, T and SR twice,
   with identical results. Form L's files are rv32's (md5 below). Form SR's training file equals round 11's
   train_known_real_swap.jsonl byte for byte. Every first line parses under its form's rule to the true value; every prompt and
   reasoning line equals the main design's; form W and T lines hold no score, forms T and SR no result word on the first line; every
   club name of form W appears verbatim in its prompt. The test files: the first 200 and the last 180 of each names-shown file as
   under Tests, the names-hidden files in the same order, and the mix, grid and club figures above come out again. Broken on purpose
   (in memory, never on disk), each must be refused: a changed prompt or reasoning line, a wrong club name, a first line of another
   form, a swapped home and away score, a shuffled test file.
2. **Tokens, with the four real tokenizers and their real chat templates** (`tokcheck_rv38.py`, a cluster CPU job, calling the
   scorer's own sequence-building function, not a copy):
   - **The training library's own text** (implementation review M1): `train_adapter.py` itself is run, unchanged, with the real
     tokenizer and settings of each model (MERGE_SYSTEM for Mistral-Nemo) but with a tiny stand-in model on the CPU and the training
     stopped before the first step, and the token ids of TRL's prepared training and evaluation sets are read. For every training
     answer of every form, the true candidate's ids must equal the first ids of that prepared text (192 of 192 per training file, 32
     of 32 per evaluation file), and every prepared text must be shorter than 768 tokens (TRL truncates the end).
   - Start ids per model (Models, "Start tokens"); Mistral-Nemo's system text merged as rv22 did; no test prompt near the 768-token
     cut.
   - Every candidate's cut falls on a token boundary; every candidate's ids extend the prompt's ids; the candidates of a prompt
     tokenize differently; every SR row (score line, then result line) meets the same rule at both newlines; the token lengths of
     form T's 11 and form SR's 108 rows per tokenizer (unequal lengths take the padded path).
   - `result_probs.py`'s sequences are checked by the same rule for Llama-3-8B and Qwen2.5-7B (Candidates, the fallback).
   - Mistral-Nemo's two tokenizations (Models): the number of texts and lines that differ.
   - Broken on purpose: a candidate ending in a blank line ("\n\n", rv39's fault) must be refused in every tokenizer where it changes
     the ids, and a candidate built without the chat template must be refused.
3. **The real models, on CPU** (`cpu_real_rv38.py` and `cpu_real_rv38.sbatch`, cluster CPU jobs, no GPU, the four models in parallel;
   Mistral-Nemo needs about 49 GB of memory in float32 and its job asks for 96 GB). It imports `form_probs.py`'s own building and
   scoring functions, with the device as a parameter; it uses no copy. For each of the four models at its registered revision:
   - **Agreement** (float32, base model, no adapter): on 2 prompts of each test file, every candidate of every form, the scorer's
     one-at-a-time and batched log-probabilities agree within 1e-4; on 2 prompts, 3 candidates per form, both agree with a plain
     forward pass of the full sequence within 1e-4.
   - **Trained adapters** (implementation review M3): (a) rv32's seed-42 adapters of Llama-3-8B and Qwen2.5-7B, form L, 3 prompts per
     test: the candidates hold at least half of the probability, and the normalised probabilities differ from rv32's saved values by
     a mean absolute difference of at most 0.03 with the same likeliest label on at least 90% of prompts, loaded in the registered
     4-bit NF4 setting on the CPU (bitsandbytes 0.50.2's CPU backend); if NF4 cannot run on the CPU within the job's limit, float32
     is used with a mean absolute difference of at most 0.15 (4-bit on a GPU against float32 on a CPU), and the run log says so.
     `form_probs.py`'s form-L path and `result_probs.py` itself (its own code, with torch's .cuda() kept on the CPU) give the same
     values within 1e-5, each from its own load of the same model with the same settings. (b) The four
     main-design adapters the pilot uses as reproduction anchors (below), with `form_probs.py`'s batched path in "main-design line"
     mode (the 108 rows "Prediction: r\nScore: h-a\n" that `r9g_grid.py` scores, cut by the same rule before "Reasoning"), on 1 prompt
     per test: the 108 rows hold at least half of the probability in every model; for Qwen2.5-7B the 108 values are compared with
     rv17's stored grid of the same adapter and prompt (Spearman correlation at least 0.9; rv17 ran a GPU, so values differ somewhat).
     This puts every model's template, lead, MERGE_SYSTEM and two-line cut through a trained adapter before the stamp.
   This step exists because rv39's dry run used only stand-ins and missed its grid fault.
4. **The job, with stand-in models** (`stub_rv38.py`), through every task of the pilot and all three batches: the right files, models,
   settings, cards and seeds for every process. Every refusal must fire: wrong card; unregistered model, form or seed; changed code
   or data; a setting left in the job's environment; a token file or HF_TOKEN; a time limit above the registered rule; the guard
   over a cap; a second run of a finished task; a pilot adapter reused after a change to its training code, data or settings; a run
   of a seed or form that the run log lists as cut; form L for Llama-3-8B at a batch without the contingency file, or at the pilot
   with it; a contingency file with a line other than l3i or q7i. Every broken output must be caught: failed training; a short or
   out-of-order file; malformed first lines; a non-finite log-probability; a prefix mismatch; a missing candidate; a record whose
   training-file md5 does not match its slot; form SR's result lines holding 0.3 of the probability after a score; a retry that finds
   an output written by other code. A check task 5e-4 off rv32's openings must read "environment, continue", not a fault. Added after
   the third read: the contingency's form-L reruns of l3i and q7i through batches 1-3 (training in each, batch 1 included) and the
   readers with them; `read_rv38.py reprice` on made-up logs with limits worked out by hand, then on the stand-in logs, with its
   release command run against the real guard and a refusal to write over a stage's limits; `submit_rv38.sh`'s batch arrays in the
   registered part order, with and without the contingency (DRY, a folder of made-up stage records).
5. **The registered analysis on stand-in outputs,** each scenario's readings and test statuses written in `stub_rv38.py` before the
   dry run runs, with little noise so each reading is clear:
   - (a) no memory anywhere: no "reaches"; Test 1 failed, Test 2 failed (pooled D(ST - T) "bounded"), words "no";
   - (b) memory through the score only (SR's score lines carry it and its result lines follow them; L, W and T carry none): Test 1
     held, Test 2 held, words "no";
   - (c) memory in the score and in words: Test 1 held, Test 2 held, words "yes";
   - (d) noise only, with widths about twice the expected ones (per-match and per-club noise in every form; the dry run checks that the
     widths are at least 1.8 times the registered ones): mostly "inconclusive"; no counted "reaches";
   - (e) no memory, but form SR is sharper than form L in all four models, with the real seasons' predictability, names shown and
     hidden alike (a form that suits the easier season): no counted "reaches" stands. (The first dry run showed that the real seasons'
     predictability gives a sharper form only about 0.05 of full recall, read "bounded" everywhere, so the placebo cannot fire here;
     (e2) tests the placebo with a stronger form effect);
   - (e2) no memory, but form SR suits 2019-20 by about 0.15 of full recall in all four models, names shown and hidden alike: the
     placebo fires for SR - L, the pooled cell reads "inconclusive", no counted "reaches" stands, and Test 1 is "failed in part";
   - (f) memory in the total written first as well as in the score: NG(T) "reaches", Test 2 failed;
   - (g) no memory, but Qwen2.5-7B alone has D(SR - L) of 0.12 of full recall: the placebo fires for SR - L, the knowing models'
     "bounded" there become "inconclusive", and Test 1 is "failed in part", not "failed";
   - (h) memory through the score in both knowing models, but Mistral-Nemo's result line after the score ignores the score (its Q
     does not follow its grid): the pooled cell may reach, Mistral-Nemo's own cell is "bounded", Test 1 "failed in part"; c and G's
     comparison show why;
   - (i) the contingency: rv32's label runs replaced by rerun files named in the run log; the analysis reads the reruns and refuses
     if both or neither are present;
   - (j) seed 44 of form W cut in all four models (the first cut): the analysis uses the seeds present and refuses if the files
     present differ from the run log's list;
   - (k) no memory; in every model the names-hidden SR grid is worse before the cutoff by rv17's size (about 1.5 RPS points) and better
     after by 0.3; the knowing models' SR form also suits 2019-20 by 0.15 of full recall, names shown and hidden alike: no counted
     "reaches" stands (design review B2);
   - (l) OLMo-2-7B's form L dropped (its candidate-mass gate failed): Test 1 still reads, with Qwen2.5-7B as the only placebo for
     SR - L and W - L; both controls' L dropped: Test 1 and the words question "not completed" (design review M3);
   - (m) memory in SR's score line, but its result lines put the probability only on the true result's other scores' results (the
     score kept, the result not lifted): SM "reaches", Test 1 "failed", and the failure sentence chosen is "SM reaches" (design
     review M2);
   - (n) only Mistral-Nemo's form W names-hidden mass below 0.5 (its names-shown W passes): D(W - L) still reads; NG(W) and E3 for W
     "cannot be read" in Mistral-Nemo (implementation review M6);
   - (o) scenario (c), but OLMo-2-7B's form W names-hidden mass below 0.5: adjustment 2 uses Qwen2.5-7B's E3 alone and the words
     answer is still "yes" (third read, B2);
   - (p) scenario (b), and Qwen2.5-7B alone has D(SR - L) of about 0.12 of full recall: the placebo fires, but the knowing values
     minus Qwen's stay above zero, so the pooled "reaches" stands and Test 1 holds (third read, minor 3);
   - (q) scenario (b), but Mistral-Nemo's form SR names-hidden result lines hold 0.3 of the probability (dropped there): its own E3
     cannot be read, so its "reaches" and the pooled one read "reaches, not confirmed by names hidden" and Test 1 is "failed in part";
   - (r) memory in the label written first only, none in SR: D(SR - L) "negative" pooled and in both knowing models, Test 1 "failed in
     part", words "mixed";
   - (s) scenario (b), and Qwen2.5-7B's total written first puts half its probability on 9 goals on the names-hidden 2019-20 prompts
     (no memory): the NG(T) placebo fires, both knowing NG(T) read "inconclusive", Test 2 "failed in part".
   Broken on purpose: each scenario's expected readings, checked against another scenario's outputs, must fail; a form-SR run whose
   result lines hold under 0.5 of the probability, not named in the drop list, must be refused.
6. **Known answers.** On rv32's restored Llama-3-8B and Qwen2.5-7B outputs (md5 against restore_map.tsv.gz): rv38_s.py's RPS of form
   L reproduces analysis/rv32_s.json's cell RPS values and names gains to 1e-9; a perfect forecast gives RPS 0 and a uniform one the
   closed-form value, for results and for totals; groups with no spread inside them give a zero-width interval, and with no club
   shared between matches the dyadic variance equals the Welch variance within 5% (the Dec 7 centring check); D(f - g) of a form
   against an exact copy of itself is 0 with a zero-width interval; Q equals G when every result line follows its score. Then the
   widths only (Sample sizes and expected precision), with their implied chances.
7. **Flag calibration.** read_rv38.py's flags on rv32's and rv36's saved outputs (no fault flag may fire) and on rv33's answers (the
   draw flag must fire).
8. **The guard** (`budget_rv38.py`): its self-test passes (below), and it prints the md5 of the shared guard it imports.
9. **Weights:** the four models' cached revisions equal the registered ones, offline, with no token file in the account.

### Pilot (one task per model and form at seed 42, with full three-epoch training; 17 tasks at once on A5000s)
- **Training tasks (14):** l3i and q7i in forms W, T and SR; o7i and mn in all four forms (OLMo-2-7B in every form, because its base
  model could not write the words or label line well in rv37). Each trains fully, then answers and scores the first 40 matches of
  each test, names shown (answers and probabilities) and names hidden (probabilities). Their adapters serve batch 1
  (`train_adapter.py` skips a finished adapter), unless the pilot leads to a change of their training code, data or settings (the job
  refuses such an adapter; a change to the scorer alone does not touch an adapter).
- **Check tasks (2), no training:** rv32's form-L seed-42 adapters of Llama-3-8B and Qwen2.5-7B, on the same 40 matches.
- **Training anchor (1)** (implementation review M4): rv32's Llama-3-8B form-L run retrained at seed 42 in today's environment (about
  300 s of training). Its trainer_log.json is compared with rv32's stored log (restored with the adapter): every logged training loss
  by step and every evaluation loss by epoch within 0.02. Its adapter is kept for comparison only.
- **Reproduction:** each model's first task first reproduces 8 saved answers on the A5000, as rv32's job did (rerun/rv32/rv32_job.sbatch,
  lines 132-153): prompts data/prompts_rv30/test_rest19.jsonl, `--limit 8`, answers at the anchor's own full length (not 16 or 24),
  the anchor's own code and settings, and the anchor's .meta checked for card, kind, adapter, the adapter's md5 and the settings line
  before the comparison (rv22's Mistral-Nemo answers have no .meta: their line in anchor_cards_rv38.tsv names the card, kind, adapter
  and the adapter's md5, c3318c69189a3d668f0f2d42ad2d323d, as in RESTORE_MANIFEST_rv38.tsv). Llama-3-8B:
  runs_r10s/l3i/known_real_s45 with `eval_one_start.py` (answers in results_rv30); Qwen2.5-7B: runs_r8h1/q7i/known_real_s42 with
  `eval_adapter.py` (results_rv30); Mistral-Nemo: runs_rv22/mn/known_real_s42 with `eval_one_start.py`, MERGE_SYSTEM=1 and bfloat16,
  on rv22's prompts and answers (results_rv22/mn/one_start); OLMo-2-7B: runs_r22/o7i/known_real_s42 with `eval_adapter.py` and
  bfloat16 (results_rv30).
- **The pilot passes, per model, only if:**
  - 8 of 8 answers are reproduced character for character;
  - in every training task the training loss is finite and falls and the evaluation loss is finite;
  - every first line is well formed in its form (40 of 40 on each test), and none holds another form's value; for form W, a miss
    caused by a misspelled club name, with the teacher-forced candidate mass passing, is an explained cause that stops only W's
    sampled measures (the repetition penalty lowers exactly the name tokens W must copy; implementation review, minor 5);
  - every probability row is complete and in order, with finite log-probabilities and no prefix mismatch, and the candidates hold at
    least half of the probability on average on each test, names shown and names hidden (for form SR: the 108 rows' total, and the
    result lines' mass after a score);
  - **reuse checks:** `result_probs.py` on rv32's adapters reproduces rv32's saved openings within 1e-6 in log-probability (same code
    and card), `form_probs.py`'s form-L path equals `result_probs.py` within 1e-5, and the training anchor passes;
  - **batched scoring:** for forms T and SR, batched against one-at-a-time scoring on the 40 prompts of the names-shown 2019-20 and
    the names-hidden 2025-26 tests differs by at most 0.25 in log-probability, gives the same likeliest candidate wherever its lead
    over the next exceeds 0.25, and moves the probability of the true value (for SR: Q's true result and the grid's true score) by at
    most 0.01 on average (only the difference is printed, never a level); a plain forward pass of the full sequence for 3 candidates
    (the first, middle and last) of 4 prompts of each of those two tests agrees within 0.25 in every form; SR's three readings of each
    score line agree within 0.05;
  - the median grid mass of form SR (the 36 scores' total probability) is at least 0.5 on each test (rv39's failed probe had medians
    between about 1e-23 and 6e-8);
  - each output record's training-file md5 matches its slot;
  - the answer-distribution table (below) has been read;
  - the scorer's peak card memory and the card's minute-by-minute memory are logged.
- **A form that cannot be read.** If one form of one model fails the candidate-mass check and the amendment rule below does not fix
  it, that form is dropped for that model in the version that fails (implementation review M6): if only the names-hidden mass fails,
  only that model's NG and E3 for the form "cannot be read", and its names-shown comparisons are read as usual; if the names-shown
  mass fails, the form's cells "cannot be read". For a control, adjustment 1 then uses the other control for every comparison that
  needs the form. The run log says so, and the model's other forms continue. Every other failed check stops the model as under Stop.
- **Consistency at the pilot (a flag):** c on the pilot's 40 + 40 names-shown prompts per SR task, per season. If it is under 0.95 in a
  knowing model, the run log says so before batch 1. Nothing changes; c is reported.
- **If the environment does not reproduce exactly.** If fewer than 8 of 8 answers are reproduced, or the reuse check misses 1e-6,
  but every log-probability of the check tasks agrees with rv32's within 1e-3, the difference is read as a numeric change of the
  environment (a driver or library build), not a fault (1e-3 in log-probability moves a probability by 0.1% of itself). It is recorded
  in the run log and the round continues with rv32's runs reused. A difference above 1e-3 is a fault to explain. If it cannot be
  explained, that model's three label runs are rerun (the contingency) and the reused files are kept only for comparison. For
  Mistral-Nemo and OLMo-2-7B, which have no check task, a reproduction miss continues only if an environment difference, written in the
  run log before any later output of that model is read, explains it (rv37's rule); otherwise that model stops (terminal), its cells
  cannot be read, and the tests read as "How the paper counts" says. The pilot reader prints this reading for each model: "exact";
  "environment, continue" (Llama-3-8B and Qwen2.5-7B only: a reproduction or reuse miss with every check log-probability within 1e-3,
  recorded, not a fault); or "fault" (above 1e-3, or a reproduction miss of Mistral-Nemo or OLMo-2-7B), with the registered
  consequence named. A training-anchor miss is a fault that names the contingency for both models (third read, M5).
- **Re-price:** the release rule under Budget, from the pilot's measured times, before batch 1, computed by `read_rv38.py reprice`
  (Time limits).
- **Amendment rule after the stamp.** If the pilot shows a design fault that the dry run could not catch (for example candidates
  holding under half of the probability in form W because of club-name variants), the coordinator writes a dated amendment, checks it
  with a free dry run, and time-stamps it before batch 1, listing every pilot fact seen. Only format-level facts may have been seen:
  well-formed shares, candidate mass, losses, times, consistency and the reproduction checks, never 2019-20 accuracy or the
  probability of the true value. No margin, reading rule or expectation may change in an amendment.

### Batches 1-3 (one seed each; each read in full and backed up before the next)
- **Batch 1:** seed 42 of the 14 runs, on the full tests (the pilot's adapters). **Batch 2:** seed 43, 14 runs. **Batch 3:** seed 44,
  14 runs (fewer if a cut applies). With the contingency, the reruns of rv32's label runs join the batch of their seed.
- **Each run passes only if:** at least 98% of first lines are well formed and at most 2% hold another form's value, on each test; the
  candidates hold at least 0.5 of the probability on average on each test (form SR: the 108 rows' total and the result lines' mass
  after a score; between 0.5 and 0.9 the run continues and is reported, as the owner chose for rv32's identical case); the loss rule
  and the md5 slot check above. The pilot's own form-SR checks (the median grid mass, a score line's three readings within 0.05) are
  report-only flags at the batches (third read, M5).
- **Batch 1 only, on names-shown 2025-26 (after the cutoff, so these show nothing about memory):** agreement with the closest earlier
  runs. Form L, mn and o7i: stated-result accuracy within 10 points of rv22's Mistral-Nemo and the main design's OLMo-2-7B seed-42
  known-real stated results on the 200 main matches (both computed at the dry run from the restored answers and written in the run
  log). Form SR: exact-score accuracy on the 200 main matches within 8 points of the main design's level (Llama-3-8B 5.3, Mistral-Nemo
  11.7, Qwen2.5-7B 12.0, OLMo-2-7B 7.7; macros). Form W: accuracy of the result its line states within 10 points of form L's, same
  model and seed. Form T: accuracy within 10 points of the total implied by form SR's written score, same model and seed. A miss is a
  fault flag, handled under "Explained" below.
- A run over its time limit is stopped by the scheduler and counts as technical (retry rule).

### Answer distribution and flags (pilot and every batch; read-only, from read_rv38.py; not part of the analysis)
- **The table.** Per run and test, the written values against the truth (the mix of results, totals or scores, and the commonest
  value's share) and against the run's own likeliest value by probability. On 2019-20 the reader prints only value mixes and
  agreement with the run's own likeliest value, never accuracy or the probability of the true value.
- **Fault flags** (nothing further is released for that model until explained): the run rules above; any non-finite value, prefix
  mismatch, missing or reordered row, or slot mismatch; a batch-1 agreement miss.
- **Report-only flags** (recorded in the run log and the appendix; nothing stops): more than half the written results are draws
  (rv33's failure); one value written for more than 60% of matches; the written value agrees with the run's likeliest value on fewer
  than 80% (results), 60% (totals) or 50% (scores) of matches; a written value's share more than 30 points from its share in the
  truth. These touch only the reported sampled measures; every counted reading uses teacher-forced probabilities.
- **"Explained"** means the run log names one of these causes with its evidence: (a) near-ties: on the disagreeing matches the median
  gap between the top two candidates is under 0.05; (b) candidate mass between 0.5 and 0.9 on names-hidden prompts, as Qwen2.5-7B's
  0.885 and 0.890 in rv32 (macros rv32.app); (c) a node or file fault, which falls under the retry rule; (d) a code fault: the code is
  fixed, the free dry run repeated and the affected tasks rerun, all in the run log, before anything else is released; (e) form W
  only: a misspelled club name with the candidate mass passing (Pilot). For any other cause, that model's next batch waits, the owner
  gets one report with one question, and the other models continue if the cause cannot touch them.

### Stop, retry, one pass, backups
- **Stop.** At the first fault flag or failed check, nothing further is released for that model until it is explained as above.
  Nothing about the design changes because of an outcome.
- **Retry.** A task is run again only for a technical failure that the job or the reader reports, decided without reading any answer
  or probability: at most once per task, with the same seed, code and card model, and only if the guard allows. A time-out is retried
  with its limit restated from the measured rate times 1.3. A task that fails twice is missing.
- **One pass.** No model, setting, test match, margin or line of the analysis changes after the first batch-1 job starts. Before that,
  only a code fault found at the pilot may change code, with the dry run repeated and both recorded, or a stamped amendment under the
  rule above.
- **Backups.** Before the next stage, each stage's answers, probabilities, adapters (about 84 MB each), trainer logs, job logs, job
  scripts and job list go to Drive (gdrive-new:backups/parser-rescue/\<date\>/rv38/), streamed through the laptop and never stored
  there, with MD5 equal on both sides. No Drive login goes on the cluster. The run log records each job's GPU-hours from the cluster's
  accounting, and the running totals under this round's cap and the football 80.

## Budget and guard
### Prices from measured run times (GPU-hours per run, one A5000 per run; rerun/rv38/price_rv38.py)
- **Measured anchors, all on A5000 cards:**
  - rv32 (Nov 16), whole runs of the same design (three-epoch training on 192 matches, four 380-match answer files, probabilities
    on all four): Llama-3-8B 24:22 to 27:10 per run, Qwen2.5-7B 22:42 to 24:28 (notes/predictions_rv32_result_only.md, run log);
    training alone about 300 s.
  - rv37 (Dec 7), the same inference load on the base models in today's environment: Mistral-Nemo 1,568 s, OLMo-2-7B 1,418 s,
    Qwen2.5-7B 1,118 s (notes/run_rv37_batch1.md). So OLMo-2-7B runs 1.27 times as long as Qwen2.5-7B, Mistral-Nemo 1.40 times.
  - rv22 (Nov 8): Mistral-Nemo's training 6.0 min alone; its answer processes use 8.9 GB, so two fit a card instead of three
    (notes/predictions_rv22_family.md).
  - rv36 (Nov 19): Gemma-3-12B runs of the result-only design took 58.2 to 65.0 min (notes/predictions_rv36_result_only_small.md),
    the worst case for a 12B model.
- **Prices:** Llama-3-8B 0.45; Qwen2.5-7B 0.41; OLMo-2-7B 0.52 (Qwen x 1.27); Mistral-Nemo 0.65 (Qwen x 1.40 for its speed, x 1.13
  for running its scorer alone before its two answer processes: 0.41 x 1.40 x 1.13). Form W costs 10% more (24 new tokens), form SR 25%
  more (two lines, and 108 scored rows per prompt on all four tests). Worst case: Mistral-Nemo as slow as Gemma-3-12B, 1.08. Batch 1
  carries no training (it uses the pilot's adapters): about 0.08 GPU-hours less per run for the 7-8B models, 0.10 for Mistral-Nemo
  and OLMo-2-7B. Pilot training tasks 0.20 (Mistral-Nemo 0.30; worst 0.45); check tasks 0.08; the training anchor 0.12. No credit is
  taken for the new runs' two answer files instead of rv32's four. These prices err high for the 7-8B models; Mistral-Nemo's ratio
  comes from probe-only runs and the pilot's small-task price sits close to one staging time seen once (649 s), so those two may err
  low, which the worst case covers.

| Stage | Tasks | At measured times | Worst case |
|---|---|---|---|
| Pilot (14 training, 2 check, 1 training anchor) | 17 | 3.48 | 4.08 |
| Batch 1 (seed 42, no training) | 14 | 6.66 | 8.27 |
| Batch 2 (seed 43) | 14 | 7.97 | 9.84 |
| Batch 3 (seed 44) | 14 | 7.97 | 9.84 |
| **Round** | 59 | **26.08** | **32.03** |
| With the contingency (rv32's six label runs rerun, two per batch) | 65 | 28.66 | 34.61 |

- Per model over the three batches, at measured times and without batch 1's training credit: Llama-3-8B 4.52, Qwen2.5-7B 4.12,
  OLMo-2-7B 6.79, Mistral-Nemo 8.48 (14.09 in the worst case).
- **Expected: about 26.1 GPU-hours**, inside the cap of 32. In the worst case (32.03 uncut), or with the contingency, the release rule
  below cuts in its fixed order before the cap can be passed; the guard refuses any submission past 32 whatever the prices said.

### Time limits (hh:mm:ss; checked in squeue after every submission)
- **Pilot, fixed:** 0:30:00 for each training task of Llama-3-8B, Qwen2.5-7B and OLMo-2-7B (OLMo's must hold a slow staging, the
  full-length reproduction, about 6 min of training and 40-match scoring); 0:40:00 for Mistral-Nemo's; 0:20:00 for the check tasks
  (0:15:00 before the third read, minor 11: staging once took 649 s, and a check task loads the model twice and scores 160 prompts);
  0:20:00 for the training anchor (held at once: 8.67 GPU-hours). Staging alone once took 649 s on one node (notes/run_rv39_g0.md),
  hence the room. Each limit is its own array.
- **Batches:** each run's time restated from the pilot (its measured training, staging and fixed time, plus its answers and
  probabilities scaled from 40 to 380 matches per test), times 1.3, plus 0:10:00 for staging, rounded up to the minute; at least
  0:20:00. Later batches restate from the batch before (batch 1 trained nothing, so batch 2 adds the pilot's training time of the
  same run). **The arithmetic is done by code, not by hand** (third read, M4): `read_rv38.py reprice --stage pilot|b1|b2` reads each
  finished training task's elapsed time from the cluster's accounting (sacct) and its logged lines (the job's header with its job id;
  STAGE, TRAIN, REPRODUCE, ANSWER, PROBS and PILOT CHECK SECONDS; each answer and scoring loop's own "wrote ...: N ... in Ns" line;
  JOB SECONDS). Fixed time is the elapsed time minus the pilot-only parts (the reproduction and the pilot's scoring checks) minus the
  answer-and-scoring section; the section is scaled per process, its model load kept and its loop times multiplied by 380 / 40 (for
  Llama-3-8B, Qwen2.5-7B and OLMo-2-7B the longest of the three concurrent processes; for Mistral-Nemo the scorer, then the longer
  answer process). A run whose times cannot be read takes the slowest readable run of its model, and says so. It writes the next
  batch's lines to logs/rv38/limits_rv38.tsv (never over existing lines of that batch) and prints the exact `budget_rv38.py --release`
  command, with the held limits of the last batch. Its arithmetic is tested in the dry run on made-up logs worked out by hand.

### The guard (a new round wrapper; the shared file is not changed)
- **The shared guard** rerun/budget_dec7.py (md5 d47a47cc5426f024797e85148a68f34f, pinned by rv37 and rv39) counts as used only
  jobs that have ended (sacct rows of running or pending jobs are skipped) and as held the full limits of pending and running jobs
  (squeue). It reads sacct before squeue, so a job that ends between the two reads is missed once: about 1.4 GPU-hours at most (rv37
  registration, review 3, minor 7). It is not edited here, because other rounds pin it.
- **This round's wrapper, rerun/rv38/budget_rv38.py** (code/rv38/budget_rv38.py on the cluster), built as rv39's wrapper was:
  - it imports budget_dec7.py unchanged and refuses to run if that file's md5 differs;
  - it reads the cluster in the safe order, **squeue first, then sacct**, so a job that ends between the two reads is counted twice
    (once as held at its full limit, once as used), never missed;
  - it sets this round's cap to 32 whatever the shared file's own formula gives (min(55, 80 - 10 - 12.5) = 55);
  - before every submission it adds, from those reads, the GPU-hours this round has used, the full limits of its pending and running
    jobs, and the new jobs' limits, and refuses past 32; it does the same for every football job (names starting "pr-") plus every
    reservation in the shared ledger plus the earnings form stage's 20 (conditional, so held as a reservation), and refuses past 80.
    The finance probe's jobs (names starting "fin-rv40-") count only against their own 20 (notes/predictions_rv40_finance_probe.md);
  - `--release` applies the release rule below and prints RELEASE ALL, RELEASE WITHOUT W SEED 44, RELEASE WITHOUT W AND T SEED 44
    or NOT RELEASED FOR BUDGET (exit 0, 0, 0, 1); given the held limits of seed 44's batch (`--last-held`, `--w44-held`,
    `--t44-held`, as `read_rv38.py reprice` prints them), it counts that batch at the larger of those and the 1.3 formula;
  - its self-test, on made-up rows, raises explicitly on any failure (never `assert`, which `python -O` strips; the shared file's own
    self-test uses assert and is not relied on) and must refuse: a submission past 32 that the shared formula would allow; a
    submission that fits 32 but passes 80 through other rounds' use or the earnings stage's reservation; and it must count a job that
    is RUNNING in the squeue read and COMPLETED in the sacct read in both, never in neither. It also checks, in its own source, that
    the squeue call comes before the sacct call (as rv39's self-test does).
- `submit_rv38.sh` runs the self-test before every submission, refuses on a failure, and prints both guards' md5s, which go in the run
  log. If a whole batch cannot be held at once, its tasks are submitted in parts as earlier tasks end, in the order below; no task is
  ever given a shorter limit to fit.

### Release rule and cut order (fixed now)
- **Before batch 1**, from the pilot's measured times: B1, B2 and B3 are the three batches' restated prices (B1 without training;
  with the contingency's two runs per batch if they apply). The round is released in full if the GPU-hours used by the pilot + B1 +
  B2 + batch 3 as the guard will hold it is at most 32. Batch 3 is counted at the sum of its runs' restated limits (each 1.3 x its
  price + 0:10:00, rounded up to the minute, at least 0:20:00), and never at less than 1.3 x B3 + 0:10:00 x its tasks (third read,
  M4: the rounding alone can add up to about 0.23 GPU-hours). At measured prices this is 3.48 + 6.66 + 7.97 + 10.36 + 2.33 = 30.80
  by the 1.3 formula and 30.89 at the rounded limits; with the contingency, 33.98 (34.08), so seed 44 of W is cut (30.41; 30.48).
- **Otherwise the cuts apply in this order**, each across all four models at once, so every control keeps the same runs as the
  knowing models:
  1. seed 44 of form W (4 runs; 2.71 GPU-hours in the worst case). It goes first because the words question is not counted. Worst
     case after this cut: 33.13 (33.20 at the rounded limits), still over the cap;
  2. seed 44 of form T (4 runs; 2.46 in the worst case). Worst case after both cuts: 29.26 (29.30), inside the cap; with the
     contingency as well, 32.44 (32.49), over it.
  Forms L and SR, which carry Test 1, are never cut, and no control is cut alone. If both cuts do not make the round fit (the worst
  case with the contingency), no batch is released and the owner gets one report.
- **Before batches 2 and 3**, the same rule with the GPU-hours actually used and the prices restated from the batch before: used +
  the batches left at their prices, the last counted as the guard will hold it, at most 32, applying the next cut if needed.
- **A batch that goes in parts, or a part that fits** (design review M4): tasks go in this order, each step across all four models at
  once: SR, then L (the contingency's reruns), then T, then W. A knowing model's form is never released without both controls' same
  form. If no cut is left, the last batch is released only in the part that fits by this order, and the rest of its runs are missing.

### Missing runs
A run that fails twice (technical), is cut, or is not released is missing. The run log lists every missing run before the analysis.
rv38_s.py refuses if the files present differ from that list, and otherwise uses the seeds present.

### Best possible and the gap
- **Speed.** Each stage is one set of 14 to 17 tasks, all at once (the account allows 50 GPUs). On free A5000s rv37's jobs started
  within seconds; a stage should take about 30-45 minutes (about an hour for Mistral-Nemo in the worst case), so the round's GPU work
  takes about four stage lengths plus the reading between them.
- **Cost.** The best possible is about 24 GPU-hours: the new runs answer two files where rv32's answered four, which the prices do not
  credit. The gap to the priced 26.1 is that error on the safe side. Two faster options are not taken, each for a stated reason: RTX
  Pro 6000 cards (about three times faster than an A5000 for rv37's probes, but rv37 waited about 7 hours for them, and every
  reproduction anchor is on the A5000); and two or three trainings per card (they halve GPU time; memory note gpu-sharing-measured),
  because the reused label runs were trained one per card, the memory note measured the speed of shared cards but not whether a shared
  card's training gives the same adapter, and the 4 trainings per batch that could share save about 0.3 GPU-hours per batch, too
  little to justify a second untested change.

## Code and data (md5 recorded here after the free dry run passes and before the time stamp; no stamp while any is missing)
- **Unchanged study code**, checked by the job, which refuses to start if any differs: `train_adapter.py`
  a0df64506cc6f1cc324b0ad097b87cf4; `eval_adapter.py` de9a3ae29ff893004ef8535d87f02ad9; `eval_one_start.py`
  96bc1635ae11cada547e53e9a9930f3b (on the cluster, code/rv17/; the md5 registered in rv26, rv27 and rv32); `result_probs.py`
  f4b5ba5df4c84e3969b9768145348a2a; `r9g_grid.py` fb35af387104aac286e8b29a8ec6d383 (the grid's 36 scores).
- **Analysis code imported unchanged:** analysis/rv32_s.py e84f10284fe6781707b29a1260d09c6e (loaders, `probs_of`,
  `full_recall_rps_gain`'s definition); analysis/rv12_s.py edadc3a33e0f3d388d4c76bfb74071f7 (`club_v`); analysis/r13_s.py
  48c8bd1122b1c23db2aba4b1ff915ca9 (`holm`); analysis/r9_g2.py 5d8c68442770abbc19c793737b8dc69d (`rps3`); analysis/rv30_s.py
  d5527af18b6eeaf003e9195863bfe3c2 (accuracy); analysis/rv37_s.json 4c141b3ad3bbe965b69021f54e2279cd (the known-by-score flags,
  descriptive only).
- **The shared guard:** rerun/budget_dec7.py d47a47cc5426f024797e85148a68f34f (imported unchanged by the wrapper).
- **Round rv32's data** (md5 as registered there; checked by the job): train_known_real 76f55ef60bbdc12aebfcd1362c02bb81 (form L),
  eval_small db7dbe4a6cd78947570d7a45baec7f4c (form L), test_all19 f09079d5793a7f5f2773f8cfb1bf6655, test_all19_mask
  475ad151d248dfb104f4dafd34bcdcbc, test_all25 3c95856d02526400cedc0cd0711eac96, test_all25_mask a2bb39617607ef2afe3f84e7dddbbae2.
- **The builder's inputs:** rerun/r7f2/prompts/train_known_real.jsonl fc128c5138c6fd294da70f90d5248e24 and eval_small.jsonl
  9e793e8c95bd96fc3eba245efb893cfb; round 11's rerun/r11s/prompts/train_known_real_swap.jsonl e28e545be90351aea5335a58f98f540d (form
  SR's training file must equal it); rerun/r19/prompts/test_x19.jsonl 30503476923e3f5812dc6e7cd9b489e6 and test_x25.jsonl
  e133cfc5d5afc29d1e6931640464efa7; rerun/r7f2/prompts/test_known19.jsonl fd98aaef49405567d72b100cc66b5850 and test_known25.jsonl
  9ead1546b3b24df86bcde74bfef5d47e.
- **Restored inputs** (every file's md5 equal to restore_map.tsv.gz's, Drive 2026-11-24/cluster_final, map md5
  110a016c15e0a7c5ded2de167359a109): 648 files in all, listed in a new manifest rerun/restore_dec7/RESTORE_MANIFEST_rv38.tsv (md5
  4820e3fb34d9062d8ff35007ae917ec7; the cluster copy incoming_rv38/RESTORE_MANIFEST_rv38.tsv is the same file); the pinned
  RESTORE_MANIFEST.tsv is not changed. By group (digest = md5 of the group's sorted "md5  path" lines from that manifest):
  rv32's six reused known-real runs, answers and probabilities on four test files each (96 files, b30961dfb9df8084e639ddabc9e375e3);
  rv32's adapters of the same six runs with their trainer logs, the check tasks' two seed-42 adapters and the training anchor's
  reference log among them (48, 6deac06b9958055da8067ffccca0d230); rv32's data files (11, 5d0f63027ce7901341fbbcda0ac8dc62);
  rv32's other Llama-3-8B cells for width (1) (153, 5de1a892e5cc9903f417f661bf06a830); the four reproduction adapters (32,
  d8de6f1827fe798b585212d16a6615e3) and their saved answers with .meta, including rv22's Mistral-Nemo seed-42 known-real answers used
  by batch 1's agreement check (8, c18b1f1e7ccf94eba88b5a1dbae9315d); rv17's stored Qwen2.5-7B grids, seeds 42-44 (12,
  922654107ae820fdd698d992ff8523fe); rv33's outputs (66, abd429e3a46188e9946e7bc821d07633); rv36's outputs (212,
  8519ba34be0280aeb63323f512597cb9). The main design's OLMo-2-7B seed-42 known-real answers on the 200 main 2025-26 matches come from
  the Dec 7 restore (rerun/restore_dec7/rerun/r22/results/o7i/known_real_s42__test_known25.json, md5
  a20b5c314383290576b146c484a63a33; copied to the cluster's dryrun_rv38/refs/ with md5 checked).
- **New code** (repo copies in rerun/rv38/, on the cluster in code/rv38/, identical; md5 recorded after the final free dry run; the job
  and submit_rv38.sh refuse unless every file in PINNED_MD5.txt matches): `rv38_forms.py` dd1d0a815e2a4426ad02d4803380c1e9;
  `form_probs.py` 41e449d528eff87352e858afeaf93a75; `make_rv38_data.py` 2ef76cc4830b49520c12248bef12da0d; `tokcheck_rv38.py` aed8bbc3d19e31ed3c266469a35fd794; `cpu_real_rv38.py` 449b25c2f1b105b3a2082e4e3b846723; `cpu_real_rv38.sbatch` 5c991626a47ceae553c19f3e55c16303; `rv38_job.sbatch` 33d0e992f241a81da61bae535b11b3c1; `submit_rv38.sh` 3d65b692457fd78b9a5522c858a36e56; `budget_rv38.py` a550a0e1b47fb8e11059c0afa546fa1a; `read_rv38.py` 58445bccf5f505008955b085351d6805;
  `stub_rv38.py` 72d9b73e5bec502a84ca61bbc9b7f20d; `dry_run_rv38.sh` 4077329ddef11edb5b07dcd0654b3688; `backup_rv38.sh` d0c87063db7b807b81f21d3c5a7f992c; `power_rv38.py` 73032e621f1a7f7ef959d7a36ace8f39; `price_rv38.py` 2dcfee85c927e5e1965a28de9abe1a5e;
  `anchor_cards_rv38.tsv` ecd3cfef672a68d7e1ce602384cf1c75; `make_pins_rv38.sh` e9598711852fd96f193a7d9861595769; `PINNED_MD5.txt` 73e4e66dbe831b2cbaeb7555be74ee5f; analysis/rv38_s.py aa0c799dc69bef749fa0f02ed3a7647b (its byte-identical cluster copy is one of the
  25 files in code/rv38/an/analysis for dry run step 5: rv38_s.py, the 22 analysis modules it imports, rv32_s.json and rv37_s.json; md5 of their "md5  name" lines in a fixed order fff93797721188d0fa7f64c2523bd546, on the laptop and the cluster alike, listed in dryrun_rv38/an_copy_md5_read3_20261208.txt); the restore helpers `restore/make_restore_list_rv38.py` bf92dd5077e164d909f9a7aa905e79b0; `restore/restore_rv38.sbatch` c8d0b32a90713a5b0ad5c6953ef69ad1; `restore/restore_rv38.tsv` b80ba7f8776bc43cddcc529eda5a88d8; `restore/members_final.txt` e9973d5fc83c04f5122e9d65f839b098; `restore/members_final_dot.txt` 85f45830c21c921d4ffc1db9bc446ef7; `restore/members_batch2small.txt` c1e7713c95b6179efcec433f43c2992e; `restore/drive_files.tsv` e1c410223274ca7cf954f6b7aeac1cdf. What each file does:
  `make_rv38_data.py`; `rv38_forms.py` (every form's line rule, candidates and parser, imported by the builder, the scorer, the reader
  and the analysis, so all read a line the same way; form W's parser: the text after "Prediction: " must match "\<A\> beat \<B\>" or
  "\<A\> and \<B\> drew", each name matched to the home or away club after lowercasing and removing punctuation, exactly, or else to the
  club sharing the longer common prefix of at least 3 characters; a tie between the two clubs, or two names that map to the same club,
  is malformed, as is anything else); `form_probs.py`; `tokcheck_rv38.py`; `cpu_real_rv38.py` and `cpu_real_rv38.sbatch`;
  `rv38_job.sbatch`; `submit_rv38.sh`; `budget_rv38.py`; `read_rv38.py`; `stub_rv38.py`; `dry_run_rv38.sh`; `backup_rv38.sh` (rv37's
  backup script with this round's Drive folder and marker file); `power_rv38.py` and `price_rv38.py` (the arithmetic above);
  analysis/rv38_s.py.
- **New data** (md5 recorded after the final free dry run): data/prompts_rv38 (forms W, T and SR: training and evaluation files),
  train_W.jsonl fb46e4dc34d80f8fabc2ad479e9439b5; eval_W.jsonl 6b4f689e2fa4d5d0ae11df11bda9a04a; train_T.jsonl
  7365c215e0f8567a63f783abbc2a6855; eval_T.jsonl ac95af169623b019b68d83172eccdfbf; train_SR.jsonl e28e545be90351aea5335a58f98f540d;
  eval_SR.jsonl bd1a2d0e4e3faa31d86ed309ace6a6d0; MD5SUMS 5e901296b5ff80b49bae7e731d72efdf; manifest.json
  2bbb4cef45d3d289284b203832219644. The cluster copies are identical (checked by the job).
- **analysis/rv38_s.py** runs on the laptop with `nice -n 10` (as analysis/rv37_s.py was run; a few minutes of CPU) after batch 3 is
  read and backed up. Modes: `--known-answer` (dry run step 6; then the widths, which print widths and chances only; exits non-zero
  on any mismatch); the registered run `--results results_rv38 --rv32 <rv32's results> --prompts data/prompts_rv32 --runs <the run
  log's list of runs present> --drops <the run log's list of forms that cannot be read> --manifest
  rerun/restore_dec7/RESTORE_MANIFEST_rv38.tsv --out analysis/rv38_s.json`, and the same with `--expect '<readings as JSON>'` (no
  `--manifest`) for the stand-in scenarios (exits 1 unless the readings equal the expected ones; 3 when it refuses its inputs: files
  that differ from the run list, both or neither label sources, a mass under 0.5 not in the drop list (form SR: the 108 rows' total
  or the result lines' mass after a score), a reused rv32 file whose md5 differs from the manifest). Keys of rv38_s.json:
  cells.<tag or pooled>.<comparison>.{point, ci95, ci90, p, p_holm, df, full_recall, point_n, ci95_n, ci90_n, ci90_n_f_fixed,
  reading, adjusted_reading, placebo_minus_control, names_hidden_check (with controls_used), e3_beside_bounded};
  cells.<tag>.NG.<form> and cells.<knowing tag>.NG_T_family_N; placebo.<type>; e3; sm; consistency; tests.{t1, t2}.{status, pooled,
  per_model, sm_case, ng_t}; words.{answer, pooled, per_model}; reported.{written_line, per_form_vs_controls, placebo_per_form,
  t_informative}; descriptive.{levels, mass, mass_parts_SR, result_lines_mass_SR, sharpness, accuracy, p_true_score_SR,
  sr_written_result_follows_written_score, written_mix, truth_mix, splits}; drops; rv32_md5_checked; summary. Every guard raises an
  error explicitly rather than using assert, which some builds strip.

## Not in this round
- The fake-target and League Two arms (real targets only; see Why).
- Five seeds (three suffice for the counted contrasts: from rv32's club and seed errors, two more seeds would narrow each interval by
  about 4%; the club term dominates).
- A words line without club names; other leagues; the 70B, Llama-3.1-8B-Instruct, the Gemma models and Mistral-7B (see Models).
- A size-matched control for Mistral-Nemo (12B against 7B controls). The counted measures compare forms inside each model, so size
  does not enter them; it enters only the reported per-form readings against the controls.
- The earnings form stage (owner's Dec 8 yes, up to 20 GPU-hours of the football 80, only if the finance probe finds earnings memory
  in at least two open models; its own registration and its own pilot price). Nothing of this round's cap is reserved for it; the guard
  holds its 20 inside the 80.

## Open before the stamp (the coordinator closes each; none may stay open)
1. A short third read of the parts changed after the two reviews, every blocking point fixed, with tables below.
2. The new code and data listed under "Code and data" are written.
3. The free dry run passes, with its results in the run log, including the measured widths and their implied chances (and the
   precision rule's report to the owner if any applies).
4. Every md5 marked "to fill" above.
5. The restores from Drive, each checked against restore_map.tsv.gz.
6. RUN_STATE.md and PLAN.md say where this round stands.

## Run log
(Filled in as the round runs: the dry run, the stamp time, each stage's jobs, cards, times, checks, GPU-hours and backups. Nothing above
changes, apart from a stamped amendment under the pilot's amendment rule.)

### Dec 8, 2026: what the attempt cut off by the usage limit had done (about 2:51 to 3:09 am ET), found at 5:52 am ET
- **The registration** was revised after the two reviews (the change table above, "Every item, what changed, and where"); the
  coordinator committed that version at the resume (0b36671). Read again in full at the resume: every BLOCKING and MAJOR item of both
  reviews has its fix in the text (table above); nothing in it was undone.
- **Code** written in rerun/rv38/: make_rv38_data.py, rv38_forms.py, form_probs.py, tokcheck_rv38.py, cpu_real_rv38.py and .sbatch,
  rv38_job.sbatch, power_rv38.py, price_rv38.py, and the restore helpers in rerun/rv38/restore/ (make_restore_list_rv38.py,
  restore_rv38.sbatch and the lists it made). Six of these were copied to the cluster's code/rv38 (kept unchanged in
  code/rv38_old_cutoff_20261208/ before the new copies went up). Not yet written: read_rv38.py, stub_rv38.py, budget_rv38.py,
  submit_rv38.sh, dry_run_rv38.sh, backup_rv38.sh, analysis/rv38_s.py.
- **Data**: data/prompts_rv38 built (MD5SUMS 5e901296b5ff80b49bae7e731d72efdf), the same files on the laptop and the cluster.
- **Exclusion lists**: rv38 added to analysis/hidden_names.py (both lists) and analysis/rv9_s.py, before any answer file of this
  round exists (owner's standing rule). Checked at the resume; kept.
- **Restore, half done**: the Nov 24 final archive streamed to the cluster's incoming_rv38/ (2,261,086,660 bytes; md5
  264533b020582e27f47a2c7eb2f88c79, equal to Drive's, rechecked 5:58 am ET) and its 621 listed members extracted; the second archive
  (rv32_batch2_small.tar.gz, rv32's six adapters) stopped at 600,305,664 of 1,340,432,860 bytes. The partial file is kept, renamed
  rv32_batch2_small.tar.gz.partial_cutoff_20261208. Nothing was installed.
- **Cluster jobs**: one CPU job, 14147403 (pr-rv38stub-restore-final), cancelled by that attempt before it started (0 s). No GPU job
  of this round has ever been submitted. sacct from 2026-12-08 shows no other rv38 job.

### Dec 8: free dry run, step 2 (the four real tokenizers and chat templates; CPU jobs 14149423-14149426, 6:32-6:37 am ET)
A first submission (14149356-14149359, 6:30 am ET) stopped in every model at the same line: three training scores (6-1, 1-6, 6-3) lie
outside the 36-score grid, so the true SR answer was not among the 108 scored rows. tokcheck_rv38.py now builds each training answer's
own first line(s) through form_probs.build itself (candidate list replaced for that call only) and the jobs were run again. Result:
**TOKCHECK PASSES in all four models.**
- TRL's own prepared text (train_adapter.py run unchanged, tiny stand-in model, train() replaced by a capture): the true candidate's ids
  are the first ids of TRL's text in 224 of 224 rows (192 training, 32 evaluation) of every form, in every model. Longest prepared
  text 248-279 tokens (limit 768); longest test prompt 197-216 tokens.
- Start ids: Llama-3-8B 128000 once (last ids 570 128009); Mistral-Nemo 1 once (last 1577 2); Qwen2.5-7B no start token (its
  template's 151644 first); OLMo-2-7B 100257 first and last (its start and end token are the same id, as the implementation review
  expected). Scorer and training text agree in every model (checked through TRL's text above).
- Every test prompt of the four files builds in every form (380 of 380 x 4 x 4) with the cut on a token boundary and the prompt a
  prefix. Candidate lengths differ inside a batch for form T in Mistral-Nemo and Qwen2.5-7B (5-7 tokens) and for form SR in all four
  (11-13), so the padded path is used there.
- result_probs.py's three sequences equal form L's in 1,520 of 1,520 prompts (Llama-3-8B and Qwen2.5-7B): the reused label runs were
  scored on the same token sequences as form L's new runs.
- Mistral-Nemo, default against fix_mistral_regex=True: 0 of 2,416 texts and 0 of 1,225 distinct candidate lines differ (rv22: 0 of
  4,184).
- Broken on purpose: a candidate ending in a blank line refused 32 of 32; a candidate built without the chat template refused 32 of
  32.

### Dec 8: free dry run, first full pass (CPU job 14149406, 6:29 am ET, folder dryrun_rv38/run_20261208_062958)
Before it, one stand-in task on the login node (o7i form L, stand-in "smoke2") found one fault: the card name's spaces split the
stand-ins' environment line in rv38_job.sbatch; fixed (an array of settings) before the job.
- Step 1 (data): the cluster build equals data/prompts_rv38 (MD5SUMS identical); rv32's form-L and test files pass every form rule;
  the registered test figures came out again (draws 24.2% and 27.4% on 380, 21.5% and 33.0% on 200; off-grid 1-6, 8-0, 0-9, all in the
  first 200; highest total 9; 20, 20, 15 and 25 clubs); 7 broken inputs refused.
- Step 4 (the job with stand-ins, 17 pilot tasks and 3 x 14 batch tasks): every task done; pilot reader 0 faults (reproduction 8 of 8
  through the restored references in all four models; the reuse check "exact"; the training anchor passed); batch 1 reused the
  pilot's 14 adapters and trained nothing, batches 2-3 trained; batch-1 reader's only faults are its agreement checks (stand-ins know
  no football), batches 2-3 readers 0 faults; 241 stand-in calls checked (program, files, model folder, settings, MAX_NEW, seed,
  offline Hub, no token). 20 refusals fired, each for its reason (card, model, form, seed, pilot seed, changed code, changed data, a
  setting in the environment, HF_TOKEN, a token file, pilot limit, batch limit, host memory, a second run, check task outside l3i/q7i,
  anchor outside the pilot, array task past the forms, a pilot adapter whose training inputs changed, a run listed as cut, batch 1
  without the pilot's adapter). 11 broken outputs caught (failed training, short file, out-of-order answers, non-finite
  log-probability, prefix mismatch, missing candidate row, malformed first line, reproduction miss, result_probs.py drifting from rv32's
  openings, a training anchor that misses rv32's losses, a record whose training-file md5 does not match its slot).
- Step 5 (analysis on stand-ins): scenarios (a), (b), (c), (d), (f), (g), (h), (i), (j), (k), (l), (l2), (m), (n) gave their
  expected readings; (e) did not (below); cross-checks of other scenarios' expectations refused as they should.
  - **(e) failed its stand-in expectation as first written** (Test 1 "failed in part"): its stand-in, SR forecasts sharpened from the
    prompts' Elo ratings in all four models, gave the sharper form only D_n about +0.05 of full recall (pooled 90% interval [-0.02,
    +0.11]), "bounded" in every model, so the placebo could not fire and Test 1 read "failed" (no counted "reaches", as registered).
    A desk check on the same stand-in forecasts: sharpening by 2, 3, 4 or 6 gives D_n +0.046, +0.062, +0.066, +0.069; a form that shies
    from draws gives at most +0.06. So the real seasons' predictability cannot make a form look like memory at this round's margin.
    Its stand-in expectation was cut back to the registered one ("no counted reaches") and scenario (e2) added, with a form effect
    strong enough to fire the placebo (change table). The cross-check "(e) against (a)'s expectation" passed for the same reason (the
    two read alike) and was replaced by "(e) against (b)".
  - (d)'s widths were about 1.4 times the registered ones, short of "twice": club-level noise was added to its stand-in and a width
    check added to the dry run (change table). (d)'s expectation had been reset to the registration's words before its output was read.
- Step 7: flag calibration PASS: rv32's 6 runs and rv36's 12 runs raise no fault flag; the draw flag fires on 18 of rv33's answer
  files. Batch 1's agreement references (2025-26, the 200 main matches, stated result read by the same "Prediction:" rule as batch 1):
  rv22's Mistral-Nemo seed-42 known-real 50.5% (file md5 64c39586a327a0aac40505b577c9fdb3), the main design's OLMo-2-7B seed-42
  known-real 38.5% (a20b5c314383290576b146c484a63a33). Batch 1's form L must land within 10 points of these.
- Step 8: the guard's self-test passes, also under python -O; on the real cluster it refuses 40 GPU-hours for rv38 (round sum 40 of 32;
  football 67.95 of 80 with the earnings stage's 20 held) and lets the pilot's 8.5 through (36.45 of 80); submit_rv38.sh DRY=1 prints
  the pilot's 7 arrays and submits nothing, and refuses batch 1 before it is released.
- Step 9: the four models' cached revisions are the registered ones (8afb486c..., 04d8a905..., a09a3545..., 470b1fba...), snapshots
  present, offline; no token file.
- Steps 2-3 were not yet finished when this job started (8 "no output yet" lines), so this pass is not the dry run of record.

### Dec 8: dry run step 6 on the laptop (analysis/rv38_s.py --known-answer, first 6:18 am ET; repeated about 6:45 am ET on the final
file, md5 5f88e57103f6ea12814da84a6fe4e479, same result; that output and its widths file are kept in rerun/rv38/dry/old_before_read3_20261208/;
repeated again at about 8:38 am ET after the third read, below)
**KNOWN ANSWER PASSES**: form L's cell RPS on rv32's restored outputs equals analysis/rv32_s.json's in all 8 cells to 1e-9, and the
names gains equal h2 and h3 (Llama-3-8B +0.145486 [-0.644659, +0.935631]; Qwen2.5-7B +0.397025 [-1.003156, +1.797207]);
rps_result equals r9_g2.rps3 on every row; perfect and uniform forecasts give 0 and the closed form (results and totals); no spread
gives a zero-width interval; with no club shared, dyadic over independent variance 0.9916 (within 5%); a form against an exact copy
of itself is 0 with a zero-width interval; Q equals G when every result line follows its score (to 1e-12, float summation order);
broken on purpose: a 1e-3 change in one log-probability is seen, a reordered row refused.
**Widths only** (rerun/rv38/dry/widths_rv38.json; t at the measured degrees of freedom, first Holm step; never a point value):
- (1) two separately trained sets inside Llama-3-8B (rv32's known-real and League Two real arms, 380 + 380): standard error 0.030 of
  full recall (df 22; 95% half-width 0.062), against the registration's planning value 0.054. Per model: "reaches" at 0.15 of full
  recall 0.98, at 0.20 1.00, "bounded" at no effect 0.98; pooled (correlation 0.3): "reaches" at 0.15 1.00, "bounded" 0.98, Test 1
  "held" at 0.15 in both models 0.92.
- (2) the grid-summed result against the label inside Qwen2.5-7B (rv17's grids, rv32's labels, 200 matches scaled to 380): 0.016
  (df 9.3), with the caveats stated (cards, scaling).
- (3) names gains from rv32's runs: 0.018 (Llama-3-8B) and 0.031 (Qwen2.5-7B) of full recall; "bounded" at no effect 0.98 and 0.92.
- (4) totals: names gain of the grid's totals 0.014; the rough D(ST - T) width 0.008 (width (2) times the totals-to-results ratio of
  the grids' names-gain widths, 0.014 / 0.029).
- (5) with memory planted on the 80 of 200 matches where most of the main design's five Llama-3-8B seeds wrote the exact score:
  0.042 at D_n 0.15 and 0.047 at 0.20 (memory widens the error by about 40-60%); per model "reaches" 0.74 and 0.90, pooled "held"
  0.88 and 0.99.
- The precision rule (tell the owner if a counted cell's "bounded" at no effect or "reaches" at 0.20 is under 0.6) does not apply.

### Dec 8: dry run step 6 again after the third read (laptop, about 8:38 am ET; analysis/rv38_s.py md5 aa0c799dc69bef749fa0f02ed3a7647b)
Command, with nice -n 10, from the repo, R=rerun/restore_dec7: `python3 -B analysis/rv38_s.py --known-answer --rv32
$R/rv38_inputs/results_rv32 --prompts $R/rv38_inputs/data/prompts_rv32 --rv17 $R/rv38_inputs/results_rv17/grid/q7i --main-l3i
$R/rerun/r8h1/results/l3i --main-l3i-10s $R/rerun/r10s/results/l3i --widths-out rerun/rv38/dry/widths_rv38.json` (output
rerun/rv38/dry/known_answer_rv38.out, md5 b09c10eda8d8b548ddb9572fb2874e52; widths md5 d15a3f5f864c6386f489b120db3b2ee2). **KNOWN
ANSWER PASSES** with the same values as above. The widths are the same; only the chances of "bounded" changed, because the third read
(M2) found that the chance left out the 95% interval's lower end (a detectably positive point is never "bounded"):
- (1) per model and pooled, "bounded" at no effect 0.96 (was 0.98); Test 1 "held" at 0.15 in both models (before the placebo) 1.00
  (was 0.92: the old function counted a per-model point between 0.062 and 0.099 as "bounded", which the rule does not).
- (3) names gains "bounded" at no effect 0.96 and 0.92 (was 0.98 and 0.92). (2) and (4) at no effect 0.98 (was 0.99). (5) unchanged
  (there the margin binds).
- New, the rule at the measured widths (w1_rule_chances): "bounded" needs a point below 0.062 per model and 0.050 pooled (the
  margin alone would allow 0.099 and 0.109). With no memory and a form effect of SR over L in all four models of 0, 0.03 and 0.05 of
  full recall: pooled "bounded" 0.96, 0.80, 0.50; per model 0.96, 0.86, 0.66; a control's placebo fires 0.04, 0.14, 0.34 (either
  control 0.07, 0.27, 0.57); Test 1 "failed" about 0.89, 0.58, 0.22. NG(T) at the grid totals' width 0.014 (w4_ng_t_rule_chances):
  with a names-hidden artifact of 0, 0.02 and 0.065 of full recall, "bounded" 0.96, 0.75, 0.01 and the placebo fires 0.04, 0.25,
  0.99; at rv32's Qwen names-gain width 0.031: 0.92, 0.80, 0.28 and 0.04, 0.08, 0.51.
- The precision rule still does not apply.
- (A first attempt of this repeat, the same minute, pointed --main-l3i at rerun/r7f2/results, which is not the main design's
  Llama-3-8B; it gave 66 of 200 known matches instead of 80 and was discarded before any use; the command above is the one of record.)

### Dec 8: free dry run, step 3 (the real models on the CPU; CPU jobs 14149360-14149363, from 6:29 am ET; AllocTRES cpu=16, no GPU)
Each job imports form_probs.py's own functions with the device as a parameter, loads the model at its registered revision from the
offline cache, and fails on any miss.
| Model | Agreement, float32, base model, 8 prompts, every candidate: largest one-at-a-time vs batched / vs full pass (limit 1e-4) | rv32's seed-42 form-L adapter, 4-bit NF4 on the CPU, 12 prompts (limits 0.03, 90%, 0.5; 1e-5) | Main-design anchor, "Prediction, then Score" rows, 4 prompts (mass >= 0.5) | Job |
|---|---|---|---|---|
| Llama-3-8B | L 0 / 1.4e-5; W 3.8e-5 / 1.8e-5; T 3.6e-5 / 2.2e-5; SR 3.1e-5 / 1.4e-5 | mean abs. difference from rv32's saved GPU values 0.012; same likeliest 11 of 12; mass 0.98; result_probs.py itself vs form_probs.py's form L 3.0e-7 | runs_r10s/l3i/known_real_s45: 0.89-0.98 | 14149360, 46:04, PASSES |
| Qwen2.5-7B | L 1.5e-5 / 2.8e-5; W 2.8e-5 / 2.5e-5; T 5.3e-5 / 5.7e-5; SR 5.5e-5 / 2.5e-5 | 0.006; 11 of 12; 0.90; 2.9e-7 | runs_r8h1/q7i/known_real_s42: 0.74-0.89; Spearman against rv17's stored grid of the same adapter and prompt 0.976, 0.981, 0.990, 0.982 (>= 0.9) | 14149361, 45:48, PASSES |
| OLMo-2-7B | L 9.1e-6 / 1.8e-5; W 1.1e-5 / 2.2e-5; T 1.5e-5 / 1.4e-5; SR 4.5e-5 / 2.0e-5 | (no reused runs) | runs_r22/o7i/known_real_s42: 0.95-0.99 | 14149362, 42:31, PASSES |
| Mistral-Nemo (MERGE_SYSTEM=1, bfloat16 settings; float32 here) | L 1.4e-5 / 1.5e-5; W 1.5e-5 / 1.7e-5; T 2.0e-5 / 1.3e-5; SR 2.8e-5 / 2.7e-5 | (no reused runs) | runs_rv22/mn/known_real_s42: 0.96-1.00 | 14149363, about 70 min, PASSES |

So every model's template, lead, merged system text (Mistral-Nemo) and two-line cut went through a trained adapter on the real weights
before the stamp, with the candidates holding 0.74-1.00 of the probability (rv39's failed probe: medians about 1e-23 to 6e-8). NF4 runs
on the CPU through bitsandbytes' CPU backend, so the registered 4-bit load (not the float32 fallback) was compared with rv32's GPU
values. The largest disagreement between scoring paths anywhere was 5.7e-5 in log-probability. Outputs: dryrun_rv38/cpu/
cpu_real_<tag>.json and tokcheck_<tag>.json on the cluster (backed up to Drive, below).

### Dec 8: the free dry run before the third read (CPU job 14149564, 7:40:03 to 7:52:44 am ET, folder dryrun_rv38/run_20261208_074003; the dry run of record is now job 14150894, below)
Run after steps 2-3 ended (Slurm dependency), on the final code: every file in rerun/rv38/PINNED_MD5.txt (md5
0c761844816cde1b96ba399dbaa0f061, the cluster copy identical) and the cluster's analysis copy (25 files, the same md5 as the repo's;
dryrun_rv38/an_copy_md5.txt). Changes after the first pass, all before this run: tokcheck's true-candidate fix (step 2), the stand-ins'
environment quoting, the job's model revision pinned (it now refuses any cached snapshot other than the registered revision: before,
it took the first snapshot listed, which was the right one but only by luck of there being one), scenario (d)'s club noise and width
check, scenario (e)'s stand-in expectation and the new (e2), and the rv33 count key in the flag calibration.
**Result: DRY RUN PASS, 105 checks passed, 0 failed** (log rerun/rv38/dry/dry_run_rv38_14149564.out, md5
73224f02c5a4ade8c11b89f3141fef47).
- Steps 2-3: the eight outputs (tokcheck and cpu_real for each model) present with no failure.
- Step 1 as in the first pass; step 4 as in the first pass (17 + 42 stand-in tasks, 241 calls checked, 20 refusals, 11 broken outputs
  caught).
- Step 5: all 16 scenarios gave their expected readings: (a) Test 1 failed, Test 2 failed, words "no"; (b) held, held, "no"; (c) held,
  held, "yes"; (d) no counted reaches, mostly inconclusive, widths 1.81 (pooled, 0.136 against 0.075) and 2.2 (per model, 0.206
  against 0.093) times the registered ones; (e) no counted reaches; (e2) placebo fires, pooled SR - L "inconclusive", Test 1 failed in
  part; (f) Test 2 failed through NG(T) "reaches"; (g) placebo fires, knowing cells "inconclusive", Test 1 failed in part; (h) pooled
  reaches but Mistral-Nemo "bounded", Test 1 failed in part; (i) the contingency's reruns read; (j) W seed 44 cut; (k) "reaches, not
  confirmed by names hidden", no counted reaches; (l) Qwen2.5-7B the only placebo; (l2) Test 1 and words "not completed"; (m) Test 1
  failed with the "SM reaches" sentence; (n) NG(W) and E3 for W "cannot be read" in Mistral-Nemo, words "no". Eleven cross-checks
  (another scenario's expectation against these outputs) refused as they should; five refusals of inputs (both and neither label
  sources, a run list that still lists a cut run, a cut run present but not listed, a mass under 0.5 not in the drop list).
- Step 7: flag calibration PASS (rv32 6 runs and rv36 12 runs with no fault flag; the draw flag on 18 of rv33's 24 answer files).
  Batch 1's agreement references written to the cluster's logs/rv38/agree_refs_rv38.json (md5 607f29fe091c6767558ae6dee8568bab;
  repo copy rerun/rv38/dry/): Mistral-Nemo 50.5%, OLMo-2-7B 38.5% (stated result, 2025-26, the 200 main matches).
- Steps 8-9 as in the first pass (the guard refuses 40 GPU-hours, lets the pilot's 8.5 through; the four revisions as registered).
- GPU-hours of this round so far: 0 (every dry-run job ran on CPU: AllocTRES without a GPU, e.g. cpu=16,mem=128G for Mistral-Nemo).

### Dec 8: the third read's fixes on the cluster, and the first dry run on them (CPU job 14150657, 8:46:10 to 9:02:58 am ET)
- The third read (8:13 am ET) listed 2 blocking and 5 major items; their fixes and the minors' are in the last change table. The
  cluster's code/rv38 was first copied unchanged to code/rv38_before_read3_20261208/ (49 files); the changed files went up at about
  8:39 am ET with their md5 compared (cl.sh put), and every file in the new PINNED_MD5.txt matched on the cluster. The cluster's
  analysis copy (code/rv38/an/analysis, 25 files) equals the repo's (digest fff93797721188d0fa7f64c2523bd546 on both sides; list in
  dryrun_rv38/an_copy_md5_read3_20261208.txt). form_probs.py, rv38_forms.py, tokcheck_rv38.py and cpu_real_rv38.py did not change, so
  steps 2-3 (the real tokenizers and the real models on the CPU) were not repeated; their outputs were read again by step 2-3's lines.
- The CPU partition was full (20 of 20 nodes, 185 jobs waiting), so the pending job was moved to the GPU partition without asking for a
  GPU (AllocTRES cpu=4, mem=24G, no GPU; the guard counts it zero). The same holds for the jobs below.
- Result: 137 passed, 3 failed (log rerun/rv38/dry/dry_run_rv38_14150657.out, md5 401a09bfd0549eabc78f34382e907259). (1) The new check
  "the printed release command runs against the real guard" expected exit 0, but the stand-ins' loop times are made up and large, so
  the guard rightly answered NOT RELEASED FOR BUDGET (36.42 of 32): the check's expectation was wrong, not the code; it now requires a
  verdict line and exit 0 or 1. (2, 3) Scenario (s): its stand-in, Qwen2.5-7B's total line flattened on the names-hidden 2019-20
  prompts, gave a names gain of only 0.35 RPS points (0.04 of full recall), 95% interval [-0.06, +0.76] RPS points, so by the rules
  the placebo did not fire; the analysis read it correctly and the stand-in was too weak for the
  situation it names. Its stand-in now moves half the line's probability to 9 goals on those prompts; its expected readings are
  unchanged. A one-scenario CPU job (14150882, 55 s, cpu=2) then gave (s)'s registered readings (placebo for NG(T) fires; both knowing
  NG(T) "inconclusive"; Test 2 "failed in part"; Test 1 "held") before the full repeat.

### Dec 8: the free dry run of record after the third read (CPU job 14150894, 9:05:41 to 9:23:36 am ET, folder dryrun_rv38/run_20261208_090541)
On the final code (PINNED_MD5.txt md5 73e4e66dbe831b2cbaeb7555be74ee5f, every listed file equal on the cluster; the analysis copy as
above). **Result: DRY RUN PASS, 140 checks passed, 0 failed** (log rerun/rv38/dry/dry_run_rv38_14150894.out, md5
b84b548a96013404ec6f38133c7d1887; AllocTRES cpu=4, mem=24G, no GPU).
- Steps 1, 2-3 (outputs read again), 7, 8 and 9 as before; the guard lets the pilot's 8.67 through (round 8.67 of 32; football 36.62 of
  80 with the earnings stage's 20 held).
- Step 4: 17 pilot and 3 x 14 batch stand-in tasks done; 265 stand-in calls checked (program, files, settings, seed, offline Hub, no
  token); 24 refusals fired, the 20 earlier ones plus form L for Llama-3-8B at a batch without the contingency file and at the pilot
  with it, a contingency file with another line, and a check task over 0:20:00; 13 broken outputs caught, the 11 earlier ones plus form
  SR's result lines at 0.3 (reader: "result lines' mass after a score 0.300 < 0.5" and "candidate mass (108 rows) 0.270 < 0.5") and a
  retry that finds an output written by other code (the task fails: "existing output ... has no matching .meta"); a check task 5e-4 off
  rv32's openings reads "environment, continue" with no reuse fault; the pilot reader prints each model's reuse reading (clean
  stand-ins: "exact").
- The contingency: form L of l3i and q7i rerun in batches 1-3, trained in each (batch 1 included), 6 of 6; the batch-1 reader reads form L
  for both and its only faults are the agreement checks (stand-ins know no football); the batch-2 and batch-3 readers find no fault.
- The reprice reader: its self-test passes (limits worked out by hand, the floor and the rounding); from the stand-in pilot logs it
  writes 16 batch-1 limits (14 runs and the contingency's 2), refuses to write over them a second time, and prints a release command
  that runs against the real guard (here NOT RELEASED FOR BUDGET, 36.46 of 32, because the stand-ins' loop times are made up); from the
  stand-in batch 1 it writes 16 batch-2 limits, adding the pilot's training time to the runs that did not train.
- submit_rv38.sh (DRY, a folder of made-up stage records): batch 1 with the contingency gives 16 arrays in the registered order SR,
  L, T, W, each across l3i, q7i, o7i, mn; without it, PART "SR L" gives SR for all four and L for o7i and mn.
- Step 5: all 21 scenarios gave their expected readings, the 16 earlier ones and (o) words "yes" with adjustment 2 using Qwen2.5-7B's
  E3 alone; (p) the placebo fires and the pooled "reaches" stands, Test 1 held; (q) "reaches, not confirmed by names hidden" pooled
  and in Mistral-Nemo, Test 1 failed in part; (r) "negative" pooled and in both knowing models, Test 1 failed in part, words "mixed";
  (s) the NG(T) placebo fires, Test 2 failed in part. 17 cross-checks refused as they should; 6 refusals of inputs, the new one a form-SR
  run whose result lines hold under 0.5 and that the drop list does not name.
- GPU-hours of this round so far: 0.

### Dec 8: backups (Drive, own client, gdrive-new:backups/parser-rescue/2026-12-08/rv38/; streamed through the laptop, md5 equal on both sides)
- rv38_dryrun1_20261208_064906.tar.gz (md5 726f7ac4ebf632e071c2ffb5293e8b13, 235 files): code, data, logs, restore manifest, the first
  pass's records.
- rv38_dryrun_20261208_075308.tar.gz (md5 2d906963c89f00999f4421887e765330, 256 files): the same for the dry run of record, with the
  step 2-3 outputs. Not copied, because they can be rebuilt exactly from the pinned code: the stand-in trees (results_rv38_stub,
  runs_rv38_stub, the scenario results). The restored inputs stay on Drive where they came from.
- rv38_dryrun_read3_20261208_092442.tar.gz (md5 26853354c0a60fb7b8d1affa9af36778, 546 files, cluster count equal; marker in
  logs/rv38/backups_rv38.tsv): code/rv38, code/rv38_before_read3_20261208, data/prompts_rv38, logs/rv38, the analysis-copy list, and
  every record of the two dry runs after the third read (14150657 and 14150894) except the scenario result trees (2.4 GB each,
  rebuilt exactly by the pinned code): their reader outputs, job logs, limits files, stand-in calls, the rebuilt data and each
  scenario's analysis output, run and drop lists; and the one-scenario job's log. Laptop files copied to
  laptop_step6_read3/ in the same Drive folder, md5 equal: widths_rv38.json d15a3f5f..., known_answer_rv38.out b09c10ed...,
  dry_run_rv38_14150894.out b84b548a..., dry_run_rv38_14150657.out 401a09bf....

### Status at the end of this step (7:54 am ET Dec 8)
Open before the stamp (list above): 1, the short third read of the parts changed after the reviews, including this step's build
changes in the change table: not done (the coordinator's next step). 2-5: done (code and data written; the free dry run passed; every
md5 filled; the restores checked against restore_map.tsv.gz). 6, RUN_STATE.md and PLAN.md: left to the coordinator. Not stamped. No
GPU job submitted.

### Status before the stamp (9:27 am ET Dec 8)
Open before the stamp: 1, the third read: done (notes/review3_rv38_dec8.md), every BLOCKING and MAJOR item fixed (last change table).
2-5: done again on the final code (the dry run of record 14150894 passed, 140 of 140; step 6 repeated; every md5 above refilled from
the files). 6, RUN_STATE.md and PLAN.md: left to the coordinator. No GPU job of this round has been submitted; GPU-hours used 0.

## Reviews of this file: each item, what changed, and where
Two independent reviews of the 2:38 am version (md5 4bf0b6a6...), Dec 8. "Design" = scratchpad dec8/review_rv38c_design.md;
"Impl" = dec8/review_rv38c_impl.md. Every BLOCKING and MAJOR item is accepted; minors are accepted unless a note says otherwise.

| Item | What changed | Where |
|---|---|---|
| Design B1: Test 1 counted the grid's result G, but its question, gate and sentences are about the written result line; the c >= 0.95 bound was mis-stated (per match, wrong scale, pooled over seasons) | Form SR now scores 108 two-line rows (each score line, then each result line) on every prompt, so the written result line's teacher-forced distribution Q is measured on all 380 + 380 matches, names shown and hidden. Test 1 counts Q (the review's optional fix, which fits the budget: SR priced +25%). G's comparison and c per season are reported; the bound sentence is corrected; the c gate (old adjustment 3) is removed because Q needs no bridge; the "held" sentence names what is counted | Why, item 1; The four answer forms; Candidates ("What form SR records", "Form SR's distributions"); Measures; Adjustments (closing note); Test 1; What the paper says; scenario (h) rewritten |
| Design B2: rv17's grid names gains (Qwen +1.79, about +0.065 of full recall more than its label) are known and unstated, and weaken adjustment 2 | rv17's and rv15's values added to "What was known" with their sources; adjustment 2 made relative to the controls (E3_k - E3_c at least half of D_k - D_c); stand-in scenario (k) with rv17's offset; the controls' NG for SR expected near +0.07 | What was known; Measures (E3); Adjustment 2; Reported; Expectation (controls); dry run 5(k) |
| Design M1: power overstated (normal, not t), and needing "reaches" in each model makes "held" unlikely at the expected effect | Every chance recomputed with t at 20 df and the Holm step stated (rerun/rv38/power_rv38.py); the counted decider of each test is now the pooled cell of the two knowing models, with "held" also needing neither model "bounded" or "negative"; dry-run width (5) with planted memory; the precision rule uses t; Expectation restated; the paper says "failed in part" near 0.15 does not show absence | Why ("pooled"); Sample sizes; Measures (pooled cell); Tests 1-2 and words; Expectation; What the paper says |
| Design M2: under the grid measure, "failed" means the score line lost its memory, not that order does not matter; the 40% in the failure sentence is the score written second | Manipulation check SM (names gain on P(true score) in SR's grid) with a fixed reading; failure sentences by case (SM reaches / SM bounded / otherwise); scenario (m) | Measures (SM); Test 1; What the paper says; dry run 5(m) |
| Design M3: an unreadable control turned a counted test into "failed in part" | Placebo uses the other control alone; neither readable: "not completed"; scenario (l) | Adjustment 1; How the paper counts; dry run 5(l) |
| Design M4: release rule and guard disagree; partial batches had no order; rv39's figure stale; the price script cut T before W | Release arithmetic counts the last batch as the guard holds it (1.3 x price + 10 min staging per task); batch 1 priced without training; fixed part order (SR, L, T, W, never a knowing form without both controls'); rv39 at its 1.073 used; rerun/rv38/price_rv38.py follows the registered cut order and prints every figure in the table | Approvals; Budget (prices, table, release rule, parts) |
| Design minor 1 (season mix) | Stated with the review's numbers; splits descriptive | Training, tests and decoding |
| Design minor 2 (E3 beside "bounded") | Reported beside every counted "bounded" | Readings ("bounded") |
| Design minor 3 (placebo is cross-family) | One sentence | Adjustment 1 |
| Design minor 4 (NG(T) trivially true) | T's RPS against a constant mix and the share with the same likeliest total, reported | Measures; What the paper says (Test 2 held) |
| Design minor 5 (Test 2 expectation ignores the placebo) | Restated with the placebo and the pooled power (held 0.50); the pooled design offsets the review's 0.40 | Expectation |
| Design minor 6 ("predicted what the forecaster carried" generalises) | "for totals" | What the paper says |
| Design minor 7 (width step must print widths only) | Width script prints widths and chances only; md5 and lines in the run log | Sample sizes |
| Design minor 8 (width (2) mixes cards, scales roughly) | Both caveats stated | Sample sizes |
| Design minor 9 (form L token rule has no fallback for reused files) | Fallback: rescore rv32's six adapters with form_probs.py, priced inside the contingency | Candidates (forms L and W) |
| Design minor 10 (batch-1 agreement miss has no consequence) | A fault flag | Batches; Flags |
| Design minor 11 (three trainings per card: weak reason) | Reason restated (no evidence that a shared card's training gives the same adapter; about 0.3 GPU-hours per batch at stake). Disagree that it should be measured at the pilot: a second untested change for little gain | Best possible and the gap |
| Design minor 12 (interval labels) | Mistral-7B's interval labelled 95%; Qwen's Holm p labelled with both families | What was known; Models |
| Design minor 13 (pilot batched-scoring check reads 2019-20) | Only the difference is printed | Pilot |
| Design minor 14 (guard wording) | "Used counts only ended jobs" stated (the shared tally already skips running rows) | The guard |
| Impl M1: training-text reference must be the training library's own output | tokcheck runs train_adapter.py itself with a tiny stand-in model on CPU and reads TRL's prepared ids; lengths under 768 | Candidates; dry run 2 |
| Impl M2: Mistral-Nemo regex warning cited a consistency test | rv22's 4,184-text identity cited; the dry run counts differences on every new string; consequence fixed now | Models; dry run 2 |
| Impl M3: the CPU step tested self-consistency, not trained models | rv32's adapters in NF4 on CPU with a tight tolerance (float32 fallback stated); the four main-design adapters in main-design line mode with mass >= 0.5, Qwen against rv17's grid; the step imports form_probs.py's functions | Dry run 3 |
| Impl M4: training in the rebuilt environment untested | Training-anchor task at the pilot (rv32's Llama-3-8B form-L seed 42 retrained; trainer log within 0.02); a failure triggers the contingency for both models | Runs and reused runs; Pilot; Budget |
| Impl M5: GPU memory and process layout for the batched scorer | Slots with the scorer counted (7-8B: scorer + two answer processes; Nemo: scorer alone, then two); batch shapes fixed (T 11; SR 3 x 36); peak memory logged; Nemo's price factor stated | Cards and jobs; Candidates; Budget |
| Impl M6: a names-hidden W failure dropped the whole form | Drop scoped to the version that fails; scenario (n) | Pilot ("A form that cannot be read"); dry run 5(n) |
| Impl minor 1 (OLMo-2's start token) | Sentence fixed; the dry run records the start ids per model | Models ("Start tokens") |
| Impl minor 2 (reproduction anchors under-specified) | Prompts, limit, full length, code, settings and .meta checks named | Pilot (Reproduction) |
| Impl minor 3 (pilot and batch trees) | Separate trees; adapters copied with md5 | Runs (File names) |
| Impl minor 4 (words parser ties) | A tie or two names mapping to one club is malformed; both in the broken-on-purpose list | Code and data (rv38_forms.py); dry run 1 |
| Impl minor 5 (repetition penalty and W) | Misspelled-name miss with passing mass is an explained cause that stops only W's sampled measures | Pilot; Flags ("Explained" (e)) |
| Impl minor 6 (training-text length) | Covered by M1's check | Dry run 2 |
| Impl minor 7 (first 200 and hidden files) | Both checks added | Tests; dry run 1 |
| Impl minor 8 (price script; Nemo factor) | New script in the repo following the cut order; 0.41 x 1.40 x 1.13 stated | Budget |
| Impl minor 9 (partial release order) | Fixed order | Release rule |
| Impl minor 10 (guard self-test must not rely on assert) | Stated | The guard |
| Impl minor 11 (pilot time limits) | 0:30:00 for 7-8B tasks; separate arrays per limit | Time limits; Job names |
| Impl minor 12 (CPU step run time) | Full-pass comparison on 2 prompts x 3 candidates per form; four parallel CPU tasks | Dry run 3 |
| Impl minor 13 (blinding at the pilot) | Only the difference is printed | Pilot |
| Impl minor 14 (contingency per model) | Per model for a scoring failure; both for a training failure | Runs and reused runs |
| Impl minor 15 (name nodes, environment evidence, file names) | fitz-01, fitz-20, fitz-31 named; the environment's provenance stated plainly (no record either way, hence both checks); file-name pattern stated | Cards and jobs; Runs and reused runs |

Changes made while building the code (Dec 8, from 5:52 am ET), before the free dry run passed and before any stamp; none touches a
margin, a reading rule, a prediction or an expectation:

| Change | Why | Where |
|---|---|---|
| Q written out: P(s) normalised over the 36 score lines, P(r given s) over the three result lines after s, Q(r) their sum of products | The earlier wording ("proportional to ..., normalised over the three results") allowed two readings; the code (rv38_forms.sr_dists) and the consistency c use this one | Candidates ("Form SR's distributions") |
| form_probs.py's form L against result_probs.py: within 1e-5 (was 1e-6) | The two add the same float32 terms, one in float32 on the card and one in float64; 1e-6 could fail on rounding alone. result_probs.py against rv32's saved openings keeps 1e-6 (same code, same card) | Candidates; dry run 3; Pilot |
| CPU agreement check on 2 prompts per test file (was 3) | Implementation review, minor 12 (CPU time); every candidate of every form is still checked, and the full-pass comparison is unchanged | Dry run 3 |
| The pilot's batched-scoring checks name their tests (names-shown 2019-20 and names-hidden 2025-26: 40 prompts each one at a time, 4 each for the full pass) | The earlier wording did not say which tests; two versions and both seasons are covered at half the GPU time | Pilot |
| The one-seed clause of the intervals removed; a cell needs two seeds in each form it uses | It contradicted "How the paper counts" (fewer than two seeds: "cannot be read" / "not completed"); the code follows the latter | Measures (Intervals) |
| Adjustment 2 when an E3 cannot be read: the "reaches" is not confirmed | Not stated before (only possible after a names-hidden drop, scenario (n)); the rule can only turn a reading into "inconclusive" | Adjustments |
| Holm families of the reported readings stated (controls over their four comparisons; E(m, f) over each knowing model's ten; written line over the two knowing models) | Not stated before; reported only | Reported, not counted |
| Peak card memory: the scorer logs its own; the card's memory is sampled every minute | The answer scripts are unchanged study code and cannot log their own | Cards and jobs; Pilot |
| Dry-run layout stated: steps 2-3 as their own CPU jobs, step 5 on the cluster from a byte-identical copy of the analysis modules, step 6 on the laptop | Matches the build | Free dry run |
| Exactly-zero differences have a zero-width interval (values below 1e-9 RPS points read as zero) | The stand-in scenarios give forms with no effect identical forecasts; without the guard, rounding at 1e-16 could make an interval "exclude" zero. Real runs never come near it | Measures (Intervals) |
| Stand-in scenario (e): its stand-in expectation reduced to the registered one ("no counted reaches"); new scenario (e2) | In the first dry run (job 14149406) the stand-in for (e), sharper SR forecasts built from the prompts' Elo ratings, gave the sharper form only D_n about +0.05 (pooled 90% interval [-0.02, +0.11]), "bounded" in every model; the placebo could not fire, so the first-written extra key "Test 1 failed in part" failed. The registered requirement (no counted reaches) held. (e2) makes the form effect strong enough to look like memory, so the placebo itself is tested | Dry run 5(e), 5(e2); stub_rv38.py |
| Stand-in scenario (d): club-level noise added, and a check that its widths are at least 1.8 times the registered ones; its expectation is the registration's own words ("mostly inconclusive", "no counted reaches"), set before any (d) output was read | The first dry run's (d) had widths about 1.4 times the registered ones, short of "twice" | Dry run 5(d); stub_rv38.py; dry_run_rv38.sh |

### Third read (Dec 8, 8:13 am ET; scratchpad dec8/read3_rv38c.md, copied unchanged to notes/review3_rv38_dec8.md): each item, what changed, and where
A fresh reader checked the registration against the code (2 blocking, 5 major, 12 minor). Every BLOCKING and MAJOR item is accepted
and fixed in the code and the text before the stamp; for M2 the coordinator's choice between the reader's two fixes is (a), with the
reason below. Minors are accepted unless a note says otherwise. No change touches a margin, a reading rule's wording, a prediction or an
expectation's figures; the release arithmetic and the reported measures are made exact, and the stand-in checks are added.

| Item | What changed | Where |
|---|---|---|
| B1: form SR's candidate-mass gate in the code was the 36 score lines' total, not the registered "108 rows' total, and the result lines' mass after a score"; the result lines' mass was never gated | read_rv38.py: form SR's candidate mass is the 108 rows' total (the 36 score lines' total times the result lines' grid-weighted mass), and the result lines' mass is gated on its own, both >= 0.5 on average per test; rv38_s.py's drop check uses the smaller of the two; stand-in break (result lines' mass 0.3) caught by the reader (both gates) and refused by the analysis when not in the drop list (scenario (q)'s outputs against (b)'s drop list) | Pilot; Batches; Code and data (rv38_s.py modes); dry run 4, 5 |
| B2: adjustment 2 refused the check when any one control's E3 could not be read | rv38_s.py uses the controls whose comparison and E3 can both be read and refuses only if the knowing E3 or every control's E3 cannot be read; it records the controls used; scenario (o) (OLMo-2-7B's W names-hidden mass 0.3: words still "yes", E3_c from Qwen2.5-7B alone) | Adjustments, item 2; dry run 5(o) |
| M1: the registered contingency could not run (the job and submit script refused form L for l3i and q7i, and batch 1 refused a run without a pilot adapter) | A coordinator-written cluster file, logs/rv38/contingency_rv38.txt, lists the tags; the job runs their form L only at a batch and only when listed (refused otherwise and at the pilot), trains it in every batch including batch 1, and marks the run; submit_rv38.sh adds these arrays in the registered part order (SR, L, T, W); the batch reader reads form L for listed tags and uses the rerun for batch 1's W-against-L agreement; dry run: 6 contingency stand-in runs (b1-b3), the readers with them, the submit order with and without the file, and three refusals | Runs and reused runs ("How it runs"); dry run 4 |
| M2: at the measured widths, "bounded" and the placebo test for any detectable difference, and the text called "bounded" one-sided; power_rv38.py and rv38_s.p_bounded left out the 95% interval's lower end | Fix (a): the rules are kept and the text now says what they do, with the chances at the measured widths (bounded needs a point below about 0.062 per model and 0.050 pooled; with no memory and a 0.05 form effect, pooled "bounded" 0.50, placebo 0.34 per control, Test 1 "failed" about 0.22; NG(T) and a +0.02 names-hidden artifact: "bounded" 0.75, placebo 0.25); both power functions corrected (bounded at no effect 0.96, not 0.98, at the measured widths) and the widths re-run; failure sentences give the cell's own 90% upper end. Why not (b): the rules as written are the conservative ones (a detectable positive form difference is never called "no memory"), they were reviewed twice and the stand-in scenarios were built on them; (b) would raise pooled "bounded" at a 0.05 form effect only from about 0.50 to about 0.69 and would leave the placebo unchanged at these widths (its "95% interval excludes zero" part already needs a point above 0.062 > 0.05), while dropping the placebo's protection against a large point with a wide interval | Readings ("bounded"); Adjustment 1; Sample sizes (names gains); Expectation (Tests 1 and 2, controls); What the paper says; power_rv38.py; rv38_s.py; run log (widths) |
| M3: several registered reported measures were not in rv38_s.py | Added: the placebo P(f) in five forms (Holm over the five); T's share of matches with the commonest likeliest total; club-aware 95% intervals on every level; SR's exact-score accuracy and P(true score); every form's sampled-line accuracy (W's stated result and T's total included); written mixes and the truth's; sharpness of every measure; SR's written result against its written score; the result lines' mass per season and version; every form comparison and names gain on the first 200 and the other 180. The registration's list now names exactly what is computed ("every measure" on the splits became every form comparison and names gain) | Measures (reported per-form, T informative, Descriptive); Code and data (keys) |
| M4: no code restated the batch limits or the release prices; rounding could make a release refused at batch 3 | read_rv38.py reprice: from sacct and the logged times (the job now logs its id in the header, REPRODUCE, PILOT CHECK and JOB SECONDS, and the scorer's loop times), it writes the next batch's limits (rounded, floor 0:20:00, never over existing lines) and prints the release command; budget_rv38.py --release takes the last batch's held limits and counts the larger of those and the 1.3 formula (self-test cases added); price_rv38.py prints both (30.89 against 30.80; decisions unchanged); a self-test on made-up logs worked out by hand and a run on the stand-in logs | Time limits; Release rule; The guard; dry run 4 |
| M5: three reader gates differed from the registered ones | (a) the pilot reader prints the registered three-way reuse reading per model (exact; environment, continue; fault) and only a fault stops; the joint rule for l3i and q7i applied; a training-anchor miss names the contingency for both; (b) the median grid mass and the score-line spread are pilot faults and batch flags; (c) as (a); stand-in check: a check task 5e-4 off rv32's openings reads "environment, continue" | Pilot ("If the environment does not reproduce exactly"); Batches |
| Minor 1 (pilot adapter "after a code change") | "a change to its training code, data or settings" in the Pilot and dry run 4 | Pilot; dry run 4 |
| Minor 2 (sm_case "in both") | "Test 1 failed, and SM 'reaches' in both knowing models" | What the paper says |
| Minor 3 (paths without a stand-in) | Scenarios (p) placebo fires and the knowing reaches survives, (q) a knowing reaches whose own E3 cannot be read, (r) a "negative" reading, (s) the NG(T) placebo firing; cross-checks (o, p against a; q, r, s against b; o against n). (s)'s stand-in was first a flatter total line (tempered to the power 0.5), which gave a names gain of only 0.04 of full recall with a wide interval, so the placebo rightly did not fire (dry run 14150657); its stand-in was made strong enough to show the situation it names (half the line's probability on 9 goals), its expectation unchanged | dry run 5 |
| Minor 4 (OLMo-2-7B's card memory with three processes) | Not changed now (the expected layout fits a 24.5 GB card); the rule is set now: an out-of-memory stop at the pilot is a code fault found at the pilot, and that model's scorer then runs alone, as Mistral-Nemo's does, with the dry run repeated, before batch 1 | Cards and jobs |
| Minor 5 (reference records) | The reproduction also checks the reference's adapter md5 and settings line; anchor_cards_rv38.tsv carries rv22's adapter md5 (c3318c69..., as in RESTORE_MANIFEST_rv38.tsv) | Pilot (Reproduction) |
| Minor 6 (answers' .meta) | The reader checks every answer file's record against its slot, as for probabilities | Runs and reused runs |
| Minor 7 (rv32's reused files' md5) | rv38_s.py --manifest checks each reused file it reads against RESTORE_MANIFEST_rv38.tsv and records the count | Runs and reused runs; Code and data |
| Minor 8 (existing outputs kept without checking their code) | rv32's existing() rule restored: kind, code md5 and training-file md5 must match, or the task fails; a stand-in retry with another code md5 is caught | Runs and reused runs; dry run 4 |
| Minor 9 (22 against 25 files) | The 25 files are rv38_s.py, the 22 analysis modules it imports, rv32_s.json and rv37_s.json | Code and data |
| Minor 10 ("the same load") | "each from its own load of the same model with the same settings" | Dry run 3(a) |
| Minor 11 (check tasks' 0:15:00) | 0:20:00; the pilot holds 8.67 GPU-hours at once (was 8.50) | Time limits |
| (not an item of the read) the workspace path named the cluster account, against this file's own anonymity rule | The path is replaced by "its path is in the job scripts" | Cards and jobs (Workspace) |
| Minor 12 (NF4 batched path first runs at the pilot) | Not done: an optional check whose values are meaningless on rv32's form-L adapter; the pilot's batched-scoring gates (one-at-a-time and full-pass comparisons on the card) test this path before any batch, as the reader notes | none |
