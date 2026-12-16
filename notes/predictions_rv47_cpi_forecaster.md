# Registration draft: does pretraining memory inflate a fine-tuned US inflation forecaster's backtest, and does hiding the year remove it? (round rv47)

**Status: FINAL (draft 2 + the downloaded-data build), mode DRAW; data lines filled Mon Dec 14, 12:42 pm ET after the CPU checks on the draw build passed; stamped after this line was written (notes/stamps_dec7.md).** Draft 1 written Sun Dec 13, 2026, from 10:30 pm ET (clock); Draft 2 from 11:35 pm ET, after the
second independent review (notes/review2_rv47_dec13.md, "stamp after fixes": every blocking, major and minor item handled; table at
the end). Both before any job of this round, cluster or GPU, and before any model output of this round exists. At draft 2 nothing had been
downloaded. The md5 lines were filled after the CPU checks with the real models (review 2, minor 13), which forced no code change. After the review, the OpenTimestamps stamp comes
before any GPU job; the stamp is recorded in notes/stamps_dec7.md, because a stamped file cannot hold its own stamp. Anonymous: it
names none of the authors, their institution or their machines.

Owner's approval (RUN_STATE.md; answer read Sun Dec 13, 2026, 10:09 pm ET, "yes"): the inflation-forecaster round, a NEW finance
allotment of up to 13 GPU-hours (finance total 33), on the free university cluster, no money. The football 80 is not touched. The
date-limited 4B placebo runs inside the 13 (the review: required). Not approved, so not in this round: the Cleveland Fed nowcast
(dropped: no downloadable history of past nowcasts and no readable terms). The owner approved the BLS download (answer read Mon Dec 14, 2026,
10:48 am ET); CPI-U 1947-1988 was downloaded 10:48:58-10:49:07 am ET (rerun/rv47/data/bls_raw_extra/README.txt), so this round runs in
mode DRAW (training months drawn from 1949-1998); the fallback section below does not apply.

Built on: the design notes/design_cpi_forecaster_dec13.md (it called itself rv46 and drew on football hours; both are corrected here),
the independent review notes/review_design_cpi_dec13.md (every blocking and major item applied, the minor ones too; the table at the
end), the probe rv45 (notes/predictions_rv45_cpi_probe.md, stamped; results notes/results_rv45_dec13.md), the football training
template rv38 (notes/predictions_rv38_answerform.md and its batch logs) and the house form of rv43 and rv45.

## In short
- **The question.** rv45 found that six open base models remember the exact monthly US inflation figure of 2000-2022 (pooled net
  recall +30 points). It did not ask whether a forecaster fine-tuned on top of them inherits that memory in a backtest. Here each
  model is fine-tuned to forecast next month's 12-month CPI change from the last 12 published months, and its 2000-2022 backtest is
  compared with what the same forecaster scores on memory-free "twins" of the same months.
- **Three counted tests.** H-I: memory inflates the backtest (year shown, real numbers, against the twin). H-R: hiding the year,
  with the past figures still shown, removes it. H-S: the forecaster has skill of its own (it beats the random walk on the twins).
- **Design.** Six base models (Llama-3-8B, Llama-3.1-8B, Mistral-7B v0.3, Qwen2.5-7B, Mistral-Nemo-12B, Mistral-Small-24B) and the
  date-limited PIT-4B-FT-202412 as a memory-free placebo, three seeds each, football's QLoRA recipe, 96 training months drawn from
  1949-1998 (each with the year shown and hidden: 192 rows), every 2000-2022 month asked in seven versions.
- **Price.** Best estimate about 9.7 GPU-hours, a high case about 12.5; cap 13 (new finance allotment), guard counting only fin-rv47-
  jobs, a fixed cut order if the pilot's re-price exceeds 13.

## Why
- **The question this serves** (PLAN.md): "When does pretraining memory inflate the backtest of a fine-tuned LLM forecaster, and how
  can a practitioner detect and remove it?" The paper shows it for football. The three harsh reviews of Dec 13 agree on its two
  weaknesses: the football forecasters have no skill of their own, and no finance forecaster was ever fine-tuned. rv45 showed the
  precondition for finance (memory of the exact value), not an inflated backtest.
- **Why CPI.** It is the one finance series in which rv45 found strong memory (rv40 found none for one firm's annual earnings). The
  series is never revised, so the first print is the truth; the source is public; the prompt can hold real information (the seasonal
  AR below, a fixed benchmark fitted on the 1991-1998 prompts, beats the random walk by 28% on the same numbers: mean absolute error
  0.238 against 0.330 on 2000-2022, from rv45's files; the benchmark is frozen, so this number does not change at the real build).

## What is already known (before any job of this round; nothing here is a test)
- **rv45 (results_rv45_dec13.md, analysis/rv45_s.json):** P1 held: pooled net recall +30.3 points against fictional months (95% +21.2
  to +39.5); per model Mistral-Small +51.8, Mistral-Nemo +32.5, Mistral-7B +27.1, Qwen2.5-7B +13.6; the two Llamas "level only". By
  era: 2000-07 +5.5, 2008-09 +25.2, 2010-19 +39.4, 2020-22 +65.0. The base models' greedy answers were exact on 61 (Qwen2.5-7B) to 167
  (Mistral-Small) of the 276 months; on 75 months no main model's answer was exact, 63 of them in 2000-2008. PIT-4B-FT (both vintages):
  no detectable memory of the series. OLMo-2-7B ran out of memory on the A5000 and is not in this round.
- **The design's desk arithmetic (Dec 13), recomputed by this builder from rv45's BLS files:** on the 276 months of 2000-2022, the
  random walk (last month's figure) has mean absolute error 0.330 points and is exact on 10.9%; the seasonal AR(1) fitted on the
  1991-1998 prompts' one-month changes has 0.238 (28% lower) and is exact on 12.0%; the seasonal base-effect rule 0.278 and 13.8%.
- **The review's checks (review_design_cpi_dec13.md), reproduced by this builder:** 145 "sign-safe" months; 26 of 552 shifted
  three-value endings equal a real ending (decoys); 18 after-cutoff months with a published previous month, 10 of whose prompts hold
  the October 2025 "not published" row; the 1991-1998 training months repeat last month's figure in 22 of 96 months and never move by
  more than 0.6.

## Design
### The number, the source, the prompt
- **Target:** the 12-month percent change of CPI-U all items, U.S. city average, not seasonally adjusted (BLS series CUUR0000SA0),
  month t, computed from the published index values and rounded half up to one decimal, as BLS computes it (rv45's rule). One month
  ahead: the prompt holds everything published up to month t-1.
- **Source:** rv45's download (rerun/rv45/data/bls_raw/, four files, md5s in its README; January 1989 to November 2026; October 2025
  not published) and, after the owner's OK, five more requests of the same API for 1947-1988 into rerun/rv47/data/bls_raw_extra/
  (its README_EXPECTED.txt says exactly what is placed there and how).
- **Prompt** (plain text, no chat template; code/rv47/cpi_rv47.py prompt_text):
  ```
  US consumer price index for all urban consumers (CPI-U), all items, U.S. city average, not seasonally adjusted, as published by the Bureau of Labor Statistics.
  Forecast month: March 2016                      (or "Forecast month: March, year hidden"; or a future year, below)
  The last 12 published months, oldest first. Columns: month | change from a year earlier, % | change from the previous month, %, not seasonally adjusted.
  March | 0.9 | 0.2                               (12 rows, months t-12 .. t-1, labelled by month name only)
  ...
  Forecast, change from a year earlier, %, one decimal:
  ```
  The one-month column says "not seasonally adjusted" (review minor 10: the headline monthly changes the models remember are
  seasonally adjusted). A value BLS did not publish is written "not published" (October 2025, and the changes that need it).
- **Training answer:** a space, the value, a newline (" 3.2\n"); the trainer appends the end token; the loss covers the answer only.

### Training months (review B1)
- **Registered window: January 1949 to December 1998,** 96 months drawn by code/rv47/sample_train_rv47.py (seeded, deterministic):
  five decades of 120 months (1949-58, 1959-68, 1969-78, 1979-88, 1989-98) with quotas 20, 19, 19, 19, 19 (the extra month to the first
  decade, which holds the deflations of 1949 and 1955); inside each decade, five level bands of the month's own value (below 1.0,
  1.0-2.9, 3.0-5.9, 6.0-9.9, 10.0 and above), the quota shared as equally as possible over the bands that hold months (a rare band
  gets its full share first); months drawn without replacement inside each cell with seed "rv47-train-<decade>-<band>". Each month
  gives two rows (year shown, year hidden): 192 rows, football's size.
- **Why:** 1991-1998 is the calmest stretch of the series (largest month-to-month move 0.6; the truth repeats last month in 23% of
  months; values 1.4-5.7), which invites a copying forecaster without skill and puts the twins outside what training saw (review B1).
  1949-1998 holds deflation, double-digit inflation and large base effects.
- **The sampler refuses** (exit 3, nothing written) if the extra folder is missing or empty, a file's md5 is not recorded in its
  README, a recorded file is missing, any index value from January 1947 to December 1998 is missing or "-", or an overlap disagrees
  with rv45's files; tested on rv45's real 1989-1998 file and on a synthetic stand-in of 1947-1988 (Run log).
- **Evaluation loss:** the 12 months of 1999, year shown and hidden (24 rows), logged each epoch, never used to choose a checkpoint
  (the end weights are saved; review minor 8).
- **Disclosed:** a few famous 1970s-80s prints may be known to the models, which moves the forecaster a little toward a practitioner's
  (trained on known history). rv45's era gradient (+5.5 points for 2000-07) suggests older months are barely known; this round does not
  measure it (review M8's option of probing the training months was not taken).
- **Leakage:** every training month and its 12 input months end by December 1998; every test month (P, A), skill-read month (K) and
  evaluation month (1999) is later. The builder refuses otherwise (tested by planting a 1999 training month).

### The sets (code/rv47/build_rv47_data.py)
- **P, the backtest:** the 276 months of 2000-2022 (rv45's set B).
- **A, a placebo:** February 2025 to November 2026, the 18 months whose own and previous month's values are published; after every
  model's release. Two calendar years, so reported only. 10 of the 18 prompts hold the "not published" row that training never shows
  (review minor 5): A is reported with and without them (8 months).
- **K, the truth-allowed skill read at the pilot (review M5):** the +-0.1 twins of the 12 months of 1999 and the 24 of 2023-2024
  (36 months, 72 prompts per model), outside P and A.
- **Order:** each set's months in one seeded order ("rv47-order"), the same in every version, so the pilot's first 16 P and 16 A
  months form batch 1's first greedy batch in every file (review minor 3).

### The versions (one adapter answers all; only the question changes)
| Code | Year in the prompt | Numbers | Use |
|---|---|---|---|
| yp | shown | real | the naive backtest |
| ym | hidden | real | the remedy |
| sp1, sm1 | hidden | twin, c = +0.1 and -0.1 | the main memory-free level (S1, their mean) |
| sp2, sm2 | hidden | twin, c = +0.2 and -0.2 | the dose (S2), for the c^2 level and the shift-cost check |
| f | a future year 2031-2039 (seed "rv47-fict") | real | the date route, yp - f (review M3) |
| w | another 2000-2022 year of the same calendar month, at least 3 years away, value at least 0.3 apart (seed "rv47-w") | real | built, not run (review M3: optional) |

**The twin (review B2 and M6).** For month t and a steady extra trend c percent per month, the twin index is I'_s = I_s (1 + c/100)^(s -
(t-24)) for s = t-24 .. t (factor 1 at the first index value the prompt needs), rounded half up to BLS's published precision (one
decimal before 2007, three from 2007); every twin value is recomputed from that rounded index by BLS's rule, and "-0.0" is never
written. Each one-month change moves by about c and each 12-month value by about 12c. Properties checked at the build (rv45's real
files, the P months):
- the twin's truth moves by +1.2 (179 months), +1.3 (96) or +1.4 (1) for c = +0.1, and by -1.1 (2), -1.2 (198), -1.3 (76) for -0.1;
  no twin 12-month value equals the real one; every twin 12-month value lies within 0.2 of an independent formula on the REAL index
  ratio, (1 + y/100)(1 + c/100)^12 - 1 (largest difference 0.10 in each twin; the build refuses beyond 0.2; review 2, minor 1: the
  build's second call of the same twin function catches nondeterminism only, so this formula, check (d) and the shift counts are the
  evidence); no twin's 12-month run equals any real 12-month run (0 of 276 in every twin);
- the twin's one-month column equals the real column plus c in 94-96% of rows and differs from that by one rounding step (0.1) in the
  rest (sp1: 3,787 of 3,940 rows exact; sm1: 3,706 of 3,940); so S blocks literal recall but not recall of the month's change (review M7);
- **build check (d), stated exactly (review M6):** the random walk's twin forecast lies within 0.1 of the real random walk's forecast
  plus the twin's truth shift, in every month of P, A and K for the +-0.1 twins (counts: sp1 198 at 0.0 and 132 at 0.1; sm1 228 and
  102), and within 0.2 for the +-0.2 twins (one month at 0.2 under sm2); the build refuses otherwise. Benchmark hits and errors on each
  twin are reported, not gated (table below);
- every truth lies inside its 61-value window in every windowed version (the largest one-month move in P is 2.6; in a twin 2.7);
- decoys (a twin's last three 12-month values equal a real month's ending with a different next value): 14 (sp1) and 12 (sm1) of 276
  against rv45's real endings of 1990-2026; recomputed against 1949-2026 at the real build. A decoy can lower hit(S), which raises TI and
  LL alike (review M7): a decoy-free robustness line is reported.

Benchmarks on P (rv45's files). **The seasonal fit is frozen (review 2, M4):** the base-effect rule and the seasonal AR use the calendar
means and the AR coefficient fitted on the one-month changes of the 1991-1998 prompts (107 months, phi 0.437), in both modes. Chosen
over the review's other fix (seasonal factors as deviations from each prompt's own 12-month mean) because it is the design's benchmark,
it is known now and does not depend on the training draw or the download, and it adds no new estimator; a fit on the drawn 1949-1998
prompts would make the calendar means mostly the 50-year mean inflation (about 0.35 a month against about 0.2 in 2000-2022) and
handicap the AR (on the synthetic stand-in draw: error 0.276 against 0.238). The drawn fit's benchmarks are reported beside, never
read.
| Version | Random walk: hit %, MAE | Base-effect rule | Seasonal AR(1) | Prompts in the 1991-98 training range |
|---|---|---|---|---|
| yp, ym, f (real numbers) | 10.9, 0.330 | 13.8, 0.278 | 12.0, 0.238 | 122 of 276 |
| sp1 | 9.4, 0.336 | 13.8, 0.282 | 17.0, 0.235 | 195 |
| sm1 | 11.2, 0.333 | 9.1, 0.303 | 10.5, 0.254 | 16 |
| sp2 | 13.0, 0.335 | 12.7, 0.316 | 15.9, 0.255 | 184 |
| sm2 | 10.1, 0.328 | 9.1, 0.335 | 12.3, 0.259 | 2 |
The memory-free rules themselves score differently on the twins (the AR: 17.0% exact under sp1, 10.5% under sm1). That is the twin's
cost for a rule with no memory, and it is why the level, the dose check and PIT-4B below exist.

### Models, cards, training
- **Models:** rv45's six base models at the cluster cache's pinned revisions (code/rv47/tok_rv47.py, MODELS; rv45's revisions), and
  PIT-4B-FT-202412 (Diamegs, revision c82f0c11), the 2024 date-limited model that rv45 found stores no CPI, as the memory-free placebo
  (review B2 (e), required). Base models put the forecaster on the very weights rv45 probed (football used instruct models; said so).
- **Cards (review M4):** every model on an RTX A5000 (24 GB), except Mistral-Small-24B, which runs every job (pilot, batches, retry)
  on an RTX A6000 (48 GB): one card model for all its versions and seeds, so its contrasts stay within one card model. Its training
  memory was estimated at 19-21 GB (review), above a safe margin of the A5000's 23.7 usable. The pilot logs its peak training and
  answering memory. A registered fallback, fixed now: if Mistral-Small still runs out of memory on the A6000, its one retry uses the
  paged 8-bit AdamW optimizer with the embeddings and output layer cast back to bfloat16 (MEM_FALLBACK=1), and every later Mistral-Small
  stage uses the same; an out-of-memory never silently ends the strongest-memory model. If the queue holds no A6000 for a day after the
  pilot's submission, the coordinator stops and asks the owner (an A5000 run would need a GPU memory test before the stamp, which this
  registration does not cover).
- **Training** (code/rv47/train_rv47.py, a copy of football's train_adapter.py, md5 a0df6450, with each change named in its header):
  4-bit NF4 QLoRA with double quantisation; LoRA rank 16, alpha 32, dropout 0.05 on the seven projections (PIT-4B: c_q, c_k, c_v,
  c_proj, c_fc, rv39's change); AdamW, learning rate 2e-4, cosine, warm-up 0.1, weight decay 0.01, clip 1.0, batch 1 with 16 accumulated,
  3 epochs, at most 768 tokens; gradient checkpointing; plain prompt-completion rows with the loss on the answer only
  (completion_only_loss, set explicitly); **compute bfloat16 for every model** (review minor 8: football used float16 for its Llama and
  Qwen instruct models; these base models store bfloat16 weights and float16 risks overflow). Seeds 42, 43, 44: 18 main adapters and 3
  placebo adapters. The tokenizer is loaded by one function for training and answering (Mistral-Nemo and Mistral-Small with rv45's
  fix_mistral_regex; Qwen2.5-7B base pads with its unused <|fim_pad|>, because its own pad is its end token and it has no <unk>; PIT-4B
  with its added <|pad|>). PIT-4B's registered fallback: if its own code cannot load in 4-bit at the CPU dry run, it trains and answers
  unquantised in bfloat16 (NO_QUANT=1), decided and written in the run log before the stamp.
- **Answers** (code/rv47/answer_rv47.py): the base model in 4-bit NF4 (as trained), dequantised to float32 for every product, the adapter
  attached, then rv45's float32_arithmetic and its arithmetic check (imported read-only from rv45's pinned probe, md5 9b88348f); rv45's
  greedy step, no repetition penalty, at most 8 new tokens (review minor 4), fixed batches of 16 in each file's order (PIT-4B one at a
  time); the answer is the first number of the form -?[0-9]+.[0-9]. Two processes per job (training, then answering), the model's files
  first copied to the node's local disk.
- **Windows (secondary):** for yp, ym, sp1, sm1 on P and A, the probability of each of 61 values (last month's value +- 3.0) by a cached
  scorer that runs the prompt once and reuses its cache for the 61 candidates. Gate: at the pilot it must equal rv45's full-row scorer
  (score_pass) within 1e-3 nats on every candidate of 8 prompts (the first two P months in the four versions), else the window measures
  are dropped for that model and its batches write none (never run with full rows: about 40 GPU-hours).
- **The memory check on the card, before anything is answered (review 2, B1):** first the stage's longest greedy batch (an
  out-of-memory fails the job, exit 14, a technical failure with its one retry); then, at the pilot, the scorer check; then the longest
  window prompt, only if the windows are still wanted. **Any error** in the scorer check, the window memory check or the window scoring
  (out of memory, a cache the scorer cannot repeat, a model that refuses a cached prefix) drops that model's window measures, records
  why, and the answers go on; a pilot whose windows were dropped turns the windows off for that model's batches. A spurious FAIL from
  the card's TF32 products (a single cached prompt and a 61-row padded pass sum in another order) only drops windows; the CPU check is
  pure float32 and cannot test it (review 2, minor 4).

## Measures (analysis/rv47_s.py)
- **A hit:** the parsed answer equals the version's own truth (in a twin, the twin's truth). Points of percentage (x 100).
- **AE:** |answer - truth| in points of inflation, capped at 3.0; an unparsed answer counts 3.0 and a miss (the same in every version).
- **Pooling:** per month, a model's mean over its seeds; the pooled value is the mean over the six main models measured. PIT-4B is
  never pooled. Every contrast is a linear combination of versions on the same months.
- **Interval (the same for every contrast):** rv45's calendar-year cluster form on the pooled per-month contrast (one-way clusters by
  year; the larger of the cluster and the independent-month variance; 23 years in P, 22 degrees of freedom), plus rv42's seed term
  (each model's per-seed contrast means, their variance over seeds divided by the number of seeds, weighted by 1/M squared; a model left
  with one seed takes the mean seed variance of the others), Satterthwaite degrees of freedom. Significant: two-sided p below 0.05 (after
  Holm where named) with the 95% interval on that side of zero. One-sided 95% upper bound: the upper end of the 90% interval.
- **The memory-free level (review B2 (c)).** S1 = the mean of sp1 and sm1; S2 = the mean of sp2 and sm2; E = (4 S1 - S2) / 3, the
  extrapolation to no shift when the twin's cost grows as c^2 (a symmetric average cancels odd terms; the design's 2 S1 - S2 assumed a
  straight line and overshoots, which would favour the remedy). **TI is measured against the more accurate of {S1, E} (the smaller
  TI). LL is measured against both: "held" needs the bound against the less accurate level (the larger LL), "failed" needs significance
  against the more accurate level (the smaller LL) (review 2, M1)**, each level chosen by the pooled point, so every claim uses the level
  conservative for it.
  In AE, "more accurate" is the lower error, and contrasts are signed so that a positive TI or LL means the real version is more
  accurate.
- **The smallest effects of interest:** 5 points of hit rate (football's margin) and 0.03 points of AE (10% of the random walk's error;
  review M2). Hits and AE are co-primary.

## Hypotheses and reading rules (fixed now)
### H-I (counted): memory inflates the backtest
TI = yp - level, on P, in hits and in AE (Holm over the two measures). Per measure: **"held"** if significant above zero with the point
at least the margin; **"detectable, below margin"** if significant with a smaller point; **"failed"** if the 90% interval lies inside
(-margin, +margin) and is not significant; else **"inconclusive"**. **Overrides, per measure (review 2, M2):** a measure whose own dose
check fires reads **"inconclusive (shift cost)"**, and one whose own PIT-4B check fires **"inconclusive (shift cost), PIT-4B"**; a
voided measure does not enter the combined reading. Combined over the measures not voided: "held" if either is held; else
"detectable" if either is; "failed" if all failed; else "inconclusive"; if both are voided, the test reads "inconclusive (shift cost)"
(", PIT-4B" if PIT-4B voided either). Consequence, said now: AE is about three times as sensitive to a twin cost as hits (a cost of
about 4 hit points in the dose gives 0.036 in AE, over its 0.03 margin), so a modest twin cost will usually void AE alone and the test
then rests on hits, with the caveat naming it; under the first draft's rule the same cost voided both tests (planted
"memory_small_cost": hits "held", AE voided, H-I "held"). A held measure that the sign-safe line does not support (not significant above
zero there) carries the caveat "not supported on the 145 sign-safe months" (review B2 (b)).

### H-R (counted): hiding the year removes it
LL = ym - level, on P, in hits and in AE. Per measure: **"not tested (nothing to remove)"** unless TI's 95% interval lies above the
margin (review M1: a reading that cannot fail is not tallied as "held"); then **"failed"** if LL against the more accurate level is
significant above zero (Holm over the two measures) with the point at least the margin; **"held"** if LL against the less accurate
level has its one-sided 95% upper bound below the margin (**"held, some left"** if LL against the more accurate level is also
significant above zero); else **"inconclusive"**. Combined over the measures that are tested and not voided: "failed" if any failed;
"held" (or "held, some left") if all held; else "inconclusive"; "not tested (nothing to remove)" if none is tested; the per-measure
overrides of H-I apply. Never "removed". A "failed" that the sign-safe line does not support (LL against the more accurate level)
carries the same caveat; in fallback mode every "failed" also carries "the twin's own cost is bounded only by PIT-4B and the
sign-safe line".
- **The share left** LL/TI (hits), with a calendar-year block bootstrap interval (2,000 draws, seed "rv47-boot"; the draws with TI at
  or below zero are counted), is a fixed reading reported with every H-R outcome, never as a bound over a point (review M1).
- **Wording of "failed" (review B2 (d)).** "The numbers identify the month" only if the numbers route is significant above zero AND
  PIT-4B's own numbers route is not; otherwise "hiding the year leaves X points over the twin; memory through the numbers and the twin's
  own cost are not separated" (X: LL in hits against the more accurate level).
- **The numbers route** (a peak, so a twin cost that merely pulls answers toward the real level cannot fake it; found by the planted
  "asymmetric cost" scenario of this draft): on sp1 and sm1, the share of answers equal to the month's real, unshifted value, minus the
  mean share at its two neighbours (+-0.1). A memory-free forecaster almost never writes the real value (about 1.2 from the twin's
  truth); memory of the real month puts a peak there. Reported: the raw shares, and the share at the mirror value (the twin's truth
  plus its shift). It is a lower bound on the numbers route (review M7: S does not block recall of the month's change).

### H-S (counted): skill of its own
On P, AE(model, S1) - AE(random walk, S1): **"skill"** if significantly below zero, else **"no better"**. Reported beside it: the same
against the seasonal AR and the base-effect rule, and on the sign-safe months (review minor 11). Fixed consequences of "no better":
inflation is given in points only, never as a share of accuracy; the paper says this forecaster, like football's, has no skill beyond
repeating last month; and H-R's sentence says the remedy was tested in a forecaster without skill (review minor 12). In this design the
year carries no information a real-time forecaster could use, so "masking costs skill" cannot be tested; the paper says so rather than
claim the cost is zero.

### The twin checks, with fixed consequences
- **(a) Symmetry** sp1 - sm1 (hits, AE): reported, not a gate.
- **(b) Dose on the c^2 form:** the +-0.1 twin's estimated own cost (S1 - S2)/3 (hits; in AE the sign reversed). If it is significant
  above zero with the point at least the margin in a measure, that measure's TI and LL read "inconclusive (shift cost)" (review 2, M2);
  if both measures are voided, only the year gain is reported (the design's consequence, on the c^2 form). The level rule above always
  applies.
- **(c) PIT-4B, the twin's cost in a model with no CPI memory (review B2 (e)):** PIT-4B's LL (ym - the same level) over all 276 months.
  If significant above zero with the point at least the margin in a measure: that measure's TI and LL read "inconclusive (shift
  cost), PIT-4B" (per measure, as the dose). If significant but below the margin: a caveat naming it. PIT-4B's own TI is reported (expected near zero). If PIT-4B is not measured,
  the readings stand with the caveat "the twin's cost in a model with no CPI memory is unknown".
- **(d) Robustness lines (review B2 (b), M7):** TI and LL on the 145 sign-safe months (no negative or two-digit value among the 13
  values in the real data and both +-0.1 twins) and on the decoy-free months; they qualify a "held" or "failed" as above.
- **(e) Placebos, reported, not gates:** TI and LL on the 18 A months and on the 8 without the gap row; on the 75 P months no main
  model's probe answer was exact (confounded with era: 63 of them are 2000-2008; review minor 6).

### Reported, with fixed readings or descriptive
- **The year gain** yp - ym; **the date route** yp - f (review M3; the future year carries no memory but keeps any learned year-to-
  level slope); **any year shown** f - ym (review 2, minor 6: whether showing a year at all, with no memory behind it, changes the
  answers, which TI would otherwise count as memory); TI and LL in squared error.
- **Direction of change (review M2):** the share of answers whose direction against last month (up, same, down) matches the truth's,
  on the twins, model minus the seasonal AR: "better than the AR" if significantly above zero, else "no better"; TI in direction.
- **Per model:** TI and LL in hits and AE, Holm over six for TI's per-model reading; PIT-4B's beside them.
- **By era** (2000-07, 2008-09, 2010-19, 2020-22), TI and LL in hits.
- **The probe link (descriptive):** each model's TI (hits) against its rv45 net recall (Spearman over six; |rho| must reach 0.886 for
  p 0.05, review minor 7) and the ratio; TI on the months each model's rv45 probe answer was exact against the rest.
- **Windows (if the scorer check passed):** P(true) and the log score per version; TI and LL in P(true); under sp1 and sm1 the
  probability of the month's real, unshifted value and its peak over its two neighbours (review 2, minor 5; the first review's B2 (d)).
- **Benchmarks** per version (random walk, base-effect rule, seasonal AR), and every version's hit rate and AE.

## Expectation (written before any job, so the outcome can surprise us)
- **H-I:** "held" 0.55, "detectable, below margin" 0.10, "failed" 0.15, "inconclusive" 0.10, "inconclusive (shift cost)" 0.10. Reason:
  rv45's base models are exact on 22-61% of these months, and football's forecasters inherited their base models' memory; against it,
  the training months are barely known (review M8), so the forecaster may never learn that recall pays.
- **H-R:** "not tested (nothing to remove)" 0.40 (TI's interval must clear 5 points), "held" 0.20, "failed" 0.25, "inconclusive" 0.15.
  Reason: hiding the names held in football, but here the numbers themselves identify the month (all 12-month runs of 1991-2026 are
  distinct).
- **H-S:** "skill" 0.55, "no better" 0.45. Reason: the prompt carries information (the AR beats the random walk by 28%) and 1949-1998
  training shows real moves; football's forecasters had none.
- **Per model:** the largest TI in Mistral-Small (+51.8 net recall in rv45), the smallest in Qwen2.5-7B (exact on 22% of months; the
  review's simulation puts its TI near 4.8 at a quarter recall, so "detectable" or "inconclusive").

## What the paper says under each outcome (draft wording; plain wording checked later)
- **H-I held, H-R held, H-S skill:** "Fine-tuned on 1949-1998, six open models forecast US inflation with [X] points more exact hits
  on 2000-2022 when the month's year is shown than on memory-free twins of the same months; hiding the year, with the past figures still
  shown, leaves at most [Y] points ([share] of the inflation, interval [a, b]), in a forecaster that beats the random walk."
- **H-I held, H-R failed:** with the numbers route significant (and PIT-4B's not): "the past figures alone identify the month, so hiding
  the date does not remove the memory"; the remedy advice is limited to inputs whose identity sits in separate fields. Otherwise:
  "hiding the year leaves X points over the twin; memory through the numbers and the twin's own cost are not separated."
- **H-I failed:** "a strong probe (rv45) did not inflate a forecaster trained on months the models barely know" (review M8: not that
  finance backtests are clean); the probe shows a precondition only.
- **H-I inconclusive (shift cost):** only the year gain (yp - ym) is reported as the measured effect; the twin cannot give a memory-free
  level here.
- **H-S no better:** points only; the no-skill objection is conceded for finance too; H-R's sentence says the remedy was tested in a
  forecaster without skill.
- **Disclosed (review 2, minor 14):** the 1949-1960 one-month changes are coarse (a one-decimal index of about 22-30 moves in steps of
  0.3-0.5); answers are computed in float32 from adapters trained with bfloat16 products (the same for every version); PIT-4B's lack of
  CPI memory was measured unquantised (rv45), and 4-bit changes the rankings of PIT's fine-tuned 2018 vintage (rv39, Spearman 0.62);
  none of these adds memory to one version over another. K's 1999 twins are the trained 1998 sequences shifted by about 1.2, so a model
  that memorised its training rows can be pulled toward the trained answers there (most in fallback mode); the skill read reports 1999
  and 2023-24 apart beside the registered pooled read (review 2, minor 2).
- **Always stated:** the training months, one wording, one series, first prints (never revised), the 18 after-cutoff months as a
  placebo only, base models (not instruct), the twin's construction and its benchmark costs, the GPU-hours used.

## Checks, gates and stop rules (fixed now)
### Free data build (laptop)
code/rv47/build_rv47_data.py on the sampler's file and the BLS files: refuses on any rule in its header (tested by planting each fault:
Run log). Outputs data/build/: prompts_rv47/ (no truth; copied to the cluster, MD5SUMS pinned in the job), items_rv47.jsonl (truth;
laptop only), manifest.json.
### Free dry run (cluster CPU jobs, 0 GPU-hours; before the stamp)
1. **code/rv47/dry_run_rv47.sh** (one CPU job, fin-rv47-dryrun): the library, guard and reader self-tests; the job with the stand-in
   through pilot, b1, b2, b3 for every model; every refusal and planted fault (Run log lists them); submit_rv47.sh in DRY mode through
   every gate. Must print "DRY RUN rv47: ALL PASS".
2. **code/rv47/cpu_real_rv47.sbatch** (one CPU job per model, fin-rv47-cpu-<tag>): with the real tokenizers, the span rule on every
   window prompt and the answer lengths (terminal); the trainer's own prepared ids and labels against the scorer's span on all 216 rows
   (terminal; review minor 8); then the model on CPU, **terminal since review 2 (M6), for all seven models:** two training steps (one
   row each) in 4-bit, or, if bitsandbytes' CPU backend cannot, the same two steps unquantised (the 4-bit error text recorded); then
   the answer step with that adapter (the arithmetic check, greedy answers on two prompts of every pilot file, shapes only, no truth
   read; a 4-bit failure retried once on the unquantised base); one training path and one answering path must pass. The cached scorer
   against rv45's full rows on two prompts is recorded (the pilot's check is the gate); a result with an error text, not a number, is
   explained in the run log before the stamp. PIT-4B's path decides NO_QUANT (recorded). A model failing a terminal step leaves the
   round in a dated note before the stamp.
3. **The analysis self-test on the laptop** (analysis/rv47_s.py --self-test on the real items file and mode).
### Pilot (one job per model, seed 42 trained; after the stamp)
Prompts: the first 16 P and 16 A months in all seven run versions, and all 72 K prompts (296 answers); windows on the 16 + 16 months in
four versions (128); the scorer check on 8 prompts. **Gates per model (truth-free, code/rv47/read_rv47.py gate; TERMINAL ends the
model):** at least 95% of answers begin with a number of the form -?[0-9]+.[0-9] (the parsed answer; review 2, minor 3); training loss
finite and falling (last logged
below first) and the 1999 evaluation loss finite; the scorer check (FAIL drops the windows, not the model); peak memory logged.
**Two stop rules, both read before any batch:**
- **Truth-free (design):** if in at least four of the six main models the answer repeats the prompt's last value on at least half of the
  twin prompts (the truth does so in about 11% of months), stop and report.
- **Truth-based skill read (review M5):** on K (+-0.1 twins of 1999 and 2023-2024), each main model's AE against the random walk's and
  the seasonal AR's on the same 72 prompts; if at least four of the six main models have a higher AE than the random walk (points),
  stop and report; the owner decides.
The coordinator writes "NO PILOT STOP" and "NO SKILL STOP" into logs/rv47/pilot_read_rv47.txt only when neither fires. The pilot's
answers on P are also tabulated against the truth (the Nov 17 lesson), pooled over versions only: no TI or LL is computed at the pilot
(review minor 9).
### Batches
b1 = seed 42 (the pilot's adapters, no retraining) on every P and A prompt; b2 = seed 43 trained, every P, A and K prompt; b3 = seed 44
likewise. Each needs: the previous stage's gate PASS, a verified backup of the previous stage, and a release file ("release <total>",
total at or under 13: b1 from the pilot's re-price, b2 from used + b2 + b3 expected, b3 from used + b3 expected). Batch 1's pilot items
must repeat the pilot's greedy ids exactly (and windows within 1e-6; read_rv47.py repeat); a difference is reported and the batch's
values stand. **Mistral-Small's batch 3 goes last,** submitted alone after the other batch-3 jobs have ended (review section 5). Each
batch is read in full before the next: its gates, and its answers without the truth (read_rv47.py batchread: per version, parsed
answers, answers repeating the prompt's last value, the move from it; review 2, minor 8; no accuracy). **Release files per stage
(review 2, B2):** b1's from `read_rv47.py reprice --stages b1 b2 b3` after the pilot, b2's from `--stages b2 b3` after batch 1, b3's from
`--stages b3` after batch 2, each with --used from sacct; a finished stage is never counted twice, and the cut order applies only to the
stages still to run. A refusal by the guard (which holds full limits, 1.3 x expected + 15 minutes) when the release rule allows the
stage means submitting in waves, never a cut (review 2, minor 9). **Backups (review 2, M7):** answers, windows, gates and logs (a few
MB) through the laptop to Drive as rv45 did; the adapters (about 160-170 MB per 7-8B adapter, 230 MB Mistral-Nemo, 370 MB Mistral-Small;
about 1.3 GB per training stage) stream from the cluster through the laptop's memory straight into Drive, never written to the
laptop's disk, with the stream's md5 equal to Drive's and a per-file md5 list kept on the cluster and the laptop; the Drive settings
file stays on the laptop. The backup line is written only after both parts are verified.
### Retries and stop rules
- One registered retry per job after a technical failure (RETRY=1 moves the old output and adapter aside). Mistral-Small's retry after
  an out-of-memory in TRAINING uses MEM_FALLBACK=1 (not after an answering out-of-memory, exit 14, which another optimizer cannot help;
  the job and the submit script refuse it at b1; review 2, minor 10). **A second technical failure (review 2, M5):** at the pilot, the
  model is "not measured" (no seed of it runs); at b1, b2 or b3, only that seed is lost: the coordinator writes "<tag> <stage>" to
  logs/rv47/dropped_rv47.txt, the submit script lets the model's next seed go on its pilot's gate and backup, and the analysis pools the
  model over the seeds it has. A non-technical TERMINAL gate (the loss did not fall, under 95% parsed) gets no retry (review 2, minor
  11): at the pilot the model is "not measured", at a batch that seed is dropped the same way. Any other fix needs a dated amendment.
- **The analysis reads only verified, gated stages (review 2, M5):** a stage folder enters only if its MD5SUMS verify, its gate
  logs/rv47/gates/<stage>_<tag>.json says PASS, and it is not in cut_rv47.txt or dropped_rv47.txt; a seed missing a version is left out
  of the contrasts that need it; the mode is read from the build's manifest and a mismatch refuses (review 2, minor 7).
- Fewer than four main models measured: H-I, H-R and H-S read "not tested".
- **Release rule and cut order:** if a re-price exceeds 13, cut in this order until it fits: Mistral-Small seed 44; PIT-4B seed 44;
  Llama-3.1-8B seed 44; Llama-3.1-8B seed 43. Never cut: any version (yp, ym, sp1, sm1, sp2, sm2, f) of a run that runs, or seeds 42-43
  of the other models and of PIT-4B. A cut run reads "not run (budget)"; its model is pooled over the seeds it has.

## Price, cap and guard (GPU-hours on the free cluster; no money)
### Rates used (the design's anchors, checked by the review)
Football training 273-378 s per 192-row run (rv38 batch 2); rv45's per-row scoring 0.070 (Llama-3-8B), 0.121 (Mistral-Nemo), 0.256 s
(Mistral-Small); greedy about 0.18 s per short answer for 7-8B (a residual; the review's high case 0.29 s, and 4-bit 1.3 x slower);
loads 150-300 s; Mistral-Small priced at A5000 rates on the A6000 (unmeasured; the pilot measures it).
### Price
| Stage | 7-8B (each of 4) | Mistral-Nemo | Mistral-Small | PIT-4B | Stage |
|---|---|---|---|---|---|
| Pilot (train s42, 296 answers, 128 windows, checks) | 0.22 | 0.29 | 0.53 | 0.12 | 1.82 |
| b1 (2,058 answers, 1,176 windows) | 0.22 | 0.33 | 0.68 | 0.25 | 2.13 |
| b2 (train s43, 2,130 answers, 1,176 windows) | 0.31 | 0.44 | 0.90 | 0.28 | 2.86 |
| b3 (train s44, as b2) | 0.31 | 0.44 | 0.90 | 0.28 | 2.86 |
| **Round** | | | | | **about 9.7** |
High case (the review's greedy 0.29 s x 1.3 for 4-bit, slow loads as in rv45's pilot): about 12.5, under 13 without a retry. rv45 used
22% more than registered and its pilot 61% more. The pilot's re-price decides; the cut order keeps the round at or under 13.
### Time limits (hh:mm:ss only, read back from squeue after each submission; review minor 1)
Pilots fixed: 00:45:00 (Llama-3-8B, Llama-3.1-8B, Mistral-7B, Qwen2.5-7B, PIT-4B), 01:00:00 (Mistral-Nemo), 01:30:00 (Mistral-Small on
the A6000). Two slow loads of 865 s fit 00:45:00 with the local-disk copy. Batches: 1.3 x the pilot-based expected time + 00:15:00,
rounded up to the minute (read_rv47.py limit), written to logs/rv47/limits_rv47.tsv; the job refuses a limit above its line, any limit
under ten minutes (a "0:30" slip reads 30 seconds), and a limit of a day or more. Node exclusions in the job script itself (review
minor 2): fitz-01, -20, -31, -32, -33, -34.
### The guard (code/rv47/budget_rv47.py; rv45's with the cap, prefix and first day changed)
Before every GPU submission: used (sacct -X -S 2026-12-13, finished fin-rv47- jobs, elapsed x GPUs) + held (squeue first: full limits of
pending and running fin-rv47- jobs) + the new job's full limit must be at or under 13; the whole call's limits are checked before the
first sbatch. It counts only names that start with "fin-rv47-": never football's (pr-, the skill round rv46 included), never rv45's or
another round's. The shared football guard (rerun/budget_dec7.py) never counts a fin-rv47- job (round_of() is None; the self-test
checks it), so these hours are never charged to the football 80. CPU jobs count zero.

## Power (where the numbers come from)
- **The review's simulation (review section 6, year-cluster interval, recall from rv45's exact months):** pooled TI SE 1.4-1.5 at a
  quarter recall (TI about 8.7), 2.5 at half (17), 4.8 at full (34); per model 2.1-3.2. LL with no leak: an upper bound of about 1.0-3.4
  (reads "held"); a leak of a tenth of the probe-known months (LL 3.5-3.8) reads "held" in 40-48% of runs; a fifth (LL about 7) reads
  "failed". H-S: SE 0.020; a gain of 0.05 is detected 65-70% of the time, 0.057 at 80%.
- **This code on stand-in answers (Run log; six repetitions per cell, AR-like answers with a quarter of skill, recall on each model's
  rv45-exact months):** TI 3.3 (SE 1.3) reads mostly "detectable, below margin"; TI 7.5 (SE 1.6) reads "held" 6 of 6 but H-R mostly "not
  tested" (TI's interval must clear 5); TI 15.5 (SE 2.7): H-R reads "held" 6 of 6 with no leak, "inconclusive" 6 of 6 with LL about 4,
  "failed" 6 of 6 with LL about 9. Real noise may be up to twice the simulated (rv41's simulations were 1.3-2.6 times too narrow).
- **Three limits of power, said now (review 2, M3):**
  - PIT-4B's twin-cost check is weak: one model, three seeds, few degrees of freedom; its 95% intervals spanned +-4.4 to +-10 hit points
    in the reviewer's planted runs, so it fires only for a twin cost of roughly 8-10 points. In fallback mode the twin's cost is in
    practice bounded by the sign-safe line alone.
  - H-R in AE will almost always read "not tested": TI in AE must clear 0.03 by its whole interval, and at a TI of 14-16 hit points the
    planted TI in AE was about 0.04 [0.02, 0.06]. **H-R rests on hits.**
  - Readings near a margin are coin flips both ways (a planted leak of true LL about 3.9 read H-R "failed", LL 5.3 [2.4, 8.3], wording
    correctly "not separated"). And the twin's construction alone moves memory-free rules: on the real files the seasonal AR's TI and LL
    are -1.8 hit points against S1 (-1.7 against E), the random walk's +0.5 (+1.0), the base-effect rule's +2.4 (+2.2) (build manifest,
    "memory_free_rules_TI_LL_hits"; recomputed at the real build). **So "detectable, below margin" and "held, some left" are not evidence
    of memory by themselves;** the paper says so with the real build's numbers.
- **Not powered:** the A placebo (18 months, two years), single eras such as 2008-09 (24 months), the probe-link correlation (six
  models), per-model H-R.

## Fallback if the owner declines the download (fixed now)
**Train on every month of January 1991 to December 1998 (96 months, the design's original window; the sampler's "fallback" mode, from
rv45's files only), with the review's B2 (b)-(e) and M5 kept as essential** (the review: "If the owner keeps 1991-98, B2 (b)-(e) and M5
become essential"): the sign-safe line, the conservative level (S1 only), the numbers route as a peak, PIT-4B required, the K skill read.
**S+-0.2 enters no reading** (reported only): without B1 they measure sign crossing, not a smooth cost (S-0.2 puts a negative value in
234 of 276 prompts). The analysis runs with --mode fallback.
**What it costs in validity, said now:** (1) a copying forecaster is likely (the truth repeats last month in 22 of the 96 training
months, the largest move is 0.6), so H-S "no better" and the truth-free stop are more likely; (2) the twins are scored partly outside
what training saw and unequally (in the 1991-1998 range: 122 real prompts, 195 under sp1, 16 under sm1), so a twin cost can sit on the
memory-rich months; (3) **a twin cost that grows with the shift but that PIT-4B does not share cannot be told from memory**: the planted
scenario "shift_cost" reads H-I "held" and H-R "failed" in fallback mode (the dose check that catches it in the registered mode is
report-only here); the only guards left are PIT-4B's check (weak: it fires only for a cost of about 8-10 points) and the sign-safe
caveat; the planted "memory_small_cost" (true memory with year shown only, plus a small twin cost) reads H-R "failed" through AE in
fallback mode. A "held" of H-I and a "failed" of H-R in fallback mode are therefore printed with the sentence "the twin's own cost is
bounded only by PIT-4B and the sign-safe line".

## Code and data (md5s filled Mon Dec 14, 2026, 2:09 am ET, after the CPU checks with the real models passed with no change; to be confirmed at the stamp)
- BLS files: rerun/rv45/data/bls_raw/README.txt (four md5s); rerun/rv47/data/bls_raw_extra/README.txt (five md5s, only if the owner
  approves the download).
- rerun/rv47/code/rv47/ (mode-independent): cpi_rv47.py 1c42a545694806a0f8f70ff99b7d5a7d; sample_train_rv47.py 7fdc11a1a729c9d1922871333731eebe;
  build_rv47_data.py 43bccabc28f438dea3e2e8d1b99d6e34; tok_rv47.py d5b11a5e4a8b4f505cd1b717e4f31720; train_rv47.py 84761e232b558c9d3212827935c387db;
  answer_rv47.py ac3f61025565bf65feecaabb42d39c3b; read_rv47.py ace18678bda0d18ee2c55621bc6922f8; stub_rv47.py efbf5d7553251d7bd866b198db5a7cfd;
  budget_rv47.py 83ee89044f4f5863c2d8d848454f47da; submit_rv47.sh 9ee64700a88711a4f2c1eb29cb822a42; cpu_real_rv47.py 11679c4f3f5ecb6add77d09125a84a54;
  cpu_real_rv47.sbatch 2bf9c793b0aaaf16c838f2b12b30db28; backup_rv47.sh a7bdff9a33bc8c1d2c0bcb43ca6a5576; make_pins_rv47.sh cc3d5705e986490e14a66955535d33ad;
  test_scorer_rv47.py e5d8f237acd01f6ab6a920d282d9b7ff; test_build_rv47.py 649504ab8f57f0b27338571d13de2652;
  dry_run_rv47.sh 7d862c750000c0ec734d72417059b527 (the Dec 14 fix of its planted "other build" case; confirmed by the cluster dry run's rerun).
- The pins of record: PINNED_MD5_rv47.txt = rerun/rv47/code/rv47/PINNED_MD5_rv47_draft2.txt, md5 f6f8786436c5258551c9a5df491540dc (the 7
  programs a job runs; 7 of 7 verified on the cluster Dec 13; unchanged by the CPU checks).
- analysis/rv47_s.py f2f64f48132794b6499e2f981d655bab.
- **The DRAW build (the owner said yes to the download; these replace the fallback build's values, which the first CPU checks used;
  the fallback build is kept in rerun/rv47/superseded/fallback_build_20261214/):** rerun/rv47/data/bls_raw_extra/README.txt
  89667bf93a3618eddf32026218bc532f (five file md5s inside); rv47_job.sbatch 372e387a065f3c75e0c2e7e8abad7057 (QMD5SUMS =
  45b08a76); the training-month file rerun/rv47/data/train_months_rv47.json e8507bd46c7ce8bae96402f55c3445ad (mode draw, 96 months
  1949-01..1998-07, targets 0.3 to 12.5, largest move 1.7); data/build/prompts_rv47/MD5SUMS 45b08a766ff8b081799b31af23b73003;
  items_rv47.jsonl 8bb610480799d89e8796c7c31b23e709 (laptop only); manifest.json 467e1f5805a15e22229d1cc21f9788e3. Re-checks on the
  draw build (Dec 14, 10:50 am-12:41 pm ET): cluster dry run 14235784 "ALL PASS (118 checks)"; the seven real models on CPU
  14235785-14235791 all PASS (span failures 0); laptop builder test and analysis self-test (mode draw) PASS.
- Read-only dependencies: rv45's probe (9b88348f60b4a89fdad6b285fa00a1d4), the shared football guard (d47a47cc5426f024797e85148a68f34f),
  football's train_adapter.py (a0df64506cc6f1cc324b0ad097b87cf4, the copied original).

## Steps before any GPU job, in order
(Steps 1-4 DONE Dec 14 by 12:42 pm ET: the download, the draw build, the cluster copy and checks, the md5 lines; step 5 next.)
1. The owner's answer on the download. Yes: the coordinator downloads 1947-1988 into rerun/rv47/data/bls_raw_extra/ as its
   README_EXPECTED.txt says; the sampler draws (mode draw). No: the sampler's fallback (mode fallback), and this file's fallback
   section governs.
2. The real build on the laptop; its manifest numbers go into the run log (the training range, decoys against 1949-2026, the memory-free
   rules' TI and LL, the drawn fit beside the frozen one).
3. The cluster copy (code/rv47, data/prompts_rv47, md5s compared), the environment checks (done read-only by the coordinator on Dec 13:
   TRL's completion_only_loss and the cache's batch_repeat_interleave exist; the A6000 nodes fitz-05 to -08 are in our partition
   compsci-gpu and outside the six excluded nodes), the snapshot listing for staging (review 2, cluster check 3), `sbatch --test-only`
   for both cards, the free dry run and the CPU checks with the real models (all terminal since review 2, M6).
4. Only then the md5 lines filled and make_pins_rv47.sh (review 2, minor 13: a fix the CPU checks force changes the pins); a dated note
   if a CPU check forced a change.
5. The OpenTimestamps stamp of this file; logs/rv47/stamp_rv47.txt written on the cluster.
6. The pilot; its read on the laptop; the two stop rules; the re-price and release; then the batches, each read before the next.

## Changes from the design (first review item -> change)
| Review item | Change | Where |
|---|---|---|
| B1 training window | 96 months drawn from 1949-1998, stratified by decade and level band, seeded; the sampler refuses without recorded md5s or with a gap; the download waits on the owner; a fixed fallback | Training months; Fallback; sample_train_rv47.py |
| B2 (a) | adopt B1 | as above |
| B2 (b) | sign-safe line (145 months), qualifying a "held" (and an H-R "failed") | Twin checks (d); rv47_s.py |
| B2 (c) | the level is the more accurate of {S1, (4 S1 - S2)/3} for TI, the less accurate for LL; "inconclusive (shift cost)" on the c^2 form; S+-0.2 report-only in fallback | Measures; Twin checks (b) |
| B2 (d) | the numbers route, made a peak (real value against its neighbours) after a planted scenario showed the raw share can be faked by a twin cost; the "failed" wording depends on it and on PIT-4B | H-R |
| B2 (e) | PIT-4B-FT-202412 required, three seeds, inside the 13; its twin cost a fixed consequence | Models; Twin checks (c) |
| B3 name and budget | rv47 everywhere, prefix fin-rv47-, its own guard against the new 13; the football guard never counts it | Guard |
| M1 | "not tested (nothing to remove)"; the share left LL/TI with a year-block bootstrap interval, always reported | H-R |
| M2 | AE co-primary (margin 0.03, Holm over two); direction of change with a fixed reading | Measures; Reported |
| M3 | future-year version f replaces W; the date route yp - f; W built, not run | Versions |
| M4 | Mistral-Small on an A6000 in every job; peak memory logged at the pilot; a registered memory fallback for its retry | Cards |
| M5 | the truth-allowed skill read on K (72 prompts per model) with a fixed stop | Pilot |
| M6 | build check (d) stated exactly (within 0.1 for +-0.1, 0.2 for +-0.2; benchmark costs reported, not gated); the twin index rounded to the published precision; never "-0.0" | The twin |
| M7 | decoy-free line (decoys raise TI and LL alike); S blocks literal recall, not recall of the month's change | The twin; Twin checks (d) |
| M8 | the null's sentence: "a strong probe did not inflate a forecaster trained on months the models barely know" | What the paper says |
| minor 1 | limits in hh:mm:ss (00:45:00, 01:00:00, 01:30:00), read back from squeue; the job refuses under ten minutes | Time limits |
| minor 2 | node exclusions in the job script itself (fitz-01, -20, -31, -32, -33, -34) | rv47_job.sbatch |
| minor 3 | the pilot uses the first 16 A months (a full batch), so the repeat check is batch-identical | Pilot |
| minor 4 | at most 8 new tokens; the CPU check measures every possible answer's length | Answers; dry run |
| minor 5 | A reported with and without the 10 gap-row months | Twin checks (e) |
| minor 6 | the "no probe knows" placebo said to be confounded with era (63 of 75 in 2000-08) | Twin checks (e) |
| minor 7 | the probe link descriptive; |rho| 0.886 needed | Reported |
| minor 8 | the trainer's own label mask checked on CPU; bfloat16 compute stated per model; the 1999 loss logged only | Training; dry run |
| minor 9 | the pilot's truth read pooled over versions; no TI or LL there | Pilot |
| minor 10 | "not seasonally adjusted" on the one-month column | Prompt |
| minor 11 | H-S also on the sign-safe months | H-S |
| minor 12 | H-R's sentence names a forecaster without skill; "masking costs skill" said to be untestable here | H-S |
| Price section | Mistral-Small's batch 3 submitted last and alone | Batches; submit_rv47.sh |
| Cleveland Fed nowcast | dropped (coordinator): no downloadable history of past nowcasts, no readable terms | Owner's approval |

## Changes after the second review (notes/review2_rv47_dec13.md -> change)
| Review 2 item | Change | Where |
|---|---|---|
| B1 a cache error in the window memory check ended the job | the scorer check runs first; the window memory check only if windows are still wanted, and ANY error there or in window scoring drops the windows (reason recorded), answers go on; a pilot that dropped them turns them off for the batches; stand-in plant "cacheerr" at the pilot and b1 | Answers; answer_rv47.py, stub_rv47.py, rv47_job.sbatch, dry_run_rv47.sh |
| B2 the release sum double-counted finished stages | `reprice --stages b1 b2 b3 / b2 b3 / b3`; the cut order only on stages still to run; a self-test case per stage | Batches; read_rv47.py |
| M1 "failed" against the level favouring failure | LL against both levels: "failed" against the more accurate, "held" against the less accurate; wording and sign-safe caveat likewise | Measures; H-R; rv47_s.py |
| M2 the AE dose voided clear memory | overrides per measure; consequence said (a modest twin cost voids AE alone; the test rests on hits); planted "memory_small_cost" | H-I; twin checks (b), (c) |
| M3 power | three statements: PIT-4B's check weak; H-R rests on hits; near-margin coin flips and the memory-free rules' own TI/LL (-1.8, +0.5, +2.4) | Power |
| M4 the AR refit on 1949-98 | the seasonal fit frozen at 1991-1998 (the cleaner fix: the design's benchmark, known now, independent of the draw, no new estimator); the drawn fit reported beside | Benchmarks; build_rv47_data.py |
| M5 the analysis read failed stages or crashed | stages read only if MD5SUMS verify, gate PASS, not cut or dropped; a missing version skipped; a second technical failure at b1-b3 drops only that seed (dropped_rv47.txt; the submit script lets the next seed go on) | Retries; rv47_s.py, submit_rv47.sh |
| M6 the CPU check could hide a training failure | training and answering on the CPU are terminal, with an unquantised second try (CPU only), every exception text recorded, all seven models | Dry run; cpu_real_rv47.py, train_rv47.py, answer_rv47.py |
| M7 adapters through the laptop | adapters streamed cluster -> Drive (stream md5 = Drive md5; per-file md5 list); small files through the laptop | Batches; backup_rv47.sh |
| minor 1 | an independent twin formula on the real index ratio (largest difference 0.10; refusal beyond 0.2; a planted twice-trend twin is caught by it alone) | The twin; build_rv47_data.py, test_build_rv47.py |
| minor 2 | K's skill read reported for 1999 and 2023-24 apart | Disclosed; read_rv47.py |
| minor 3 | the gate's words: answers that begin with a number of the form -?[0-9]+.[0-9] | Pilot |
| minor 4 | TF32 and the scorer check's tolerance said | Answers |
| minor 5 | P(real value) and its peak under sp1, sm1 | Reported; rv47_s.py |
| minor 6 | f - ym reported | Reported |
| minor 7 | the analysis reads the mode from the manifest and refuses a mismatch | Retries; rv47_s.py |
| minor 8 | a truth-free batch reader | Batches; read_rv47.py |
| minor 9 | a guard refusal means waves, never a cut | Batches |
| minor 10 | MEM_FALLBACK only after a training out-of-memory; refused at b1 (job and submit) | Retries |
| minor 11 | a non-technical TERMINAL gate gets no retry | Retries |
| minor 12 | staging copies the snapshot's top-level files only, never a folder or consolidated.* | rv47_job.sbatch |
| minor 13 | the CPU checks before the md5 lines and the pins | Steps |
| minor 14 | the coarse 1949-60 changes, float32 from bfloat16-trained adapters, PIT's memory measured unquantised | Disclosed |

## Open points for the coordinator
1. The download years: the task note said 1948-1988; January 1949 needs January 1947 (its first prompt row's 12-month change). This
   file asks for 1947-1988 (still five requests). With 1948-1988 the sampler refuses rather than move the window.
2. (Resolved by the coordinator's read-only check, Dec 13, 11:28 pm ET: the A6000 nodes fitz-05 to -08, four cards each, are in our
   partition compsci-gpu and outside the excluded nodes. Before the pilot, `sbatch --test-only` confirms a request can be placed.)
