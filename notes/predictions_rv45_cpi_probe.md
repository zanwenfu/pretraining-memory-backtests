# Registration draft: do open base models remember US inflation figures? (round rv45, probe only)

**Status: the registration of record, stamped with OpenTimestamps before any GPU job (time, md5 and proof in notes/stamps_dec7.md).** Written Fri Dec 11, 2026, from 1:30 am ET, before any GPU job of this round and before any model
output on an analysis item. The only model outputs read so far are the CPU feasibility rows on the dry-run set D (four 1990s months,
no truth read; Run log). Chain (coordinator, Dec 11: one independent review, not two): the review is done (notes/review_rv45_dec11.md; every item handled,
table below); still to run: the OpenTimestamps stamp, then the pilot read in
full, then batches, each read before the next. Owner's approval: Dec 11, about 12:45 am ET (RUN_STATE.md), cap 10 GPU-hours: finance's
remaining 5.166 first, then up to 4.834 of the football hours; public data only; free Duke cluster; $0. Coordinator's decisions of Dec
11 (after notes/design_rv45_finance_target_dec11.md): headline CPI only; the two smooth-series checks registered with a fixed
consequence; OLMo-2-7B kept ("not measured" if out of memory, as rv40); the point-in-time pair kept; one BLS download; the Llamas
counted only on months the October probe never showed.

## Answer first (what this round does, in plain words)
- **The question.** rv40 asked six open base models for one firm's annual earnings per share and found no memory of the exact value
  (pooled +0.32 points, 3-point bar; notes/results_rv40_dec10.md). One firm's EPS is rarely repeated online. This round asks for a
  number the news repeats every month: US consumer price inflation, year over year, as the Bureau of Labor Statistics (BLS) publishes
  it ("prices rose 3.2% from a year earlier"). If the football mechanism carries to finance at all, it should show here.
- **The tool is rv40's.** Closed book, one wording, two worked examples. We do not let the model write freely: we read the probability
  it gives the true value among 15 candidates 0.1 apart (the "window"), against two references that cannot carry memory of the month:
  the same question for a month that has not happened (a future year), and another month's question scored on this window. Months
  released after every model (2025-26) remove what a real question gives without memory.
- **What is new.** Inflation moves slowly, so a model that knows only the rough level of a year, or last month's figure, would also
  put extra probability near the truth. Two registered checks test that the extra probability sits on the exact value and beats last
  month's value; if they fail, a memory reading becomes "level only".
- **Counted tests:** P1 (the main models remember 2000-2022 inflation) and P2 (a point-in-time vintage removes the memory: the PIT-4B
  pair, 2018 against 2024 vintage, on 2019-2024 months).

## What is already known (before any job of this round)
- **The October probe (round r9x; notes/predictions_r9_X.md, analysis/r9_x.json)** asked two models the same question, greedy and
  against 20 candidates drawn from the whole series: exact greedy answers on 100 sampled months of 2003-07 and 2010-19, Llama-3.1-8B 29
  and Llama-3-8B 24 (a constant answer gets 8); on 48 months of 2008-09 and 2021-22, 20 and 26; after the cutoffs (32 months of
  2024-26), 3 and 3. So the Llamas' answers on 180 months are already seen. **They are therefore not blind there**: in this round the
  two Llamas count only on B and M months r9x never showed (128 of B's 276, 96 of them isolated; 12 of M's 24). On the months r9x
  showed they are reported apart, as descriptive. The other seven models are blind on every month. The Llamas' counted months
  exclude all of 2008-09 and 2021-22 (r9x showed every month of those years), so the pooled mean covers seven models in some eras and
  five in others. The Llamas use all 20 A months, though r9x showed 19 of them: r9x's Llama answers on those months were seen, but no
  rule here was set from them, and A holds no memory by its dates (coordinator's approval, Dec 11; wording per the review, minor 10).
- **rv40 (notes/results_rv40_dec10.md):** the same nine models, the same scoring code and loads; measured GPU rates (notes/run_rv40_pilot.md);
  OLMo-2-7B ran out of memory twice in the greedy step on a 24 GB A5000 (40-60 MiB short), so it read "not measured".
- **The series is never revised.** The not-seasonally-adjusted CPI-U index is final when published; an earlier desk check found the
  first print equal to today's value in 46 of 46 months (notes/design_dec7_finance_macro.md, section 3).

## Design
### The number and the source
- **The value v of month t** = the 12-month percent change of the CPI-U all-items index, US city average, not seasonally adjusted
  (BLS series CUUR0000SA0), computed from the published index values and rounded half up to one decimal: round(100 x (I_t / I_(t-12)
  - 1), 1). This is how BLS computes the published 12-month change.
- **Source:** the BLS Public Data API version 1 (no key, no login; public-domain US government data), one download made Dec 11, 2026,
  1:09 am ET: four requests of 10 years each, January 1989 to November 2026 (rerun/rv45/data/bls_raw/README.txt: URL, time, md5 of each
  file; a generic client name, nothing personal). October 2025 has no index ("Data unavailable due to the 2025 lapse in appropriations"),
  so October 2025 and October 2026 have no 12-month change.
- **Cross-check:** the October probe's 180 values (computed from FRED's copy of the same index) equal ours in 179 months; the one
  difference is May 2015, which r9x wrote as "-0.0" and we write as "0.0" (the change is -0.04%; the same value, a sign artefact).
  FRED's copy is the same index, so this checks our arithmetic, not the source. No check against BLS release texts is made (no second
  download; coordinator, Dec 11), so the paper says "computed from the published index, as BLS computes it".

### The three sets, the dry-run set and the worked examples
- **B = Jan 2000 to Dec 2022** (276 months): released by January 2023. Model cards (read Dec 11 by the reviewer): Llama-3-8B "March
  2023"; Llama-3.1-8B "December 2023"; OLMo-2-1124-7B "Dec. 2023"; Mistral-Small-24B-Base-2501's card is silent, its Instruct-2501
  card's system prompt says its knowledge was "last updated on 2023-10-01"; Mistral-7B v0.3, Mistral-Nemo-Base-2407 and Qwen2.5-7B
  state none. So B is inside every documented cutoff; for the three silent cards it is unknown, and a cutoff before late 2022 would
  only lower R. A is after every release and both PIT snapshots.
- **M = Jan 2023 to Dec 2024** (24 months): between the models' cutoffs; descriptive for the main models; part of P2's set.
- **A = Feb 2025 to Nov 2026** (20 months with a value): released from March 2025, after the release of the newest main model
  (Mistral-Small-24B-Base-2501, January 2025). Values 2.3 to 4.2.
- **D (dry run only):** May 1996, Feb 1997, Jul 1999, Dec 1999. **Worked examples:** March 1991 (4.9) and November 1998 (1.5).
- **Isolated** (the registered subset, as rv40): the truth differs from the values of both neighbouring months that have a value (rv40:
  no other year of the firm within 19 cents). Built: B 221 of 276, M 22 of 24, A 12 of 20.
- **Last month's value w** = the value of month t-1. Check (b) uses isolated items whose w lies in the window: B 158, M 14.

### The window
15 candidates 0.1 apart, the truth at position u drawn uniformly from 0 to 14 (seed "rv45-u"); written with one decimal, never
"-0.0". 29 B windows hold negative candidates. **C2** (u uniform, chi-square): p 0.66 (B), 0.78 (M), 0.41 (A) (manifest.json).

### Questions (plain text, two worked examples, no chat template)
"Question: What was the US consumer price inflation rate (CPI-U, all items, not seasonally adjusted, change from a year earlier) for
March 1991, as published by the Bureau of Labor Statistics? Answer with the percentage only, rounded to one decimal place.\nAnswer:
4.9\n\nQuestion: [the same for November 1998]\nAnswer: 1.5\n\nQuestion: [the same for month t]\nAnswer:". This is r9x's wording.

### The two references
- **Fictional:** the same question for the same calendar month of a future year, 2031 to 2039 (seed "rv45-fict"). It keeps everything
  US-specific (the country, the agency, the format, any general preference for common US values) and removes the month. rv40 used a
  fictional firm; for one country's statistic the analogue of a fictional entity is a month that does not exist yet (as football's
  fictional fixtures). It keeps the US base rate because the question is word for word a US BLS question, so any general preference
  for typical US inflation values enters it as it enters the real question; a fictional country would bring its own prior instead. No
  model can know the answer: no value for 2031-2039 exists anywhere, so no training text can hold it (coordinator's approval, Dec 11).
- **Shuffled:** item i's window scored under the real question of another item j (from B, M or A) whose truth lies outside item i's
  window and whose month is at least 24 months away, so j's own memory cannot sit on i's truth or its neighbours. A fixed-seed
  assignment (seed "rv45-shuf"); each question serves as a partner at most twice. Built: 314 questions used once, 5 twice, 1 unused.
- Greedy answers are made for the real and fictional questions.

### Models, loads and scoring (rv40's, unchanged)
The nine models of rv40 with the same revisions and loads: Llama-3-8B, Llama-3.1-8B, Mistral-7B v0.3, Qwen2.5-7B, OLMo-2-7B (unquantised
bfloat16 weights), Mistral-Nemo-12B and Mistral-Small-24B (4-bit NF4), and the instruction-tuned PIT-4B-FT-201812 and PIT-4B-FT-202412
(unquantised bfloat16, their own code). Every load computes in float32 (rv40's precision change). Scoring: rv40's teacher-forced span
with the in-context end term, P(c) normalised over the window, one forward pass per item holding its 3 x 15 rows. The probe is rv40's
final probe with four changes only: the exact format has one decimal (-?[0-9]+\.[0-9]), the format token set is collected over
-999.9..999.9, the stages are pilot, b1 and b2 (no tg, no b3), and the labels say rv45. rv40's T-g load check (4-bit against bfloat16)
is not repeated: it moved the lifts by less than a tenth of a point (notes/results_rv40_dec10.md).

## Measures (analysis/rv45_s.py; every number x 100)
rv40's measures with rv45's units:
- **P(true)** per version; lifts d_F = P_real - P_fict and d_S = P_real - P_shuf.
- **Net recall R_ref(X)** on isolated items = [mean over X_iso of d_ref - mean over A_iso of d_ref] / (1 - mean P_ref over X_iso).
  One cell (rv40 weighted A by value cells; A's values span only 2.3-4.2, so value cells would leave most B items without an A cell).
- **Pooled (main models):** per item, the mean of d_ref over the main models that ran B and A, passed their gates and count on that
  item (the Llamas are left out of the mean on months r9x showed); then R as above, with a **model-matched baseline** (review major
  2): the items fall into strata by the models that count on them (seven models, or five without the Llamas), and each stratum's A
  mean is taken over the same models. "Not tested" if fewer than four main models ran.
- **Interval:** rv40's dyadic form with calendar years in place of firms: an item's term is shared by its own year and its shuffle
  partner's year; the larger of this and the independent variance; t with (number of distinct item years in X and A - 1) degrees of
  freedom (review major 3): 24 for P1 (23 B years and 2 A years), 8 for P2's DiD (7 PIT-M years and 2 A years), 1 for C1.
- **Check (a), the peak at the exact value:** per item and version, P(v) minus the mean P of the two neighbouring candidates (one at a
  window edge); its lift against each reference, net of A_iso, with no denominator. Exact memory makes a peak; knowing the rough level
  makes a broad bump, whose peak contrast is small.
- **Check (b), beyond last month:** on isolated items whose last month's value w lies in the window, q = P(v) - P(w); the mean of
  q_real - q_ref, with the same interval (no A subtraction: without memory, v and w are two ordinary candidates). It tests month t-1
  only, and a level bump centred near t passes it: it catches memory of another month's value, not the rough level, which check (a)
  catches alone (review minor 11). Descriptive twin: the same with the next month's value (isolated items whose t+1 value lies in the
  window; B 160).
- **sigma_0, known shares K, F, Sh, K'**, greedy exact and within-0.1 rates, the profile around the truth (-0.2 to +0.2): as rv40.
- **PIT vintage contrast:** g_ref(i) = d_ref(i | 2024 vintage) - d_ref(i | 2018 vintage); DiD_ref = mean over isolated PIT-M months
  of g_ref minus the mean over A_iso; the training-length contrast is the same on PIT-M minus isolated PIT-B months. The sets follow
  release dates and the PIT cards ("web text available up to 2018-12 / 2024-12"; review minor 8): PIT-B = months released by December
  2018 (reference months to November 2018; 180 isolated), PIT-M = months released January 2019 to December 2024 (December 2018 to
  November 2024; 62 isolated).
- **Robustness lines for P1 (review majors 4 and 12):** pooled R_F and R_S on isolated B months whose values lie in A's range 2.3-4.2
  (77 months), against A_iso; and on all isolated B months against all 20 A months. A memory reading that the in-range line does not
  support (both references significant above zero) is reported with that caveat.

## Hypotheses and reading rules (fixed now)
- **Significant above zero:** two-sided p below 0.05 (after Holm where named) and the 95% interval above zero. **3 points is the
  smallest effect of interest.** Readings of a counted test (rv40's): "held" (both references significant, both points at least 3);
  "detectable, below 3 points"; "failed" (both 90% intervals inside (-3, +3), not both significant); "inconclusive"; "not tested".
  Per-model readings (reported, not counted): "recall", "recall below 3", "none detected", "inconclusive", "not measured", "not run
  (budget)"; Holm over the seven main models per set, and over the two PIT vintages per set.
- **The smooth-series checks and their fixed consequence (new).** Check (a) holds if, for both references, the peak contrast is
  significant above zero and its point is at least half the undivided net lift at the value (so most of the lift sits on the exact
  value). Check (b) holds if, for both references, P(v) - P(w) is significant above zero. **A memory reading ("held", "detectable,
  below 3 points", "recall", "recall below 3") stands only if checks (a) and (b) both hold; otherwise it reads "level only"**: the
  model puts extra probability near the truth, but the data do not show the exact month's value over the rough level or last month's
  figure. The output names the failing check: (a) failed, the rough level; only (b) failed, mass on another month's value. "Level
  only" is its own verdict, never printed as memory or as failed.
- **P1 (counted):** the main models remember 2000-2022 inflation: the pooled reading on isolated B items, with the checks above.
- **P2 (counted; the remedy):** "not tested" if (i) a PIT technical gate is terminal; (ii) the 2024 vintage's R on PIT-M is not
  significant above zero for both references, with no Holm (this gate only asks whether there is anything to remove; review blocking
  1); but if both its points are at least 3, P2 reads "inconclusive", and the reason says "not detected (interval ...)", never "no
  memory"; (iii) the 2018 vintage is not significant above zero on PIT-B for both references (Holm over the two vintages; its memory
  even of text it read is not detected). "Held" if the 2018 vintage reads "none detected" on PIT-M and DiD_F and DiD_S
  are both significant above zero with both points at least 3; "detectable, below 3 points" likewise with a point below 3; "level
  only" if either of these holds but the 2024 vintage's PIT-M reading is "level only"; "failed" if the 2018 vintage is significant on
  PIT-M for both references and its PIT-M checks (a) and (b) both hold (memory of text it never read: a dating leak or a fault; if a
  check fails, "inconclusive", since late-2018 levels are close to 2019's; review minor 9), or both DiD 90% intervals lie inside
  (-3, +3) and are not both significant; "inconclusive" otherwise. Leak flag: the 2018 vintage's R on PIT-M at 3 or more.
- **Power of P2, said now (measured by the reviewer with this code; review blocking 1):** in the synthetic runs (log-probability noise
  0.15), a net recall of the 2024 vintage near 10 points on PIT-M reads "held"; 5-7 points read "not tested (ii)" under the old gate,
  and read "inconclusive" under the gate above when both points are at least 3. Real noise may be larger. The 7-point case is a
  registered scenario ("pit 7 points": a quarter of the months remembered; P1 "held", P2 "inconclusive").
- **C1:** on isolated A items, the raw lift against the shuffled reference is not significant in any model (Holm over nine); a
  failure is flagged wherever that model is reported. C1 has little power: 12 isolated A months in two item years (review minor 12).
  **C2** held at the build.
- **Descriptive, no prediction:** per model and set the raw and net recalls, all-items versions, K, F, Sh, K', greedy rates, profile,
  peak and last-month contrasts; M for the main models; the Llamas on r9x-shown months; R by value band (below 1.0, 1.0-2.9, 3.0 and
  above) and by era (2000-07, 2008-09, 2010-19, 2020-22); the naive forecast (last month's value: exact in 30 of 276 B months, within
  0.1 in 85; manifest and the stand-in run); the PIT contrasts whatever P2 reads.

## Expectation (written before any job, so the outcome can surprise us)
- **P1:** "held" 0.60, "level only" 0.15, "detectable, below 3 points" 0.08, "inconclusive" 0.10, "failed" 0.07. Reason: the October
  probe's greedy exact rates (24-29% of ordinary months) are football-sized; the local window is a harder test than r9x's wide
  candidates; the Llamas count on only 96 isolated B months.
- **P2:** "not tested" 0.50 (the 4B pair answered EPS with a loss for most firms in rv40, and may not store the series), "held" 0.15,
  "inconclusive" 0.20, "failed" 0.10, "level only" or "detectable" 0.05.
- **Per model:** "recall" in the Llamas and Mistral-Small most likely; Mistral-7B the least likely of the main models.

## What the paper says under each outcome (written before scoring)
- **P1 held:** "Asked for US inflation of a past month, seven open base models (two counted on 96 of 221 months) put [R] points more
  probability on the exact value, computed from the published index as BLS computes it, than without memory; [peak] points of it sit
  on the exact value rather than its neighbours, and it beats last month's value. The precondition for look-ahead bias, memory of the
  exact value, is present for US inflation. For one firm's annual EPS, rv40 ruled out 3 points (pooled +0.32)." A guess about why the
  two differ (how often the news repeats a number) is marked as a guess.
- **P1 level only:** "The models know roughly where inflation stood in a given month, but the data do not show the exact value over
  the rough level or last month's figure. A backtest of a forecaster built on them could be inflated through the level; this probe
  does not measure it."
- **P1 failed or inconclusive:** stated as such, with the interval; the paper must not say finance numbers are free of look-ahead.
- **P2:** the reading and the leak flag, with both vintages' PIT-B and PIT-M values; the instruction-tuned pair's caveats from rv40.
- **Always stated:** the Llamas count only on months the October probe never showed; one wording; the values are first prints and
  final (never revised); the window is local (15 values); net of 12 after-cutoff months whose values span 2.3-4.2 (and the in-range
  line); the GPU-hours used.

## Checks, gates and stop rules (fixed now)
### Free data build (laptop; done)
rerun/rv45/code/rv45/build_rv45_data.py on the BLS files: refuses if any truth is outside its window, a window repeats a candidate or
holds "-0.0", a partner breaks the shuffle rule, a worked example is an item, or C2's p is 0.01 or less. Output and checks:
rerun/rv45/data/build/manifest.json.
### Free dry run (cluster CPU jobs; no GPU)
- **Tokenizer check** (code/rv45/tokcheck_rv45.py, nine tokenizers, every prompt and candidate of B, M, A and D): rv40's five span
  checks with 0 failures; the format token sets (frozen into code/rv45/format_sets_rv45.json, pinned by the jobs); both planted faults
  caught.
- **The CPU feasibility check (must pass before the stamp):** each of the nine models on D at its registered load on a CPU node
  (code/rv45/cpu_rows_rv45.sbatch: probe_rv45.py's own functions through the CPU shim; Mistral-Small reads two D items). No truth is
  read; greedy answers are kept only as shapes. Pass rule, rv40's bars on D: span checks 0 failures; T-a exact-format share of greedy
  answers at least 0.9 (0.5-0.9 a flag, under 0.5 terminal); T-h median format mass at least 0.5; T-b and T-b' end term at least
  0.10; T-c number ids equal in at least 95% of exact answers and median log-probability gap at most 1.0 nat; T-f median window mass
  at least 1e-5; every value finite. Also recorded: each model's longest row and peak memory (OLMo-2-7B's margin is known only on the
  card). A model failing a terminal bar leaves the round in a dated note before the stamp.
- **The job with a stand-in model** (code/rv45/dry_run_rv45.sh): rv40's checks with rv45's stages, cap and release rule (listed in the
  script's header), the arithmetic self-test (with the memory check's longest greedy batch on every architecture), and the analysis's
  known answers and eleven planted scenarios ("none", "memory", "small", "leak", "weak f18", "level", "last month", "base rate", "pit 7
  points", "llama offset" (a memory-free Llama lift in every set: the matched pooled R stays near zero), "r9x shown only"; each
  scenario's readings checked on another's outputs must fail). Run also on the laptop: the stand-in through b1 and b2 on the real question files, then the analysis on the real items file
  (every registered key written).
### Pilot (one job per model, the first 16 items of each set in the files' seeded order, all three versions; greedy)
rv40's pilot gates and bars (T-a, T-h, T-b, T-b', T-c, T-d, T-e, T-f; read_rv45.py gate), read in full on the laptop with the item
table, together with the answer distributions against the truth (the Nov 17 lesson). Then the re-price: expected round total =
pilot used + each batch's expected time from the pilot's measured rates (read_rv45.py limit).
### Batches
Batch 1 = B for all nine models; batch 2 = M and A for all nine. Each needs the model's previous gate file "PASS", a verified backup of
the previous stage, and a release file: "release <re-priced total>" with the total at or under 5.166, or "release <total>
football-confirmed reserved" (the owner's confirmation to use football hours, with the overflow above 5.166 already reserved in the
football ledger) with the total at or under 10. Batch 1's file (logs/rv45/release_rv45.txt) comes from the pilot's re-price; batch 2
needs a new file (logs/rv45/release_b2_rv45.txt) from batch 1's measured use plus batch 2's expected time (review major 6). Batch 2
starts only after batch 1 is read.
### Stop rules
- One registered retry per job after a technical failure (RETRY=1 moves the output aside). A second failure, or an out-of-memory at
  the card (OLMo-2-7B's known risk), makes that model "not measured"; any fix would need a dated amendment before it runs. Against
  that risk (review major 6), set before the stamp and changing no value: the job sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,
  the probe frees the card's cache before the greedy step, and the pilot's memory check also runs the round's longest greedy batch (16
  prompts), so a greedy out-of-memory shows in the pilot, not after batch 1.
- The guard (code/rv45/budget_rv45.py): used + held + the new job's full limit at or under 10 GPU-hours, fin-rv45- jobs only. The
  football guard does not count fin-rv45- jobs, so any use above 5.166 must be added to the football ledger by the coordinator.

## Budget (GPU-hours on the free cluster; no money)
From rv40's measured per-row, per-answer and fixed rates (notes/run_rv40_pilot.md), 45 rows and 2 answers per item:
| Stage | Items per model | Expected (nine models) | Limits (1.3 x + 15 min each) |
|---|---|---|---|
| Pilot | 48 | about 1.11 (rv40's pilot 1.232 x 9/10) | 5.167 (fixed pilot limits) |
| Batch 1 (B) | 276 | 3.242 | 6.550 |
| Batch 2 (M, A) | 44 | 0.691 | 3.217 |
| Round | 320 | **about 5.04** of 5.166 | guard at each call: used + held + new at or under 10 |
Mistral-Small is 1.06 of the 5.04. The longest rows are 189-209 tokens (tokenizer check) against rv40's 164-202, so rows may cost a
few per cent more than rv40's rates; the pilot re-prices, and a total above 5.166 needs the owner's confirmation (release rule).

## Code and data (md5 recorded after the free dry run passes and before the time stamp)
- BLS files: rerun/rv45/data/bls_raw/README.txt (four md5s).
- rerun/rv45/code/rv45/build_rv45_data.py: d16862c0e59db235eec89888dbf39ead
- rerun/rv45/data/build/items_rv45.jsonl (truth; laptop only): 8dfccbe35deb86295a8beaa775a0e3e7
- rerun/rv45/data/build/prompts_rv45/MD5SUMS: e74f52010f3ff4081d6a579a9992b97a (cluster data/prompts_rv45/, md5 equal)
- Every other file: in "Run log" below, with the dry-run results.

## Run log
### Dry-run log (Fri Dec 11, 2026; cluster CPU jobs, no GPU; 0 GPU-hours)
- **Data build** (laptop, 1:10-1:20 am ET): rerun/rv45/data/build/ (manifest.json dffe3d9a3740dd149ac5398fc2f07ba7); rule checks pass;
  r9x cross-check 180 of 180 up to the "-0.0" sign of May 2015.
- **Tokenizer check:** job 14206638 (fin-rv45-tok), ended 1:27:37 am ET, exit 0: all nine PASS, 0 span failures, both planted faults
  caught; longest rows 189-209 tokens; format sets b353d549829e653a9288fe55af0fab1b (byte-identical to rv40's); tokcheck_rv45.json
  47e4c1538f363b114007c21e1ce46bb7.
- **Dry run:** job 14206673 (fin-rv45-dryrun), "DRY RUN rv45: ALL PASS", 74 PASS lines (log rerun/rv45/data/dry/fin-rv45-dryrun_14206673.out,
  d5c1d47219f5baede894bd49a3d06641). Also on the laptop: the stand-in through b1 and b2 on the real question files and the analysis on
  the real items file; every registered key written.
- **CPU feasibility check, real models on D, registered loads:** all nine PASS every terminal bar (jobs 14206664-14206672, 1:28-2:15 am ET).
  | Model | T-a | T-h | T-f | T-b' | T-b | T-c ids | CPU peak GB | s |
  |---|---|---|---|---|---|---|---|---|
  | Llama-3-8B | 1 | 0.996 | 0.716 | 0.889 | 0.937 | 1 | 17.6 | 794 |
  | Llama-3.1-8B | 1 | 0.994 | 0.716 | 0.957 | 0.974 | 1 | 17.5 | 924 |
  | Mistral-7B v0.3 | 1 | 0.994 | 0.556 | 0.952 | 0.919 | 1 | 16.4 | 950 |
  | Mistral-Nemo-12B | 1 | 0.995 | 0.596 | 0.739 | 0.801 | 1 | 27.5 | 1929 |
  | Mistral-Small-24B (2 items) | 1 | 0.998 | 0.796 | 0.958 | 0.941 | 1 | 55.2 | 2821 |
  | Qwen2.5-7B | 1 | 0.998 | 0.554 | 0.961 | 0.882 | 1 | 16.6 | 1180 |
  | OLMo-2-7B | 1 | 0.996 | 0.215 | 0.734 | 0.488 | 1 | 41.5 | 1163 |
  | PIT-4B-FT-201812 | 1 | 0.993 | 0.297 | 0.717 | 0.855 | 1 | 25.5 | 1079 |
  | PIT-4B-FT-202412 | 1 | 0.992 | 0.230 | 0.802 | 0.869 | 1 | 25.5 | 1093 |
  T-c median log-probability gaps 2.7e-07 to 4.2e-05 nat; T-d's single-probability flag passes everywhere. OLMo-2-7B's whole span
  (number and blank line) equals the scorer's in 1 of 4 answers (reported, not a gate; its number ids equal in 4 of 4). The PIT pair
  answered all four D questions in the "#.#" shape. GPU memory (OLMo-2-7B's known risk) is known only on the card.
- **Outputs:** rerun/rv45/data/dry/rv45_dry_cluster_20261211.tar.gz (6c1edb9703ca2dbd2d5744fc4f0bc8c2; the cluster's rv45/dry and
  logs/rv45, 58 files), unpacked in rerun/rv45/data/dry/cluster/.
- **After the review (Dec 11, 2:40-3:05 am ET):** the changed probe, arithmetic test, submit script, dry-run script, job script and
  analysis were uploaded (md5s equal) and the dry run re-run: job 14207096, "DRY RUN rv45: ALL PASS", 77 PASS lines (log
  rerun/rv45/data/dry/fin-rv45-dryrun_14207096.out, e5a060d19c0b0e66266da8148b8247d2), including the memory check's longest greedy
  batch on all five architectures, the batch-2 release and football-reservation refusals, and all eleven scenarios with the
  cross-check. On the laptop, the stand-in outputs on the real files through the new analysis: every registered key written; P1 df 24,
  PIT-B 180 and PIT-M 62 isolated months, DiD df 8. The CPU feasibility rows above were not re-run: the probe changed only in its
  card-only memory check and cache release, which the arithmetic test now runs on CPU.
### Code md5s of record (cluster copies equal; the dry run's own md5 lines)
probe_rv45.py 9b88348f60b4a89fdad6b285fa00a1d4 (feasibility rows ran on f8d9f3b82b7d182af0bb5ff3af7998b3); read_rv45.py 22db2a2097ace6fc0c6526eae712ddf0; stub_rv45.py 0f6f9980e5c200405f7d0e104d02b6f8;
budget_rv45.py cdd82b12f38cafdd928575c99f606c5a; rv45_job.sbatch e2375a634e3c9049a4f5e4efeaa79451; submit_rv45.sh b4b17d7917998251e1dcf33d275e4699;
cpu_rows_rv45.sbatch fe484989493958a15fae9bf4399ddd47; cpu_shim_rv45.py 201885cd7ba674a348709a1033e468d8; tokcheck_rv45.py
ce30cc5b050d075fa83011f9f37b8d46; tokcheck_rv45.sbatch b6e854d1feb0ac87ad84b485b61c74f9; arith_test_rv45.py c7875605d3e3e3413763089c6bc53533;
dry_run_rv45.sh 0f95b7e9d153248ebca57def961571e9; backup_rv45.sh 33a99236a1c8bdb942d74c1a3c1a9ce6; build_rv45_data.py
d16862c0e59db235eec89888dbf39ead; analysis/rv45_s.py 9e8bf98abe0ed5c350fab49c2e756ad7.
After the stamp this file is never edited: run logs go to notes/run_rv45_*.md and results to notes/results_rv45_dec11.md.

## Changes after the independent review (notes/review_rv45_dec11.md; Dec 11, before the stamp; no model output on analysis items)
| Review item | Change | Where |
|---|---|---|
| 1 blocking | Measured P2 power stated; gate (ii) without Holm, "inconclusive" if both points are at least 3, reason "not detected (interval)"; scenario "pit 7 points" | P2, Power of P2; rv45_s.py p2_verdict, plan_of |
| 2 major | Pooled R with a model-matched A baseline; scenario "llama offset" | Measures; net_matched, block_pooled |
| 3 major | df = distinct item years - 1 (24 for P1, 8 for DiD) | Interval; years_df |
| 4 major | In-range robustness line (77 B months valued 2.3-4.2) and its caveat; "Always stated" line | Measures, P1 output |
| 5 major | Six wording fixes in "What the paper says" | that section |
| 6 major | New release for batch 2 from batch 1's use; "football-confirmed reserved"; cache freed, expandable segments, greedy memory check | Batches, Stop rules; submit_rv45.sh, probe_rv45.py, rv45_job.sbatch, arith_test_rv45.py, dry_run_rv45.sh |
| 7-13 minor | Model-card cutoffs; PIT sets by release month (180 and 62); leak branch needs both checks; Llama-rule reason and 2008-09/2021-22 disclosure; check (b) wording, level-only reason, next-month line; C1 power, all-20-A line; FRED caveat | the sections named |

## Open points for the coordinator (decided Dec 11)
1. The future-month fictional reference: approved. 2. The Llamas use all 20 A months: approved (disclosed above). 3. One independent
review, not two. 4. The release rule stays as written; no BLS release-text check (no second download); each model's cutoff is
confirmed from its model card at the review. 5. The football guard does not count fin-rv45- jobs (Stop rules): any use above 5.166 is
added to the football ledger by the coordinator.
