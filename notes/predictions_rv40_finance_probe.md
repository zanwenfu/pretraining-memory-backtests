# Registration draft: do open base models remember the EPS that US firms reported? (round rv40, probe only)

**Current status (fresh read 6, Tue Dec 8, 2026, from 10:35 pm ET):** a fresh reader checked every change since fresh read 4 (the
precision change, fresh read 5's fixes and the S&P list check) against the files, the code, the CPU rows' records, the price script
and the data, and re-did the S&P comparison with its own code. No blocking item; one major item, fixed here: the submit script now also
excludes the node fitz-31, as the coordinator's rule and every rv38 GPU job do (table "Fresh read 6 and what it changed"). The free dry
run passes again with the final files (job 14163766, 78 checks). The owner's decisions of Dec 8, 10:27 pm ET raise no finance cap, so
the cap stays 20 and the registered cuts apply (Before the stamp). Not time-stamped. No GPU job of this round exists.

**Current status (open point 1 answered: the S&P list check, Tue Dec 8, 2026, from 10:29 pm ET):** the owner said yes to the check
before the stamp (RUN_STATE.md, "OWNER DECISIONS, Dec 8, 2026, 10:27 pm ET", item 4). The one approved file, "S&P 500 Historical
Components & Changes (Updated).csv" from the public GitHub repository fja05680/sp500 (MIT licence), was downloaded once at 10:29:48 pm
ET from the default branch, whose head was commit a2430f2af0c79ddf0748e91de11bdeb1616ab5a7 before and after. It is byte-identical to the
build's membership file (md5 16979a5cebe42c4d3e3e0cced0f9d532 for both), so its lists in force on 2015-12-31, 2020-12-21 and 2024-12-23
equal ours ticker by ticker (502, 505 and 503 tickers; 0 differences). As open point 1 says, the source is now recorded as that public
compilation at that commit, and nothing else changes: no list, row, item, code file or md5 changed, so no rebuild, dry run, tokenizer
check or re-price is needed (open point 1, "Done"; notes/run_rv40_sp500_check.md). Not time-stamped: the price decision (Before the
stamp) and the stamp itself come next. No GPU job of this round exists.

**Current status (fresh read 5 of the precision change, Tue Dec 8, 2026, from 5:47 pm ET):** a fresh reader checked the precision
change against the code diff, the CPU rows' own records, the dry-run logs, the price script (re-run: identical output) and the
installed libraries (PIT's own model code, transformers 5.20.2, bitsandbytes 0.50.2). Every model and load computes in float32 as
stated, every record carries the arithmetic, and the round stays inside 20 GPU-hours through its registered cuts. No blocking item;
two major items, both fixed here: the outcome sentences now say what "seven" means when the budget rule leaves a model out, and
submit_rv40.sh now also excludes the node fitz-32, as every new GPU job of the project does (table "Fresh read 5 and what it
changed"). Not time-stamped: the owner's answer on open point 1 and the price decision come first (Before the stamp). No GPU job of
this round exists.

**Current status (precision change, Tue Dec 8, 2026, from 3:49 pm ET):** at the coordinator's request, every load of every model now
computes in float32 with TF32 products on the card, as rv38's scoring fix does. The weights stay as stored, and every output record
states its arithmetic (table "The precision change (Dec 8) and what it changed"; Models, "Arithmetic"). The arithmetic self-test (36
cases), the free dry run (78 checks) and the real-model CPU rows on D pass (every model under its registered load; 17 of 18 runs, the
other being PIT-4B-FT-202412's 4-bit load, terminal as in the sixth revision). Re-priced at rv38's measured slowdown, the whole plan
costs about 21.9 GPU-hours, so the round stays inside 20 only through its registered cuts (Budget). Not time-stamped: besides the
owner's answer on open point 1, a fresh read of this change and a decision on the price come first (Before the stamp). No GPU job of
this round exists.

**Current status (fresh read 4 applied, Tue Dec 8, 2026, from 11:43 am ET):** a fresh reader checked the sixth revision against the
code and the data (session scratchpad dec8/read4_rv40.md; verdict before its fixes "not ready": no blocking item, two major items).
Both major items are fixed here: P2's outcome sentences now carry both caveats in every outcome, with an "inconclusive" sentence that
was missing; and T-d stops a model only for a shift the eight items share, not for one noisy item (table "Fresh read 4 and what it
changed"). read_rv40.py and its pin in rv40_job.sbatch changed; the reader's self-test and the free dry run passed again. Not
time-stamped: the owner's answer on open point 1 comes first. No GPU job of this round exists.

**Current status (sixth revision, Tue Dec 8, 2026; this session started at 10:51 am ET, after a usage limit cut off an earlier attempt of
the same step at about 10:30 am ET; finished at 11:42 am ET):** the fresh reader of the mapping table and the names (open point 8;
notes/run_rv40_mapping_reader.md) and the coordinator's calls on open points 6, 7 and 8 are applied. Four mapping rows and 27 firm names
changed; the data were rebuilt (B now has 443 items); the five 7-8B main models now load unquantised in bfloat16; and the tokenizer
check, the free dry run and the real-model CPU rows on D were run again with the final code (table "The fresh mapping reader, the
coordinator's calls and what the sixth revision changed"; Run log, fourth entry). Not time-stamped: the owner's answer on open point 1
(the S&P list check; the consequence of each answer is written there) and a fresh read of this revision come first. No GPU job of this
round exists.

**Fifth revision status (Tue Dec 8, 2026; clock 9:07 am ET when it started, 9:35 am ET when this text was finished):** built, free dry run passed, and fresh read 3
of this file applied (session scratchpad dec8/read3_rv40.md, to be copied to notes/review3_rv40_dec8.md at the stamp; verdict
"blocking"): its two blocking and three major items are fixed in the code, the data and this text (table "Fresh read 3 and what the
fifth revision changed"). Not time-stamped: the fresh reader of the mapping table and the names (open point 8) and the coordinator's
calls on open points 1, 6 and 7 come first (Before the stamp). No GPU job of this round exists. The paragraphs below keep each earlier
revision's status line as it was written.

Status: SECOND DRAFT, revised Tue Dec 8, 2026 (clock 2:01 am ET when the revision started) after two independent reviews written the
same night: design and statistics (session scratchpad dec8/review_finance_design.md) and data and implementation
(dec8/review_finance_data.md). The first draft had md5 51b9ab235459736b0c80a38b8b61ed27. Not built, not dry-run, not time-stamped. No
GPU job of this round exists. What remains before the stamp is listed in "Before the stamp" near the end. Anonymous: it names none of
the authors, their institution, their contact or their machines.

**Third revision, Tue Dec 8, 2026 (clock 6:05 am ET when it started), after the real-model feasibility check on CPU** (Run log,
"Dry-run log"; full record notes/run_rv40_feasibility.md). Before it this file had md5 86f68ad6e6a582e7ac2c0e37b3bc7f46: the second
draft (b88663b1d67b6db112acbc01cd34f5f1) plus the evidence-file line under "Code and data" and the S&P-list trace under open point 1.
Decided from technical checks only, on four dry-run questions that belong to no analysis set, with no answer compared with a truth:
(1) the PIT-4B base pair fails at least two terminal checks under both loads and leaves the round; P2 now uses the instruction-tuned
pair PIT-4B-FT-201812 and PIT-4B-FT-202412 (tags f18 and f24, which replace p18 and p24 everywhere below), loaded unquantised in
bfloat16, the load under which both pass every check; (2) T-b' reads the blank line after the second worked example, not the first;
(3) T-c compares the number's own tokens, not the number and the blank line; (4) fix_mistral_regex=True for Mistral-Nemo and
Mistral-Small. The Expectation section stays as written before any job (it was written for the base pair). Still not built in full and
not time-stamped; no GPU job of this round exists.

**Fourth revision, Tue Dec 8, 2026 (the build and the free dry run, 6:10 to 8:48 am ET).** The code, the SEC data set and
the free dry run are built (Code and data; Run log, "Dry-run log", second entry). Changes decided on the real SEC pages or the built
windows before any model output of an analysis item: the graded mapping evidence and the reader's role, the split flag, the shuffled
reference (annual-value constraint and a seeded assignment, since no derangement exists), the name rule's details and hand fixes,
the registered D (Winnebago and Thor, fiscal 2013), and how the CPU check runs (the table "The fourth revision"). Each change is
also marked "Fourth revision" where it is made. Still not time-stamped; no GPU job of this round exists; what remains is listed in
"Before the stamp".

Approved by the owner on Tue Dec 8, 2026, about 12:45 am ET ("yes to 1 2 4"; RUN_STATE.md, "OWNER DECISIONS, Dec 8", item 2): 20
GPU-hours on the free cluster for a probe-only earnings test on open models, with its own cap and its own guard, separate from the 80
of the football rounds rv37-rv39. SEC EDGAR requests carry the owner's approved contact (recorded in RUN_STATE.md) and nothing else
personal, at most 5 requests per second. Not approved and not used: WRDS, Kalshi, Polymarket, any paid data, any token on the cluster.
This round expects about 15.5 GPU-hours (11.5 without its optional third batch) and may use at most 20. Inference only: no training.
(Precision change, Dec 8: in float32 the whole plan costs about 21.9 GPU-hours at rv38's measured slowdown, so the registered cuts keep
the round inside 20; Budget, "Precision change: the re-price".)

## Answer first (what this round does, in plain words)
- We ask nine open models (seven base models and an instruction-tuned point-in-time pair), closed-book, for one number: a large
  US firm's diluted earnings per share (EPS) for one fiscal year, exactly as the firm first reported it in its annual report (10-K). We do not let the models write freely. We read the probability
  each model gives to the true value against 19 nearby values one cent apart (the "window"), as the football paper read the
  probability of the true score against the 36 scores.
- Two references remove what a model would give the true value without memory: the same question about a fictional firm, and
  another real firm's question scored on the same window (the "shuffled" reference). A third comparison removes what real names alone
  give: the same measure on fiscal years that began after every model's training text ended.
- **Only "isolated" items count.** An item enters the registered tests only if no EPS the firm reported for any other fiscal year
  lies within 19 cents of the asked value. Otherwise a model that remembers a nearby year could raise the asked value without
  remembering it, and such nearby years sit close to the value more often before the cutoff than after it (review B1). Built (sixth revision): 157
  of 443 B items (35%), 247 of 463 M items (53%) and 261 of 467 A items (56%) are isolated; all items are also reported.
- Three sets of firm-years, each from the S&P 500 list in force at the start of its period, so no firm is chosen for surviving: B =
  fiscal years ending in 2016 (before every model's cutoff), M = fiscal years ending in 2021, A = each firm's first fiscal year that
  started on or after Sep 24, 2024 (after every model's training text). Each listed ticker is traced, by one evidence rule, to the firm
  that filed under it at the time. One item per firm per set (built: 443, 463 and 467 items).
- Registered tests, each read as "held" (significant and at least 3 points), "detectable, below 3 points", "failed" (no effect as large
  as 3 points), "inconclusive" or "not tested": (P1) the seven main models, pooled, remember 2016 EPS beyond both references and beyond
  the after-cutoff comparison; (P2) the point-in-time pair PIT-4B-FT-201812 and PIT-4B-FT-202412 (the instruction-tuned
  versions; the base pair cannot be probed, third revision): the 2024 vintage remembers 2021 EPS and the 2018 vintage, whose
  pretraining text ends in 2018, does not, while the 2018 vintage does remember 2016 EPS (a check that it can store EPS at all); (P3)
  memory is larger for firms with a larger public float, counted only if the data can measure a 3-point difference.
- Every problem the Dec 7 check found, and every blocking and major item of the two Dec 8 reviews, is fixed or answered (the two
  tables at the end).

## Why
- **The question this serves.** The agreed question (PLAN.md section 2; owner's "yes to all", Dec 7): "When does pretraining memory
  inflate the backtest of a fine-tuned LLM forecaster, and how can a practitioner detect and remove it?" Before a fine-tuned EPS
  forecaster can be tested, we must know whether the base models it would start from remember reported EPS at all, and whether a
  point-in-time model removes that memory. This round answers both, with the paper's own detection tool and no training.
- **What the reviewers asked.** Reviewer es6h: "test on one financial number-prediction dataset (quarterly EPS vs analyst consensus,
  before and after the cutoff)". Reviewer fT11: no financial evidence (W1), no working remedy tested, naming point-in-time models (W5),
  and one before/after-cutoff table with a non-LLM baseline (W6, Q3) (notes/finfm_reviews_dec4.md). PLAN.md step 5b: "Probe the base
  models: EPS-value recall vs beat/miss recall, by firm size (inference only)". The beat/miss half needs an analyst consensus; no free,
  permissively licensed consensus before 2024 was found (notes/design_dec7_finance_earnings.md, section 3.1), so this round probes the
  value only, and adds a descriptive before/after table against a naive forecast (Measures). It tests neither a fine-tuned forecaster
  nor a consensus, so it answers es6h's request only in part, and the paper says so.
- **Why probe only, first.** The Dec 7 design (notes/design_dec7_finance_earnings.md) needed about 130-160 GPU-hours at least and five
  gated models, and its check (notes/review_check_design_dec7_finance_earnings.md) found six blocking problems. The check's own fix
  (its section 6) was a probe of open models of about 15-20 GPU-hours, with a fine-tuned run only if some open model recalls EPS. The
  owner approved exactly that on Dec 8.
- **Why annual diluted EPS and not another number.** (1) It is one number per firm-year, audited, stated to the cent in one format
  ("$5.35"), in the firm's own 10-K, and repeated in yearly coverage. (2) Annual figures avoid the missing fiscal fourth quarter of
  10-Q data (check, F13). (3) One item per firm per set removes the clustering of a firm's quarters (check, F10). (4) Revenue and net
  income are written in many scales and roundings ("US$394.3 billion", "$394,328 million"), so a grid of exact values would mix forms.
  Quarterly EPS, which es6h named, can follow in a later round if this one finds memory; the consensus it needs is not free before
  2024. What a null result here does not cover (headline or adjusted EPS, split-adjusted values, other wordings, full-precision
  inference) is written into the outcome sentences below.

### What is already known (before any job of this round)
- **The detection tool and its known faults** (football rounds):
  - The probe: a direct question in plain text after a worked example; the true score's probability normalised over a fixed grid; a
    match "known" if P(true) >= 0.5; the fictional correction (K - F) / (1 - F) (paper Section 3; code/r19_audit.py, code/r7_probe.py).
  - **The end-token fault** (rv39, notes/run_rv39_g0.md): each grid row ended in "\n\n" at the end of the string. With PIT-4B's GPT-2
    tokenizer that is one token (628), while inside running text the same blank line is two tokens (198, 198); so every row ended in a
    token the model almost never sees there, and the median grid mass fell to between 9e-24 and 6e-8 in all three PIT jobs (stored check
    rerun/restore_dec7/rv39_g0/rv39/results/diag/tok_check.out: "Answer: 1-1\n\n" ends in 628; "Answer: 1-1\n" ends in 198; the worked
    example inside the prompt has 198, 198). Lesson recorded with the task: a dry run must load the real model, on CPU, for a few rows.
  - **The leading-space fault** (notes/grid_fault_check.md, Nov 2): Mistral's chat grid scored the score straight after "[/INST]"
    with no space; the first digit had probability about 1e-6 and the grid mass was 1e-20 to 3e-5. Fixed by scoring what the model
    actually writes.
  - **The wording rule's fallback failed in the same model** (rv37, notes/run_rv37_W_repilot.md): OLMo-2-7B's candidate mass was below
    0.5 under the first wording (0.37-0.46) and again under the one fixed fallback (0.389-0.478), so form W was dropped.
  - **A gate on answer shape can be tripped by memory itself** (rv37, notes/results_rv37_dec7.md): the sharpness rule read form S
    "inconclusive" in all five knowing models while every version of S read "recall".
  - **Unexplained:** PIT-4B-202412's greedy answers held a score in 0.0% of the six club-football files (85.9% on the World Cup file),
    against 100% for the 2018 vintage on the same code (notes/run_rv39_g0.md). Its cause was not found. This round's pilot reads that
    model's finance answers in full before any batch (Checks, Pilot).
  - **Card and batch shape** (memory note grid-card-rounding; notes/grid_fault_check.md): a grid repeats exactly only on the same card
    model and the same batch shape; on Nov 2 other batch shapes moved single log-probabilities by up to 1.3 and one match's P(true) by
    0.11 (Mistral), and in rv39 padding against one row at a time moved normalised probabilities by at most 0.012 (its T6). So every
    model runs every set on one card model (A5000) and one fixed pass shape.
  - **GPU 16-bit arithmetic** (rv38's pilot, Dec 8, notes/run_rv38_pilot.md; recorded by the sixth revision, which changes no gate
    because of it): in four football models (4-bit, float16 or bfloat16 compute) on A5000 cards, scoring the same rows in a batch and
    one at a time gave distributions 0.4-2.3% of probability apart on average, and the mean change of the true value's probability
    between the two ways was 0.0016 to 0.0109 (two of eight runs above 0.01). This round's T-d gate (Pilot) is terminal if the mean
    signed lift difference between the padded pass and one row at a time exceeds 0.01 over eight items, a bar of the same size.
    **Fresh read 4 (Dec 8):** T-d now stops a model only when that mean's 95% interval over the eight items also excludes zero, so one
    noisy item gives a flag, not a stop (Pilot, T-d).
    **rv38's fix, and this round's precision change (Dec 8, before the stamp):** rv38 found no code fault behind its failed checks. It
    fixed them by scoring in float32, with TF32 products allowed on the card (notes/run_rv38_scoring_fix.md). On the same four models'
    saved adapters every registered batched-scoring check then passed: the largest one-at-a-time against batched difference fell from
    0.41-2.47 to 0.0045-0.036 in log-probability (limit 0.25), and the mean change of the true value's probability fell to 0.00004-0.00033.
    Putting only the output layer in float32 did not help (Qwen2.5-7B's form T stayed at 2.45), because the noise builds up in the
    stream between layers. The fix cost 1.45 to 1.75 times the 16-bit time for batched scoring on the same card. This round adopts the
    same arithmetic for every model and every load (Models, "Arithmetic").
- **Measured rates for the price** (A5000, Dec 7; job logs restored in rerun/restore_dec7/rv37_batch1/logs/rv37/ and
  rerun/restore_dec7/rv39_g0/logs/rv39/):
  - rv37 batch 1, closed-book W/L/T scoring, 200 passes of 36 teacher-forced sequences each ("TASK SECONDS score ..._real_ex1,...,
    t_a19_fict_ex1"): Qwen2.5-7B 222 s, OLMo-2-7B 274 s, Mistral-Nemo 315 s, Mistral-Small 594 s. Per sequence: 0.0308, 0.0381,
    0.0438, 0.0825 s. Llama-3-8B, Llama-3.1-8B and Mistral-7B ran on RTX Pro 6000 cards there; their A5000 rate is taken as Qwen's
    times 1.03, from rv37's A5000 anchors for one probe question (Llama-3-8B 1.18 s, Llama-3.1-8B 1.10 s, Qwen2.5-7B 1.15 s; the
    "Mistral-7B 1.11 s" anchor is a stand-in, rv22's Llama-2-7B base job with the same code, because Mistral-7B base has no A5000
    anchor: notes/predictions_rv37_probes.md, Price).
  - rv37 batch 1, greedy answers, batches of 16, 200 questions: 8 new tokens (form L) Qwen 9 s, OLMo 10 s, Nemo 14 s, Small 25 s;
    16 new tokens (form W) 14, 16, 21, 36 s.
  - rv39 G0 (PIT-4B, A5000): "PROBE SECONDS 1169" (2018 vintage) and "1202" (2024 vintage) for 1,240 questions, each a 36-row grid
    plus a greedy answer at batch 1 with 8 new tokens; 0.97 s per question at most. Staging the weights took 30 s, 36 s and, on one
    node, 649 s. A 7B model's load once took 10 min 14 s on one node (notes/run_rv37_W_repilot.md).
  - Peak memory: Mistral-Small 16.2 of 23.6 GB on an A5000 for a pass of 36 sequences of 207 tokens (notes/run_rv37_pilot.md).
- **The data: a 10-firm SEC sample pulled for the first draft** (Dec 8, 1:12-1:20 am ET; 44 requests, at most about 3.4 per second,
  with the approved contact; 41 answered 200, 3 answered 404; 6.24 MB; raw files and the request log, with each file's md5, in the
  session scratchpad folder dec8/sec_sample/; log md5 9704476c8b786f42a1b875e15a10f68c; shape report dec8/sec_sample/shape_report.txt,
  md5 c4533d50bc94a5f197c1e97ce593311b, made by dec8/scripts/shape_sec_sample.py). Firms: Apple, NVIDIA, Microsoft, Walmart, General
  Electric, Ford, Eastman Kodak, Berkshire Hathaway, Alphabet, Tesla (chosen for known traps), plus Polaris and J. C. Penney (the
  worked examples). Endpoints: companyconcept (EarningsPerShareDiluted, EarningsPerShareBasic, two EarningsPerShareBasicAndDiluted),
  submissions, five frames, SEC's current ticker file, three 10-K cover pages (R1.htm). Both reviews re-ran these counts and found them
  right, except the lags in item 8 (now corrected). Further frames were pulled for the reviews: 6 by the design review (calendar 2015,
  2017, 2021-2024; 1:39:49-1:39:55 am ET; log dec8/review_fin/pull_log_review.tsv, md5 69adc2c5872facd0ab6fe23f3772c4ce) and 5 for this
  revision (calendar 2013, 2014, 2018, 2019, 2020; 1:57:42-1:57:49 am ET, about one per second, approved contact only; log
  dec8/rev/pull_log_rev.tsv, md5 3013c57dbf6f8719dc7cf22909da31ab). What the data show:
  1. **"fy" and "fp" describe the filing, not the period.** In the six firms with full histories (Apple, NVIDIA, Microsoft, Walmart,
     GE, Ford), 34 to 38 of their 51 to 57 annual facts in annual reports carry an "fy" that differs from the year the period ended (a
     10-K repeats the two earlier years under its own "fy"). Periods must be read from their start and end dates.
  2. **52- and 53-week years.** Annual durations are 363, 364, 365 and 370 days. A filter of 340-390 days keeps all of them.
  3. **Each annual value appears about three times** (the original 10-K and the next two 10-Ks' comparative columns), so the first
     filed fact is the value "as first reported" and the later ones show restatements.
  4. **Restatements are frequent and some are large.** Annual periods whose later value differs from the first by more than half a
     cent: Apple 6 of 20 (splits in 2014 and 2020: fiscal 2019's 11.89 became 2.97; a 2010 10-K/A restated fiscal 2008 from 5.36 to
     6.78), NVIDIA 4 of 19 (splits: 4.52 became 1.13; 11.93 became 1.19), Microsoft 2 of 19 (the 2018 revenue standard: fiscal 2016's
     2.10 became 2.56, fiscal 2017's 2.71 became 3.25), Walmart 3 of 19 (a 2024 split; one 1-cent change), General Electric 6 of 19
     (discontinued operations and a 1-for-8 reverse split: 2016's 0.89 became 0.75; 2019's -0.62 became -4.99; 2022's -0.05 became
     +0.05), Ford 4 of 19 (2013's 1.76 became 1.77, then 2.94; 2017's 1.90 became 1.93), Kodak 0, Alphabet 2 (a 2022 split), Tesla 4
     (splits). Restated values come from later 10-Ks, from 10-K/As (Apple 3 facts) and from 8-K recasts (annual facts in 8-Ks: Apple 6,
     Microsoft 9, GE 15, Ford 3, Alphabet 2).
  5. **Some original filings have no plain fact.** The first plain (non-dimensional) diluted EPS for Alphabet's 2013, 2014, 2016 and
     2017 years appears 401 to 772 days after the year ended (most likely because its original filings report EPS by share class; an
     inference, not checked); for Kodak's 2014, 2015, 2019 and 2020 years 432 to 805 days after. Tesla's 2015 and 2016 losses are
     absent from EarningsPerShareDiluted in their own 10-Ks but present in EarningsPerShareBasicAndDiluted (2016: -4.68, filed 60 days
     after the year ended).
  6. **Berkshire Hathaway has no EarningsPerShareDiluted** (404) and no annual-duration basic EPS fact; it cannot enter.
  7. **Units:** every EPS fact is in USD/shares except 3 Walmart facts in "pure".
  8. **Original 10-K lags:** 24 to 91 days after the year ended, over every year of each firm's own 10-Ks (data review's chk5.py,
     re-run Dec 8: Apple 30-38, NVIDIA 24-47, Microsoft 26-34, Walmart 41-60, GE 29-58, Ford 34-59, Kodak 56-91, Alphabet 31-36,
     Tesla 29-54; the first draft's per-firm ranges came from the printed periods only).
  9. **No two different values for one period inside one filing** in the sample, and every sample value is a whole number of cents.
     The cross-section frames do have bad values: 32 of 3,791 diluted values for 2016 and 86 of 5,092 for 2025 are not whole cents,
     and there are gross scale errors (2016 minimum -4,102,200 and maximum 80,741; 2025 maximum 9,390,000).
  10. **Frames give restated values and calendar-mapped years**: the 2016 frame holds Microsoft's 2.56 and GE's 0.75 (restated), and
      puts NVIDIA's and Walmart's years ending late January 2017 under 2016. Frames are used only to count, never to build items.
  11. **Names.** The "entityName" in the API is today's name (J. C. Penney's file is labelled "OLD COPPER COMPANY, INC."; Facebook
      is "Meta Platforms, Inc." in the 2015 frame). The name on the 10-K cover varies in style: "MICROSOFT CORPORATION", "WAL MART
      STORES INC" and "General Electric Company" on their 2016-17 covers. Names therefore need a fixed rule (Design, Questions).
  12. **Public float is not usable to choose firms.** The float frames hold scale errors among the largest values (2015, second
      quarter: Standard Motor Products 712 trillion dollars, Garmin 5.6 trillion, Biglari 686 billion; 2024: 12 values above 3.5
      trillion, and McGrath RentCorp 2.58 trillion below that), and a firm whose float date is not near June 30 is missing from a
      quarter's frame (Apple and Microsoft are absent from both second-quarter frames). So firms are chosen from the S&P 500 lists,
      and the float enters only as a cleaned size measure for P3, read per firm (Design, Firms).
  13. **Mapping the S&P lists to SEC firm numbers (CIK) through SEC's current ticker file, as a first rough count.** The membership
      file on disk (~/IdeaProject/trade-forever/data/external/sp500_membership/components.csv, md5 16979a5cebe42c4d3e3e0cced0f9d532;
      tickers only, no names): list in force on Jan 1, 2016 (snapshot 2015-12-31): 502 tickers, 384 firms mapped, 115 tickers
      unmapped; Jan 1, 2021 (snapshot 2020-12-21): 505 tickers, 442 firms, 59 unmapped; Jan 1, 2025 (snapshot 2024-12-23): 503 tickers,
      482 firms, 18 unmapped. Of the mapped firms, 360 (+4 under the basic-and-diluted tag only) have a 2016 diluted value in the
      frame, and 463 a 2025 value. Among those 2016 values: 34 losses, 1 with |EPS| below 0.20, none of 100 or more; among the 2025
      values: 33 losses, 5 below 0.20, 4 of 100 or more. Both reviews reproduced these counts exactly.
  14. **The API gives no trading symbol** (dei/TradingSymbol: 404), so historical tickers cannot be mapped through it.
  15. **The current ticker file maps some tickers to the wrong firm** (data review, chk2.py and chk3.py; design review, miss16.py and
      miss_ma.py; all re-run Dec 8 with the same outputs). In the 2015-12-31 list, 22 tickers map to a CIK first registered after the
      snapshot (CIK above 1,660,000): new holding companies such as DIS (Walt Disney's holding company, CIK 1744489, instead of the
      firm that filed the 2016 10-K, 1001039) and XOM (ExxonMobil Holdings Corp, 2115436, instead of Exxon Mobil, 34088), and reused
      tickers such as APC (now ARKO Petroleum), POM (now POMDOCTOR), STI (now Solidion Technology) and SE (now Sea Ltd); 4 such tickers
      in the 2020 list (APA, BLK, LB, XOM) and 1 in the 2024 list (XOM). Of the 384 mapped 2016 firms, 21 have no 2016 value in the
      frame: 13 are such later CIKs, and 8 (ADI, AXP, BRK.B, HSY, MNST, STZ, UAA, V) are the right firms, missing from the frame for
      other reasons (several report EPS by share class; not checked one by one). Wrong firms also get in: BBT (BB&T in 2015) maps to
      CIK 1108134 (Berkshire Hills Bancorp in its 2016 filings; 2016 diluted EPS 1.88; float 0.88 billion), and PARA (Paramount in
      2024) to Parabolic Technologies (CIK 1826011; 2025 EPS -1,189.11, one of the "4 of 100 or more" above).
  16. **The membership file names firms by a later ticker.** Its 2015-12-31 row holds AABA (the name Yahoo took in 2017), ARNC (from
      November 2016), BHGE (from July 2017), ANDV, WELL and UAA, and lacks YHOO, AA, BHI, TSO, HCN and UA (data review; re-checked on
      the file Dec 8). The file beside it, ticker_start_end.csv (md5 615eba29c709419d4816a4906a86b974), gives each ticker one span over
      the firm's whole membership (ARNC 1996-01-02 to 2020-04-06; BHGE 1996-01-02 to 2019-10-18; AABA 1999-12-08 to 2017-06-19). So
      a ticker in the file identifies a firm, sometimes by a ticker it took later. The file's own source is not recorded on disk;
      the check of open point 1 (Dec 8, 10:29 pm ET) found the file byte-identical to the public compilation fja05680/sp500 at
      commit a2430f2 (open point 1, "Done").
  17. **Nearby years sit close to the asked value more often before the cutoff than after it** (design review B1; frames, current
      ticker mapping; rough, re-run Dec 8). The prior year lies 1-10 cents from the 2016 value for 33 of 350 firms (9.4%) and the next
      year for 22 of 360 (6.1%); for 2025, fiscal 2023 (for most firms the latest year a model with a late-2024 cutoff could read)
      does so for 18 of 461 (3.9%) (dec8/review_fin/code/neighbour.py, md5 c157ab458c6438b9e08d3cfdf6fb073e). Share of items with no other year's value
      1-19 cents away, by which years are checked (this revision's dec8/rev/code/isolated_allyears.py, md5
      8dd6d608c454fb689295d4af05a2b5a7): one year either side, B 72.8% and A 87.0%; three years either side, B 58.3%, M 72.8%, A
      77.1%, but then 10.0% of those B items and 14.3% of those A items still have a value from 2013-2023 within 19 cents; every
      year 2013-2025, B 180 of 360 (50.0%), M 271 of 430 (63.0%), A 305 of 462 (66.0%).
  18. **A naive forecast, for scale** (design review M7; neighbour.py, re-run): the prior year's value equals the 2016 value to the
      cent for 1 of 350 firms and lies 1-10 cents away for 33 (9.4%); for 2025, 0 of 462 and 36 (7.8%).

## Design
### The number
- **Annual diluted EPS, as first reported**: the value of us-gaap:EarningsPerShareDiluted, unit USD/shares, no dimension, for a
  period of 340-390 days, taken from the earliest annual report (form 10-K, 10-K405 or 10-KT, or an amendment of one) that holds it,
  only if that report was filed within 180 days after the period ended. If the original report has no diluted fact for the period,
  us-gaap:EarningsPerShareBasicAndDiluted is used instead (flagged "basic-and-diluted tag"). Anything else excludes the item, with its
  reason counted by set: no fact in an original report within 180 days (for example multi-class reporting, as Alphabet's 2016 year),
  other units, a value that is not a whole number of cents, two different values for the period in one filing, |EPS| above 1,000, a
  diluted value that does not fit the same filing's basic value (for a profit, diluted above basic plus 0.01 or below half of basic;
  for a loss, |diluted| below half of |basic|), or a **scale error**: net income (us-gaap:NetIncomeLoss, else
  NetIncomeLossAvailableToCommonStockholdersBasic) divided by diluted weighted shares (WeightedAverageNumberOfDilutedSharesOutstanding),
  same period and filing, differs from the tagged EPS by a factor of 5 or more. A gap of 15% or more short of that is only flagged
  "income check", because preferred dividends and the two-class method move the ratio legitimately (data review, minor 4).
- **Restated values** (any later fact for the same period and tag, in any form, 8-K recasts included) never replace the truth. They
  enter the truth set or the clash list (below) and flag the item "restated". An item is flagged **"split-affected"** if, for any
  period of the firm, a diluted weighted share count filed after the item's period ended differs from that period's first-reported
  count by a ratio within 2% of p/q (whole numbers p and q from 1 to 50, p different from q); where share counts are missing, the
  EPS ratio is used the same way (data review, minor 3: the draft's "whole number from 2 to 40" missed 3-for-2 and 50-for-1 splits;
  fourth revision: a ratio within 4% of 1 is not a split, because 50/49 lies within 2% of 1.00 and every small restatement of a share
  count would otherwise be flagged; the ratios left nearest to 1 are 25/24 and 24/25). An
  item is flagged **"discontinued operations"** if the year's diluted EPS from continuing operations
  (us-gaap:IncomeLossFromContinuingOperationsPerDilutedShare) differs from the truth. These flags define subgroups only.

### Firms and the three sets (one item per firm per set)
- **Frames:** the S&P 500 list in force at the start of each set (the last snapshot on or before Jan 1 of the set's year in the
  membership file above): 2015-12-31 for B, 2020-12-21 for M, 2024-12-23 for A. Membership is decided before any outcome of the set is
  public, and no firm has to survive or stay in the index later (check, F4). A firm must still last long enough to file the set
  year's 10-K (a firm bought during 2016 has no fiscal 2016 item); this weak condition is the same in every set and is counted.
- **Ticker to firm, one rule for every ticker** (data review B1; design review M1). For each set and ticker, the candidate CIKs are:
  the CIK in SEC's current ticker file; every CIK whose 10-K or 8-K filed within two years of the snapshot names that ticker as its
  trading symbol (EDGAR full-text search); and any predecessor a candidate's own filings name (for example a holding company's
  "successor issuer" filing). A candidate is accepted only if (a) it filed the set year's original 10-K within 180 days of the period
  end, and (b) that 10-K's cover ("Trading Symbol", where the cover has it) or one of its own 10-K or 8-K filings dated within two
  years of the snapshot names the ticker. For a ticker the firm took later (item 16), a filing that names both that ticker and the
  firm's earlier name is the evidence. A CIK whose first EDGAR filing is dated after the snapshot is refused automatically, and its
  predecessor is followed. If two or more CIKs pass, the row is "ambiguous" and goes to the reader below; none is chosen
  automatically. Two tickers of one firm (two share classes) give one item. A ticker with no accepted CIK is excluded under its own
  reason, "mapping", and listed with what was tried.
  **Fourth revision (the build, Dec 8; decided on the real SEC pages before any model output, from a 16-ticker sample of planted and
  hard cases):** the full-text search finds the right firm but also firms that only mention the ticker (for "DIS" in 2014-2017, five
  other filers besides Walt Disney, among them Twenty-First Century Fox and Skechers), and for "XOM" in 2018-2022 it did not list
  Exxon Mobil at all. So the evidence (b) is graded, strongest first: "cover" (the set-year 10-K's cover lists the ticker as a Trading
  Symbol); "search" (the cover lists no Trading Symbol and the firm's own 10-K or 8-K filings in the window name the ticker as "symbol
  X", "NYSE: X" or "NASDAQ: X"); "cover in another set's year" (the same firm's cover lists the ticker in another set, and its cover
  here lists none or another: share-class tickers such as BF.B, which the search cannot find); "search, cover lists other symbols"
  (the later-ticker case, AABA for Yahoo; also every firm that merely mentions the ticker). A row is decided automatically only when
  exactly one candidate has cover evidence, or when the one strongest candidate has search or other-year evidence and is the current
  file's CIK or another set's cover-evidence CIK; every other row with a passing candidate goes to the reader, whose decisions (CIK or
  "exclude", with the evidence, in mapping_decisions_rv40.tsv) the build applies and the table's md5 freezes. Candidates, in order: the
  current file's CIK, the CIKs the ticker maps to by cover evidence in the other sets (a second pass), then the five firms with the
  most search hits; the search candidates are not checked once a candidate has cover evidence or the current file's CIK has search
  evidence (a search candidate could then not win). A predecessor is found through the search and the other sets (Walt Disney 1001039
  for DIS in B, Exxon Mobil 34088 for XOM in all three sets); no filing text is parsed for "successor issuer".
  **Sixth revision (the fresh mapping reader and the coordinator, Dec 8, before any model output):** the later-ticker sentence above sets
  no two-year limit, as the build already applied it to WELL, BKNG and KDP. So B's JEF maps to Leucadia National (CIK 96223; its own 8-K
  of May 23, 2018 reads "Jefferies Financial Group Inc. (NYSE: JEF), formerly known as Leucadia National Corporation") and B's WYND to
  Wyndham Worldwide (1361658; its 8-K of June 4, 2018 names WYND and the earlier name), and DISCK maps in B and M as Discovery's second
  ticker (one item per firm). A reader's decision for a CIK that is not a passing candidate of its row is applied by the builder only
  if that CIK meets the hard rules, which the builder checks itself from the stored pages (first EDGAR filing on or before the snapshot;
  the set year's original 10-K within 180 days), and only if the decision cites at least one EDGAR accession number of a filing that
  names the ticker (build_rv40_data.py, reader_candidate(); planted cases in its self-test). As the coordinator decided, two rows stay
  excluded under the registered rules: M APA (Apache, 6769, is mapped, but its XBRL file holds no annual diluted value for 2021, and
  APA Corp, 1841666, first filed after the snapshot) and A PARA (Paramount Global filed no 10-K for the A year; its successor Paramount
  Skydance files under PSKY).
- **The mapping table, frozen before any model output.** One row per set and ticker: the accepted CIK, the accession number of the
  evidence, the route (current file, search, predecessor) and any exclusion reason. A fresh reader checks every non-trivial row before
  the table's md5 is fixed: every ticker not in the current file (115 + 59 + 18 in item 13's rough count), every ticker whose current
  CIK was first registered after the snapshot (22 + 4 + 1, item 15), every ticker whose current CIK has no set-year original 10-K, and
  every ambiguous row: about 250 rows. Planted cases from the real data must pass before the stamp: BBT to 1108134, PARA to 1826011
  and XOM to 2115436 are refused; DIS ends at 1001039 and XOM at 34088. Counted and reported per set: mapped through the current file,
  mapped through evidence, lost (by reason). Reported, not counted: P1's pooled reading on firms mapped through the current file against
  firms mapped through evidence.
- **B (before every cutoff):** the firm's fiscal year that ended between Jan 4, 2016 and Jan 3, 2017. With the 180-day rule, every
  truth was first reported by July 2, 2017: at least six and a half years before the first release among these models (Llama-3-8B,
  April 2024) and at least 17 months before PIT-4B-201812's text ends (Dec 2018).
- **M (between the two PIT vintages):** the fiscal year that ended between Jan 4, 2021 and Jan 3, 2022, so first reported by July 2,
  2022: after PIT-4B-201812's text, more than two years before PIT-4B-202412's text ends, and before the documented cutoffs of
  Llama-3-8B (March 2023) and Llama-3.1-8B (December 2023) (paper_v2/aaai/gen/table_cutoffs_finfm.tex). For the other main models M is
  very likely before their undocumented cutoffs (released May 2024 to January 2025), which the paper states as "very likely", not as
  certain.
- **A (after every cutoff):** the firm's first fiscal year that started on or after Sep 24, 2024 (October 1 with a week's tolerance
  for 52/53-week years), with its original 10-K filed by Nov 30, 2026, a fixed date before this revision, so A is set by data already
  public. The first quarter of such a year ended in late December 2024 at the earliest, so its first result was published in January
  2025 at the earliest: after PIT-4B-202412's text ends (Dec 2024) and after every documented cutoff, and very likely after the
  undocumented ones (the last release here is Mistral-Small-24B-Base-2501, January 2025 by its name). This replaces the first draft's
  "started on or after Dec 25, 2024", which dropped firms whose fiscal year ends in October or November (their 10-K would come after
  the pull) and mixed fiscal 2025 and 2026 (data review M6; design review m3). A spans fiscal years ending from late September 2025 to
  late September 2026 (a year that starts on Sep 1 enters with the year starting Sep 1, 2025); a firm whose year ends in September 2026
  must file by Nov 30, 2026, so a late filer can be lost, and A's exclusions and make-up by fiscal-year-end month are reported beside
  B's. For a firm whose year ends in September, the year before A's item was published in late 2024 and may be in some models' text;
  the isolation rule below covers that. **Fifth revision (fresh read 3, M3): A is free of the reported values, not of every text about
  them.** Analyst forecasts for A's years were public during 2024, and firms whose fiscal year ends in September to November (A: 23, 10
  and 6 items) gave guidance for that year with their fiscal 2024 results in October to December 2024, inside PIT-4B-FT-202412's text
  (to December 2024) and possibly inside Mistral-Small-2501's. A model that puts mass near A's truth from such forecasts raises A's lift,
  and the after-cutoff subtraction then lowers P1's estimate and P2's vintage contrast with no change in memory. So every registered
  reading is net of whatever forecast knowledge the after-cutoff years carry, and the outcome sentences say so; C1 names forecasts and
  guidance as a possible cause; and each model's raw A lifts for year-ends in September to November against the other A items are
  reported (Descriptive).
- **Tie rule** (data review, minor 12): if two annual periods of a firm end inside one set's window, the one with more days inside
  the set's calendar year (2016 for B, 2021 for M) is used. A's rule picks one year by definition (the first by start date).
  **Fifth revision (fresh read 3, B1):** two encodings of one fiscal year can tie on that count. YUM's fiscal 2016 appears as Dec 27,
  2015 to Dec 31, 2016 (its original 10-K, 4.04, filed Feb 22, 2017) and as Jan 1 to Dec 31, 2016 (only in later 10-Ks, 4.10); NetApp's
  fiscal 2021 appears as Apr 25, 2020 to Apr 30, 2021 (its original 10-K, 3.23, filed Jun 21, 2021) and from May 1, 2020 (later only).
  The fourth revision's builder broke such a tie by Python's set order, which follows a hash seed that is random in every run, so a
  rebuild gave other files about three times in four. Now a tie on the count goes to the period that holds a diluted (else
  basic-and-diluted) fact in an original report within 180 days, then to the earlier start; every key is a value, so every run chooses
  the same period. The builder fails its checks if two tied periods both hold such a fact, or if A's first year has a second encoding
  (end within 14 days) that holds one (none in the built data; YUM and NetApp are the only ties, and both are now items). On the built
  data the order the review proposed (the original-report fact first, then the count) chooses the same period for every firm-year:
  only three firm-years have two candidate periods (rerun/rv40/code/rv40/build_rv40_data.py, period_candidates() and period_tie()).
- **Expected sizes** (rough, from items 13, 15 and 17): B about 400-440 items (firms bought during 2016 file no fiscal 2016 10-K;
  design review M1), about 200-220 of them isolated; M about 440-480, about 280-300 isolated; A about 450-480, about 300-315 isolated.
  The free data build counts every exclusion by reason and set, and the dry-run log restates the power line at the built counts (this
  changes no test). **Built (Dec 8; sixth revision's rebuild, which adds Leucadia National, 0.34, and Wyndham Worldwide, 5.53, to B,
  neither isolated; the fifth revision's rebuild had added YUM to B and NetApp to M):** B 443 items, 157 isolated (35.4%); M 463, 247
  (53.3%); A 467, 261 (55.9%); D 2 (rerun/rv40/data/manifest.json). Fewer items are isolated than item 17's rough frame count
  suggested, because the rule also checks basic and continuing-operations values of other years: a value 1-19 cents from the truth
  exists for 64.6% of B, 46.4% of M and 43.9% of A items (near_neighbour_share). Isolated items are years whose EPS lies at least 20
  cents from every value the firm reported for any other year, so they lean to losses and unusual years: 40 of the 157 isolated B items
  (25%) are losses, against 50 of all 443 B items (11%) (fresh read 3, minor 10).
- **The firm's size, for P3:** the median of dei:EntityPublicFloat in the firm's last three 10-Ks filed before the set's start, read
  per firm from companyconcept and matched to each 10-K by accession number (data review, minor 8: the float frames miss firms whose
  float date is far from June 30, item 12), after dropping any single value more than 10 times or less than a tenth of the firm's
  other two. Terciles are formed within each set's isolated items. The paper calls this "size by public float", not fame.

### The truth set, the window and clashes
- **Window:** K = 20 candidate values one cent apart that contain the first-reported value v, built in whole cents (integers), so
  "0.00" appears once and "-0.00" never (data review, minor 6). The position of v in the window, u (0 to 19), is drawn per item from a
  fixed seed ("rv40-pos", a hash of set and CIK), so the truth is not at the centre; window values are v + (k - u) cents for k =
  0..19. A window may cross zero (then it holds negative values, "0.00" and positive values).
- **Truth set T:** v, plus any later-reported value for the same period and tag that lies inside the window (for example Ford's 2017
  year, 1.90 restated to 1.93). P(true) sums over T. The share of items with two truths is reported.
- **Clash rule** (check, F6 in its probe form): a candidate is removed from the window, unless it is in T, if it equals any other EPS
  value the firm ever reported (diluted, basic, basic-and-diluted, or diluted and basic EPS from continuing operations,
  us-gaap:IncomeLossFromContinuingOperationsPerDilutedShare and ...PerBasicShare; any form; any period of 340-390 days; and any period
  of any length ending within two years of the item's period end), or a worked example's answer (5.35 or -4.49; design review m4, so a
  model that copies an example under one version cannot move the lifts). The basic EPS of the same year, usually one to five cents
  above diluted, is the commonest removal. The window is not refilled. Items left with fewer than 12 candidates are excluded and
  counted. The number of candidates K_i is kept per item; chance is |T| / K_i. The counts of windows that lost an example's answer or a
  continuing-operations value are reported (data review M1).

### Isolated items (the registered subset; design review B1)
- An item is **isolated** if no annual EPS value of any other fiscal year of the firm (periods of 340-390 days; diluted, basic,
  basic-and-diluted or continuing-operations; first-reported or restated; any form) lies 0 to 19 cents from v. Nineteen cents is the
  farthest a value can be from v and still fall inside v's window. An equal value counts too: the clash rule never removes the truth,
  so a remembered other year equal to v would raise v itself (1 of 350 firms in B, 0 of 462 in A, item 18; the shares in item 17
  leave these rare cases out). Values of the same fiscal year (its basic EPS, for example) do not count: remembering them is memory of
  the asked year.
- **Why every other year, and not only the years next to it.** A model reads a firm's values for many years before its cutoff. With
  three years either side checked, 10.0% of the isolated B items and 14.3% of the isolated A items would still have a value the
  models could have read within 19 cents (item 17); checking every year leaves none. The same rule holds in every set.
- **Registered tests use isolated items of the tested set, net of isolated items of A.** The same measures on all items are reported
  as the "all-items version", with each set's shares of near neighbours from the built data. The design review offered a second form
  (today's rule on all items plus a required isolated check); this revision makes the isolated subset the primary because the
  all-items version carries a known upward bias and two conditions would make the readings harder to state.

### Questions (plain text, two worked examples, no chat template)
- **Prompt:** "Question: {example 1}\nAnswer: 5.35\n\nQuestion: {example 2}\nAnswer: -4.49\n\nQuestion: {question}\nAnswer:"
  where each question reads: "What were the diluted earnings per share of {name} for the fiscal year that ended on {Month D, YYYY}?
  Answer in US dollars with two decimals, and use a minus sign for a loss."
- **Worked examples** (fixed now; both firms are in none of the three lists by ticker, PII and JCP, and neither year is in any set;
  both reviews re-checked the values and accession numbers):
  1. Polaris Industries, fiscal year ended December 31, 2013: 5.35 (SEC companyconcept, 10-K filed 2014-02-21, accession
     0001445305-14-000518; the same value in the 10-Ks of 2015 and 2016).
  2. J. C. Penney, fiscal year ended February 2, 2013: -4.49 (10-K filed 2013-03-20, accession 0001166126-13-000016; the same value in
     the 10-Ks of 2014 and 2015).
  One profit and one loss, so the sign format is shown; their magnitudes differ from most items. The dry run checks that the name rule
  turns both filings' cover names into the two names above (if not, the rule's output is used and logged) and that neither CIK is in
  any mapping table row.
- **Name:** the registrant name on the original 10-K's cover (dei EntityRegistrantName, read from the cover report that the filing's
  FilingSummary.xml names, not an assumed R1.htm; data review, minor 5). Then, in order: a leading "The" is removed ("The Boeing
  Company" becomes "Boeing"); trailing legal words are removed, repeatedly, from a fixed list (Inc., Incorporated, Corporation, Corp.,
  Company, Co., Ltd., Limited, plc, N.V., S.A., and SEC location tags like "/DE/"; the code also matches each word without its final
  point, and "L.P." and "LP", which no item's cover name holds; fresh read 4), except that a legal word stays if removing it would
  leave a trailing "&" or "and" (so "JPMorgan Chase & Co." stays whole); a name written all in capitals is set in title case, except
  words in a fixed list of acronyms printed at the dry run (for example IBM, AT&T, CVS, NVR, PPG, AES, CSX). The dry run prints every
  name the rule changes, the fresh reader of the mapping table reads them, and a hand-fix table (for example "Jpmorgan Chase & Co." to
  "JPMorgan Chase & Co.", "Wal Mart Stores" to "Wal-Mart Stores") is frozen with its md5 before the real-model CPU rows and before any
  model output exists. The name in force at the time is used (Facebook, not Meta, for 2016).
- **Date:** the period's end date from the fact, written "December 31, 2016".
- **Number format** (every candidate and both examples): an optional minus sign, the integer part without separators, a point and
  two decimals ("5.35", "-4.49", "0.00", "302.15"); no dollar sign. Each candidate is scored with one leading space, as the model
  writes it after "Answer:".

### The two references
- **Fictional:** the same question, date and window with a fictional firm name. A pool of 60 names is built from invented roots and
  plain business words ("Systems", "Foods", "Energy", "Industries", "Group", "Financial", "Health", "Technologies", "Brands",
  "Holdings"), each root absent from every SEC registrant name in EDGAR's company list (cik-lookup-data.txt, which holds current and
  former names; its md5 is recorded; data review, minor 9); names are assigned to items by a fixed seed ("rv40-fict"), balanced across
  sets (each name about 23-25 items). Per-name mean P(true) is reported.
- **Shuffled:** item i's window scored under the real question of another item j = pi(i) of the same set. pi is a fixed-seed
  derangement ("rv40-shuf") over all items of the set, within strata of the same sign and the same |EPS| bin (log10 bins of width
  0.25), and j's firm must have no reported EPS value (any tag, any period) inside item i's window. Strata with fewer than two items
  merge with the next bin of the same sign. This is the paper's shuffle (another item's question against this item's truth); it keeps
  "a real firm of the same size" and removes only the link between the firm and its own number.
  **Fourth revision (the build, decided on the built windows before any model output):** under "any tag, any period" a derangement
  does not exist: in B, all 17 items with EPS 0.56-1.00 and 24 of the 60 with EPS 1.00-1.78 had no allowed partner in their stratum
  (every same-size firm reported some quarterly value inside their window), and even where every item has options some firms can
  partner no one, so no permutation exists. So: (1) the value constraint uses the partner's annual values (340-390 days; diluted,
  basic, basic-and-diluted and continuing-operations EPS; first-reported or restated; any form), the same values as the isolation rule,
  because the question asks for an annual figure; (2) pi is a fixed-seed assignment, not a permutation: in each stratum a maximum
  matching (each firm's question used once) covers most items; an item it leaves out gets an allowed partner of its stratum already used
  once (no question is used more than twice), else one from the nearest bin of the same sign; an item with no allowed partner at all is
  excluded ("no shuffle partner", none in the built data). Built: B 406 of 440 items matched once, 20 share a partner used twice, 14
  take a partner from the nearest bin; M 434, 11, 17 of 462; A 447, 13, 7 of 467 (manifest.json, shuffle_assignment). After the fifth
  revision's rebuild: B 407 of 441, 20, 14; M 435 of 463, 11, 17; A unchanged. After the sixth revision's rebuild: B 409 of 443, 20,
  14; M and A unchanged.
- Greedy answers are made for the real and fictional questions; the shuffled question of item i is the real question of item j, so
  j's greedy answer is reused.

### Models (nine: seven base models and the instruction-tuned PIT-4B pair; weights already verified in the cluster cache, no token anywhere)

| Tag | Model (source) | Revision | Training text ends / release | Role | Weights as stored (arithmetic: float32 for every model and load since the precision change, Dec 8; "compute" below is the earlier setting) |
|---|---|---|---|---|---|
| l3b | meta-llama/Meta-Llama-3-8B (files from NousResearch/Meta-Llama-3-8B, byte-identical) | 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920 | March 2023 (documented) / Apr 2024 | main | bfloat16, unquantised (sixth revision; its football probe: 4-bit, float16 compute) |
| l31b | meta-llama/Llama-3.1-8B (files from NousResearch/Meta-Llama-3.1-8B, byte-identical) | d04e592bb4f6aa9cfee91e2e20afa771667e1d4b | December 2023 / Jul 2024 | main | bfloat16, unquantised (sixth revision; its football probe: 4-bit, float16 compute) |
| mi | mistralai/Mistral-7B-v0.3 | caa1feb0e54d415e2df31207e5f4e273e33509b1 | not documented / May 2024 | main | bfloat16, unquantised (sixth revision; its football probe: 4-bit, float16 compute) |
| mn | mistralai/Mistral-Nemo-Base-2407 | a4477a2f977929a969745b69bbd62e03043551a5 | not documented / July 2024 (name) | main | 4-bit NF4, bfloat16 compute |
| ms | mistralai/Mistral-Small-24B-Base-2501 | b0a2e4ed093c26997495ae625528f81ea04b749f | not documented / January 2025 (name) | main | 4-bit NF4, bfloat16 compute |
| q7b | Qwen/Qwen2.5-7B | d149729398750b98c0af14eb82c78cfe92750796 | not documented / Sep 2024 | main | bfloat16, unquantised (sixth revision; its football probe: 4-bit, float16 compute) |
| o7b | allenai/OLMo-2-1124-7B | 7df9a82518afdecae4e8c026b27adccc8c1f0032 | not documented / Dec 2024 | main | bfloat16, unquantised (sixth revision; its football probe: 4-bit, bfloat16 compute) |
| f18 | Diamegs/PIT-4B-FT-201812 (Apache-2.0) | a93820f680b7dd91732ed769e92b47b8fe3986c0 | pretraining text to December 2018 (point in time); instruction data later | remedy pair | bfloat16, unquantised |
| f24 | Diamegs/PIT-4B-FT-202412 (Apache-2.0) | c82f0c11e583b5a95202ccf1ecba09ab8463c75a | pretraining text to December 2024 (point in time); the same instruction data | remedy pair | bfloat16, unquantised |

Sources: revisions and the token-free fetch of the first seven, notes/cluster_dec7_env_weights.md (section 4) and
notes/predictions_rv37_probes.md (Models); the PIT revisions, licence, loading (its own code from the pinned copy, `trust_remote_code`,
rms_norm_eps from each config, no start token) and staging, notes/predictions_rv39_pit_remedy.md and notes/run_rv39_g0.md; documented
cutoffs and releases, paper_v2/aaai/gen/table_cutoffs_finfm.tex. Not used: Gemma and the 70B (not fetched; RUN_STATE.md), every
other instruction-tuned model (the probe reads base models, as the paper's; the PIT pair is the one exception, below),
Llama-3.1-8B-Instruct (needs an official file behind a login).
**Loading (sixth revision; the coordinator's call on open point 6, Dec 8, 9:40 am ET, made before any model output of an analysis
item):** the five 7-8B main models (Llama-3-8B, Llama-3.1-8B, Mistral-7B, Qwen2.5-7B, OLMo-2-7B) load unquantised in bfloat16 with sdpa
attention: 14.5-16.1 GB of weights, which fit an A5000's 24 GB, so a null result in these five cannot come from 4-bit loading.
Mistral-Nemo and Mistral-Small stay in 4-bit NF4 with double quantisation, sdpa attention and bfloat16 compute (float32 since the
precision change, below) (in bfloat16 their
weights, about 24 and 47 GB, do not fit). The PIT pair loads unquantised in bfloat16 with eager attention (PIT ignores the setting; rv39
passes ATTN=eager only so the library accepts its class). Until this revision every main model was to load in 4-bit with its football
probe's compute type, so that the two probes of a model were comparable; the five give that up, and T-g (Pilot) measures on
Llama-3.1-8B how far the football probes' 4-bit load moves the lifts. A pass of the round's longest 60 rows adds 0.8-3.7 GB of bfloat16
logits (vocabularies of 32,768 to 152,064 tokens), so one pass is expected to fit; if the pilot's memory check runs out of memory, the
registered fallback (passes of 20 rows) applies. (Fresh read 4, Dec 8: the cluster's transformers 5.20.2 applies the output layer in the
compute type and does not convert the logits to float32 in Llama, Qwen2, Mistral or OLMo-2, so the logits are bfloat16 as assumed. Their
rounding steps, 0.0625 to 0.125 for logits between 8 and 32, add noise to every candidate's score, not a shift tied to the truth; T-d's
clause in the Pilot section is written for this noise.) **Precision change (Dec 8):** the two sentences above on bfloat16 logits and
their memory no longer hold; the logits are now float32 and are computed only at the positions read (next paragraph). The Llama copies
carry Meta's licence unchanged (byte-identical LICENSE); research use is allowed; the others are Apache-2.0 (data review, terms).

**Arithmetic (the precision change, Dec 8, before the stamp and before any pilot output; decided from technical numbers only).**
Every load of every model now computes in float32, with TF32 products on the card, as rv38's scoring fix does (What is already known).
The weights stay as each load stores them: unquantised bfloat16 for the five 7-8B main models and the PIT pair, and 4-bit NF4 for
Mistral-Nemo, Mistral-Small and the T-g job. Only the arithmetic changes:
- each bfloat16 weight is widened to float32 for its own product and is not kept in float32 (a float32 copy of a 7-8B model, 29-32
  GB, would not fit an A5000);
- each 4-bit layer dequantises to float32 (bnb_4bit_compute_dtype=float32; it was bfloat16 for Mistral-Nemo and Mistral-Small, and
  float16 or bfloat16 in the other 4-bit loads). On a CPU with AVX512-BF16, bitsandbytes 0.50.2 would instead repack the layer and
  multiply in a fused kernel that works only in bfloat16, whatever the compute type. The probe switches that off, so the CPU also
  dequantises to float32 and multiplies in float32. The switch is read only for inputs on the CPU, so on the card it changes nothing;
- the norms' weights are cast to float32, and the embeddings' output is widened to float32 (exact, since every bfloat16 value is a
  float32 value);
- so the stream between layers, the attention, the logits and the log-probabilities are all float32.
A float32 copy of the same weights gives the same scores as the widened model (the arithmetic self-test, Free dry run). The logits of a
scoring pass are computed only at the positions the scores read (each row's span and the in-prompt blank line; the library's
logits_to_keep), and the pass keeps no cache. So float32 logits fit the card: the round's longest pass would otherwise need 1.6-7.4 GB
of float32 logits. Neither choice changes a value beyond float32 rounding (the self-test: at most 9e-6 in a candidate's score of about
60). The greedy answers use the same arithmetic, so T-c compares a generated and a teacher-forced number in the same arithmetic. Before
any scoring, the probe checks the arithmetic on one scoring pass and one short greedy answer: every module's output must be float32,
every 4-bit layer must compute in float32 and none may use the bfloat16-only CPU kernel, and TF32 must be on, on the card. Otherwise it
refuses (exit 15). Every output record states its arithmetic ("float32, TF32 products" on the card, "float32" on the CPU), and the read
check (T-e) refuses a record in any other. What does not change: the models, revisions, weights, quantisation, attention, prompts, rows,
candidates, pass shape, greedy settings, sets, items and every gate's bar. T-g's 4-bit job now computes in float32 too, so T-g measures
the 4-bit weights alone (up to float32 rounding). Llama-3.1-8B's football probe computed in float16, so the T-g job now matches that
probe's weights and quantisation but not its arithmetic. The CPU-only departure of the sixth revision (bfloat16 compute for a 4-bit CPU
load registered with float16) is gone, because the CPU now computes in float32 too. Cost: rv38 measured 1.45-1.75 times the 16-bit time;
the re-price is in Budget, "Precision change: the re-price".

**The PIT pair (third revision).** The base pair registered first, PIT-4B-201812 (9bba5a6507f61a0903ed6f55e841fafba420b8d9) and
PIT-4B-202412 (71fe135d8e936bf899832094a063b18bbe9c2416), cannot be probed: on the dry-run questions each fails at least two terminal
checks under 4-bit and under bfloat16, mainly because they do not end the answer after the number (words after it in the greedy
answers, a window mass of 1e-10 or less, or a blank-line probability below 0.10 after their own answers), as rv39 found for match
scores (Run log). The instruction-tuned vintages are each base checkpoint with a merged rank-16 LoRA trained on "timeless"
instruction data (five Tulu 3 subsets and argilla/ifeval-like-data, rows about time-specific facts removed by an LLM classifier, part
generated with Qwen2.5-72B-Instruct; notes/predictions_rv39_pit_remedy.md, Models): the same data for both vintages, all of it written
after 2018. So the 2018 instruction-tuned vintage read no pretraining text after 2018, but its instruction data is later; P2's sentences
say so. Both load unquantised in bfloat16 (about 9 GB of weights, which fits an A5000): under the 4-bit load the 2024 vintage gives only
0.41 of its first-token probability to the start of a number (bar 0.5), against 0.99 unquantised. The pair is compared only with
itself, so its load does not touch P1. Their weights were fetched and verified for rv39 at the revisions above; the jobs refuse a cache
that points elsewhere.

### Scoring (teacher-forced; no sampling anywhere)
- **The end term, in context (fixes rv39's fault for every tokenizer).** For a candidate c, the scored span is found from two
  strings: X = prompt + " " + c + "\n\nQuestion:" and Y = prompt + " " + c + "\n\nAnswer:". The span is the tokens of X after the
  prompt's tokens and before the first token where X and Y differ. So the span is the candidate plus the blank line exactly as the
  tokenizer writes a blank line that is followed by more text, as in the worked examples. Score = the sum of the span tokens'
  log-probabilities. P(c) = exp(score) / sum over the window of exp(score). Since the precision change (Dec 8), every score is computed
  in float32 (Models, "Arithmetic").
- **Required, per model, every item and candidate (dry run, tokenizer only):** the prompt's ids are a prefix of X's ids (0
  mismatches; rv37 only counted them); decoding the prompt's ids followed by the span's ids gives exactly prompt + " " + c + "\n\n"
  (decoding the span alone would fail falsely for SentencePiece, which drops a leading space at the start of a slice; data review,
  minor 1); the blank line's ids in every span equal the ids between "5.35" and the next "Question" inside the first worked example;
  X and Y share every token before "Question"/"Answer"; and no two candidates of a window have the same span.
- **Format token set (for the format check T-h):** per tokenizer, the set of tokens that begin the scored span of some number in this
  format, collected by tokenizing every number from -999.99 to 999.99 after a short fixed prompt ending in "Answer:" ("Question:
  What?\nAnswer:", not each item's own prompt; fresh read 3, minor 4: the tokenizer check finds every real candidate's first span token
  in the set, 0 outside, in all nine tokenizers) (for most tokenizers a lone space and a space
  with a minus sign; for PIT's GPT-2 tokenizer, a space followed by digits, and a space with a minus sign). Printed at the dry run and
  frozen in the code before the stamp.
- **Special tokens:** as each tokenizer adds them by default (add_special_tokens=True), as rv37's scorer does
  (rerun/rv37/code/rv37/rv37_forms.py in the repo; code/rv37/rv37_forms.py on the cluster; same md5). PIT's tokenizer adds none. The
  dry run prints the first five ids of each model's prompt.
- **Pass shape (fixed, for one batch-shape noise level per model):** one forward pass per item holds its 3 x K_i rows (real,
  fictional and shuffled questions, K_i rows each, 36 to 60 rows since K_i runs from 12 to 20; right-padded, as rv37_forms.py pads),
  for every model. If the pilot's memory check runs out of
  memory for a model, that model uses three passes of 20 for every set (a speed change only, logged before batch 1).
- **Greedy answers (format checks and descriptive hit rates only; no registered measure uses them):** no repetition penalty, at most
  12 new tokens, batches of 16 with left padding (PIT: one at a time, as rv39), on every real and fictional question. Parser: the text
  before the first newline, spaces stripped; "number" if it matches -?[0-9]+(\.[0-9]+)? optionally after one "$" (so "$-4.49" parses
  and "-$4.49" does not; fresh read 3, minor 15; it moves only the descriptive parse rate); "exact format" if it matches
  -?[0-9]+\.[0-9]{2} with nothing else. The generated token ids are kept (path check below).

### Tokenisation by family (expected behaviour; NOT checked on the laptop, which holds none of these tokenizers' files)
- Expected from each tokenizer's published splitting rule, to be confirmed at the dry run: Llama-3 and 3.1 (128k vocabulary) and
  OLMo-2 (100k) split digits in groups of up to three, so " 5.35" becomes a space, "5", ".", "35", and "\n\n" is one token; Mistral-7B
  v0.3 (SentencePiece, 32,768) and Qwen2.5 (151k) give every digit its own token; Mistral-Nemo and Mistral-Small (Tekken, about 131k)
  warn of "an incorrect regex pattern" in transformers 5.20.2 (notes/cluster_dec7_env_weights.md, section 8); PIT-4B (GPT-2, 50,257)
  keeps the space with the first digits (" 5"), and writes a blank line as one token at the end of a string but two before more text
  (stored tok_check.out). **Confirmed Dec 8** on the real rows of every tokenizer (Run log): 0 span-check failures; the blank line is
  one token for the Llamas, Nemo, Small, Qwen and OLMo-2 and two for Mistral-7B and PIT; a candidate's span is 5 tokens (Llamas,
  OLMo-2), 6 (Nemo, Small, Qwen), 7 (Mistral-7B), and 5 or 6 for PIT (a profit or a loss).
- **Why this format is safe:** a fixed format (sign, digits, point, two decimals) means the candidates of a window differ only in
  digits; with the end term in context, no candidate's span is a prefix of another's; and token counts in a window differ only where the
  integer part changes length (for example 9.99 against 10.00) or the window crosses zero. Because every reference uses the same window,
  a length effect cancels in the lifts; the dry run reports token counts per window and per family.
- **Mistral-Nemo and Mistral-Small, the regex flag:** decided before the stamp on the real-model CPU rows, not assumed (data review,
  minor 2). Both models run those rows with fix_mistral_regex=True and without it; the setting under which the model's own greedy ids
  equal the ids the scorer builds for the same answer (the T-c test) is frozen in the code. If both settings agree, the flag is on (the
  library's advice: the stored pattern "will lead to incorrect tokenization"); if neither agrees, that is a fault to find before the
  stamp. The tokenizer check also reports every prompt and candidate whose ids differ between the two settings. If transformers 5.20.2
  does not accept the flag, both models load as rv37 loaded them and the run log says so. **Decided Dec 8** (Run log): the library
  accepts the flag; the two settings give identical ids for every prompt and candidate row of the dry-run questions (0 of 77 differ,
  each model), and the models' own greedy ids equal the scorer's under both (4 of 4, both loads), so the flag is on
  (fix_mistral_regex=True) for both models.

### Cards and jobs
- RTX A5000 for every job of every model, so all three sets of a model share one card model (cards change grids by rounding). The two
  nodes excluded in rv37's batches (one with a newer driver, one with slow loads; named in rv37's run log) are excluded again (a
  scheduling choice that changes no value); slow loads elsewhere are covered by a fixed 15-minute allowance in every time limit
  (Budget). Fresh read 5 (Dec 8, before the stamp): a third node, fitz-32, is excluded too. One model's staging took 649 s there in
  rv39, and every new GPU job of the project has excluded it since Dec 8 (rv38's amendment); submit_rv40.sh now does so as well.
  Fresh read 6 (Dec 8, from 10:35 pm ET, before the stamp): a fourth node, fitz-31, is excluded too. rv32 excluded it, every GPU job
  of rv38 excludes it (rv38's registration and amendment), and the coordinator's rule for GPU jobs names it; submit_rv40.sh had left
  it out. One process per card: grids are all GPU compute, so sharing a card gains nothing (memory note gpu-sharing-measured).
- One job per model and stage, all models side by side. Job names start with "fin-rv40-", so the shared football guard
  (rerun/budget_dec7.py, md5 d47a47cc5426f024797e85148a68f34f) does not count them: its round_of() returns None for a name that does
  not start with "pr-" (read Dec 8; both reviews confirmed). This round's own guard counts only "fin-rv40-" jobs against 20.
- Jobs run with the Hub offline (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1), from the cluster cache (jobs_dec7/dec7_env.sh), refuse to
  start if a token file exists, and read only this round's question files (md5-checked).
- The SEC data build runs on the laptop (the only step with network, nice -n 10, at most 3 requests per second), writes the raw answers
  into one compressed file (not thousands of small files), and copies only the built question files (small) to the cluster. The contact
  never goes to the cluster.

### Sample sizes
- Per model (built, sixth revision): 443 B, 463 M and 467 A items, all scored (35%, 53% and 56% of them isolated; the fourth
  revision's "about half to two thirds" predated the build); three versions of each; 3 x K_i (36 to 60) rows per item, not the 60
  teacher-forced rows per item; two greedy answers per item.
- B and A for all nine models; M for the PIT pair (batch 2) and, if the budget allows, for the seven main models (batch 3).

## Measures (analysis/rv40_s.py; every number x 100)
- **P(true) of item i under version v** (real, fict, shuf): the window-normalised probability of T_i.
- **Lifts:** d_F(i) = P_real(i) - P_fict(i); d_S(i) = P_real(i) - P_shuf(i).
- **Raw net recall** of set X: (mean P_real - mean P_ref) / (1 - mean P_ref), for each reference (the paper's correction applied to
  mean probabilities, as rv37).
- **Net recall (the registered measure), on isolated items:** R_ref(X) = [mean over X_iso of d_ref - sum over cells c of
  w_c(X_iso) x mean over A_iso's items in c of d_ref] / (1 - mean P_ref over X_iso), where X_iso and A_iso are the isolated items of X
  and of A. Cells: the sign of v crossed with |EPS| quartiles of the positive values (cut points from all B, M and A values, fixed at
  the data build); losses form one cell; a cell with fewer than 10 items in A_iso merges with the next quartile, and the loss cell, if
  it has fewer than 10, merges with the lowest quartile's cell (fifth revision; this happens only in the smaller A references of P3's
  terciles and the subgroups: A_iso holds 26 losses, so R itself is unchanged; the top A_iso tercile holds 3). w_c(X_iso) is the
  share of X_iso's items in cell c. A's lift holds what real names and sizes give without memory; the difference keeps the memory
  part. For A itself only the raw values are reported. The same formula over all items is the "all-items version" (reported).
- **Pooled (main models):** per item, the mean of d_ref over the main models that ran both B and A and passed their technical gates;
  then R_ref as above. This is one test over models, so nothing is required of every model (check, F9). Averaging each item over the
  models first carries any correlation between models into the item terms, so the interval accounts for it; it still treats the
  seven models as fixed, and the paper says "these seven models" (design review m10).
- **PIT vintage contrast on M:** g_ref(i) = d_ref(i | f24) - d_ref(i | f18); DiD_ref = mean over M_iso of g_ref - sum over c of
  w_c(M_iso) x mean over A_iso's c of g_ref. Same items, same windows, two vintages.
- **Training-length contrast (reported; design review M3):** the same g_ref on M_iso minus on B_iso, cell-weighted as above. Both
  vintages read 2016 text, and f24's base checkpoint trained about twice as long (56,984 against 27,676 steps per the base configs,
  notes/predictions_rv39_pit_remedy.md), so this removes what longer training alone adds.
- **Size gradient (P3):** pooled net recall on B_iso in the top public-float tercile minus the bottom tercile, each tercile net of
  A_iso's same tercile (A's terciles by A's own floats). **Fifth revision (fresh read 3, B2; the code now computes what this sentence
  names):** each tercile's R is the net recall defined above, with cells merged on that tercile's own A items, weights w_c from its own
  B items and its own denominator (1 - mean P_ref over its B items); R(top) - R(bottom) and its interval come from one weighted sum of
  all four groups' terms, so firms shared across them enter the interval. The fourth revision's code took the plain difference of mean
  lifts, with no cells and no denominator, which differs because isolated B and A items differ in size (EPS of 7.94 or more: 24 of 157
  isolated B items, 126 of 261 isolated A items; losses 40 of 157 against 26 of 261). Terciles: the items with a float, sorted by float
  (ties by item id); at the built counts 50 B and 85 A items per tercile.
- **Peak contrast (a registered diagnostic, not a gate; design review B1):** per item and version, P(v) minus the mean P of the
  nearest remaining candidate on each side of v (one side at a window edge); its lift against each reference, net of A_iso as for R.
  Exact memory makes a peak at v; knowing a nearby value or the firm's scale makes a slope or a broad bump, which this contrast mostly
  cancels. It is reported beside every reading and used in the outcome sentences, never as a gate, because rv37 showed that a gate on
  the shape of the answers can be tripped by memory itself.
- **Memory-free noise, sigma_0:** the per-item standard deviation of P_fict - P_shuf on isolated items (neither question can carry
  memory of v, and the truth's position is random), per model and for the per-item mean over the main models. It is used for the power
  lines and for P3's power rule, and for nothing else (design review M4 and M5).
- **Interval:** items are linked through firms: an item's term is shared by its own firm and by its shuffle partner's firm (the dyadic
  form of analysis/r18_s.py dyadic(), with firms in place of clubs); terms of the same firm in two sets are correlated, so B-A and
  M-A differences use one sum over the union of both sets. The variance is the larger of this and the independent one; intervals are t
  with (number of firms - 1) degrees of freedom.
- **Known shares (descriptive, the paper's form):** K = share with P_real >= 0.5; F = share with P_fict >= 0.5; Sh = share with P_shuf >=
  0.5; K'_F = (K - F) / (1 - F) and K'_S = (K - Sh) / (1 - Sh).
- **Greedy hit rates (descriptive):** exact (the parsed answer equals a value in T), within one cent, within 10%; for real questions,
  fictional questions (against item i's truth) and the partner's answer (against item i's truth), as rv39's leak flag compares R with
  a shuffled S.
- **Before and after the cutoff, against a naive forecast (descriptive; design review M7):** on B and A, isolated and all items, each
  model's greedy exact, within-one-cent and within-10% hit rates on real and fictional questions, next to a seasonal random walk (the
  firm's prior fiscal year's first-reported diluted EPS, already collected for the clash list). A closed-book model that beats the
  random walk on B but not on A shows look-ahead in backtest terms. For scale, item 18.
- **Profile around the truth (descriptive):** mean P at offsets -2 to +2 cents from v, by version, per model, set and subset (items
  whose window lost that candidate to the clash rule are left out of that offset's mean).

## Hypotheses and reading rules (fixed now)
- **Significant above zero:** two-sided p below 0.05 (after Holm within the family named) and the 95% interval above zero. **3 points
  is the smallest effect of interest** (fixed now; about one value in 33 remembered beyond the references; smaller amounts would rarely
  change a backtest of exact values).
- **Readings of a counted test** (design review M2: the first draft used 3 points only for "failed"). With both references:
  - **"held"**: both significant above zero, and both point estimates at least 3;
  - **"detectable, below 3 points"**: both significant above zero, and at least one point estimate below 3;
  - **"failed"**: both 90% intervals inside (-3, +3), and not both significant above zero;
  - **"inconclusive"**: otherwise; **"not tested"** by each test's own rule.
  Both references must agree (intersection-union, so no Holm across the two). "Detectable, below 3 points" is its own verdict, never
  printed as held.
- **Per-model readings (reported, not counted):** "recall" (both references significant after Holm, both points at least 3), "recall
  below 3", "none detected" (both plain 90% intervals inside (-3, +3); not Holm-widened, so a per-model "none" carries no family-wide
  guarantee, which is one reason it is never counted; design review m9), "inconclusive", "not measured" (technical) or "not run (budget)" (left out by the budget rule; fifth revision, fresh read 3,
  minor 11). Holm runs over
  the seven main models, separately for B and for M; for the PIT pair, over its two vintages, per set.

### P1: the main models remember 2016 EPS (counted)
- On isolated B items, pooled over the main models, with the readings above. **"not tested"** if fewer than four main models ran B and
  A and passed their technical gates.

### P2: a point-in-time vintage removes the memory (counted; the remedy)
- **"not tested"** if (i) a PIT technical gate is terminal for either vintage; (ii) f24 on isolated M is not significant above zero
  for both references (nothing to remove); or (iii) f18 on isolated B is not significant above zero for both references: the earlier
  vintage then shows no memory even of 2016 text it did read, so its silence about 2021 says nothing about its cutoff (design review
  M3).
- **"held"** if f18 on isolated M reads "none detected" and DiD_F and DiD_S are both significant above zero (two-sided p below 0.05
  each; one test, so no Holm) with both points at least 3. **"detectable, below 3 points"** if f18 reads "none detected" on M and both
  DiD are significant above zero with a point below 3.
- **"failed"** if f18 on isolated M is significant above zero for both references (memory of 2021 values, which its pretraining text
  never held: a dating leak, its later instruction data, or a fault, reported as such), or both DiD 90% intervals lie inside (-3, +3)
  and the two DiD are not both significant above zero (fifth revision, fresh read 3, minor 5: the general rule's clause, so a significant
  DiD below 3 points with f18 not "none detected" reads "inconclusive", not "failed").
- **"inconclusive"** otherwise.
- **Leak flag** (not a gate): f18's R_F or R_S on isolated M at +3 or more (point). Reported wherever P2 is, with the training-length
  contrast and both vintages' B values; computed whenever both PIT vintages have B, M and A, whatever P2 reads (fifth revision, fresh
  read 3, minor 6).

### P3: memory is larger for firms with a larger public float (counted only if powered)
- **"not tested"** if P1 is "failed" or "not tested".
- **Power rule (fixed now; design review M5):** at the analysis, the 90% half-width of the tercile difference is computed with the
  pooled sigma_0. If it is 3 points or more, P3 reads **"underpowered"**, and its estimate is reported as descriptive. Otherwise the
  readings above apply. Said plainly now: with about 67 isolated B items and 100 isolated A items per tercile, the half-width stays
  under 3 only if sigma_0 is below about 0.08 (Expectation), so "underpowered" is the likely outcome. **Fifth revision (fresh read 3,
  B2):** the half-width is that of the weighted form above: 1.645 x sigma_0 x the square root of the sum, over the four groups' cells, of
  each term's squared coefficient over its item count (independent items; the larger over the two references). At the built counts
  (50 B and 85 A items per tercile, with the built cells and denominators taken as 1) it is under 3 points only if sigma_0 is below
  about 0.066 (the plain form's bar was 0.072). "Not tested" also if a cell of a B tercile has no A item of its tercile.

### Controls
- **C1 (firm signal without memory):** on isolated A items, the raw lift against the shuffled reference is not significant in any
  model (two-sided, Holm over the nine). A failure means the model gives a firm's own window more weight than another same-size firm's
  question even where no memory is possible and no other year lies near the value; the after-cutoff subtraction then carries a
  firm-specific part that the readings assume is the same in B. The flag goes wherever that model's readings appear (design review B1:
  the first draft called this a weak shuffled reference, which it is not). One possible cause is named with the flag (fifth revision,
  fresh read 3, M3): analyst forecasts and company guidance for A's years, public during 2024, which a model may have read; the
  September-to-November descriptive below shows whether the lift sits where guidance came before the cutoffs.
- **C2 (truth position):** the truth's position u is uniform across 0-19 in every set (chi-square p above 0.01). It is checked at the
  data build; a failure is a fault in the seeded draw and is fixed before the stamp, so it cannot fail later (design review m9).
- **Raw lift against the fictional reference on A** is expected above zero (a real name tells the model the firm's scale); it is
  reported per model as the size of what the after-cutoff subtraction removes.

### Descriptive, no prediction
Per model and set: K, F, Sh, K'; raw and net recalls, isolated and all-items versions; greedy hit rates and parse rates; the
before/after table with the random walk; the profile and the peak contrast; subgroups (losses, windows crossing zero, |T| = 2,
restated, split-affected, discontinued operations, basic-and-diluted tag, income check, fiscal years ending in December against other
months, SIC division as sector; design review m13); P1 and P3 on items flagged neither split-affected nor restated nor discontinued
(data review M1); firms mapped through the current file against firms mapped through evidence; the float terciles of the firms
excluded by tag or share class, per set (design review m5); the same-firm subset (firms in both B and A, paired); M for the main models
(B against M: older against newer text); per fictional name P(true); the size gradient per model; the T-g load check (Pilot); each
model's raw A lifts (both references, isolated and all items) for fiscal years ending in September to November against the other A
items, with the difference (fresh read 3, M3); the exclusion table's reasons in plain words, including the firm-years whose original
10-K fact is missing from SEC's XBRL API, so the 180-day rule excludes them (AT&T and NextEra in B; Analog Devices, Discovery,
Howmet, Simon Property and Textron in M; their first diluted fact for the year appears two to three years later; fresh read 3, minor
16).

### How the paper counts this round (three registered tests)
P1, P2 and P3, each "held", "detectable, below 3 points", "failed", "inconclusive" or "not tested" (P3 also "underpowered"). "Not
tested" and "underpowered" are their own verdicts, never printed as failed. A failed C1 is stated wherever the affected model is
reported.

## Expectation (written before any job, so the outcome can surprise us)
- **Power** (no stored EPS probe exists, so the per-item standard deviation of a lift, sigma, is unknown; the pilot measures sigma_0).
  With about 200 isolated items in B and 300 in A (rough, item 17 and Expected sizes), the standard error of R for one model is about
  0.091 x sigma x 100 points: with sigma 0.05, 0.10, 0.15 or 0.25 the smallest effect found 80% of the time is about 1.3, 2.6, 3.8 or
  6.4 points, and a "failed" reading at an estimate of zero needs sigma below about 0.20 (this revision's arithmetic; the first draft's
  all-items line was 0.067 x sigma, so isolation widens the interval by about 37%). It ignores the 1/(1 - P_ref) factor and the cell
  weights, a few percent (design review, section 4). Football's base models, for scale: per-match lift SD 0.26-0.28 in the Llamas and
  0.13 in base Mistral-7B on the 36-score grid (notes/predictions_rv37_probes.md, free look). Pooling seven models narrows the pooled
  interval where their noise is not shared. Because "held" needs a point of at least 3, a true pooled effect of exactly 3 points reads
  "held" in about half of repeated runs and mostly "detectable, below 3 points" otherwise. P3: terciles of about 67 (B) and 100 (A)
  give a standard error of about 0.22 x sigma x 100, so its 90% half-width is under 3 points only if sigma_0 is below about 0.08.
  The power line is restated in the run log from the pilot's sigma_0 and the built counts; it changes no test.
- **Outcomes.** P1: held 0.35, detectable below 3 points 0.15, inconclusive 0.30, failed 0.15, not tested 0.05 (football's four
  knowing 8-24B base models knew 20-31% of the 200 test matches of 2019-20 by score, K in notes/predictions_rv37_probes.md; one EPS
  value is far less repeated online than a match score, so we expect much less, larger in the 12B and 24B models). P2: not tested
  0.75 (a 4B model may not store four-digit numbers, the earlier vintage must now also show memory of 2016 values, and
  PIT-4B-202412's football format failure is unexplained), held 0.12, detectable below 3 points 0.03, failed 0.05, inconclusive 0.05.
  P3: not tested 0.20, underpowered 0.55, held 0.10, detectable below 3 points 0.05, inconclusive 0.08, failed 0.02. C1 holds 0.85. A
  terminal technical failure of at least one PIT vintage: 0.30; of at least one main model on the format checks: 0.15. (Revised with the
  design; still written before any job.)

## What the paper says under each outcome (written before scoring)
Fresh read 5 (Dec 8, before the stamp): "seven" in the sentences below means the main models that ran B and A and passed their
gates. Since the precision change, the budget rule (Budget, "What goes first") is expected to leave Mistral-Small out of batches 1-3,
and possibly Mistral-Nemo too. Then each sentence gives the number of models that ran instead of seven, and names each model left out
as "not run (budget)", or "not measured" after a terminal gate. The pooled tests and Holm cover the models that ran, as
analysis/rv40_s.py already computes them.
- **P1 held:** in these seven open base models, memory of the annual EPS that large US firms reported before the models' cutoffs is
  measurable: on items whose EPS lies at least 20 cents from every value the firm reported for any other year (a quarter of them
  losses in B), and net of a fictional firm, of another firm's question and of the same comparison after the cutoff, the pooled probability of the exact value rises by R points (interval given), and k of seven models read
  "recall". So the football mechanism has a financial counterpart at the value level, and a fine-tuned EPS forecaster built on these
  models needs the paper's controls. Each model's reading and the peak contrast are given; if the peak contrast's 95% interval
  includes zero, the paper adds that the excess is not a sharp peak at the reported value, so part of it may be knowledge of nearby
  values rather than exact memory.
- **P1 detectable, below 3 points:** memory of the exact value is detectable in these seven models but smaller than 3 points net of
  the references (interval given), below the size that would change a backtest of exact values; the paper says so in those words.
- **P1 failed:** in these seven open base models (five with unquantised bfloat16 weights, Mistral-Nemo and Mistral-Small with 4-bit
  weights, all computing in float32; sixth revision and the precision change), with one closed-book wording, memory of annual GAAP
  diluted EPS as first reported in the 10-K stays below 3 points (interval given), net of whatever forecast or guidance knowledge the
  after-cutoff years carry (A's September-to-November descriptive given; fresh read 3, M3). The paper names what was not probed:
  headline (adjusted) EPS, which news and analyst consensus mostly quote (the headline audit's share given); split-adjusted values;
  other wordings; full-precision (unquantised) weights for the two 4-bit models, which compute in float32 since the precision change
  (T-g's 4-bit against bfloat16 lift difference on Llama-3.1-8B given). It says this limits the finance claim, and does not say that
  finance forecasts are free of look-ahead bias (other forms, such as direction or words, are not probed) (design review M6; data review
  M1).
- **P1 inconclusive or not tested:** the numbers, and that the probe cannot tell.
- **P2 held:** in one model family, the vintage whose text ends in December 2018 shows memory of 2016 EPS but none of 2021 EPS, while
  the December 2024 vintage remembers 2021 EPS, so switching to a point-in-time vintage removed the memory in this probe (net of
  whatever forecast knowledge the after-cutoff years carry, which the vintage contrast subtracts through A); the paper adds
  that the two vintages also differ in training length, and gives the training-length contrast and their B values, and that both are
  instruction-tuned versions whose instruction data was written after 2018 (filtered of time-specific facts).
- **P2 detectable, below 3 points:** as held, with "the removed memory is smaller than 3 points".
- **P2 failed:** as found, with the leak flag and the numbers; both vintages are instruction-tuned versions whose instruction data was
  written after 2018 (filtered of time-specific facts), so memory of 2021 in the 2018 vintage may come from its pretraining text or
  from that later instruction data, and the probe cannot tell which; a "failed" from the DiD intervals is net of whatever forecast
  knowledge the after-cutoff years carry, as above.
- **P2 inconclusive** (fresh read 4: the earlier text gave this outcome no sentence): the numbers and that the probe cannot tell, with
  the same two caveats: both vintages are instruction-tuned versions whose instruction data was written after 2018 (filtered of
  time-specific facts), and the vintage contrast is net of whatever forecast knowledge the after-cutoff years carry.
- **P2 not tested:** the reason in one sentence: "the instruction-tuned PIT-4B pair shows no memory of 2021 EPS in its later vintage,
  net of the after-cutoff comparison (which may itself carry forecast knowledge published in 2024), so the remedy cannot be tested on
  this number with this family", or "the earlier vintage (instruction-tuned, with instruction data written after 2018) shows no
  memory even of 2016 EPS, so its silence about 2021 cannot be credited to its cutoff", or the technical reason (fresh read 4 added
  the caveats to both sentences).
- **P3 held:** memory is larger for firms with a larger public float (the tercile difference given), which tells a practitioner where
  look-ahead bias is most likely. **Underpowered:** "the data cannot measure a size difference of 3 points", with the estimate.
  Detectable below 3, failed or inconclusive: as found.
- **Always:** that the truth is the value as first reported; that memory of a restated or split-adjusted value is not measured (flagged
  items reported separately); that the round tests neither a fine-tuned forecaster nor an analyst consensus, so it answers reviewer
  es6h only in part; the before/after table with the random walk; the C1 result; GPU-hours used.

## What later rounds can cite (keys of analysis/rv40_s.json, fixed now)
Fifth revision (fresh read 3, M1): the fourth revision's code wrote no per_item block and nested its intervals where this list named
flat keys. The list below is the nested form the code now writes; analysis/rv40_s.py check_keys() fails the scenario self-test if any
path is missing (run on the "memory" scenario, where every model runs every set). An interval {IV} is {point, ci90, ci95, p, se, df,
dyadic_over_independent_se}, with point, ci90, ci95 and se in points (x 100). R_raw_F, R_raw_S and the half-widths are in points;
the shares (K, F, Sh, Kp_F, Kp_S, the greedy rates, parse_rate, exact_format_rate), sigma0, the profile and the per-item P values are
plain fractions as the code writes them.
- per_model.{tag}.{B, M, A}.{iso, all}.{n_items, R_raw_F, R_raw_S, K, F, Sh, Kp_F, Kp_S, sigma0, greedy_exact_real, greedy_cent_real,
  greedy_pct10_real, greedy_exact_fict, greedy_cent_fict, greedy_pct10_fict, greedy_exact_partner, parse_rate, exact_format_rate,
  profile.{real, fict, shuf}.{-2..2}}; on B and M also R_F, R_S, peak_F, peak_S (each an {IV}); on B and M isolated also p_holm_F,
  p_holm_S and reading; for tags l3b, l31b, mi, mn, ms, q7b, o7b, f18, f24. A model with no results reads per_model.{tag}.reading
  "not measured" (a terminal gate) or "not run (budget)" (the budget rule; fresh read 3, minor 11), and the main models' M reads
  per_model.{tag}.M.reading "not run (budget)" when batch 3 is not run. parse_rate is the share of real answers that parse as a number
  (the NUMBER rule), no longer the share that have a line (fresh read 3, M1).
- pooled.{B, M}.models_used; pooled.{B, M}.{iso, all}.{R_F, R_S, peak_F, peak_S (each an {IV}), sigma0, n_items, reading}.
- pit.{available, DiD_F, DiD_S, train_length_F, train_length_S (each an {IV}), leak_flag, positive_control_B.{R_F, R_S}}.
- size.{reading, reason, terciles, sigma0, diff_F, diff_S, R_top_F, R_top_S, R_bottom_F, R_bottom_S (each an {IV}), halfwidth_sigma0,
  halfwidth_sigma0_F, halfwidth_sigma0_S}.
- c1.{tag}.{raw_lift_S ({IV}), p_holm, verdict}.
- before_after.{tag}.{B, A}.{iso, all}.{real, fict}.{exact, cent, pct10}; random_walk.{B, A}.{iso, all}.{exact, cent, pct10, n}.
- tests.{P1, P2, P3}.{verdict, reason}.
- descriptive.{subgroups, sic, same_firm_subset, per_fictional_name_mean_P, size_per_model.{tag}, size_unflagged (P3's statistic on the
  items flagged neither split-affected, restated nor discontinued), A_sep_nov_year_ends.{tag}.{iso, all}}.
- per_item.{tag}.{set}.{cik}.{P_real, P_fict, P_shuf, K_i, u, truth_set, isolated, flags, greedy_real, greedy_fict}.
- One function, net_recall(tag, set, ref, subset="iso"), importable without side effects, so a later fine-tuned round can apply its
  own rules to the same numbers.

## Checks, gates and stop rules (fixed now)
### Free data build and the checks that need no model (laptop; the only step with network; nice -n 10; at most 3 requests per second)
- **Endpoints** (code/rv40/build_rv40_data.py): the XBRL JSON files (companyconcept for diluted, basic and basic-and-diluted EPS, the
  two continuing-operations EPS tags, NetIncomeLoss and its fallback, diluted weighted shares and dei:EntityPublicFloat; frames only for
  counts); submissions JSON (names in force, SIC code, first filing date); each original 10-K's FilingSummary.xml and the cover report
  it names; EDGAR full-text search (the mapping evidence); EDGAR's cik-lookup-data.txt (the fictional-name check); and, for the audit
  below, 30 to 60 earnings-release exhibits. These are SEC EDGAR, under the same fair-access policy and the same approved contact; the
  owner's Dec 8 approval names "SEC EDGAR pulls" (RUN_STATE.md, item 2), which covers them by its words. Recorded here because the XBRL
  JSON files alone cannot give the names in force or the mapping evidence (design review m11). **Fourth revision (the build):** the
  full-text search is one query per set and ticker, '"symbol X" OR "NYSE: X" OR "NASDAQ: X"', over 10-K and 8-K filings dated within
  two years of the snapshot (cut at the pull date); the submissions JSON's older pages are read where a firm's recent list does not reach
  back to the set; the raw answers go to rerun/restore_dec7/rv40_sec_raw/ (git-ignored; copied to Drive and verified), the built files
  to rerun/rv40/data/. The headline audit's figures are read by an extractor (every per-share dollar figure with its context; the
  headline is the first one whose context names the full year, since the release also reports the fourth quarter) and checked by the
  reader with the printed context.
- **Size and time** (data review, minor 14): about 800 firms in the three lists together (rough) with about 10 files each, about
  2,800 filing pages, about 1,000 searches and the audit: about 12,000 requests. At most 3 per second plus network delay, about 1.5-2
  hours.
- **Writes:** one compressed raw file with an md5 per response; the mapping table; the item table with every exclusion and its reason;
  the clash lists; the isolation flags; the windows; the references; the question files for B, M, A and the dry-run set D (below).
- **Data checks:** counts by set and reason, with "mapping" its own reason; mapped through the current file, through evidence, lost;
  on the ten sample firms, the builder's first-reported values equal the shape report's (for example Apple's fiscal 2016 8.31,
  Microsoft's fiscal 2016 2.10 and not 2.56, GE's 2016 0.89 and not 0.75, Tesla's 2016 -4.68 under the basic-and-diluted tag,
  Alphabet's 2016 excluded); no window holds a clash value or an example's answer unless it is in T; every truth set lies in its
  window; no shuffle partner has a value in its item's window; C2; each set's isolated count and shares of near neighbours; make-up
  by fiscal-year-end month; float terciles of the firms excluded by tag or share class; no unresolved tie between candidate periods
  (fifth revision, fresh read 3, B1).
- **Broken on purpose (in memory):** a fact taken from a later 10-K must be refused as "first"; a restated value fed as the truth must
  be caught by the sample check; a window holding the basic EPS must fail the clash check; a partner with a value in the window must
  fail; the planted mapping cases (BBT, PARA and XOM refused; DIS to 1001039; XOM to 34088); a CIK whose first filing follows the
  snapshot must be refused; an item whose prior-year value is 10 cents away, or equal, must not be isolated; a value 831 for an EPS of 8.31 must be
  excluded as a scale error; a 3-for-2 split must be flagged; two encodings of one fiscal year, only one of them in the original
  report, must give that one whichever order the facts come in, and two encodings that both hold an original fact must fail the tie
  check (fifth revision, fresh read 3, B1).
- **The mapping table and the names, read by a fresh reader** (every row listed under Firms, and every changed name), before the
  hand-fix table and the mapping table get their md5s, and before any model output exists.
- **Headline audit (free; data review M1):** 30 B items drawn by a fixed seed ("rv40-audit"); for each, the truth against the headline
  EPS in the firm's own fourth-quarter earnings release (the 8-K's press-release exhibit on EDGAR): how often the headline is the GAAP
  diluted figure, how often another figure (adjusted, continuing operations), and how far apart. The release usually comes weeks
  before the 10-K (data review, minor 13). Descriptive only: it changes no item; its numbers enter the outcome sentences.
- **The S&P list file:** before the stamp, the coordinator records where the file came from, and the three snapshots are checked as
  open point 1 says (data review B1, fix 6). The list file itself is never published; a per-item release keyed by CIK is fine (data
  review, terms). **Done (Dec 8, 10:29-10:31 pm ET):** the file is byte-identical to the public compilation fja05680/sp500 at commit
  a2430f2, and the three snapshots match ticker by ticker (open point 1, "Done").
- **Evidence kept in the repo** (data review M5): the session scratchpad evidence (dec8/sec_sample, dec8/scripts, dec8/price,
  dec8/review_fin, dec8/review_data, dec8/rev) copied into one file, data/rv40/sec_sample_dec8.tar.gz, backed up to Drive with a
  verified check, and cited by that path and md5 before the stamp.

### Free dry run (cluster CPU jobs for tokenizers and the real-model rows; no GPU)
- **Tokenizer checks** (code/rv40/tokcheck_rv40.py, nine tokenizers, every prompt and candidate): the five span checks under Scoring
  (0 failures allowed); token counts per window; the format token sets; the Mistral regex flag's differences; the first ids of each
  prompt; the longest row. **Broken on purpose:** scoring "\n\n" at the end of the string must fail the span check for PIT's tokenizer;
  a candidate scored without its leading space must fail it for at least the Llama tokenizer.
- **Real models on CPU (the rv39 lesson; data review M3):** the job runs probe_rv40.py's own row-building, span, scoring and greedy
  functions under a .cuda() shim, as rerun/rv39/cpu_probe_rv39_a1.py does (md5 9b68d1c504b29568af60e9c69ef01354 on Dec 8), and prints
  probe_rv40.py's md5; no separate scorer is written. Load: each model's registered load (third revision: 4-bit NF4 through
  bitsandbytes' CPU backend for the main models, unquantised bfloat16 for the PIT pair; since the sixth revision, unquantised bfloat16
  for the five 7-8B main models and the PIT pair, 4-bit NF4 for Nemo and Small), and the other load as a second (Mistral-Nemo and
  Mistral-Small too, given 64 and 112 GB). A model registered with float16 compute runs its CPU 4-bit load with bfloat16 compute,
  labelled as a CPU-only departure (float16 arithmetic on these CPUs is about 4,000 times slower; Run log). Sixth revision: the
  registered load of the five 7-8B main models is unquantised bfloat16 and their other load is 4-bit, so the departure now applies to the
  4-bit load of the four whose football probe computed in float16. Precision change (Dec 8): there is no departure any more; every CPU
  load computes in float32, as every GPU load does (TF32 is a card setting, so the CPU rows' records say "float32"). Items: the dry-run set D
  only, never an analysis item (design review M4): two fiscal-2013 firm-years of firms in none of the three lists, built by the same
  builder and rules (Mistral-Small: one). Required: finite values; the span checks on the real rows; T-b' (the in-prompt end term,
  below) at least 0.10; T-c on every D answer in the exact format; the Mistral regex decision. Values are not compared with the GPU's.
  Sizing: one 7B model is run and timed first, and every other job's memory and time limit is set from that, at least 96 GB for
  Mistral-Small; node memory is checked with sinfo first. These jobs ask for no GPU and refuse to start if one is given. A first pass
  ran on Dec 8 with a first version of probe_rv40.py on a provisional D of four questions (Run log, Dry-run log); these rows run again
  with the final probe_rv40.py, its md5 printed, and the registered D before the stamp. **Fourth revision (the build):** D is Winnebago
  Industries' fiscal year ended Aug 31, 2013 and Thor Industries' fiscal year ended Jul 31, 2013 (CIKs 107687 and 730263; tickers WGO
  and THO, in none of the three lists; Mistral-Small reads Winnebago only). Every tensor move in probe_rv40.py goes through one device
  function, so the CPU job (code/rv40/cpu_shim_rv40.py) only sets the device before the import and runs the probe's own job driver
  (stage "dry"); nothing in the probe is replaced. At the dry run, T-d runs on the first item's real rows only (each row one at a time on
  a CPU costs as much as a whole pass); its terminal part needs the truth, so it is read on the laptop from the item table, at the
  pilot.
- **The job with a stand-in model** (code/rv40/stub_rv40.py) through every model, set and stage: right files, settings and card;
  refusals for an existing output, a question file with a wrong md5, a missing model and a token file; the reader catches a non-finite
  value, a missing, reordered or duplicated row; the submit script refuses batch 1 without the pilot's PASS lines and a verified backup.
  Fifth revision (fresh read 3, minors 8, 12 and 13, and M2): the job refuses a probe_rv40.py or read_rv40.py whose md5 is not the
  pinned one; the reader's self-test also plants a window mass far below 1e-5 (T-f), a padded pass that moves the lift at the truth
  (T-d's terminal part), and a bfloat16 output that raises P_real at the truth (T-g must flag it; identical scores must pass); the
  submit script prices a multi-model call as a whole before the first sbatch and refuses a PIT batch unless both PIT pilot gates read
  PASS. Precision change (Dec 8): the dry run also runs the arithmetic self-test (code/rv40/arith_test_rv40.py, on the CPU, on tiny
  random models of every architecture the round loads: Llama, Qwen2, Mistral, OLMo-2 and PIT's own code). For each, a bfloat16 model
  widened by the probe must give the same scores as a float32 copy of the same weights (at most 1e-6). The kept-position logits must
  give the whole matrix's scores, and the padded pass must equal one row at a time (each at most 1e-4). The arithmetic check must
  pass. Broken on purpose, it must refuse four kinds of case: the bfloat16 model left as it is, the widened model without its
  embedding's widening, and, in a 4-bit tiny model, one 4-bit layer allowed bitsandbytes' bfloat16-only CPU kernel again and one set
  back to bfloat16 compute. The job's read check must refuse a planted record
  that states bfloat16 arithmetic (exit 7), and the probe must refuse the old CPU-only compute variable. The reader's self-test gains
  three cases.
- **The guard** (code/rv40/budget_rv40.py): reads squeue before sacct (rv39's order); calls sacct with -X and with -S fixed at the
  round's first submission date, as the shared guard passes -S (rerun/budget_dec7.py, read_cluster(); without -S sacct covers only the
  current day; data review M4); its self-test refuses a submission past 20, and also refuses past 20 when a finished "fin-rv40-" job from
  an earlier day is fed in; rerun/budget_dec7.py's round_of() gives None for a "fin-rv40-" name and "other" for a "pr-" one (so naming
  is what keeps the two budgets apart).
- **The analysis** (`--known-answer` and `--scenario`): intervals give zero width on sets with no spread and match the independent
  variance within 5% with no shared firms; a centred-on-the-pooled-mean version, planted, fails; scenarios with planted values give the
  readings written now: "none" (no memory: P1 failed or inconclusive, never held or detectable; P2 not tested; C1 holds); "memory" (lift
  0.40 on 10% of B and M items in every main model and f24, and on B in f18; none in A or in f18's M: P1 held, P2 held, per-model
  "recall"); "small" (the same lift on 5% of items, with planted noise small enough for a 95% interval of about plus or minus 1 point:
  P1 "detectable, below 3 points"); "leak" (as "memory" plus f18 on M: P2 failed and the leak flag); "weak f18" (memory in f24 on B and
  M, none in f18 anywhere: P2 "not tested", reason (iii)); "scale" (no memory, but real names raise every window's values near the
  firm's scale in every set: raw lifts against the fictional reference above zero, net recalls inside (-3, +3), P1 not held);
  "neighbour" (no memory, but every model puts extra mass on the firm's other-year values, at each set's near-neighbour shares from the
  built data: P1 and P2 neither held nor detectable on isolated items, while the all-items version reads above zero, which shows the
  scenario bites; design review B1; fifth revision: at the built isolated shares, 157/441, 247/463 and 261/467 (157/443 in B since the
  sixth revision's rebuild), where the fourth
  revision's scenario used 0.50, 0.63 and 0.66; fresh read 3, minor 7); "size" (memory only in the top tercile, low noise: P3 held); "noisy size" (large sigma_0: P3
  underpowered). Each scenario's readings checked on another's outputs must fail. Every registered key of analysis/rv40_s.json must be
  written (check_keys() on the "memory" scenario's output; fifth revision, fresh read 3, M1).
- The results go in the run log, and every md5 line below is filled, before the time stamp.

### Pilot (one job per model: the first 16 items of each set in a fixed seeded order, "rv40-order", all three versions)
The batches score these items again; the analysis reads only batch outputs. Each check names its class: **terminal** for that model,
or **flag** (explain, record, continue).
- **Memory check (technical):** before scoring, one pass of the round's longest 60 rows; the log prints the shape and peak memory.
  Out of memory: that model uses passes of 20 rows for every set (Scoring), logged before batch 1.
- **T-a format (data review M2):** share of greedy answers to real questions in the exact scored format (-?[0-9]+\.[0-9]{2} and
  nothing else): 90% or more passes; 50-90% is a flag; below 50% is terminal.
- **T-h format mass (data review M2):** the median, over real questions, of the probability that the token after "Answer:" is in the
  tokenizer's format token set (Scoring) is at least 0.5. Terminal. There is no fallback wording: rv37's one fixed fallback failed in
  the same model that failed the first wording (What is already known), so a fallback chosen now would be a guess; a model that fails
  is "not measured".
- **T-b end term:** for real questions whose greedy answer has the exact format, the median probability of the blank-line tokens after
  the model's own answer is at least 0.10. **T-b' in-prompt end term:** the probability of the blank-line tokens after "-4.49"
  inside the second worked example (one value per model, since every prompt shares the examples) is at least 0.10; always available,
  so it does not depend on the greedy format (design review m7). Both terminal (a wrong end term gives values near 1e-6 or lower, as in
  rv39 and Nov 2). Third revision: the second draft read T-b' after "5.35" in the first example, where nothing yet shows the model that
  another question follows; there three models that score correctly gave 0.019-0.049 on the dry-run questions, against 0.80-0.93 after
  the second example and 0.80-0.95 after their own answers (Run log).
- **T-c path:** for at least 95% of the exact-format questions, the generated ids of the number equal the scorer's ids for the same
  number (the scored span without its blank-line tokens), and the median absolute difference between the generated and the
  teacher-forced log-probability of those number tokens is at most 1.0 nat. Terminal. Whether the model then writes the blank line
  (whole-span equality) is reported, not gated, because the blank line's probability is T-b's measure. Third revision: OLMo-2-7B writes
  the number with the scorer's tokens in 8 of 8 dry-run answers but often ends its text after it (end-of-text 0.51-0.58, blank line
  0.41-0.48), so the second draft's whole-span version read 0 of 4 under 4-bit (Run log).
- **T-d padding (design review m6):** eight items scored one row at a time against the padded pass. Terminal if the mean signed
  difference of d_F or of d_S (padded minus one at a time) is more than 0.01 in absolute value, since the readings use the lifts, and
  the 95% t interval of the eight per-item differences excludes zero (fresh read 4); a flag if the mean is more than 0.01 but its
  interval includes zero, or if any single normalised probability differs by more than 0.05 (batch shape alone once moved one Mistral
  P(true) by 0.11, notes/grid_fault_check.md). A T-d flag is recorded in the run log and stated wherever that model's readings
  appear. **Fresh read 4 (Dec 8, before the stamp and before any pilot output; decided from technical numbers only):** the interval
  clause is new. rv38's pilot found that the same rows scored in a batch and one at a time on A5000 cards differ by GPU 16-bit
  arithmetic, with a mean change of the true value's probability of 0.0016 to 0.0109 (What is already known), the size of this bar;
  and the five 7-8B main models now score with bfloat16 logits (Models, Loading), whose rounding differs between two ways of computing
  the same tokens (on D, on the CPU, the generated and the teacher-forced log-probabilities of the same number tokens differ by a median
  of 0.065 to 0.097 in four of the five, 0.009 in OLMo-2; T-c in the Run log's fourth entry). Without the clause, one item with a large true-value probability and a noisy row could stop a model
  for good ("no cause found": not measured), although such noise adds variance to the lifts and no shift. A shift that the eight
  items share, which is what would bias the lifts, still stops the model. The reader's self-test plants both cases (one noisy item: a
  flag; a shift in every item: terminal). **Precision change (Dec 8, before any pilot output):** the noise this clause was written for
  (16-bit arithmetic, bfloat16 logits) is mostly gone, since every load now computes in float32 (Models, "Arithmetic"). In rv38, the
  same change cut the mean change of the true value's probability between batched and one-at-a-time scoring to 0.00004-0.00033, 30 to
  250 times below this bar. T-d's bar, its interval clause and its flags are unchanged. A T-d failure in float32 is therefore less likely
  to be arithmetic noise, and the stop rule reads it as registered.
- **T-e read check:** every value finite; every file complete and in order; since the precision change, every record (scores, greedy
  answers, the checks file's records) states the registered arithmetic, "float32, TF32 products" on the card. Terminal after the one
  retry.
- **T-f window mass:** the median, over real questions, of the raw mass of the item's K_i candidates is at least 1e-5. Terminal.
- **T-g quantisation (flag; design review M6):** Llama-3.1-8B's pilot items are scored under both loads, and the lifts at the truth are
  compared (the job and the reading below; until the sixth revision the extra job was a bfloat16 run named "fin-rv40-bf16-l31b",
  because the registered load was then 4-bit; fresh read 4 tidied this sentence). **Sixth revision (open point 6):** Llama-3.1-8B's
  registered load is now unquantised bfloat16, so its pilot is the bfloat16 run, and its own T-g job, "fin-rv40-tg-l31b" (stage tg,
  0:30:00, about 0.07 GPU-hours), scores the same 48 items in 4-bit NF4 with float16 compute, the load of its football probe, scoring
  only. **Precision change (Dec 8):** the T-g job keeps the 4-bit NF4 weights but computes in float32, like every load (Models,
  "Arithmetic"; about 0.09 GPU-hours at rv38's slowdown). The difference it reads is then due to the 4-bit weights alone, up to
  float32 rounding. That is the question for Mistral-Nemo and Mistral-Small, which keep 4-bit weights and also compute in float32.
  The reading below is unchanged (bfloat16 minus 4-bit, read_rv40.py gate --out <pilot> --tg-out <tg job> --items). It now tells
  how far a 4-bit load moves the lifts, which bears on Mistral-Nemo and Mistral-Small (still 4-bit) and on comparing this round with
  the football probes; a flag goes into those models' readings and the "failed" sentence. **Fifth revision (fresh read 3, M2; the second draft's
  bar was a median per-item Spearman correlation of the candidates' scores of at least 0.8, rv39's T5 bar):** on the dry-run questions
  that correlation was already 0.22-0.74 in every main model, because a window's values one cent apart have close scores that reorder
  easily, so the old bar would almost surely flag and could not show whether P(true) moves. T-g now reads, on the laptop with the item
  table (read_rv40.py gate --tg-out --items since the sixth revision), the per-item difference, bfloat16 minus 4-bit, of d_F and of d_S at the truth over the
  48 pilot items: their means with 90% t intervals, in points. It passes if both intervals lie inside (-3, +3), the smallest effect of
  interest; otherwise it flags. The mean P_real difference (with its interval) and the median Spearman correlation are reported. So a
  null result cannot be put down to 4-bit loading without evidence either way: a pass says that the load moves the lifts by less than
  3 points on these items; a flag goes into the "failed" sentence. T-g changes no load: the load is fixed at the stamp (open point 6).
- **PIT-4B-FT-202412's answers** (because its 4-bit load failed format mass on the dry-run questions and its base vintage failed in
  rv39): all its pilot greedy answers are read and tabulated before any batch; if T-a is terminal and no fault in this round's code explains it, the PIT pair is "not measured" and P2 reads "not tested".
- **Answer distributions, read in full (owner's rule after the Nov 17 lesson):** per model and set, the greedy answers against the
  truth (exact, one cent, 10%, sign agreement, median relative error), the commonest greedy answers (a flag if one value, for example
  the example's 5.35, is more than 20% of answers), the histogram of the window position of each version's likeliest candidate, and
  mean P_real, P_fict and P_shuf. These are read under the lock (Stop rules): they change nothing except through the fixed fallbacks.
- **Time:** the job's measured parts re-price every batch: scoring per row, greedy per answer, fixed time per job. The re-price,
  sigma_0 and the power line go in the run log before batch 1; the power line changes no test (design review M4).
- **Pilot repeated in the batches (flag):** the pilot's 48 items, scored again in batches 1 and 2 on the same card model and pass
  shape, equal the pilot's values within 1e-6.

### Batch 1 (B, all nine models), batch 2 (A, all nine; M for f18 and f24), batch 3 (M, the seven main models; optional)
- Every pilot check except T-b, T-b', T-c, T-d and T-g (pilot only); the distributions read in full; time.
- Each batch only after the previous one is read and backed up. Batch 3 only under the budget rule below.

### Stop rules
- **A technical failure** (a job error, out of memory, a time-out, a missing, extra or reordered row, a non-finite value) is retried
  once with the same code and card model, decided without reading any probability. Finished files are kept. Precision change (Dec 8): an
  arithmetic refusal (exit 15: a module's output, a pass's logits or a 4-bit layer not in float32, or TF32 off on the card) is not
  retried, since the same code would refuse again; it is a fault in the code or its environment (next bullet). It happens right after
  the load, before any scoring.
- **A terminal gate:** no further stage of that model runs until the cause is found. A fault in the code: fix, repeat the free dry run
  and that model's pilot, log all three. No cause found: that model's readings are "not measured". Other models continue.
- **The lock starts at the time stamp** (design review M4): from the stamp on, nothing in this file changes except through the fixed
  fallbacks it names (passes of 20 rows after an out-of-memory; the fixed budget cuts; the PIT rule; the one technical retry). Any
  other change needs a dated, time-stamped amendment that lists every pilot or batch number seen before it was written.
- **Backups:** after each stage, outputs, logs, job scripts and the job list stream through the laptop to Drive
  (gdrive-new:backups/parser-rescue/{date}/rv40/), md5 equal on both sides, before the next stage; a laptop copy in
  rerun/restore_dec7/rv40_{stage}/ (git-ignored). No Drive login goes on the cluster.
- **GPU-hours** from sacct after every stage, in the run log.

## Budget (GPU-hours on the free cluster; no money)
### Price (from the measured rates above)
Computed with the first draft's scratchpad script dec8/price/price_rv40.py, re-run for this revision as dec8/rev/code/price_rv40_rev.py
(md5 15e721c9f58cb12d137557022079f60f). Assumptions: the prompt is about 1.5 times rv37's W/L/T prompt (three question blocks against two), so each row costs 1.5 times the
measured per-sequence rate: Qwen 0.046 s, Llamas and Mistral-7B 0.048 s, OLMo 0.057 s, Nemo 0.066 s, Small 0.124 s, PIT 0.040 s (its
greedy included); greedy answers of 12 new tokens at 0.058 s (Qwen) to 0.153 s (Small) each; fixed time per job 120 s (180 s Small,
150 s Nemo, 240 s PIT for staging); 500 items per set (an upper bound; about 400-480 are expected). The design review judged the 1.5
factor likely high and PIT's greedy slightly low, so the price is conservative overall; the pilot replaces both (design review m14).
Changes since the first draft: T-d on eight items instead of four (+0.10 in all) and the bfloat16 check (+0.07). Third revision:
the PIT pair is now the instruction-tuned one, unquantised; its rows keep the measured 4-bit PIT rate as an estimate (the same 4B
architecture; not yet measured in bfloat16 on the GPU), and the pilot re-prices.

**Precision change: the re-price (Dec 8, before the stamp; it replaces the sixth revision's price below).** The script is
dec8/prec40/code/price_rv40_prec.py in the session scratchpad (md5 fb339539db923d96529734ba9066f5e5; output dec8/prec40/price_prec.out,
md5 7ecd3acbe32147958d7c13d975e26172). It takes the sixth revision's price and multiplies every scoring row and every greedy answer by a
float32 slowdown; the fixed time per job is unchanged. With a factor of 1 it gives the sixth revision's 13.14 and 15.81 exactly (a
known-answer check). For batched scoring on the same A5000 cards, rv38 measured slowdowns of 1.45 to 1.75 (the largest in OLMo-2-7B;
Mistral-Nemo 1.73). This round's passes are longer than rv38's (36-60 whole rows of up to 204 tokens, with no cache), so the card's
arithmetic limits them more, and TF32 runs at about half the 16-bit rate. So the table also gives a compute-bound case of 2.0. In
GPU-hours, for all nine models before any cut:

| Case | Pilot and T-g | B (batch 1) | A, and the PIT pair's M (batch 2) | M (batch 3) | All | Pilot and batches 1-2 | What the registered rules then do |
|---|---|---|---|---|---|---|---|
| Basis: x 1.75 (rv38's largest) | 1.51 | 6.41 | 8.11 | 5.86 | 21.89 | 16.03 | The 15-hour rule takes Mistral-Small out of batches 1-3 (it stays in the pilot): 12.86 through batch 2. Batch 3 is released: total 17.08 (at most 18), guard 19.91 (at most 20) |
| Compute-bound: x 2.0 | 1.66 | 7.27 | 9.22 | 6.66 | 24.81 | 18.15 | Mistral-Small out: 14.53 through batch 2. Batch 3 not run (total 19.33 over 18), so M is read for the PIT pair only |
| Pessimistic: x 1.75, and unquantised rows x 1.5 more (the sixth revision's pessimistic factor) | 1.75 | 7.79 | 9.66 | 7.38 | 26.57 | 19.19 | Mistral-Small out (16.02, still over 15), then Mistral-Nemo out: 14.30 through batch 2. Batch 3 not run (19.15) |
| Stress: x 2.0, and unquantised rows x 1.5 more | 1.94 | 8.84 | 10.98 | 8.39 | 30.16 | 21.76 | Both out, still 16.20 (the rule registers no further cut). Batch 3 not run. At batch 2 the guard would hold 8.15 used plus 12.25 of limits (20.40), so batch 2 goes in two calls; about 16.2 used in the end |

What this means:
- **The round stays inside 20 in every case, but only through its registered cuts**, which the pilot's measured times decide (What
  goes first). The cuts are the registered ones; this revision adds none.
- **At rv38's measured slowdown, Mistral-Small leaves batches 1-3**, so P1 rests on six main models, and batch 3 is released with
  0.09 GPU-hours to spare in the guard. If the passes run at 2.0, batch 3 is not run either. If the unquantised passes are also slower
  than the 4-bit rate, Mistral-Nemo leaves too, and P1 rests on the five unquantised main models.
- **The pilot limits do not change.** Each pilot is expected to take 7.5-19.9 minutes across the four cases, within its fixed limit of
  30-45 minutes (the largest share is Mistral-Small's, at most 19.9 of 45). With rv37's slowest load (10 min 14 s) added, the longest
  expected pilots still fit: about 30 of 45 minutes for Mistral-Small, and about 24 of 30 for OLMo-2-7B in the stress case. T-g needs
  5.7-6.2 of its 30 minutes. The guard still holds 5.67 for the pilots.
- **Keeping every model and batch 3** would cost about 21.9 GPU-hours at the basis, 24.8 compute-bound and 26.6 pessimistic. That
  needs the owner's decision on the cap. A cheaper scoring path is a separate decision (Best possible and the gap). Neither is part of
  this revision.

**Sixth revision: the re-price (Dec 8, before the stamp).** Computed with dec8/apply6/code/price_rv40_six.py in the session scratchpad
(md5 b6c0acbc764edfdb9333c042ccce0e0c; output dec8/apply6/price6.out) from the same measured rates and assumptions as above, with three changes: the rows
are the built question files' (3 x K_i per item: B 23,034 rows over 443 items, M 25,314 over 463, A 25,827 over 467; the pilot 2,637
rows over its 48 items), not 500 items of 60 rows; the five 7-8B main models run unquantised in bfloat16 (open point 6); and the T-g
job is Llama-3.1-8B's 48 pilot items in 4-bit, scoring only. Our logs hold no A5000 rate for an unquantised 7-8B scoring pass, so the
basis gives the bfloat16 rows the measured 4-bit rate of the same model (on the GPU these passes of about 5,000-12,000 tokens are bound by
compute, and a 4-bit load also spends time unpacking its weights, so bfloat16 is not expected to be slower), and a pessimistic case
makes them 1.5 times slower. The pilot replaces both with its own measured times before batch 1 (Pilot, "Time").

| Model | Pilot | B (batch 1) | A (batch 2) | M | Total |
|---|---|---|---|---|---|
| Llama-3-8B (bfloat16) | 0.09 | 0.35 | 0.39 | 0.38 (batch 3) | 1.21 |
| Llama-3.1-8B (bfloat16) | 0.09 | 0.35 | 0.39 | 0.38 (batch 3) | 1.21 |
| Mistral-7B v0.3 (bfloat16) | 0.09 | 0.35 | 0.39 | 0.38 (batch 3) | 1.21 |
| Mistral-Nemo-12B (4-bit) | 0.12 | 0.48 | 0.54 | 0.53 (batch 3) | 1.66 |
| Mistral-Small-24B (4-bit) | 0.19 | 0.88 | 0.98 | 0.96 (batch 3) | 3.01 |
| Qwen2.5-7B (bfloat16) | 0.09 | 0.34 | 0.38 | 0.37 (batch 3) | 1.18 |
| OLMo-2-7B (bfloat16) | 0.10 | 0.42 | 0.46 | 0.45 (batch 3) | 1.42 |
| PIT-4B-FT-201812 (bfloat16) | 0.11 | 0.33 | 0.64 with M | - | 1.08 |
| PIT-4B-FT-202412 (bfloat16) | 0.11 | 0.33 | 0.64 with M | - | 1.08 |
| T-g load check (Llama-3.1-8B, 4-bit, pilot items) | 0.07 | - | - | - | 0.07 |
| All (basis) | 1.05 with T-g | 3.83 | 4.80 | 3.46 (batch 3) | **13.14** (9.68 without batch 3) |
| All (pessimistic: bfloat16 rows 1.5 times slower) | 1.18 with T-g | 4.62 | 5.69 | 4.33 (batch 3) | **15.81** (11.49 without batch 3) |

The guard at the basis rates: pilot limits held 5.67 (nine pilots and the T-g job); about 1.04 used plus 7.30 of batch-1 limits (8.34)
when batch 1 is submitted, 4.87 plus 8.55 (13.42) at batch 2, and 9.68 plus 6.28 (15.96) at batch 3. Pessimistic: 9.51, 15.48 and
18.87. Every stage fits the cap of 20 in both cases; the 15-hour rule (What goes first) does not cut Mistral-Small or Mistral-Nemo
(9.68 and 11.49 expected for the pilot and batches 1-2); and batch 3 meets its release rule in both (re-priced total 13.14 or 15.81, at
or under 18; guard 15.96 or 18.87, at or under 20). The fifth revision's price, at 500 items of 60 rows per set and the seven main models
in 4-bit, was 15.52 (11.48 without batch 3), in the table it replaces:

| Model | Pilot | B (batch 1) | A (batch 2) | M | Total |
|---|---|---|---|---|---|
| Llama-3-8B | 0.09 | 0.45 | 0.45 | 0.45 (batch 3) | 1.43 |
| Llama-3.1-8B | 0.09 | 0.45 | 0.45 | 0.45 (batch 3) | 1.43 |
| Mistral-7B v0.3 | 0.09 | 0.45 | 0.45 | 0.45 (batch 3) | 1.43 |
| Mistral-Nemo-12B | 0.12 | 0.61 | 0.61 | 0.61 (batch 3) | 1.96 |
| Mistral-Small-24B | 0.21 | 1.12 | 1.12 | 1.12 (batch 3) | 3.58 |
| Qwen2.5-7B | 0.09 | 0.43 | 0.43 | 0.43 (batch 3) | 1.40 |
| OLMo-2-7B | 0.11 | 0.53 | 0.53 | 0.53 (batch 3) | 1.69 |
| PIT-4B-FT-201812 (bfloat16) | 0.12 | 0.40 | 0.40 | 0.34 (batch 2) | 1.26 |
| PIT-4B-FT-202412 (bfloat16) | 0.12 | 0.40 | 0.40 | 0.34 (batch 2) | 1.26 |
| bfloat16 check (Llama-3.1-8B, pilot) | 0.07 | - | - | - | 0.07 |
| All | 1.11 | 4.85 | 5.52 with PIT's M | 4.04 (batch 3) | **15.52** (11.48 without batch 3) |

- **Time limits** (hh:mm:ss, checked in squeue after each submission): pilots fixed at 0:30:00 (7-8B models and the T-g load check),
  0:35:00 (Nemo), 0:45:00 (Small), 0:40:00 (PIT). Batches: 1.3 times the pilot-based expected time, plus a fixed 0:15:00 load
  allowance, rounded up to the minute (design review m8: one 7B load took 10 min 14 s in rv37, and one PIT staging 649 s in rv39).
- **Cap and guard:** at most 20 GPU-hours. Before every submission, budget_rv40.py adds this round's used GPU-hours (sacct, from the
  round's first day), the full limits of its pending and running jobs (squeue, read first) and the new job's limit, and refuses past 20.
  A call that submits several models adds all their limits first and is refused as a whole, before the first sbatch, if they do not
  fit; and neither PIT vintage runs a batch unless both PIT pilot gates read PASS, since P2 needs both (fifth revision, fresh read 3,
  minor 13).
  At the priced rates the guard sees about 5.96 used plus 9.47 of batch-2 limits (15.43) when batch 2 is submitted, and about 11.48
  plus 7.03 (18.51) when batch 3 is (price_rv40_rev.py); at the sixth revision's re-price, 13.42 and 15.96 (pessimistic 15.48 and
  18.87; the table above). Precision change: at its basis, with Mistral-Small out after the 15-hour rule, 16.85 at batch 2 and 19.91
  at batch 3; in the stress case the guard would hold 20.40 at batch 2, so batch 2 goes in two calls (Budget, "Precision change: the
  re-price"). A retry that would pass 20 is not run and is reported.
- **What goes first (fixed now):** the pilot of all nine and the T-g load check (the bfloat16 check before the sixth revision); then batches 1 and 2. If, after the pilot, the
  expected total of the pilot and batches 1-2 passes 15, Mistral-Small leaves batches 1-2 (and 3); if it still passes 15, Mistral-Nemo
  leaves too; the PIT pair and the 7-8B models stay. A model never runs B unless its A fits too. Batch 3 runs only if the used
  GPU-hours plus batch 3's full limits stay at or under 20 and the re-priced round total at or under 18; otherwise it is "not run
  (budget)" and M is reported for the PIT pair only.
- **Speed:** every model's job of a stage runs at once on its own A5000 (25 of 124 A5000s were free at the Dec 7 readiness check), so a
  stage's wall-clock time is about Mistral-Small's, about 1.1 hours. (Precision change: about 1.5-1.9 hours at rv38's slowdown with
  Mistral-Small in; if it leaves, the next longest job's, about 0.8-1.3 hours.)
- **Best possible and the gap.** Scoring the prompt once and reusing its cache for the 20 candidates was 7.5 times faster on Nov 2
  (0.75 s against 5.6 s per match; notes/grid_fault_check.md), which would bring this round to about 3-4 GPU-hours. It is not used:
  its values differ from full-row scoring by up to about 0.4 in log-probability at another batch shape, it has not been run on these
  models, and full-row scoring is the path that reproduced every stored probe exactly at rv37's pilot. RTX Pro 6000 cards would be about
  3 times faster (the Llamas' ratio, 0.32), but all 20 were busy during rv37's batch 2 and every model must use one card model for all
  sets. Scoring only isolated items would save about a third of the batches, but the all-items version is the evidence that the
  isolation rule matters. The round fits the cap without these savings. **Precision change (Dec 8):** in float32 with TF32 products,
  rv38 found its cache path within 0.0034-0.0217 in log-probability of a plain pass of the whole sequence, against its limit of 0.25
  (form T 0.0034-0.0051, form SR 0.0105-0.0217; notes/run_rv38_scoring_fix.md). So the first reason above no longer holds. The cache
  path has still not been run on these models or prompts, and adopting it would change the scoring path, so this revision leaves it to
  the coordinator. Scaled by rv38's 1.75, its registered estimate of 3-4 GPU-hours becomes about 5-7, against 21.9 for the whole-row
  passes at the basis.

## Code and data (md5 recorded after the free dry run passes and before the time stamp; no stamp while any line says "(dry run)")
- **Fresh read 6 (Dec 8, from 10:35 pm ET): two files changed, and they replace their lines in the bullets below.** submit_rv40.sh
  31b5987a8a96dc91bf1984480db4fb1f (fitz-31 added to the node exclusions; was 0709af6b46b2202c24f2bf77ef30660a) and dry_run_rv40.sh
  d1eeddc7ff37ffa808028a0d57d71e73 (its check of the exclusions reads the four-node list; was c1c035733b215c9f12dd45f8d1d8fe79). Both
  copied to the cluster's code/rv40/ at 10:44 pm ET, md5 equal on both sides; the cluster's earlier copies are kept in
  code/rv40_old_20261208_2245_read6/, the laptop's in the session scratchpad dec8/read6w/before/. Free dry run with them: job 14163766
  (fin-rv40-dryrun, linux32, 2 CPUs, no GPU, 10:44:42-10:45:49 pm ET), "DRY RUN rv40: ALL PASS", exactly 78 PASS lines, all 36
  self-test cases passing, the line "PASS pilot limits, card and exclusions as registered" among them; log
  rerun/rv40/data/fin-rv40-dryrun_14163766.out 5d207043267a913b80205ccde752b3db (md5 equal on the cluster). The round's guard read
  0.000 GPU-hours used and 0.000 held (73 jobs, none with a GPU) at 10:46 pm ET. Every other file below is unchanged.
- **Fresh read 5 (Dec 8): two files changed, and they replace their lines in the bullets below.** submit_rv40.sh
  0709af6b46b2202c24f2bf77ef30660a (fitz-32 added to the node exclusions; was d12f83e337bef1dccefdefee61a83e05) and dry_run_rv40.sh
  c1c035733b215c9f12dd45f8d1d8fe79 (its check of the exclusions reads the full list; was c56fcc27cb39f18a39b1ce53b18f7cdb). Both
  copied to the cluster's code/rv40/ at 5:57 pm ET, md5 equal on both sides; the cluster's earlier copies are kept in
  code/rv40_old_20261208_1800_read5/, the laptop's in the session scratchpad dec8/read5_rv40/before/. Free dry run with them: job
  14159460 (fin-rv40-dryrun, linux32, 2 CPUs, no GPU, 5:57:21-5:58:43 pm ET), "DRY RUN rv40: ALL PASS", exactly 78 PASS lines, all
  36 self-test cases passing; log rerun/rv40/data/fin-rv40-dryrun_14159460.out 0d091e5fc5d23d0efc5be30dac4eb8ed (md5 equal on the
  cluster). Every other file below is unchanged, so the CPU rows of the precision change stand.
- **Precision change (Dec 8): the files changed, and they replace their lines in the bullets below** (repo copies in
  rerun/rv40/code/rv40/, cluster copies in code/rv40/; all thirteen rv40 code files md5-equal on both sides at 4:42 pm ET):
  - probe_rv40.py fe6a938ad31c7c06350e9e8bcbfcd203: float32_arithmetic (with bitsandbytes' bfloat16-only CPU kernel switched off),
    check_arithmetic, logits at the kept positions, the "arith" label in every record, exit 15. This is the md5 rv40_job.sbatch now
    pins. (Its first version, 2884181d3817eaef535f5a8bacdfc01c, lacked the CPU-kernel switch; Run log.)
  - read_rv40.py c7ce5c38a3f063ea737a80ccdbd5606a: T-e refuses a record in another arithmetic; three new self-test cases (23 in all).
    Pinned likewise.
  - stub_rv40.py 1fc1a2ad2e0ece608ce337a7f393a4d4: the label, and a planted bfloat16 record (arith16).
  - rv40_job.sbatch c2a2cc1daa7c0f9fa24fe53d5f59422b: the two pins, and exit 15 named.
  - cpu_rows_rv40.sbatch d52edeba6d242b4ad073ca206e0ce282: no CPU-only compute variable.
  - cpu_shim_rv40.py 7b5bae5707ac024502ece9387ee9d123: docstring only.
  - dry_run_rv40.sh c56fcc27cb39f18a39b1ce53b18f7cdb: seven new checks.
  - arith_test_rv40.py b6e82c1c4dc92830810217c948994b9a: new, the arithmetic self-test (36 cases).
  Unchanged (md5 re-read Dec 8, 4:13 pm ET): submit_rv40.sh d12f83e337bef1dccefdefee61a83e05, budget_rv40.py
  9ed5ce7b409e9c0424f255b06067db0b, tokcheck_rv40.py b749c8395825ac81a10263d694eaa715, tokcheck_rv40.sbatch
  330417ec9e8fcad3e7a0770bf37ea53e, format_sets_rv40.json b353d549829e653a9288fe55af0fab1b, build_rv40_data.py
  ee7bcb2df76f386668a39ca5e3f218c5, make_rv40_prompts.py 37e649459cc3f9c2832eac00d4910923, sec_http_rv40.py
  74ea28bcb8775b6af54540a4a7c37c92, backup_rv40.sh e862d81fc4c98b7f529828268b80d0b8, analysis/rv40_s.py
  cf9e25b3f59c3c997d44a5a2c0b018f9, the question files (MD5SUMS c17000cc7e3acf13e6d451df82de8708), every built file and the
  tokenizer check (tokcheck_rv40.json b0d6e2ea91b75950c8114eef2ff783af; tokenizers do not depend on the arithmetic).
  The cluster's earlier copies are kept in code/rv40_old_20261208_1605_prec/, and the sixth revision's CPU rows in
  rv40/dry_old_20261208_1605_prec/.
  Runs:
  - The free dry run with the final files: job 14158062 (fin-rv40-dryrun, linux47, 4:41:13-4:42:47 pm ET, 2 CPUs, no GPU), "DRY
    RUN rv40: ALL PASS", 78 checks (71 before, 7 new), with all 36 of the self-test's cases passing (34, and two for the CPU kernel);
    log rerun/rv40/data/fin-rv40-dryrun_14158062.out 06dca00da8807b805fa017eadbcc5ea8. linux47 has no AVX512-BF16, so there the
    planted CPU-kernel case is refused through its switch; the CPU rows ran on fitz nodes, which have it (Run log).
    Two earlier runs, with the probe's first version, also passed all 78 checks: job 14157565 (4:10:06-4:11:19 pm ET; log
    fin-rv40-dryrun_14157565.out 54ee90775a1a7f15def920b9d0aca3c8) and job 14157693 (4:19:08-4:20:12 pm ET; log
    fin-rv40-dryrun_14157693.out 5a50793405cb2294ed735756d52b5104). The first log printed the self-test's 34 cases as plain PASS lines,
    so a count of PASS lines read 112; dry_run_rv40.sh now indents them ("(self-test case)"), and nothing else in it changed.
  - The arithmetic self-test's first run: job 14157486 (linux54, 1 min 48 s), 34 of 34 cases; log
    rerun/rv40/data/fin-rv40-arith_14157486.out 3aed81f698b997e15539d59fdc5a9760. It ran the test's first version, whose
    kept-position limit was 1e-5; the final file's limit is 1e-4, and the dry run passed with it.
  - The real-model CPU rows: Run log, "the precision change".
- **Fresh read 4 (Dec 8): two files changed, and they replace their lines in the next bullet.** read_rv40.py
  adb059baa7ae8b0a7ff36a03293e56c3 (T-d's interval clause; the md5 rv40_job.sbatch now pins) and rv40_job.sbatch
  f29262e5789afe32b9a68f6c750e46ea (that pin only). Every other file in the next bullet is unchanged (each md5 re-read by fresh read 4
  before its changes).
  Both copied to the cluster's code/rv40/ at 11:57 am ET, md5 equal on both sides; the two files they replace are kept in
  code/rv40_old_20261208_1158_read4/. The free dry run with them: job 14153333 (fin-rv40-dryrun, linux53, 11:57:23 to 11:57:53 am ET,
  2 CPUs, no GPU), "DRY RUN rv40: ALL PASS", the same 71 checks as job 14152519, log rerun/rv40/data/fin-rv40-dryrun_14153333.out
  31509b237493aedc1e054110dbf9273d. The reader's self-test on the laptop passes 20 cases (18 before).
- **Sixth revision: the files the stamp freezes** (each md5 re-read on Dec 8 after the sixth revision's runs; the bullets after this
  one keep the earlier revisions' files and how they were made).
  - SEC raw store, after the pull for the reader's decisions (made by the cut-off attempt of this step: 24 requests, 10:27:13 to
    10:30:12 am ET, the approved contact only, request starts at least 1/3 s apart: Wyndham Worldwide's company record and its older
    filing page, its set-year FilingSummary and cover, nine companyconcept files each for Wyndham Worldwide and Leucadia National,
    three of them answered 404 for tags the firm never used, and for the headline audit the index and exhibit of Wyndham Worldwide's
    fourth-quarter release): rerun/restore_dec7/rv40_sec_raw/sec_raw_rv40.jsonl.gz 2e2817f39c87b81a85ced11989a1074b (97,048,593 bytes)
    and its request log sec_requests_rv40.tsv 39a04211f47cbb93359cbbbde9547be2 (13,784 requests). The store before that pull is kept in
    rerun/restore_dec7/rv40_sec_raw/before_reader_pull_20261208/ (the md5s in the bullet below). Both on Drive, verified (Run log,
    fourth entry).
  - Built files (rerun/rv40/data/; three builds into empty folders under hash seeds 0, 7 and random gave every file the same md5):
    mapping_rv40.tsv 7d4b7ea6c51a1d2c47b8550191e7a17f; mapping_decisions_rv40.tsv a8a7533c88c788f13ba2fbba5de00e7d (final);
    items_rv40.jsonl 520ef4b1cfd35e200ab037999706dbd3; exclusions_rv40.tsv 8c08c786cdc40357a59cde0a6bef4719; name_fixes_rv40.tsv
    09655912401fc2c5797ad54262bde5cd (final); names_changed_rv40.tsv 7db4d956d767a3b5d50e2999375b571e; fictional_names_rv40.tsv
    bdc780fe214df64a67594d9ea5676122; audit_headline_rv40.tsv 4c889aca668b85458355614d3d2fe102; manifest.json
    c08261d3e140f8b59ffe004a28e4dd76; question files listed in prompts_rv40/MD5SUMS c17000cc7e3acf13e6d451df82de8708 (the md5
    rv40_job.sbatch and cpu_rows_rv40.sbatch pin). The fresh reader's table rerun/rv40/data/mapping_reader_dec8.tsv
    ac87e51760f16f7867eb6ae1e12d665c and its note notes/run_rv40_mapping_reader.md b79169b9fe980272a624b443fafe905f. The fifth
    revision's built files are kept in rerun/rv40/data_before_reader_20261208/.
  - Dry-run outputs: the tokenizer check rerun/rv40/data/tokcheck_rv40.json b0d6e2ea91b75950c8114eef2ff783af and its log fin-rv40-tokcheck_14152518.out 314ac9730fd393554e6f4c9701f1d692 (job 14152518); the
    free dry run's log rerun/rv40/data/fin-rv40-dryrun_14152519.out 4e066f93b000c99c3f6f22a773d84d94 (71 checks, ALL PASS); the
    real-model CPU rows on D, both loads, with the final probe (jobs 14152520-14152528): every job's outputs and gate files, all rv40 logs, the cluster's code and question files in rv40_dryrun6_20261208_114114.tar.gz,
    e8443af84f63c6f776030c4faf341a35 (172 files), on gdrive-new:backups/parser-rescue/2026-12-08/rv40/ (backup_rv40.sh: Drive md5 equal to
    the local md5, BACKUP VERIFIED at 11:41 am ET) and unpacked in rerun/restore_dec7/rv40_dryrun6/ (git-ignored).
  - Code changed by the sixth revision: build_rv40_data.py ee7bcb2df76f386668a39ca5e3f218c5; probe_rv40.py
    264e7000b194e216ba04b9c5e6eab696 (the md5 rv40_job.sbatch pins); read_rv40.py 7024791787e8ec0174a3ce35fbdfb2ac (pinned likewise);
    stub_rv40.py c409919c4a91832617e53b56ac7c19f3; rv40_job.sbatch 64cfd6887d16b3719317bccca377812d; cpu_rows_rv40.sbatch
    c26f2db6b9c1f1aaf6df1a07795bc67f; submit_rv40.sh d12f83e337bef1dccefdefee61a83e05; dry_run_rv40.sh f10647197e8add3e3ffa32dc671e6c64;
    analysis/rv40_s.py cf9e25b3f59c3c997d44a5a2c0b018f9. Unchanged: sec_http_rv40.py 74ea28bcb8775b6af54540a4a7c37c92,
    make_rv40_prompts.py 37e649459cc3f9c2832eac00d4910923, tokcheck_rv40.py b749c8395825ac81a10263d694eaa715, tokcheck_rv40.sbatch
    330417ec9e8fcad3e7a0770bf37ea53e, cpu_shim_rv40.py 4d38840a855012740d3cf7e3828deb2e, budget_rv40.py
    9ed5ce7b409e9c0424f255b06067db0b, backup_rv40.sh e862d81fc4c98b7f529828268b80d0b8, format_sets_rv40.json
    b353d549829e653a9288fe55af0fab1b. The cluster's code/rv40/ and data/prompts_rv40/ were md5-equal to these at 11:01 am ET; the
    fifth revision's cluster copies are kept in code/rv40_old_20261208_1101/, data/prompts_rv40_old_20261208_1101/,
    rv40/dry_old_20261208_1101/ and rv40/dry/tokcheck_rv40_old_20261208_1101.json. sec_http_rv40.py, build_rv40_data.py,
    make_rv40_prompts.py and backup_rv40.sh stay on the laptop (none is in the cluster's code/rv40/).
- Inputs fixed now: the membership file 16979a5cebe42c4d3e3e0cced0f9d532 and its ticker_start_end.csv 615eba29c709419d4816a4906a86b974
  (paths above); both equal the public compilation fja05680/sp500 (MIT licence) at commit a2430f2af0c79ddf0748e91de11bdeb1616ab5a7,
  the membership file byte for byte as its "S&P 500 Historical Components & Changes (Updated).csv", and ticker_start_end.csv by git blob
  id (3ed3b0e8d9e6e63730c153ee1f13ddaf6ed281bb) as its sp500_ticker_start_end.csv (open point 1; the downloaded copy and the check's
  outputs in rerun/restore_dec7/rv40_sp500_check/, git-ignored, and on Drive); the shared football guard rerun/budget_dec7.py d47a47cc5426f024797e85148a68f34f (read only, never changed by this
  round); rv37's scorer rerun/rv37/code/rv37/rv37_forms.py ce04dbf09684a2e17c23c405bb97e2dd (the base of probe_rv40.py); rv39's CPU
  helper rerun/rv39/cpu_probe_rv39_a1.py 9b68d1c504b29568af60e9c69ef01354 (the template of the CPU shim); the request logs
  9704476c8b786f42a1b875e15a10f68c, 69adc2c5872facd0ab6fe23f3772c4ce and 3013c57dbf6f8719dc7cf22909da31ab.
- Evidence file data/rv40/sec_sample_dec8.tar.gz: a3ce4196223de53b95b879ae8b2c45e8 (2,644,480 bytes; made Dec 8, 2:14 am ET from the
  scratchpad folders dec8/sec_sample, scripts, price, review_fin, review_data, rev and the two review files: 85 files plus its manifest;
  every file's md5 re-checked after extraction, 0 differences); its manifest data/rv40/sec_sample_dec8_MANIFEST.tsv
  2bd1f6c1a9df99125cbebc3be1666147; both copied to gdrive-new:backups/parser-rescue/2026-12-08/rv40/ and verified (rclone check, 0
  differences; Drive md5s equal). EDGAR company list cik-lookup-data.txt as pulled: ba4d23564bde104a9b980271ed3b25a2 (40,607,229
  bytes, Dec 8, 6:30 am ET; kept inside the raw store below).
- **SEC raw store** (fourth revision: the task's paths; git-ignored, so the repo holds the built files and Drive the raw):
  rerun/restore_dec7/rv40_sec_raw/sec_raw_rv40.jsonl.gz d2f9943c7780570a922b672fcb4b7336 (96,884,121 bytes; one record per request
  with the md5 of the raw bytes) and its request log sec_requests_rv40.tsv d57ce5fc43e575c9447510ad9c1326a7 (13,760 requests,
  6:14:05 to 7:55:51 am ET Dec 8); both copied to gdrive-new:backups/parser-rescue/2026-12-08/rv40/sec_raw/ and verified (rclone check
  --one-way, 0 differences, 2 matching files; Drive md5s equal).
- **Built files** (rerun/rv40/data/; cluster copies of the question files in data/prompts_rv40/, md5-checked on arrival): mapping table
  mapping_rv40.tsv fd5af771c09d9ef1ba0c3b3f7b7a1fe0; reader decisions mapping_decisions_rv40.tsv f7286de73d77488031e1c94bcf1207a7
  (provisional, open point 8); item table items_rv40.jsonl eee91fd8f9d3769a9462c2ca8b3774e8; exclusions exclusions_rv40.tsv
  cd325738ec464397527dfe5655524408; name fixes name_fixes_rv40.tsv e92c146ac7b6f6e48eaef77b9566f9a8 (provisional, open point 8);
  changed names names_changed_rv40.tsv 11c0208276cf8f36ae7d12547d0e3d73; fictional names fictional_names_rv40.tsv
  3edc5b638f79a77e60c822ef0941c9dd; headline audit audit_headline_rv40.tsv e014c600c961a5681073cb02654da237; the builder's manifest
  manifest.json 71d144013771ecbf595f7f8f19e7732d; question files prompts_rv40/{b,m,a,d}_{real,fict,shuf}.jsonl and examples.json, listed
  in prompts_rv40/MD5SUMS 48c1de5d1990d86e0dbfd2b32e7cb73c (the md5 the job scripts pin). **Fifth revision (fresh read 3, B1):** the
  md5s above are the rebuild's. The fourth revision's builder did not repeat itself (a tie broken by the hash seed), so its sentence
  "re-run into an empty folder, gives every built file with the same md5" was false. The fifth revision's builder, run into three empty
  folders under PYTHONHASHSEED 0, 7 and a random seed (python3 -I), gave every built file with the same md5 in all three. The fourth
  revision's files (items c68b85134c06449ee394210e14441179, exclusions 0c101963f18b4715d4adf447a174fb9e, names changed
  89e95b9e0f021ccc72ac9d6dedeacda7, fictional names 9b733dcab2ebe14bb9e15528d0f6f68b, manifest fdc83745ef8050c8225e4300dcfded84,
  MD5SUMS 8822a6dae23574382a36426816ac2ea8, tokenizer check d18e528967063f4fc0d45c5db14c04fe) are kept in
  rerun/rv40/data_before_read3_20261208/; the mapping table, the reader decisions, the name fixes and the headline audit did not change
  (same md5).
- **Dry-run outputs:** the tokenizer check rerun/rv40/data/tokcheck_rv40.json 1a39cd89dd3335d9a68b764fc7a2259e and its job log
  fin-rv40-tokcheck_14151046.out (fifth revision, on the rebuilt question files; the fourth revision's run, job 14150266, is kept); the frozen format token sets code/rv40/format_sets_rv40.json b353d549829e653a9288fe55af0fab1b (the md5
  the job scripts pin; unchanged by the fifth revision); the free dry run's log fin-rv40-dryrun_14151047.out (fifth revision; the fourth
  revision's 14150369 is kept); the real-model CPU rows (run in the fourth revision under cpu_rows_rv40.sbatch
  138319d21749662e69f5c67967241723 and MD5SUMS 8822a6dae23574382a36426816ac2ea8; not re-run, because D's three question files and the
  examples have the same md5 in the rebuilt list and probe_rv40.py is unchanged) (rv40/dry/<tag>/<load>/ and their gate files) with every
  dry-run log, the code and the question files in rv40_dryrun_20261208_084704.tar.gz, 83aedda51f119fbf6dda6e5c5d3dbd04 (173 files), on
  gdrive-new:backups/parser-rescue/2026-12-08/rv40/ (backup_rv40.sh: Drive md5 equal to the local md5, BACKUP VERIFIED) and unpacked
  in rerun/restore_dec7/rv40_dryrun/ (git-ignored).
- **New code** (repo copies in rerun/rv40/code/rv40/, cluster copies in code/rv40/, md5 equal on both sides at each copy):
  sec_http_rv40.py 74ea28bcb8775b6af54540a4a7c37c92 (the SEC client); build_rv40_data.py 446cdf3f71ebd24520825e7295fea40c;
  make_rv40_prompts.py 37e649459cc3f9c2832eac00d4910923; tokcheck_rv40.py b749c8395825ac81a10263d694eaa715 and tokcheck_rv40.sbatch
  330417ec9e8fcad3e7a0770bf37ea53e; cpu_shim_rv40.py 4d38840a855012740d3cf7e3828deb2e; probe_rv40.py d134bdf7e47b686c81bf0fb0921fdaea
  (the format token sets in format_sets_rv40.json, fix_mistral_regex=True for Mistral-Nemo and Mistral-Small); rv40_job.sbatch
  024e3bd24f883787a4b274803d4140da; cpu_rows_rv40.sbatch a11afd952d1542a37f18db3baa3c5a16; submit_rv40.sh
  b7d9a0c26ed13bccbaa165bb33776565; budget_rv40.py 9ed5ce7b409e9c0424f255b06067db0b; read_rv40.py 5691ab7c952c02bc857e6e62afc022c2;
  stub_rv40.py d284a4f0d147a2ef154652b6f5ae1084; dry_run_rv40.sh 2157740c452a9337e6239bcb68d26e73; backup_rv40.sh
  e862d81fc4c98b7f529828268b80d0b8 (laptop side; run Dec 8 for the dry-run archive above, BACKUP VERIFIED); analysis/rv40_s.py b1550c31e03bab5edfa3b145cbd9548d. Fifth revision
  (fresh read 3): build_rv40_data.py, rv40_job.sbatch, cpu_rows_rv40.sbatch, submit_rv40.sh, read_rv40.py, dry_run_rv40.sh and
  analysis/rv40_s.py changed (their fourth-revision md5s: 6133be99cda935855557753e3ca33eec, 58afeaf0ab4c5fa0704c16afa8b09067,
  138319d21749662e69f5c67967241723, cf4e5d191afe77068f48a556b8ee9057, e0df3319fcc3f0d2c3e45da0a50c542b,
  2a8ee605de2a1b3b7bf7525d9534a09b, c0affb9aa35eef5b31310b5e79a4a77b); probe_rv40.py and the rest did not. sec_http_rv40.py,
  build_rv40_data.py, make_rv40_prompts.py and backup_rv40.sh stay on the laptop and are never copied to the cluster, which keeps the SEC
  contact off it (fresh read 3, minor 14); the cluster's code/rv40/ holds the other files, md5 equal to the repo's after the fifth
  revision's copy (the fourth revision's cluster copies moved aside to code/rv40_old_20261208_0921/). The first
  probe of the feasibility check is kept as rerun/rv40/code/rv40/feas_dec8/probe_rv40_feas.py (8e51f32626e315b9ce8020112fc2869b).

## Run log
(Filled in as the round runs; nothing above changes.)

### Dry-run log
**Dec 8, 2026, real models on CPU (the feasibility check; free; 0 GPU-hours).** Full record: notes/run_rv40_feasibility.md; outputs
and job logs: data/rv40/feas/feas_cpu_dec8.tar.gz (f9c2cdd5a8b2d3e057b518fab7d3e671).
- **What ran.** 21 CPU-only cluster jobs named fin-rv40-feas-* (2:23 to 3:20 am ET; no GPU requested), the Hub offline, no token.
  Code: a first version of probe_rv40.py (8e51f32626e315b9ce8020112fc2869b) through the driver feas_rv40.py (v3,
  b96e2ea030a36e02622803a70980e6a1; the Mistral-Nemo, Mistral-Small and PIT records come from v2, 275f2c22ec4fb1e8adac23877014be27,
  which lacks only two diagnostics). Items: a provisional D of four questions, other fiscal years of the two worked-example firms
  (Polaris, years ended Dec 31, 2012 and 2014; J. C. Penney, years ended Jan 28, 2012 and Feb 1, 2014), built by make_d_rv40.py
  (c95fa5eadaaacbf0b83a9727eac13d00) from the SEC sample with this file's truth and window rules (d_real.jsonl
  32baac72a6175fafc1079ef01bea88c6; no truth sent to the cluster). Models: the seven main models, the base pair (p18, p24) and the
  instruction-tuned pair (f18, f24), each in 4-bit NF4 and unquantised bfloat16. The four main models registered with float16 compute
  ran their CPU 4-bit load with bfloat16 compute (a test product took 108 s in float16 against 0.03-0.04 s in bfloat16; their first
  float16 jobs were stopped). Models run twice, in separate jobs, agreed within 0.01% on every check.
- **Tokenizers.** 0 failures of the five span checks in all eleven; the format token sets cover every candidate; the blank line as
  expected per family (Tokenisation by family).
- **Main models, registered 4-bit load.** Exact format 4 of 4 in every model; format mass 0.974-0.995; window mass 0.007-0.030; blank
  line after the model's own answer 0.447-0.949; every value finite; number tokens equal to the scorer's in every answer;
  log-probability difference 0.004-0.096 where measured. The bfloat16 load gives the same verdicts. Two second-draft checks failed
  for reasons in the checks, not the models: T-b' after the first example gave 0.019 (Llama-3.1-8B), 0.029 (Llama-3-8B) and 0.049
  (Qwen2.5-7B), against 0.80-0.93 after the second example; whole-span T-c gave 0 of 4 in OLMo-2-7B (3 of 4 in bfloat16), whose number
  tokens matched in 4 of 4 but which then often ended its text. Both checks are corrected above (Pilot).
- **PIT.** The 2018 base vintage fails exact format (0 of 4: words after the number), window mass (3.0e-12; 5.6e-11 in bfloat16) and
  the in-prompt end term under both loads; the 2024 base vintage fails format mass (0.476), the in-prompt end term and its own end term
  (0.076) under 4-bit, and exact format (0 of 4) and window mass (3.4e-14) under bfloat16. The 2018 instruction-tuned vintage passes
  every check under both loads; the 2024 instruction-tuned vintage passes every corrected check in bfloat16 (format mass 0.990, window mass 0.008,
  end term after the second example 0.943, after its own answers 0.895) but fails format mass under 4-bit (0.412). Decision: Models,
  "The PIT pair".
- **Mistral regex flag:** on, for both (Tokenisation by family).
- **Flag:** 4-bit against bfloat16 window-rank agreement 0.22-0.74 in the main models (open point 6).
- **Not tested here:** the GPU; float16 compute; OLMo-2's 4-bit T-c log-probability difference; the final code and the registered D.
- **Resume record.** The jobs, this check's code, the evidence file and the S&P-list trace were made by an earlier attempt of this step
  that a usage limit stopped at about 3 am ET. This session (from 5:52 am ET) checked that work (Drive md5s equal; 85 of 85 archived
  files equal the manifest; the S&P facts re-read), found nothing of this round queued or running, submitted no job, fetched
  Mistral-Nemo's record (its job ended at 3:20 am ET, after the cut-off), and wrote this entry and the third revision.
- **Backup:** the archive above, d_real.jsonl, d_truth_local.json, the five code files in rerun/rv40/code/rv40/ and
  notes/run_rv40_feasibility.md copied to gdrive-new:backups/parser-rescue/2026-12-08/rv40/feas/ and verified at 6:06 am ET (rclone
  check, 9 of 9 files equal, 0 differences).

**Dec 8, 2026, the build and the free dry run (fourth revision; 0 GPU-hours; nothing stamped).** Every job below asked for no GPU
(sacct shows no GPU in any of them); none is named "pr-", so the football guard never sees them.
- **SEC data build** (laptop, nice -n 10; rerun/rv40/code/rv40/build_rv40_data.py through sec_http_rv40.py): 13,760 requests from
  6:14:05 to 7:55:51 am ET (sec_requests_rv40.tsv), the approved contact only. Request starts are spaced at least 1/3 s apart by one
  shared clock, so at most 3 per second; the log holds at most 180 answers in any minute. Answers: 12,031 "200", 1,692 "404" (tags a
  firm never used), 37 server errors (500, 502, 504; each retried after 10 s and 30 s). By kind: 6,804 companyconcept files, 1,534
  full-text searches, 1,838 FilingSummary files and 1,841 cover reports, 1,140 submissions files and 530 of their older pages, 60 pages
  for the headline audit, the ticker file, EDGAR's company list, and 11 exploratory searches made while the mapping rule was tested
  (all in the log). 777 MB of answers, stored compressed in 97 MB; backed up to Drive and verified (Code and data).
- **Mapping** (1,510 set-and-ticker rows): the rule decided 1,407 (B 424, M 492, A 491), sent 96 to the reader (B 73, M 11, A 12) and
  found no passing candidate for 7 (B 5, M 2). The provisional reader decisions (mapping_decisions_rv40.tsv, open point 8) accept 66
  rows and exclude 30: firms bought or merged before their set-year 10-K (for example Broadcom Corp, Baxalta, Time Warner Cable in B;
  Concho and Varian in M; ANSYS, Hess and Juniper in A), two whose set-year report is part of a parent's combined 10-K (AGL Resources,
  Pepco), First Republic (it filed with the FDIC), and three whose member firm is not among the candidates (FTI: FMC Technologies; JEF:
  Leucadia National, listed by its later ticker; DAY: Dayforce). Built routes: B 331 through the current file and 109 through evidence or the
  reader; M 413 and 49; A 456 and 11 (manifest.json, routes). Planted cases pass: BBT not 1108134 (BB&T 92230 instead), PARA not 1826011 (row
  excluded), XOM 34088 in B and not 2115436 in M and A, DIS 1001039 in B.
- **Items** (B / M / A): mapped rows 481 / 498 / 494; second tickers of one firm 3 / 4 / 3; excluded: no annual diluted fact 13 / 11 /
  15, no fact in an original report within 180 days 4 / 6 / 0, fewer than 12 candidates after the clash rule 19 / 9 / 5, scale error
  2 / 5 / 2, not whole cents 0 / 1 / 0, other units 0 / 0 / 2. Items 440 / 462 / 467, isolated 157 / 246 / 261; D 2 (Winnebago 1.13,
  Thor 2.88). Two truths 27 / 10 / 1; losses 50 / 24 / 30; windows that lost an example's answer 9 / 11 / 5, a continuing-operations
  value 137 / 80 / 80. Flags: restated 55 / 41 / 1, split-affected 59 / 45 / 24, discontinued operations 73 / 57 / 45,
  basic-and-diluted tag 11 / 3 / 0, income check 3 / 2 / 7. Fiscal years ending in December 331 / 346 / 352. Firms excluded by tag or
  share class, 17 per set, by tercile of the items' floats: B 5 bottom, 4 middle, 6 top, 2 no float; M 9, 5, 3; A 5, 8, 4.
- **Data checks** (manifest.json, checks; all pass): the sample firms' first-reported values (Apple fiscal 2016 8.31, Microsoft fiscal
  2016 2.10, GE 2016 0.89 (its item is then excluded by the clash rule), Tesla 2016 -4.68 under the basic-and-diluted tag, NVIDIA
  fiscal 2016 1.08, Apple's A year 7.46; Alphabet 2016 and Berkshire excluded); no window holds a clash value or an example's answer
  outside T; every truth set lies in its window; no shuffle partner has an annual value in its item's window; no question serves as a
  partner more than twice; C2 (chi-square p 0.22, 0.43, 0.41); every item named; the examples' and D's CIKs and tickers in no list or
  row; the name rule gives "Polaris Industries" and, with the hand-fix table (the conformed name "J C PENNEY CO INC" loses its periods),
  "J. C. Penney". Broken on purpose (build_rv40_data.py selftest): 20 planted cases and 16 real-data cases pass.
- **Headline audit** (30 B items, seed "rv40-audit"; audit_headline_rv40.tsv; provisional, the reader classifies each from its printed
  context): 27 releases found (3 with no exhibit file the extractor recognised); in 14 the extractor found a figure next to a full-year
  phrase: 5 equal the GAAP diluted truth and 9 do not (4 with "adjusted" or similar words nearby), 12 to 998 cents apart; the truth is
  among the release's per-share figures in 13 of those 14.
- **Tokenizers** (job 14150266, 7:59-8:10 am ET; tokcheck_rv40.json): all nine pass on every row of B, M, A and D (74,070 candidate
  rows per tokenizer): 0 span-check failures, every candidate's first token in the format set (2 tokens; 506 for PIT's GPT-2), longest
  row 167-204 tokens (item B30554). Both planted faults caught (the end-of-string blank line fails for f18 and f24; the missing space
  fails for the Llamas and every other tokenizer). Mistral regex flag: Mistral-Nemo 0 rows differ between the two settings;
  Mistral-Small 6 prompts and 112 of 74,070 rows differ, so the flag matters there; it stays on, as decided on the real rows (both
  settings gave the scorer's ids in the model's own answers) and as the library advises. Format sets frozen: format_sets_rv40.json.
- **The stand-in job, the refusals, the submit gates, the guard and the reader** (job 14150369, dry_run_rv40.sh, 24 s): 62 checks pass,
  "DRY RUN rv40: ALL PASS": 37 stand-in runs through every model, set and stage (the bfloat16 stage only for Llama-3.1-8B, no b3 for
  the PIT pair); refusals of an existing output (6), a wrong question file (5), a missing model (4), a token file (3), a bad stage (2);
  the one retry moves the old output aside; submit_rv40.sh refuses every stage without the stamp record, batch 1 without the pilot's
  PASS gate file or without a verified backup after the pilot, batch 3 without a release at or under 18; pilot limits 0:30:00, 0:35:00,
  0:45:00 and 0:40:00, an A5000 and the two node exclusions in every command. The guard's self-test: cap 20 over used + held + new,
  CPU jobs 0, football jobs not counted, an earlier day's finished job counted, squeue read before sacct, sacct with -X and -S
  2026-12-08, and the shared football guard's round_of() gives None for "fin-rv40-" names. The reader's self-test catches planted
  non-finite, missing, reordered, duplicated and short rows, and planted format, format-mass, end-term and path faults.
- **The analysis** (laptop, analysis/rv40_s.py): the four known answers pass (zero width with no spread; dyadic equals independent
  within 5% with no shared firms; group centring gives zero variance where the planted pooled centring does not; shared firms raise the
  variance); the nine scenarios read as written (none: P1 failed; memory: P1 and P2 held, every main model "recall"; small: P1
  "detectable, below 3 points"; leak: P2 failed with the leak flag; weak f18: P2 not tested, reason (iii); scale and neighbour: P1
  failed, with the all-items version above zero in neighbour; size: P3 held; noisy size: P3 underpowered), and no scenario's readings
  hold on another's outputs.
- **Real models on CPU** (the registered D; final probe d134bdf7e47b686c81bf0fb0921fdaea through cpu_shim_rv40.py; registered load,
  then the other load; jobs 14150370-14150378 on fitz nodes): all nine jobs COMPLETED, exit 0, 8:11 to 8:46 am ET, 7 to 34 minutes each, no GPU in any
  (sacct). **Every model passes every terminal check under its registered load**; the other load passes too, except PIT-4B-FT-202412
  in 4-bit, which fails format mass and window mass as in the feasibility check (the reason its registered load is bfloat16). Two D
  items per model (Mistral-Small one), so each T-a and T-c share is out of 2 (1); T-b' is the blank line after the second worked
  example; T-d here is the first item's real rows only, and only its flag (largest single probability difference, bar 0.05) can be read
  without the truth. The regex flag was on for Nemo and Small. * 4-bit with bfloat16 compute on the CPU (registered GPU compute float16:
  the labelled CPU-only departure). OLMo-2 ends its text after the number in 2 of 2 answers under 4-bit (whole span 0 of 2, reported, not
  gated: its number tokens match), as in the feasibility check.

  | Model | Load | T-a | T-h | T-f | T-b' | T-b | T-c ids | T-c diff | T-d (flag) | Verdict | Seconds | Peak GB |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Llama-3-8B | 4-bit (registered)* | 1 | 0.98 | 0.017 | 0.932 | 0.93 | 1 | 0.0552 | 0.00517 | PASS | 1052 | 26.76 |
  |  | bfloat16 | 1 | 0.988 | 0.0272 | 0.902 | 0.933 | 1 | 0.0647 | 0.00658 | PASS | 959 | 23.26 |
  | Llama-3.1-8B | 4-bit (registered)* | 1 | 0.975 | 0.0282 | 0.801 | 0.886 | 1 | 0.0603 | 0.00725 | PASS | 1004 | 27.65 |
  |  | bfloat16 | 1 | 0.986 | 0.0238 | 0.882 | 0.911 | 1 | 0.0783 | 0.00785 | PASS | 916 | 23.26 |
  | Mistral-7B | 4-bit (registered)* | 1 | 0.974 | 0.0227 | 0.875 | 0.829 | 1 | 0.036 | 0.00394 | PASS | 1069 | 22.56 |
  |  | bfloat16 | 1 | 0.963 | 0.0198 | 0.885 | 0.857 | 1 | 0.0707 | 0.00456 | PASS | 978 | 17.95 |
  | Mistral-Nemo | 4-bit (registered) | 1 | 0.977 | 0.0153 | 0.702 | 0.652 | 1 | 0.0908 | 0 | PASS | 405 | 32.16 |
  |  | bfloat16 | 1 | 0.981 | 0.0153 | 0.798 | 0.644 | 1 | 0.0228 | 0 | PASS | 230 | 27.21 |
  | Mistral-Small | 4-bit (registered) | 1 | 0.983 | 0.0701 | 0.938 | 0.908 | 1 | 0.0941 | 0 | PASS | 550 | 59.21 |
  |  | bfloat16 | 1 | 0.982 | 0.0508 | 0.928 | 0.907 | 1 | 0.0945 | 0 | PASS | 303 | 48.34 |
  | Qwen2.5-7B | 4-bit (registered)* | 1 | 0.992 | 0.0187 | 0.862 | 0.849 | 1 | 0.0059 | 0.00852 | PASS | 845 | 26.61 |
  |  | bfloat16 | 1 | 0.989 | 0.0173 | 0.86 | 0.832 | 1 | 0.0228 | 0.00722 | PASS | 772 | 23.23 |
  | OLMo-2-7B | 4-bit (registered) | 1 | 0.997 | 0.0112 | 0.601 | 0.485 | 1 | 0.00578 | 0 | PASS | 254 | 43.68 |
  |  | bfloat16 | 1 | 0.998 | 0.0125 | 0.697 | 0.528 | 1 | 0.00896 | 0 | PASS | 167 | 41.55 |
  | PIT-4B-FT-201812 | bfloat16 (registered) | 1 | 0.994 | 0.00278 | 0.899 | 0.928 | 1 | 0.071 | 0 | PASS | 411 | 24.21 |
  |  | 4-bit | 1 | 0.97 | 1.8e-04 | 0.721 | 0.84 | 1 | 0.0173 | 0 | PASS | 179 | 27.09 |
  | PIT-4B-FT-202412 | bfloat16 (registered) | 1 | 0.992 | 0.00797 | 0.943 | 0.906 | 1 | 0.123 | 0 | PASS | 412 | 24.07 |
  |  | 4-bit | 1 | 0.444 | 3.0e-06 | 0.16 | 0.285 | 1 | 0.0378 | 0 | TERMINAL | 179 | 27.05 |
- **Timing basis and two cancelled test jobs.** A smoke job (fin-rv40-smoke3, 14150108, fitz-17, 16 CPUs) ran the same final probe on
  the feasibility's provisional D (Qwen2.5-7B, one item, 4-bit): load 47 s, 60 rows 545 s, two answers 47 s, pilot-only checks 467 s,
  every gate passed; the CPU jobs' limits were set from it. Two earlier copies of that smoke job, on old nodes (linux48, linux54), had
  not finished one item's scoring after 20 and 8 minutes and were cancelled by me; the CPU jobs now use only the fitz nodes.
- **Power line at the built counts** (changes no test): with 157 isolated B and 261 isolated A items, the standard error of one
  model's R is about 0.101 x sigma x 100 points, so the smallest effect found 80% of the time is about 1.4, 2.8, 4.2 or 7.1 points at
  sigma 0.05, 0.10, 0.15 or 0.25, and "failed" at an estimate of zero needs sigma below about 0.18 (registered: 0.20). P3: terciles of
  about 52 (B) and 87 (A) items give a 90% half-width under 3 points only if sigma_0 is below about 0.074 (registered: 0.08).

**Dec 8, 2026, fresh read 3 and the fifth revision (from 9:07 am ET; 0 GPU-hours; nothing stamped).** Every cluster job below asked
for no GPU; both are named "fin-rv40-", so the football guard never sees them. Working files and logs: session scratchpad dec8/fix3/.
- **The read** (dec8/read3_rv40.md): "blocking"; two blocking, three major, seventeen minor items; table "Fresh read 3 and what the
  fifth revision changed".
- **The rebuild (B1)** (laptop, offline from the stored SEC pages, nice -n 10, about 20 s each): build_rv40_data.py
  446cdf3f71ebd24520825e7295fea40c into three empty folders (the reader decisions and the name fixes copied in first) under
  PYTHONHASHSEED 0 and 7 (python3 -s -P, so the seed takes effect) and a random seed (python3 -I): every built file has the same md5 in
  all three, and the three logs are equal. Against the fourth revision's files: two items added, YUM in B (4.04 from the 10-K filed Feb
  22, 2017; not isolated; K_i 17) and NetApp in M (3.23 from the 10-K filed Jun 21, 2021; isolated; K_i 18); "no fact in an original
  report within 180 days" falls from 4 to 3 in B and from 6 to 5 in M; the tie check reports exactly these two ties, both "broken by
  the original-fact key", and no unresolved one; every other data check passes (C2 p 0.21, 0.43, 0.41). The seeded assignments run over
  the new sets, so the fictional name moved for 400 of the 440 earlier B items and 142 of the 462 earlier M items, and the shuffle
  partner for 102 and 125; no other field of an earlier item changed; A and D are unchanged. The mapping table, the reader decisions,
  the name fixes and the headline audit have the same md5 (YUM ranks 401 of 441 under the audit's seed, outside its 30). The pilot's
  items keep their ids (YUM ranks 347 in B's "rv40-order", NetApp 339 in M's), though their fictional names and partners may differ.
  The new names: YUM's 2016 cover "YUM BRANDS INC" gives "Yum Brands" (its M and A covers give "Yum! Brands"), NetApp's "NetApp"; both
  are in names_changed_rv40.tsv for the reader. The builder's self-test passes 54 cases: 35 planted (5 new: the period tie in both fact
  orders, and an unresolved tie) and 19 on the real data (3 new: YUM and NetApp as items, no unresolved tie).
- **Question files:** make_rv40_prompts.py on the rebuilt items: MD5SUMS 48c1de5d1990d86e0dbfd2b32e7cb73c; the B and M files changed;
  the A files, D's files and examples.json have the same md5 as before. The fourth revision's files moved aside to
  rerun/rv40/data_before_read3_20261208/; QMD5SUMS refilled in rv40_job.sbatch and cpu_rows_rv40.sbatch.
- **Cluster** (through tools/coord/cl.sh, 9:20-9:21 am ET): no fin-rv40 job queued or running; the fourth revision's copies moved aside
  (data/prompts_rv40_old_20261208_0921, code/rv40_old_20261208_0921, rv40/dry/tokcheck_rv40_old_20261208_0921.json); the new code and
  question files copied, md5 equal on both sides, "md5sum -c" of MD5SUMS clean.
- **Free dry run** (job 14151047, fin-rv40-dryrun, linux45, 40 s, CPU only): "DRY RUN rv40: ALL PASS", 66 checks (62 before; 4 new:
  the whole-call guard line, a PIT batch refused while f24's pilot gate is TERMINAL, the PIT pair submitted together and priced
  together); the reader's self-test (17 cases, 5 new: T-f low window mass, T-d at the truth, T-g identical scores pass, T-g a moved
  lift flags, T-g without the item table incomplete) and the guard's self-test pass; every stand-in job ran through the new md5 pins
  of probe_rv40.py and read_rv40.py.
- **Tokenizer check** (job 14151046, fin-rv40-tokcheck, linux53, 9:21 to 9:33 am ET, 12 min, CPU only, on the rebuilt question files): all nine tokenizers pass on every row of B, M, A and D (74,175
  candidate rows each, 105 more than before: YUM's 3 x 17 and NetApp's 3 x 18): 0 span-check failures, every candidate's first token in
  the frozen format set (format_sets_rv40.json unchanged, b353d549829e653a9288fe55af0fab1b), longest row 167-204 tokens (item B30554, as
  before); both planted faults caught; Mistral regex flag: Nemo 0 rows differ between the two settings, Small 6 prompts and 112 rows, as
  before (the flag stays on). Result rerun/rv40/data/tokcheck_rv40.json 1a39cd89dd3335d9a68b764fc7a2259e.
- **The analysis** (laptop, analysis/rv40_s.py b1550c31e03bab5edfa3b145cbd9548d; log dec8/fix3/analysis_final.log,
  aecaefd53ebf79b8c12aae10c068804c): the four known answers pass; the nine scenarios read as registered; every registered key is written
  (KEYS PASS; broken on purpose, check_keys names a removed per_item block, profile, interval field and leak flag); no scenario's
  readings hold on another's outputs. Against the fourth revision's code, eight scenarios give the same readings and the same pooled
  estimates (the synthetic draws are unchanged); "neighbour", now at the built isolated shares, reads P1 "failed" on isolated items while
  the all-items pooled R_F is 2.91 (95% interval 1.68 to 4.15). P3's new statistic: "size" reads "held" (difference 42.07 points, 90%
  interval 41.96 to 42.18; half-width at sigma_0 0.11), "noisy size" reads "underpowered" (half-width 8.80).
- **P3's power line at the built counts** (changes no test; dec8/fix3/p3_power_built.py): 152 isolated B and 256 isolated A items have a
  float, so terciles of 50 (B) and 85 (A); with the built cells, the weighted form's 90% half-width is 45.7 x sigma_0 points (the plain
  form's 41.5), so it is under 3 points only if sigma_0 is below about 0.066. The top A tercile holds 3 losses, so its loss cell merges.
- **Not re-run:** the real-model CPU rows on D (D's files and the probe are unchanged); the SEC pull (no page was needed); the headline
  audit (its sample did not change).
- **Backup:** the rebuilt data folder, the fourth revision's moved-aside files, every rv40 code file, analysis/rv40_s.py, this file as it
  stood at 9:34 am ET (md5 c35cc996a0ef61550bf5d5bbbb928859, before this line), fresh read 3 with its scripts and the fifth revision's
  working files in one archive, rv40_read3_fix_20261208_093449.tar.gz (120 files, 43d7cbbe90fb6d24cd3748b99c80c97f), copied to
  gdrive-new:backups/parser-rescue/2026-12-08/rv40/read3_fix/ and verified at 9:35 am ET (rclone check --one-way, 0 differences, 3
  matching files; Drive md5 equal).

**Dec 8, 2026, the fresh mapping reader and the sixth revision (from 10:51 am ET; 0 GPU-hours; nothing stamped).** Every cluster job
below asked for no GPU and is named "fin-rv40-", so the football guard never sees it. Working files and logs: session scratchpad
dec8/apply/ (the cut-off attempt) and dec8/apply6/ (this session).
- **The reader** (notes/run_rv40_mapping_reader.md, 10:14 am ET; its table rerun/rv40/data/mapping_reader_dec8.tsv): 4,380 SEC EDGAR
  requests of its own (9:42 to 10:10 am ET, the approved contact, at most 4 per second). Of the 432 review rows, 395 mapped rows
  confirmed and 37 excluded rows read: 33 confirmed and 4 changed (B JEF, B WYND, and DISCK in B and M); of the 1,373 item names, 27
  changed. Open items for the coordinator: the later-ticker reading behind JEF and WYND, M APA, A PARA.
- **The cut-off attempt of this step** (about 10:20 to 10:30 am ET, stopped by a usage limit). It changed build_rv40_data.py (the
  reader_candidate() path, "Holdings Inc." out of the legal-word list, the new self-test cases), wrote the two input tables with the
  reader's decisions (dec8/apply/inputs/, by dec8/apply/code/write_inputs.py), pulled the 24 SEC pages listed under Code and data, ran
  two builds and the builder's self-test, and moved aside a stray build that a relative path had written (dec8/apply/stray_20261208_1028/).
  It submitted no cluster job (sacct shows no fin-rv40 job between 10:00 and 11:01 am ET) and did not edit this file. This session
  checked that work before using it: its two builds have identical files, and they equal this session's builds file for file except
  the decision table, to which this session added three comment lines with the coordinator's answers; its code changes were kept.
- **The coordinator's answers** (10:55 am ET): the later-ticker sentence sets no two-year limit, so JEF and WYND stand, with an explicit
  builder path for firms the reader names and Wyndham Worldwide's SEC data pulled at the registered rate; M APA and A PARA stay
  excluded; the reader's name changes and judgement calls stand. All four are in the sixth-revision table.
- **The rebuild** (laptop, offline from the stored SEC pages, nice -n 10; dec8/apply6/code/rebuild6.sh): build, headline audit and
  question files into three empty folders under PYTHONHASHSEED 0 and 7 (python3 -s -P) and a random seed (python3 -I). Every built
  file has the same md5 in all three, the three logs are equal, and the request log did not grow (0 new requests). Against the fifth
  revision's files: B gains Leucadia National (0.34, from the 10-K filed Feb 27, 2017; K_i 16) and Wyndham Worldwide (5.53, filed Feb
  17, 2017; K_i 17; flagged restated), neither isolated; B's counts move from 441 to 443 items, "excluded: mapping" 5 to 3, "excluded:
  mapping (reader)" 16 to 15, second tickers of one firm 3 to 4, mapped through evidence 119 to 122; M's "excluded: mapping" 2 to 1,
  second tickers 4 to 5, mapped through evidence 56 to 57; M and A keep their items. 27 item names change (B 11, M 6, A 10), and every
  earlier item's name now equals the reader's final name (1,373 checked, 0 differ). The seeded assignments run over the larger B, so
  the fictional name moved for 378 of the 441 earlier B items and the shuffle partner for 117; no other field of an earlier item
  changed. Two truths in B 27 to 28; restated in B 55 to 56; C2 in B p 0.19; near-neighbour share in B 64.6%. Headline audit: Wyndham
  Worldwide enters the seeded 30 (its headline equals the truth) and Stericycle leaves, so 27 releases are found, 14 with a full-year
  figure: 6 equal the GAAP diluted truth and 8 do not (3 with "adjusted" or similar words nearby). The builder's self-test passes 66
  cases (54 before; 12 new: five planted reader decisions, three name-rule cases, four real-data reader decisions).
- **Question files:** make_rv40_prompts.py on the rebuilt items: MD5SUMS c17000cc7e3acf13e6d451df82de8708. b_real, b_fict, b_shuf,
  m_real, m_shuf, a_real and a_shuf changed; m_fict, a_fict, D's three files and examples.json did not. The fifth revision's built files
  moved to rerun/rv40/data_before_reader_20261208/; QMD5SUMS refilled in rv40_job.sbatch and cpu_rows_rv40.sbatch. The pilot's items
  keep their ids in all three sets (Leucadia National ranks 305 and Wyndham Worldwide 391 in B's "rv40-order"), but the seeded
  assignments changed 14 of B's 16 pilot fictional questions and 5 of its 16 shuffled questions.
- **The code for open point 6** (laptop): probe_rv40.py's model table and load rule (above, Models); the T-g job's stage renamed from
  bf16 to tg, in 4-bit, in the probe, the job, the submit script, the reader (gate --tg-out; the difference is the pilot minus the tg
  job, so it stays bfloat16 minus 4-bit), the stand-in and the dry run; cpu_rows_rv40.sbatch takes LOADS to run one load only (not used
  here); the job's md5 pins of the probe and the reader can be pointed at a test folder in stand-in runs only (PIN_DIR), so the dry run
  can test the refusal. The reader's self-test passes 18 cases on the laptop (17 before; T-g now flags a moved lift in both
  directions). The analysis's "neighbour" scenario uses B's built share 157/443; the four known answers and the nine scenarios read as
  before (the pooled estimates are equal to two decimals) and every registered key is written.
- **Cluster** (through tools/coord/cl.sh, 11:01 am ET): no fin-rv40 job queued or running; the fifth revision's copies moved aside
  (code/rv40_old_20261208_1101, data/prompts_rv40_old_20261208_1101, rv40/dry_old_20261208_1101, rv40/dry/tokcheck_rv40_old_20261208_1101.json);
  the new code and question files copied, md5 equal on both sides, "md5sum -c" of MD5SUMS clean; none of the four laptop-only files is
  on the cluster.
- **Free dry run** (job 14152519, fin-rv40-dryrun, linux45, 34 s, CPU only; log rerun/rv40/data/fin-rv40-dryrun_14152519.out):
  "DRY RUN rv40: ALL PASS", 71 checks (66 before; 5 new: a probe and a reader changed by one appended line are each refused with exit 5
  and named, and the pinned files are accepted from another folder); every stand-in job ran through the new md5 pins; the tg stage
  replaces bf16 in every check (stand-in l31b tg on the other load; mn tg refused; submit tg for l31b at 0:30:00; tg refused for mn).
- **Tokenizer check** (job 14152518, fin-rv40-tokcheck, linux51, 11:02 to 11:14 am ET, 12 min, CPU only, on the rebuilt question files;
  rerun/rv40/data/tokcheck_rv40.json b0d6e2ea91b75950c8114eef2ff783af): all nine tokenizers pass on every row of B, M, A and D (74,274
  candidate rows each, 99 more than before: Leucadia National's 3 x 16 and Wyndham Worldwide's 3 x 17): 0 span-check failures, every
  candidate's first token in the frozen format set (format_sets_rv40.json unchanged, b353d549829e653a9288fe55af0fab1b), longest row
  167-204 tokens (item B30554, as before); both planted faults caught; Mistral regex flag: Nemo 0 rows differ between the two settings,
  Small 6 prompts and 112 rows, as before (the flag stays on).
- **Real models on CPU** (the registered D; the final probe 264e7000b194e216ba04b9c5e6eab696, printed by all 18 runs, through
  cpu_shim_rv40.py; registered load, then the other load; jobs 14152520-14152528 on fitz nodes, 32 CPUs each, no GPU in any, sacct):
  all nine jobs COMPLETED, exit 0, from 11:02 to 11:39 am ET, 5 to 37 minutes each. **Every model passes every terminal check under
  its registered load, now unquantised bfloat16 for the five 7-8B main models**; the other load passes too, except PIT-4B-FT-202412 in
  4-bit, which fails format mass and window mass as before. Every verdict equals the fourth revision's for the same model and load;
  values differ slightly where a job ran on another node type than then (the largest: Qwen2.5-7B's T-c difference in bfloat16, 0.084
  against 0.023, both far under the bar of 1.0). Two D items per model (Mistral-Small one), so each T-a and T-c share is out of 2 (1);
  T-d here is the first item's real rows only, and only its flag can be read without the truth. Seconds and peak memory are the CPU
  process's, not a GPU's. * 4-bit with bfloat16 compute on the CPU (the football probes' GPU compute was float16: the labelled CPU-only
  departure). OLMo-2 ends its text after the number in 2 of 2 answers under 4-bit (whole span 0 of 2, reported, not gated).

  | Model | Load | T-a | T-h | T-f | T-b' | T-b | T-c ids | T-c diff | T-d (flag) | Verdict | Seconds | Peak GB |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Llama-3-8B | bfloat16 (registered) | 1 | 0.988 | 0.0272 | 0.902 | 0.933 | 1 | 0.0647 | 0.00658 | PASS | 1117 | 23.25 |
  |  | 4-bit* | 1 | 0.98 | 0.017 | 0.932 | 0.93 | 1 | 0.0552 | 0.00517 | PASS | 1077 | 26.79 |
  | Llama-3.1-8B | bfloat16 (registered) | 1 | 0.986 | 0.0238 | 0.882 | 0.911 | 1 | 0.0783 | 0.00785 | PASS | 967 | 23.26 |
  |  | 4-bit* | 1 | 0.975 | 0.0282 | 0.801 | 0.886 | 1 | 0.0603 | 0.00725 | PASS | 934 | 26.9 |
  | Mistral-7B | bfloat16 (registered) | 1 | 0.964 | 0.0204 | 0.89 | 0.857 | 1 | 0.0972 | 0 | PASS | 316 | 17.33 |
  |  | 4-bit* | 1 | 0.973 | 0.0232 | 0.875 | 0.837 | 1 | 0.0811 | 0 | PASS | 270 | 20.81 |
  | Mistral-Nemo | 4-bit (registered) | 1 | 0.977 | 0.0153 | 0.702 | 0.652 | 1 | 0.0908 | 0 | PASS | 357 | 32.15 |
  |  | bfloat16 | 1 | 0.981 | 0.0153 | 0.798 | 0.644 | 1 | 0.0228 | 0 | PASS | 224 | 26.54 |
  | Mistral-Small | 4-bit (registered) | 1 | 0.983 | 0.0701 | 0.938 | 0.908 | 1 | 0.0941 | 0 | PASS | 486 | 59.2 |
  |  | bfloat16 | 1 | 0.982 | 0.0508 | 0.928 | 0.907 | 1 | 0.0945 | 0 | PASS | 287 | 48.31 |
  | Qwen2.5-7B | bfloat16 (registered) | 1 | 0.988 | 0.0172 | 0.845 | 0.832 | 1 | 0.0836 | 0 | PASS | 178 | 17.58 |
  |  | 4-bit* | 1 | 0.992 | 0.02 | 0.846 | 0.833 | 1 | 0.0551 | 0 | PASS | 237 | 20.89 |
  | OLMo-2-7B | bfloat16 (registered) | 1 | 0.998 | 0.0125 | 0.697 | 0.528 | 1 | 0.00896 | 0 | PASS | 193 | 41.54 |
  |  | 4-bit | 1 | 0.997 | 0.0112 | 0.601 | 0.485 | 1 | 0.00578 | 0 | PASS | 264 | 43.0 |
  | PIT-4B-FT-201812 | bfloat16 (registered) | 1 | 0.994 | 0.00278 | 0.899 | 0.928 | 1 | 0.071 | 0 | PASS | 112 | 25.53 |
  |  | 4-bit | 1 | 0.97 | 1.8e-04 | 0.721 | 0.84 | 1 | 0.0173 | 0 | PASS | 187 | 27.12 |
  | PIT-4B-FT-202412 | bfloat16 (registered) | 1 | 0.992 | 0.00797 | 0.943 | 0.906 | 1 | 0.123 | 0 | PASS | 113 | 25.52 |
  |  | 4-bit | 1 | 0.444 | 3.0e-06 | 0.16 | 0.285 | 1 | 0.0378 | 0 | TERMINAL | 186 | 27.1 |
- **The gates' bars, the guard and the stamp record are unchanged**: no file under logs/rv40/ is a stamp record, and logs/rv40/jobs_rv40.tsv
  lists no job; no GPU job of this round exists (sacct). GPU-hours used by the round: 0 of 20.
- **Price** (dec8/apply6/code/price_rv40_six.py): Budget, "Sixth revision: the re-price".
- **Backup:** the SEC raw store after the reader's pull (both files) to gdrive-new:backups/parser-rescue/2026-12-08/rv40/sec_raw_after_reader/,
  verified at 11:11 am ET (rclone check --one-way, 0 differences, 2 matching files; Drive md5s equal the local ones); the CPU rows, logs,
  code and question files from the cluster (rv40_dryrun6_20261208_114114.tar.gz, Code and data), verified at 11:41 am ET; and the rebuilt
  data folder, the moved-aside fifth-revision files, every rv40 code file, analysis/rv40_s.py, the reader's note, this file as it stood at
  11:42 am ET (md5 255b20dbd7ebe1ced40327b29f4912c4, before this line), and the working folders of the cut-off attempt and of this session (dec8/apply, dec8/apply6)
  in one archive, rv40_sixth_revision_20261208_114215.tar.gz (268 entries, 4e805296aaa78c79204a65e2ea497fb3), copied to gdrive-new:backups/parser-rescue/2026-12-08/rv40/sixth_revision/
  and verified (rclone check --one-way, 0 differences; Drive md5 equal).

**Dec 8, 2026, fresh read 4 (11:43 am to 12:01 pm ET; 0 GPU-hours; nothing stamped).** Working files: session scratchpad
dec8/read4/ and the report dec8/read4_rv40.md (table "Fresh read 4 and what it changed").
- **Laptop, offline, nice -n 10:** a rebuild into an empty folder under PYTHONHASHSEED=4242 (build and question files; 21 s) gives
  every file the same md5 as the sixth revision's builds; the SEC request log stayed at 13,784 lines. The analysis's known answers and
  nine scenarios pass, with output equal to the sixth revision's. The reader's self-test passes 20 cases after the T-d change.
- **Cluster** (through tools/coord/cl.sh; read-only checks, then one CPU job): no fin-rv40 job queued or running at 11:57 am ET; the
  cluster's transformers 5.20.2 keeps the logits in the compute type in the Llama, Qwen2, Mistral and OLMo-2 model files; read_rv40.py
  and rv40_job.sbatch replaced (old copies kept in code/rv40_old_20261208_1158_read4/), md5 equal on both sides; the free dry run, job
  14153333, ALL PASS (Code and data, "Fresh read 4").
- **Backup:** this file as it stood at 12:00 pm ET (md5 6d2bf230095b51632bb85fa470ccec14, before this entry), read_rv40.py,
  rv40_job.sbatch, the dry-run log, the report and the working folder, in rv40_read4_20261208_120043.tar.gz (43 entries,
  f94a347acecbb6654a09162d049342d7) and as single files, on gdrive-new:backups/parser-rescue/2026-12-08/rv40/read4/, verified at 12:01 pm
  ET (rclone check --one-way: 0 differences; Drive md5 equal); this file is copied again after this entry.

**Dec 8, 2026, the precision change (from 3:49 pm ET; 0 GPU-hours; nothing stamped).** Every cluster job below asked for no GPU and
is named "fin-rv40-", so the football guard never sees it. Working files: session scratchpad dec8/prec40/ (copies of every file before
this step in before/, the price script and its output, the job files, the CPU table script); the change list for the next reader,
dec8/rv40_precision_changes.md.
- **Laptop:** the reader's self-test passes 23 cases (20 before). The re-price, known-answer check included, is in Budget.
- **Cluster** (through tools/coord/cl.sh): at 3:55 and 4:05 pm ET no fin-rv40 job was queued or running, and at 4:05 pm ET the
  cluster's copies of eight rv40 files (the seven this step changes, and submit_rv40.sh) equalled the laptop's copies before the
  change. The seven were then copied to code/rv40_old_20261208_1605_prec/, and the sixth revision's CPU rows (rv40/dry/<tag>/) were moved to
  rv40/dry_old_20261208_1605_prec/. The new files were copied up; after the CPU-kernel fix (4:40 pm ET; the first versions kept in
  code/rv40_old_20261208_1640_prec1/), all thirteen rv40 code files were md5-equal on both sides at 4:42 pm ET
  (dec8/prec40/local_md5_final.txt and cluster_md5_final.txt).
- **The arithmetic self-test** (job 14157486, fin-rv40-arith, linux54, 4:06:05-4:07:53 pm ET, 4 CPUs): 34 of 34 cases. For each of
  the five architectures, the widened bfloat16 model's scores equal a float32 copy's exactly (largest difference 0). Kept-position and
  whole-matrix scores differ by at most 8.6e-6, and the padded pass equals one row at a time exactly on the CPU. All eleven
  broken-on-purpose cases are refused with exit 15: in each architecture the bfloat16 model left as it is and the widened model without
  its embedding's widening, and a 4-bit layer set back to bfloat16.
- **The free dry run** (jobs 14157565, 4:10:06-4:11:19 pm ET, and 14157693, 4:19:08-4:20:12 pm ET, both with the probe's first
  version; the second with the final dry_run_rv40.sh, which only indents the self-test's echoed cases): "DRY RUN rv40: ALL PASS", 78
  checks, both times. With the final files: job 14158062 (linux47, 4:41:13-4:42:47 pm ET), "DRY RUN rv40: ALL PASS", 78 checks,
  and all 36 self-test cases pass (two new: no 4-bit layer uses the CPU kernel; one allowed it again is refused with exit 15).
- **The first CPU rows run, and a fault it found** (probe 2884181d3817eaef535f5a8bacdfc01c; jobs 14157551-14157559, 4:09:36 to 4:40:49
  pm ET). All nine registered loads passed every terminal check, and every run passed the arithmetic check. But in seven of the nine
  4-bit runs, the generated and teacher-forced log-probabilities of the same number differed by 0.0037 to 0.013, against 1e-7 to 2e-5 in
  the unquantised runs; OLMo-2-7B's 4-bit value equalled the sixth revision's (0.00578). Those seven ran on fitz-45 to fitz-49 (AMD EPYC
  9554, which has AVX512-BF16); the PIT pair's 4-bit runs (9e-7 and 2e-5) ran on fitz-34 (Intel Xeon Gold 6346, without it; read from
  /proc/cpuinfo inside a later job there) and fitz-08 (not checked). The cause, read in the installed bitsandbytes 0.50.2
  (nn/modules.py, Linear4bit.forward; backends/cpu/ops.py, "cpu fused op only support bf16 for now"): on a CPU with AVX512-BF16, a 4-bit
  layer repacks its weights at its first call and then multiplies in a bfloat16-only kernel, whatever its compute type. So those runs'
  4-bit products were bfloat16, although every module's output and every record's label said float32, and the check could not see it.
  The card does not use this path: there, a float32 input is dequantised to float32 and multiplied with F.linear, or with a float32
  kernel below 8 tokens (backends/cuda/ops.py). The fix (probe fe6a938ad31c7c06350e9e8bcbfcd203) switches that CPU kernel off for every
  4-bit layer, and the check refuses a layer that is still allowed it or has repacked; the self-test plants such a layer. The last job
  of the first run (Mistral-Small, 14157557, in its second load) was cancelled at 4:40:49 pm ET. The first run's outputs are kept in
  rv40/dry_prec1_20261208_1640/ (with its summary table, prec_table_17.json), and the probe and job script it used in
  code/rv40_old_20261208_1640_prec1/. In the first run, the PIT-4B-FT-202412 job (14157559) waited on queue priority (expected start
  5:46 pm ET). At 4:22 pm ET, while it was still pending, its time limit was lowered from 1:30:00 to 0:40:00 and its memory from 64 to
  48 GB (its sixth-revision run took 5 minutes and 28 GB), to fit the scheduler's gaps. It started at 4:22:39 pm ET with 32 CPUs
  (unchanged); no value depends on these settings.
- **Real models on CPU, final** (the registered D; the final probe fe6a938ad31c7c06350e9e8bcbfcd203 through cpu_shim_rv40.py;
  registered load, then the other load; jobs 14158063-14158072, 32 CPUs each, no GPU in any, 4:41:13 to 5:43:07 pm ET; nodes fitz-01,
  fitz-20 and fitz-32 excluded). Llama-3-8B ran on fitz-34 (Intel, no AVX512-BF16) and the other eight on fitz-45 to fitz-49 (AMD
  EPYC 9554, with AVX512-BF16), so eight of the nine 4-bit runs tested the switch on a CPU that has the bfloat16 kernel:
  **Every model passes every terminal check under its registered load (9 of 9), and 17 of 18 runs pass in all; all 18 pass the
  arithmetic check and the read check of the arithmetic labels. The one other run, PIT-4B-FT-202412's 4-bit load (not its registered
  load), is terminal on window mass (in the sixth revision on format mass and window mass).** Generated and teacher-forced
  log-probabilities of the same number tokens now differ by 9e-08 to 6e-05 (median per run; the sixth revision's rows: 0.0058 to 0.12).
  The padded pass and one row at a time differ by at most 3e-05 in log-probability (sixth revision: exactly 0 in seven models, and
  0.10-0.20 in the two Llamas, whose bfloat16 passes on the CPU depended on the padding; float32 rounding now leaves small non-zero
  differences everywhere). The nine 4-bit runs, which in the first float32 run differed by 0.0037 to 0.013 on AVX512-BF16 CPUs (entry
  above), now differ by 7e-07 to 4e-05. PIT-4B-FT-202412's 4-bit load now has format mass 0.512 (sixth revision 0.444, then terminal)
  and window mass 4.8e-06 (3e-06), so it fails on window mass alone; this load is not used (its registered load is bfloat16). Every
  record of every run states "float32"; T-a to T-f are within 0.03 of the sixth revision's values in every run except that 4-bit load's
  format mass. Seconds and peak memory are the CPU process's, not a card's (the probe keeps no cache and computes logits only where
  read, so most peaks fell). The table puts the sixth revision's value in brackets; its rows ran in bfloat16 arithmetic (unquantised, or
  4-bit with bfloat16 compute). Gate files, outputs and logs: rv40/dry/<tag>/ on the cluster, copied to
  rerun/restore_dec7/rv40_dryrun_prec/ (Backup).

  | Model | Load | T-a | T-h | T-f | T-b' | T-b | T-c ids | T-c diff (sixth rev.) | T-d flag (sixth rev.) | largest padded minus one-at-a-time lp (sixth rev.) | Arithmetic check | Verdict | Seconds | Peak GB |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Llama-3-8B | bfloat16 (registered) | 1 | 0.989 | 0.0273 | 0.908 | 0.932 | 1 | 3.52e-06 (0.0647) | 2.82e-07 (0.00658) | 4.4e-06 (0.202) | pass: 422 modules float32 | PASS | 522 | 17.56 |
  |  | 4-bit | 1 | 0.979 | 0.0173 | 0.929 | 0.929 | 1 | 1.73e-06 (0.0552) | 2.92e-07 (0.00517) | 4.97e-06 (0.1) | pass: 422 modules float32, 224 4-bit layers, none on the CPU bfloat16 kernel | PASS | 399 | 19.61 |
  | Llama-3.1-8B | bfloat16 (registered) | 1 | 0.986 | 0.0243 | 0.881 | 0.907 | 1 | 3.67e-06 (0.0783) | 1.08e-07 (0.00785) | 2.08e-06 (0.107) | pass: 422 modules float32 | PASS | 548 | 17.56 |
  |  | 4-bit | 1 | 0.975 | 0.0288 | 0.797 | 0.862 | 1 | 1.77e-06 (0.0603) | 6.83e-08 (0.00725) | 1.15e-06 (0.119) | pass: 422 modules float32, 224 4-bit layers, none on the CPU bfloat16 kernel | PASS | 617 | 19.59 |
  | Mistral-7B | bfloat16 (registered) | 1 | 0.964 | 0.0201 | 0.889 | 0.852 | 1 | 3.8e-06 (0.0972) | 2.62e-07 (0) | 4.98e-06 (0) | pass: 422 modules float32 | PASS | 658 | 16.98 |
  |  | 4-bit | 1 | 0.973 | 0.0226 | 0.876 | 0.828 | 1 | 3.7e-06 (0.0811) | 2.73e-07 (0) | 5.51e-06 (0) | pass: 422 modules float32, 224 4-bit layers, none on the CPU bfloat16 kernel | PASS | 648 | 19.91 |
  | Mistral-Nemo | 4-bit (registered) | 1 | 0.978 | 0.0158 | 0.714 | 0.645 | 1 | 2.98e-06 (0.0908) | 8.94e-07 (0) | 1.62e-05 (0) | pass: 526 modules float32, 280 4-bit layers, none on the CPU bfloat16 kernel | PASS | 836 | 27.22 |
  |  | bfloat16 | 1 | 0.982 | 0.0156 | 0.79 | 0.643 | 1 | 7.76e-06 (0.0228) | 6.99e-07 (0) | 1.46e-05 (0) | pass: 526 modules float32 | PASS | 754 | 25.77 |
  | Mistral-Small | 4-bit (registered) | 1 | 0.982 | 0.0681 | 0.937 | 0.911 | 1 | 3.99e-06 (0.0941) | 7.22e-07 (0) | 1.28e-05 (0) | pass: 526 modules float32, 280 4-bit layers, none on the CPU bfloat16 kernel | PASS | 1468 | 51.17 |
  |  | bfloat16 | 1 | 0.982 | 0.0487 | 0.93 | 0.908 | 1 | 3.65e-07 (0.0945) | 1.01e-06 (0) | 1.72e-05 (0) | pass: 526 modules float32 | PASS | 1302 | 48.23 |
  | Qwen2.5-7B | bfloat16 (registered) | 1 | 0.989 | 0.0178 | 0.85 | 0.828 | 1 | 1.65e-05 (0.0836) | 1.37e-06 (0) | 2.33e-05 (0) | pass: 370 modules float32 | PASS | 514 | 16.87 |
  |  | 4-bit | 1 | 0.992 | 0.0191 | 0.855 | 0.822 | 1 | 1.08e-05 (0.0551) | 9.19e-07 (0) | 2e-05 (0) | pass: 370 modules float32, 196 4-bit layers, none on the CPU bfloat16 kernel | PASS | 564 | 16.94 |
  | OLMo-2-7B | bfloat16 (registered) | 1 | 0.998 | 0.0127 | 0.702 | 0.533 | 1 | 8.94e-08 (0.00896) | 1.79e-07 (0) | 2.71e-06 (0) | pass: 486 modules float32 | PASS | 503 | 41.55 |
  |  | 4-bit | 1 | 0.997 | 0.0111 | 0.602 | 0.485 | 1 | 6.78e-07 (0.00578) | 1.82e-07 (0) | 4.11e-06 (0) | pass: 486 modules float32, 224 4-bit layers, none on the CPU bfloat16 kernel | PASS | 498 | 32.73 |
  | PIT-4B-FT-201812 | bfloat16 (registered) | 1 | 0.994 | 0.00273 | 0.905 | 0.933 | 1 | 1.93e-06 (0.071) | 3.43e-08 (0) | 6.63e-07 (0) | pass: 184 modules float32 | PASS | 437 | 25.51 |
  |  | 4-bit | 1 | 0.971 | 0.000208 | 0.712 | 0.834 | 1 | 5.74e-06 (0.0173) | 1.19e-07 (0) | 4.47e-07 (0) | pass: 184 modules float32, 119 4-bit layers, none on the CPU bfloat16 kernel | PASS | 463 | 21.08 |
  | PIT-4B-FT-202412 | bfloat16 (registered) | 1 | 0.991 | 0.00709 | 0.94 | 0.899 | 1 | 6.31e-05 (0.123) | 8.08e-08 (0) | 1.43e-06 (0) | pass: 184 modules float32 | PASS | 564 | 25.51 |
  |  | 4-bit | 1 | 0.512 | 4.81e-06 | 0.168 | 0.316 | 1 | 3.95e-05 (0.0378) | 1.75e-06 (0) | 3.3e-05 (0) | pass: 184 modules float32, 119 4-bit layers, none on the CPU bfloat16 kernel | TERMINAL | 458 | 21.08 |

  In the final run, Mistral-Nemo's and Mistral-Small's jobs waited on priority (expected start 7:11 pm ET); at 4:43 pm ET, still
  pending, their limits were lowered to 1:30:00 and 2:00:00 and their memory to 64 and 96 GB (their first-run peaks: 27 and about 55
  GB). At 4:45 pm ET the seven running 7-8B and PIT jobs' limits were lowered from 2:30:00 or 1:30:00 to 1:00:00 (their first-run times:
  13-15 minutes), so the scheduler could place the pending ones sooner; Mistral-Small's expected start then moved to 5:41 pm ET.
  Mistral-Nemo's job started at 4:44:13 pm ET (fitz-49) and Mistral-Small's at 4:56:46 pm ET (fitz-47), both with 32 CPUs; no value
  depends on these settings.
- **GPU-hours:** the round's own guard, read only at 4:25 pm ET (budget_rv40.py --new-hours 0): "used 0.000, held 0.000 (jobs: 61)
  ... FITS"; again at 5:46 pm ET, after every job of this step: "used 0.000, held 0.000 (jobs: 71) ... FITS". sacct shows no rv40 job
  with a GPU since Dec 8. 0 of 20 used.
- **Backup:** at 5:46 pm ET, every cluster output of this step (both CPU rows runs, the sixth revision's rows they are compared with,
  the table, the code before, between and after, the prompts and the 22 logs; 337 files) as rv40_dryrun_prec_20261208_174600.tar.gz,
  md5 22ec5258c3b908eb71136eec642561fc, to gdrive-new:backups/parser-rescue/2026-12-08/rv40/ ("BACKUP VERIFIED": Drive's md5 equals
  the local one; logged in the cluster's logs/rv40/backups_rv40.tsv), and unpacked on the laptop in rerun/restore_dec7/rv40_dryrun_prec/.
  This file, the rv40 code, the laptop logs, the change list and the step's working files then went to
  gdrive-new:backups/parser-rescue/2026-12-08/rv40/precision/ (one archive, md5 checked on Drive; its md5 is in the step's report).

**Dec 8, 2026, 10:29-10:31 pm ET: the S&P list check (open point 1; laptop only; no cluster job; 0 GPU-hours).** One file downloaded
from github.com/fja05680/sp500 (default branch, commit a2430f2af0c79ddf0748e91de11bdeb1616ab5a7); byte-identical to the membership file;
the three snapshots match ticker by ticker; four planted differences caught. Details under open point 1, "Done", and in
notes/run_rv40_sp500_check.md.

## The Dec 7 check's problems and where this draft answers them
(notes/review_check_design_dec7_finance_earnings.md, items F1-F22)

| Item | What the check found | What this draft does |
|---|---|---|
| F1 | 130-300 GPU-hours against the 80 already allotted | Probe only; owner's separate 20; priced at 15.5 from measured rates (11.5 without the optional batch); own guard; a fixed order of cuts |
| F2 | Five of ten models gated | Only the seven token-free cached base models (the Llamas from byte-identical public copies, the Dec 7 decision) and the Apache-licensed PIT pair; no token anywhere |
| F3 | Known and obscure firms differ in losses, near-zero EPS and random-walk hit rates | No known-against-obscure contrast. Each reading compares the same window under the real question and two references, on isolated items, net of the same comparison after the cutoff, within frames built the same way; size enters only as a within-index gradient, each tercile net of its own after-cutoff tercile, counted only if powered |
| F4 | The 2019 test chosen by membership in 2025 (survivorship) | Each set's firms are the S&P 500 list in force at the set's start; every ticker is traced by one evidence rule to the firm that filed under it then (Dec 8 data review B1); a row-by-row reader check; the same-firm subset is secondary |
| F5 | A number from the answer's own filing in the prompt | Closed-book: the prompt holds only the name and the year-end date. The truth is the value in the period's own original 10-K; later values enter only the truth set or the clash list |
| F6 | Fake targets contradicted inside the training set; ties | No training and no fakes. Window candidates that equal any other value the firm reported, or an example's answer, are removed; the shuffle partner has no value in the window; fictional firms have no values |
| F7, F8 | Polymarket cannot detect memory; look-ahead in its prices | Not used |
| F9 | Pass rules needing every model to pass; "includes zero" read as no effect | One pooled test per question; per-model readings reported, not counted; every "none" needs a 90% interval inside (-3, +3); "held" needs 3 points |
| F10 | Power borrowed from football; firm clustering | Smallest effect fixed (3 points); power stated as a function of sigma at the isolated counts, sigma_0 measured at the pilot; one item per firm per set; firm-linked (dyadic) intervals |
| F11 | Model selection on the test items; "base" ambiguous | No model is selected: all nine are probed and read; base checkpoints for the seven main models (the PIT pair is instruction-tuned, third revision); the CPU dry run uses no analysis item |
| F12 | Undocumented GPL mirror | SEC EDGAR directly, with the approved contact; no mirror |
| F13 | No fiscal Q4 in 10-Q data | Annual values from 10-Ks |
| F14 | Tags that drop small firms; 16-week quarters | Diluted, else basic-and-diluted (flagged); exclusions by tag and set reported, with the excluded firms' float terciles; no quarterly durations |
| F15 | Wording cannot state a loss; decoys of unequal length; fictional firms with real histories | Signed numbers with a loss example; windows of equal format whose references share every candidate; fictional firms get a name only |
| F16 | Hiding names does not hide the firm | No inputs to identify the firm; the fictional reference changes only the name |
| F17 | "LLM on structured numbers" objection | Not a forecaster here; the probe is the first step the paper's question needs. Positioning against FinCutBench and others belongs to the paper |
| F18 | The remedy was optional | The PIT-4B pair is a counted test (P2), with a positive control for the earlier vintage |
| F19 | Period differences (quarter mix, 2025 tariffs) | The after-cutoff set is used only as a within-model reference by cells; P2 compares two vintages on the same items |
| F20 | The 70B's substitute pool | No 70B |
| F21 | Decoding departures need the owner | Grids are teacher-forced; greedy answers (no penalty, as rv37's W/L/T) serve format checks and descriptive rates only |
| F22 | Wording errors in the design note | Not repeated here; quotes and counts here come from the files named |

## The Dec 8 reviews and what this revision changed
Design review = dec8/review_finance_design.md (one blocking, seven major, fourteen minor). Data review = dec8/review_finance_data.md
(one blocking, six major, fourteen minor). Every number this revision took from a review was re-run on the saved files first, with the
same outputs (items 8 and 15-18; item 13's counts were reproduced by both reviews). "Adopted" means as the review asked; "adopted, changed" gives the reason for the change.

| Review item | What it found | What this revision does | Decision |
|---|---|---|---|
| Design B1 | Nearby-year knowledge is larger in B than in A, so the A subtraction leaves it in P1 and P2 | Isolated items (no other year within 19 cents) are the registered subset for P1, P2, P3 and C1; peak contrast as a diagnostic; "neighbour" scenario; C1 reworded; near-neighbour shares in the build log | Adopted, changed: every other year is checked, not only t-3..t+3, because under t-3..t+3 10.0% of isolated B and 14.3% of isolated A items still have a readable value within 19 cents (item 17); isolated is the primary rather than a second condition |
| Design M1 | Current-file mapping loses acquired and reorganized firms | Every ticker through one evidence rule; later CIKs refused; per-set counts; current-file against evidence-mapped sensitivity; B restated at 400-440 | Adopted |
| Design M2 | "Held" ignores the 3-point effect of interest | Four readings: held (at least 3), detectable below 3, failed, inconclusive; for P1, P2, P3 and per model; a sentence for each | Adopted |
| Design M3 | No positive control for the earlier PIT vintage | P2 "not tested" unless f18 shows memory of 2016; training-length contrast reported | Adopted |
| Design M4 | The lock starts too late; memory data read before it | Lock from the stamp; sigma for power from P_fict - P_shuf and the power line changes no test; CPU rows on set D only; hand-fix table frozen before them | Adopted |
| Design M5 | P3 can hardly fail | Power rule fixed now (sigma_0): "underpowered" if the 90% half-width is 3 or more; power stated; "size by public float" | Adopted (the review's first option) |
| Design M6 | A null is broader than what is measured | The "failed" sentence names GAAP as first reported, 4-bit, one wording, no headline or split-adjusted values; bfloat16 check of Llama-3.1-8B at the pilot (T-g, 0.07 GPU-hours) | Adopted |
| Design M7 | Outcomes speak about storage only | Before/after table with a seasonal random walk (descriptive); "answers es6h only in part" | Adopted |
| Design m1 / data 10 | "At least seven years" is wrong | "At least six and a half years" (first reports by July 2, 2017; Llama-3-8B April 2024) | Adopted (as the data review noted, the 180-day rule binds before the draft's "filed by Dec 31, 2017" clause, so that clause and M's are removed) |
| Design m2 / data 11 | Mistral-7B anchor is a Llama-2-7B stand-in; scorer repo path | Said where cited; repo and cluster paths given | Adopted |
| Design m3 | A depends on an unfixed pull date and mixes fiscal years | A redefined (start on or after Sep 24, 2024; 10-K by Nov 30, 2026) | Adopted (with data M6) |
| Design m4 | Example answers in windows can move d_F | 5.35 and -4.49 join every clash list unless in T; counted | Adopted |
| Design m5 | Tag and share-class exclusions remove well-known firms | Their float terciles reported per set | Adopted |
| Design m6 | T-d at 0.05 on single probabilities | Terminal on the mean signed lift difference (0.01), flag at 0.05 on single values; eight items | Adopted |
| Design m7 | CPU rows may give no exact-format answers; Small's memory | T-b' in-prompt end term; sizing from a timed 7B job, at least 96 GB for Small | Adopted |
| Design m8 | Time limits leave no room for slow loads | Fixed 15-minute allowance on every limit; pilot limits raised | Adopted (allowance rather than naming another node) |
| Design m9 | Holm and "none detected"; C2 failure | "None" uses plain 90% intervals (stated); C2 is a build check fixed before the stamp | Adopted |
| Design m10 | Pooled interval treats models as fixed | Per-item averaging carries the correlation; "these seven models" | Adopted |
| Design m11 | Non-XBRL EDGAR endpoints | Listed under the build, with the owner's words; open point 5 | Adopted |
| Design m12 | Scorer path | Repo path given | Adopted |
| Design m13 | Sector subgroup | SIC division added | Adopted |
| Design m14 | Price likely high overall | Noted; the pilot re-prices | Adopted |
| Data B1 | Mapping maps successor and unrelated firms; the list file uses later tickers | One evidence rule; first-filing refusal; frozen table; reader check of about 250 rows; planted cases; "mapping" reason; list-file check (open point 1) | Adopted |
| Data M1 | The truth may differ from the headline number in the window | Continuing-operations EPS in the clash list and a "discontinued" flag; sensitivity without split, restated, discontinued items; 30-item headline audit; "failed" sentence | Adopted |
| Data M2 | The format gate does not test the scored format | T-a counts the exact format; T-h format mass at least 0.5 (terminal) | Adopted, changed: no fallback wording, because rv37's fixed fallback failed in the same model |
| Data M3 | CPU dry run does not run the real code and is not sized | Real probe functions under a .cuda() shim, 4-bit NF4 on CPU, bfloat16 second load for 7-8B and PIT; timed 7B first; set D | Adopted, changed: no bfloat16 load for Nemo and Small (memory) |
| Data M4 | Guard needs sacct from the round's start | -S fixed at the first submission date, plus -X; earlier-day self-test | Adopted |
| Data M5 | Evidence only in the scratchpad | One tar.gz in the repo, backed up and cited before the stamp | Adopted (a step before the stamp; this revision may edit only this file) |
| Data M6 | A drops October and November year-ends | A redefined; make-up by fiscal-year-end month reported | Adopted, changed: Sep 24 (October 1 with the draft's one-week tolerance) |
| Data minor 1 | Span decode check fails for SentencePiece | Decode prompt plus span | Adopted |
| Data minor 2 | Regex flag set a priori | Decided on the CPU rows by T-c, frozen before the stamp | Adopted |
| Data minor 3 | Split flag misses ratios | Share-count ratio p/q with p, q up to 50 | Adopted |
| Data minor 4 | Mis-scaled values pass | Net income over diluted shares | Adopted, changed: excluded at a factor of 5 or more (a window on a wrong scale cannot hold the real value), flagged at 15% |
| Data minor 5 | Name rule pitfalls; R1.htm assumed | Leading "The", trailing "&", acronyms, FilingSummary.xml | Adopted |
| Data minor 6 | Float artefacts | Windows in whole cents | Adopted |
| Data minor 7 | Earlier-year memory | Covered by isolation and the peak contrast | Adopted (in design B1) |
| Data minor 8 | Float frames miss firms | dei:EntityPublicFloat per firm by accession | Adopted |
| Data minor 9 | Fictional-name check file | cik-lookup-data.txt, md5 recorded | Adopted |
| Data minor 10 | Lag ranges | Item 8 corrected from chk5.py | Adopted |
| Data minor 12 | Tie rule | More days inside the set's calendar year | Adopted |
| Data minor 13 | First public value is the release | Covered by the headline audit | Adopted |
| Data minor 14 | Request count | About 12,000 requests, 1.5-2 hours | Adopted |
| Data terms | S&P list ownership; licences | List never published; per-item release by CIK; licences stated | Adopted |

## The fourth revision (the build): what changed and why
Each change was decided on the real SEC pages or on the built windows, before any model output of an analysis item existed.

| Where | Change | Why |
|---|---|---|
| Firms, ticker to firm | Evidence graded (cover, search, cover in another set's year, search with other cover symbols); only one cover-evidence candidate, or one search-evidence candidate that is the current file's or another set's CIK, decides a row; every other row goes to the reader; five search candidates per row; a second pass adds the CIKs a ticker maps to by cover evidence in the other sets | The search lists firms that only mention a ticker (DIS 2014-2017: Fox, Skechers and others besides Disney) and missed Exxon Mobil for XOM in 2018-2022; share-class tickers (BF.B) give no search hits |
| Firms, predecessors | Found through the search and the other sets; no filing text is parsed | Disney (1001039) and Exxon Mobil (34088) were found this way |
| The number, split flag | A ratio within 4% of 1 is not a split | 50/49 is within 2% of 1.00, so every small restatement of a share count would have been flagged |
| Shuffled reference | Partner constraint on annual values only; a seeded assignment (a maximum matching, then a question used at most twice, then the nearest bin) instead of a permutation | Under "any period" no derangement exists (B: 17 of 17 items with EPS 0.56-1.00 and 24 of 60 with EPS 1.00-1.78 had no allowed partner) |
| Names | Cover report chosen past "Audit Information"; location tags with spaces or backslashes removed; hyphenated parts and apostrophes cased; small words lower case; the conformed name in force (submissions file) where a filing has no FilingSummary (one item: Salesforce, M); 81 hand fixes, among them "J C Penney" to "J. C. Penney" so the second example keeps its registered name | The real covers: 539 of 710 item names came from capitals; 6 covers had no name at first |
| Dry-run set D | Winnebago FY2013 and Thor FY2013 | "Two fiscal-2013 firm-years of firms in none of the three lists" |
| CPU jobs | The probe's own driver on CPU (stage "dry"); T-d on the first item's real rows; only fitz nodes | One row at a time costs a whole pass on a CPU; old nodes were too slow for bfloat16 |
| Headline audit | An extractor with printed contexts; the reader classifies | The fourth-quarter release reports the quarter and the year; an automatic headline is not reliable |
| Stage gates | Every GPU stage needs the stamp record (logs/rv40/stamp_rv40.txt); a batch needs the previous stage's gate file (read on the laptop, where T-d's truth is) and a verified backup line | No GPU job can start before the stamp; T-d needs the item table |

## Fresh read 3 and what the fifth revision changed
The fresh read 3 (session scratchpad dec8/read3_rv40.md, written Dec 8, 9:05 am ET, by a reader who had not seen the earlier reviews;
to be copied to notes/review3_rv40_dec8.md at the stamp) checked this file against the code and the built data. Verdict "blocking":
two blocking, three major and seventeen minor items. It found the SEC truths right (0 differences over all 1,369 items, re-derived
with its own code), every md5 equal to its file, the scoring and gate bars equal to the text, and no rule decided on analysis-item model
outputs. Every blocking and major item is applied below; the minor items are applied except where the table says why not. Each change
is also marked "Fifth revision" where it is made. No model output of an analysis item exists.

| Item | What the read found | What the fifth revision does | Decision |
|---|---|---|---|
| B1 | The builder broke a tie between two encodings of one fiscal year (YUM in B, NetApp in M) by Python's set order, which follows a random hash seed, so a rebuild gave other files about three times in four; the text's "same md5 on a re-run" was false | Tie broken by holding an original-report fact, then the earlier start; a tie check that fails the build; planted cases; three builds into empty folders under hash seeds 0, 7 and random give every built file the same md5; YUM (B, 4.04) and NetApp (M, 3.23) are now items; question files, md5 pins and the tokenizer check redone | Adopted, changed: the registered tie rule (days inside the set's year) stays the first key, and the original-report fact breaks only its ties, where the read put the fact first; on the built data both orders choose the same period for every firm-year (three firm-years have two candidate periods) |
| B2 | P3 as coded was the plain difference of mean lifts, with no cells and no denominator, not the registered net recall per tercile | Each tercile's R as registered (cells merged on its own A tercile, its own weights and denominator), the difference from one weighted sum so shared firms enter the interval; the power rule's half-width for this form; the loss cell merges when an A reference holds fewer than 10 losses; "size" and "noisy size" re-run | Adopted (the read's first option; the text already named this statistic) |
| M1 | No per_item block; keys nested where the list named flat ones; no profile, no size gradient per model, no P3 on unflagged items; parse_rate always 1.0; no mean P_real difference for T-g | per_item written; the key list rewritten to the nested form the code writes, with a self-test that fails on any missing path; profile, size per model and P3 on unflagged items computed; parse_rate is the NUMBER rule's share; the mean P_real difference in T-g | Adopted (keys: the list follows the code, the read's second option, because the nested intervals carry se and df too) |
| M2 | T-g's Spearman bar cannot give the evidence it was added for (0.22-0.74 already on D) | T-g reads the lift difference at the truth, bfloat16 minus 4-bit, over the 48 pilot items, with 90% intervals; pass inside (-3, +3), else a flag; the Spearman reported; planted cases in the reader's self-test | Adopted. Open point 6 (the load) still needs the coordinator's call before the stamp; this revision does not decide it |
| M3 | A is free of reported values but not of forecasts and guidance published in 2024, so the subtraction can hide memory | Said in A's design paragraph and in the P1 "failed" and P2 sentences; C1 names forecasts and guidance; a descriptive of A's raw lifts for September-to-November year-ends against the rest | Adopted |
| minor 1 | T-g's job name differs | The text uses submit_rv40.sh's "fin-rv40-bf16-l31b" | Adopted |
| minor 2, 3, 4 | Pass shape, T-f's candidates, the format-set context | Worded as the code does it | Adopted |
| minor 5 | P2 "failed" and "detectable" overlap | "And the two DiD are not both significant above zero" added to the text and the code | Adopted |
| minor 6 | Leak flag and positive control only past (ii) and (iii) | Computed whenever both vintages have B, M and A | Adopted |
| minor 7 | The neighbour scenario's shares | The built isolated shares | Adopted |
| minor 8 | No planted T-f or T-d terminal fault | Both planted in the reader's self-test | Adopted |
| minor 9 | Names with trailing punctuation are not in the changed-name list | The reader scans every final name (open point 8); a scan of the built names flags 25 | Adopted (for the reader) |
| minor 10 | Isolated B items lean to losses | Said in the design and the P1 sentence | Adopted |
| minor 11 | "not measured" for a budget drop | "not run (budget)" from a gate file | Adopted |
| minor 12 | probe_rv40.py and read_rv40.py only printed | Their md5s pinned in rv40_job.sbatch; every stand-in job of the dry run passed through the pins, but no planted wrong md5 tests the refusal itself yet | Adopted |
| minor 13 | A multi-model call checked job by job; PIT batches with one vintage | The whole call priced first; PIT batches need both pilot gates | Adopted |
| minor 14 | Stale text | A current status line; the built isolated shares; backup_rv40.sh's run; laptop-only files named | Adopted |
| minor 15 | NUMBER accepts "$-4.49" but not "-$4.49" | The text says so; the probe is not changed (the CPU rows ran on this probe) | Adopted, changed: wording, not code |
| minor 16 | Exclusions from gaps in SEC's XBRL API | The exclusion table gives that reason in plain words | Adopted |
| minor 17 | The request log cannot show the rate | The rate rests on the spacing code, as the run log says | Adopted |

## The fresh mapping reader, the coordinator's calls and what the sixth revision changed
The fresh reader of the mapping table and the names (open point 8; notes/run_rv40_mapping_reader.md, written Dec 8, 10:14 am ET, by a
reader who had not seen the builder's reasoning, from 4,380 SEC EDGAR requests of its own) read the 432 review rows of the mapping table
and the names of all 1,373 items. Its verdict: 31 changes, 4 mapping rows and 27 names. The coordinator decided open points 6 and 7 at
9:40 am ET and answered the reader's open items at 10:55 am ET. Every change below was decided on SEC pages or on technical grounds; no
model output of an analysis item exists.

| Item | What was found or decided | What the sixth revision does | Decision |
|---|---|---|---|
| Reader: B JEF | The 2015-12-31 list holds JEF, the ticker Leucadia National took in 2018 (it holds no LUK). Leucadia filed its FY2016 10-K on Feb 27, 2017; its 8-K of May 23, 2018 names JEF and "formerly known as Leucadia National Corporation" | Mapped to 96223; one more B item (0.34; not isolated; K_i 16) | Applied (coordinator's answer (a)) |
| Reader: B WYND | The same case: Wyndham Worldwide's FY2016 10-K was filed Feb 17, 2017; its 8-K of June 4, 2018 names WYND and the earlier name | Mapped to 1361658; its SEC pages pulled (above); one more B item (5.53; restated flag; not isolated; K_i 17) | Applied (coordinator's answer (a)) |
| Reader: DISCK in B and M | Discovery's own filings name DISCK (8-K of Dec 7, 2015; FY2021 cover) | The second ticker of DISCA's firm (one item per firm); no item changes, since DISCA's items are excluded by the data rules | Applied |
| Reader: B FTI and A DAY | Their reason texts named the wrong firms; the decisions were right | Reason texts corrected in mapping_decisions_rv40.tsv | Applied |
| Reader: 27 names | 16 faults of the code's name rule: a stray comma, an inverted name, four acronyms set in title case, and ten names that lost "Holdings" because the code's legal-word list held "Holdings Inc.", which the registered list does not; 9 conformed names that lost the firm's own spelling; 2 brand capitals | "Holdings Inc." removed from the code's list, so it matches the registered list; 17 hand fixes added (name_fixes_rv40.tsv); the names of all 1,373 earlier items now equal the reader's final names (0 differ) | Applied (coordinator's answer (d)) |
| Builder: a decision for a CIK outside the row's candidates | The builder stopped on such a decision: JEF's CIK had been refused by the automatic two-year search, and WYND and DISCK had no candidate | reader_candidate(): the builder checks the hard rules itself from the stored pages, and the decision must cite an EDGAR accession number unless the cover lists the ticker; five planted cases in its self-test | Applied (coordinator's answer (a): an explicit path for firms the reader names) |
| Coordinator (a) | The later-ticker sentence (Firms) sets no two-year limit, as the build already applied to WELL, BKNG and KDP | JEF and WYND map as above; Wyndham Worldwide's SEC data pulled at the registered rate | Recorded in Firms |
| Coordinator (b) | M APA: Apache traded as APA at the snapshot, but its XBRL file holds no 2021 diluted value, and APA Corp first filed after the snapshot | Stays excluded under the registered rules | Recorded in Firms |
| Coordinator (c) | A PARA: Paramount Global filed no A-year 10-K; its successor files under PSKY | Stays excluded | Recorded in Firms |
| Coordinator (d) | The reader's 27 name changes, and its stated judgement calls (word-like names written in capitals set in title case, as the rule says; Verisign; curly apostrophes taken from covers; bare names such as CA, Ball, Target, Gap and Pool; "V.F.") | Stand as the reader left them | Recorded |
| Open point 6 (the load) | T-g, even read on the lifts, measures one model on 48 items, and no rule can change the load after the stamp; the five 7-8B main models fit an A5000 unquantised (fresh read 3, M2) | The five load unquantised in bfloat16; Nemo and Small stay in 4-bit; T-g scores Llama-3.1-8B's 48 pilot items in its football probe's 4-bit load (job fin-rv40-tg-l31b) and reads bfloat16 minus 4-bit lift differences with 90% intervals; the probe's loads, the stage name tg in every job script, the reader, the stand-in and the dry run changed; the CPU rows on D re-run under both loads | Adopted (coordinator, Dec 8, 9:40 am ET) |
| Open point 7 (P2) | The PIT pair's instruction data was written after 2018 | P2 kept, with that caveat in Models and in P2's sentences (already there) | Adopted (coordinator, Dec 8, 9:40 am ET) |
| Open point 1 (the S&P list) | Its source is not recorded; a check needs a non-SEC download, which needs the owner's yes | What each answer does, written under open point 1 | Owner's yes before the stamp (Dec 8, 10:27 pm ET); checked 10:29-10:31 pm ET: byte-identical to fja05680/sp500 at commit a2430f2, 0 differences; source recorded, nothing else changed (open point 1, "Done") |
| Fresh read 3, minor 12 | No planted change tested the job's md5 pins of the probe and the reader | PIN_DIR (stand-in runs only); the dry run plants a one-line change in the probe and in the reader (each refused, exit 5, and named) and accepts the pinned files from another folder | Adopted |
| Price | The fifth revision priced 500 items of 60 rows per set, with the main models in 4-bit | Re-priced on the built rows with the new loads: 13.14 GPU-hours (9.68 without batch 3), or 15.81 if the bfloat16 rows run 1.5 times slower; inside 20 in both (Budget) | Adopted |
| rv38's GPU 16-bit result | Batched and one-at-a-time scoring differed on A5000 cards by amounts of the size of T-d's bar | Recorded under "What is already known"; T-d is unchanged | Recorded; not a decision of this revision |

## Fresh read 4 and what it changed
Fresh read 4 (session scratchpad dec8/read4_rv40.md, written Dec 8 from 11:43 am ET by a reader who had not seen the earlier reviews;
to be copied to notes/review4_rv40_dec8.md at the stamp) read the sixth revision's table, every part changed since fresh read 3, the
mapping reader's note and the code diff. It found no blocking item and two major items, both fixed here; its minor items are fixed in
the text where the table says so. Checked and found right: a rebuild into an empty folder under a fourth hash seed (4242) gives every
built file the same md5 as the sixth revision's three builds (the headline audit not re-run) and makes no request; every md5 in the
sixth revision's "files the stamp freezes" equals its file; the reader's 27 names and 4 mapping rows are in the built data (1,373 names
checked, 0 differ); the bfloat16 load is the same in the probe, the job scripts, the reader, the stand-in, the dry run, the price and the
guard's limits; each counted prediction can still fail; no rule was chosen from a number that judges memory. No model output of an
analysis item exists.

| Item | What the read found | What fresh read 4 does | Decision |
|---|---|---|---|
| Major 1 | P2's caveats (instruction data written after 2018; the after-cutoff subtraction may carry 2024 forecast knowledge) were missing from the "not tested" sentences, and "inconclusive" had no sentence | Both caveats in the "failed", "inconclusive" and "not tested" sentences ("held" and "detectable" already had them) | Adopted |
| Major 2 | T-d was terminal on a mean over eight items at the size of rv38's GPU noise, now with bfloat16 logits in five models; one noisy item could remove a model for good | Terminal only if the mean exceeds 0.01 and its 95% t interval excludes zero; otherwise a flag carried into that model's readings; read_rv40.py adb059baa7ae8b0a7ff36a03293e56c3, its pin in rv40_job.sbatch; two new self-test cases (one noisy item: a flag; the t quantiles) | Adopted; decided from technical numbers only, before any pilot output |
| Minor | T-g's first sentence still named the old bfloat16 job "fin-rv40-bf16-l31b" | Sentence rewritten | Adopted |
| Minor | The dry-run section still gave 4-bit as the main models' registered CPU load | Both revisions' loads stated | Adopted |
| Minor | The "neighbour" scenario text gave B's share as 157/441 | 157/443 added | Adopted |
| Minor | The memory estimate assumed bfloat16 logits without a check | Checked in the cluster's transformers 5.20.2 (Llama, Qwen2, Mistral, OLMo-2 keep the compute type); stated in Loading | Adopted |
| Minor | The code's legal-word list matches each word without its final point, and "L.P."/"LP", which the registered list does not name | Stated in the name rule; no item's cover name holds "L.P." or "LP" | Adopted |
| Minor | The two new B names (Leucadia National, Wyndham Worldwide) were not read by the mapping reader | Read here: each is the rule's output from its FY2016 cover ("LEUCADIA NATIONAL CORP", "WYNDHAM WORLDWIDE CORP") and the firm's own name then | No change |
| Minor | rv40_s.py's P2 reason labels ("PIT-4B shows no memory of 2021 EPS in its later vintage (ii)") lack the caveats | The paper uses this file's sentences, not the labels | No change (labels only; the analysis code is unchanged) |

## The precision change (Dec 8) and what it changed
The coordinator asked, before the stamp, for the scoring precision that rv38's fix adopted (notes/run_rv38_scoring_fix.md): logits and
log-probabilities in float32 for every model, bfloat16-loaded and 4-bit, with TF32 allowed, the arithmetic recorded in every output
record, the text, the price and T-d's note updated, the free dry run and the real-model CPU rows run again, and new md5s pinned. The
decision rests on rv38's technical scoring numbers only; no model output of an analysis item exists. The change list for the next
reader is in the session scratchpad, dec8/rv40_precision_changes.md.

| Where | Change | Why |
|---|---|---|
| Arithmetic, every load (probe_rv40.py) | float32_arithmetic(): every bfloat16 weight widened to float32 for its own product; every 4-bit layer dequantised to float32 (bnb_4bit_compute_dtype=float32; it was bfloat16 for Nemo and Small, and float16 or bfloat16 in the other 4-bit loads); the norms' weights cast to float32; the embeddings' output widened; TF32 on, on the card | rv38: only a float32 stream with float32 (TF32) products passed every batched-scoring check in bfloat16 models; a float32 output layer alone did not. A float32 copy of a 7-8B model (29-32 GB) does not fit an A5000, so the weights stay bfloat16 and are widened per product |
| Logits (score_pass) | Computed only at the positions read (logits_to_keep), no cache kept | Float32 logits of the longest pass would need 1.6-7.4 GB; neither choice changes a value (self-test: kept-position and whole-matrix scores agree to float32 rounding) |
| Checks (probe) | check_arithmetic() before any scoring: every module's output float32 on one scoring pass and one short greedy answer, every 4-bit layer in float32, TF32 on (card); a pass's or a greedy answer's logits not float32 refuse; exit 15 | So no job can score in another arithmetic without stopping |
| Records (probe, stand-in) | "arith" in every score line, greedy line, the checks file's info and its own-answer and padding records: "float32, TF32 products" (card) or "float32" (CPU) | The coordinator's instruction; the reader can refuse a record in another arithmetic |
| Read check T-e (read_rv40.py) | Refuses a record whose arithmetic is not the stage's registered one, or a folder with more than one; reader self-test 23 cases (20 before) | The record is only useful if it is checked |
| T-g (Pilot) | The tg job keeps the 4-bit NF4 weights and computes in float32 like every load | T-g then measures the 4-bit weights alone, which is the question for Mistral-Nemo and Mistral-Small; the football probes' float16 arithmetic is no longer matched |
| T-d (Pilot) | Note only: bar, interval clause and flags unchanged | The noise the clause was written for is mostly gone in float32 (rv38: 30-250 times below the bar) |
| CPU dry run (cpu_rows_rv40.sbatch, cpu_shim_rv40.py, probe) | The CPU-only departure (bfloat16 compute for a 4-bit CPU load registered with float16) removed; the probe refuses its variable | The CPU now computes in float32 too |
| Free dry run (dry_run_rv40.sh, arith_test_rv40.py new) | The arithmetic self-test on tiny models of all five architectures and a 4-bit tiny model; a planted bfloat16 record refused by the job's read check; the old CPU variable refused | Broken-on-purpose checks for the new code |
| Price (Budget) | Re-priced with rv38's measured slowdown (1.75; compute-bound 2.0; pessimistic and stress cases): 21.9-30.2 GPU-hours for the whole plan; inside 20 only through the registered cuts | rv38's measured times |
| Pins (rv40_job.sbatch) | PMD5 and RMD5 refilled | The probe and the reader changed |
| Stop rules | An arithmetic refusal (exit 15) is not retried; it is a fault in the code or its environment | The same code would refuse again; it happens right after the load, before any scoring |
| CPU 4-bit kernel (probe, self-test; found by the first CPU rows run) | Every 4-bit layer's switch to bitsandbytes' bfloat16-only CPU kernel turned off; the check refuses a layer allowed that kernel or repacked for it; a planted case in the self-test | In the first run the 4-bit loads' products were bfloat16 inside that kernel while every module output, and the label, said float32; the check could not see it (Run log) |

## Fresh read 5 and what it changed
Fresh read 5 (Dec 8, from 5:47 pm ET, by a reader who had not seen the change made) read the precision change's list
(dec8/rv40_precision_changes.md), the code diff of all eight rv40 files against the last commit, and this file's changes against its
committed version (md5 6aef31e0a4a27723df95a85e70318d99). Checked and found right:
- **Float32 in every model and load.** The 18 CPU rows' own records (laptop copy rerun/restore_dec7/rv40_dryrun_prec/) all carry the
  final probe fe6a938ad31c7c06350e9e8bcbfcd203 and the label "float32" in every record, with no module output in another type and no
  4-bit layer outside float32 or on the CPU bfloat16 kernel. Read in the cluster's own copies: PIT's model code computes its rotary
  tables in the type of the embedding's output (float32 after the widening) and calls the library's attention, so its card path is
  float32 too; transformers 5.20.2 makes its output layer honour the kept positions in all nine models (the CPU rows' shape check
  passed in every run).
- **Records and the read check.** The label is in every score line, greedy line, own-answer and padding record and the checks file;
  the job calls the read check with its stage, so a GPU stage accepts only "float32, TF32 products".
- **Price and guard.** The price script re-run on the laptop gives its stored output byte for byte, and its numbers match the Budget
  table. The guard (budget_rv40.py, unchanged, cap 20) read 0.000 used and 0.000 held at 5:59 pm ET.
- **Final code ran.** The dry-run log of job 14158062 and every CPU row carry the final md5s; the laptop and cluster copies of all
  thirteen rv40 code files were equal before this read. Nothing else changed: git shows only the seven listed files and the new
  self-test in the round's code, and every "unchanged" md5 in Code and data matches its file.
- **Fresh read 4's two changes** (P2's caveats in the "failed", "inconclusive" and "not tested" sentences; T-d's interval clause in
  read_rv40.py) read and found as described.

| Item | What the read found | What fresh read 5 does | Decision |
|---|---|---|---|
| Major 1 | The outcome sentences say "these seven open base models", and P1's "failed" sentence names Mistral-Small. At rv38's slowdown the budget rule is now expected to leave Mistral-Small out of batches 1-3 (and Mistral-Nemo in the pessimistic cases), so in the expected case those sentences would be false and could only change through an amendment after the stamp | One paragraph at the head of "What the paper says under each outcome": "seven" means the main models that ran B and A and passed their gates; each sentence gives the number that ran and names any model "not run (budget)" or "not measured". No code change: analysis/rv40_s.py already pools and runs Holm over the models that ran | Adopted |
| Major 2 | submit_rv40.sh excluded only fitz-01 and fitz-20. Every new GPU job of the project has excluded fitz-32 too since Dec 8 (one model staging took 649 s there in rv39; rv38's amendment). After the stamp the script could change only through an amendment | submit_rv40.sh excludes fitz-32 too (0709af6b46b2202c24f2bf77ef30660a); the dry run checks the full list (dry_run_rv40.sh c1c035733b215c9f12dd45f8d1d8fe79; on its own the old check would still have matched the longer list, so it now ends the list with "-c 4"; tested on the laptop: the old list now fails the check, the new one passes); Cards and jobs states it. Free dry run again: job 14159460, ALL PASS | Adopted; a scheduling choice that changes no value |
| Minor | greedy()'s refusal of non-float32 logits can never fire: transformers 5.20.2's generate casts each step's logits to float32 itself (generation/utils.py, line 3229). The arithmetic check's hooks on the greedy answer are the real guard | Stated here; no code change (the probe's md5 is pinned, and the guard that matters exists) | Noted |
| Minor | Stop rules say an exit 15 "happens right after the load, before any scoring". score_pass's and greedy's own refusals could in principle fire later, though not once the check has passed with the same code | Stated here | Noted |
| Minor | rv40_job.sbatch's new comment on the arithmetic sits inside its list of stages, between tg and b1 | Comment only; no change (the job file would need a new md5 and dry run for a comment) | Noted |
| Minor | The card's memory in float32 is untested: the longest pass's float32 activations, and a float32 copy of the output layer for each pass (about 2.1-2.7 GB in the Llamas, Qwen2.5 and the Mistral-Nemo and Mistral-Small heads), are new. Rough sums stay under the A5000's 24 GB, closest for Mistral-Small in 4-bit | The registered memory check and its fallback (passes of 20 rows) cover it; the pilot is the first evidence | Noted |
| Minor | The price's basis for the unquantised rows is still the measured 4-bit rate times 1.75; rv38 measured its slowdown on 4-bit models only, and widened bfloat16 products have never run on a card | The compute-bound and pessimistic cases bracket it, and the guard holds the cap whatever the rate; the pilot re-prices | Noted |

## Fresh read 6 and what it changed
Fresh read 6 (Dec 8, from 10:35 pm ET, by a reader new to this round, who read fresh read 4 only to know what changed after it; session scratchpad dec8/read5_rv40.md, the
file name the workflow gave it, to be copied to notes/review5_rv40_dec8.md at the stamp) read every change since fresh read 4: the
precision change, fresh read 5's two fixes, the S&P list check (notes/run_rv40_sp500_check.md) and the latest dry-run logs. No GPU was
used; one CPU job ran (the free dry run). Checked and found right:
- **md5s.** All 56 md5s checked equal their files on the laptop: the files Code and data freezes or cites (code, analysis, built
  files, logs, the SEC store, the membership files, the evidence file), the S&P check's download, outputs and scripts, and this file
  as it was before this read (6277dcfb7cbd7f9d0938c5122b40676d); the 13 question files
  equal MD5SUMS; the cluster's code/rv40/ and data/prompts_rv40/ equal the laptop's (10:41 pm ET); the job pins (probe, reader,
  questions, format sets) equal their files.
- **Float32 everywhere stated.** Every load goes through load_model(), which asks bnb_4bit_compute_dtype=float32 and then runs
  float32_arithmetic() and, in run(), check_arithmetic() before any scoring; the memory pass, the scoring passes, the greedy answers, the
  own-answer scoring (T-b, T-c), the padding check (T-d) and the T-g job all use that one model object. Every record carries "arith",
  and the job's read check refuses a record in another arithmetic for its stage. The 18 CPU rows' own records carry the final probe's
  md5 and "float32" in every record, with no module output in another type and no 4-bit layer outside float32 or on the CPU bfloat16
  kernel; four gate files read against the Run log's table agree.
- **The S&P comparison, re-done with separate code** (dec8/read6w/sp_recheck.py and sp_more.py, python3 -I): the download's git blob id
  computed here equals the listing's (656b033b...) and its md5 equals the build file's; the lists in force on Jan 1 of 2016, 2021 and
  2025 are the rows dated 2015-12-31, 2020-12-21 and 2024-12-23, with 502, 505 and 503 tickers, every one with exactly one mapping row
  and none extra; the firms with two tickers are the four (B), five (M) and three (A) the note names; no two tickers merge under the
  builder's normalisation. Against 26 membership facts from S&P's past announcements, as the reader knows them (no source was
  fetched; for example Tesla in from Dec 21, 2020 and Apartment Investment and Management out; Apollo, Workday and Lennox in and Qorvo,
  Amentum and Catalent out on Dec 23, 2024; the Sep 2020 and Sep 2024 changes; HPE, PayPal and Kraft Heinz in by the end of 2015), the
  file agrees 26 of 26. Thirty mapping rows drawn with a fixed seed (ten per set) each give, by the EDGAR name in the row, the firm
  that traded under the ticker then. This is a spot check of the compilation, not the 20-changes check, which stays undone.
- **Items and prices.** B 443, M 463 and A 467 items (157, 247 and 261 isolated) in the item table, the question files and the
  manifest; the S&P counts reconcile with them (B: 484 mapped rows less 4 second tickers less 37 exclusions is 443; M: 499 - 5 - 31 =
  463; A: 494 - 3 - 24 = 467). Rows 23,034, 25,314 and 25,827, and 2,637 for the pilot, as the price uses. The precision price script,
  re-run, gives its stored output byte for byte, and every number in Budget's table and guard lines matches it.
- **Each prediction can still fail.** The analysis's own scenarios, re-run with the budget cuts the re-price expects (Mistral-Small out,
  then Mistral-Nemo too, batch 3 not run): P1 still reads "failed" with no memory and "held" or "detectable" with it on six or five
  models, and "not tested" below four; P2 still reads "failed" in the leak scenario (dec8/read6w/budget_scen.out).
- **No rule chosen from numbers that judge memory.** The changes since fresh read 4 rest on rv38's technical numbers, the dry-run set
  D, the SEC and GitHub records, and scheduling; no model output of an analysis item exists.

| Item | What the read found | What fresh read 6 does | Decision |
|---|---|---|---|
| Major 1 | submit_rv40.sh excluded fitz-01, fitz-20 and fitz-32 but not fitz-31, which rv32 excluded, every GPU job of rv38 excludes, and the coordinator's rule for GPU jobs names. After the stamp the script could change only through an amendment | submit_rv40.sh excludes fitz-31 too (31b5987a8a96dc91bf1984480db4fb1f); the dry run checks the four-node list (dry_run_rv40.sh d1eeddc7ff37ffa808028a0d57d71e73; tested on the laptop: the old list fails the new check, the new list passes); Cards and jobs states it. Free dry run again with the final files (Code and data) | Adopted; a scheduling choice that changes no value |
| Minor | The status lines and "Before the stamp" still say the stamp waits on a price decision. The owner's decisions of Dec 8, 10:27 pm ET (RUN_STATE.md, item 4) are to check the list and then stamp and run the pilot; they raise no finance cap | Recorded under Before the stamp: the cap stays 20 and the registered cuts apply as written in Budget; nothing else changes | Recorded; the coordinator confirms |
| Minor | "Before the stamp" also asks for fresh reads 3 and 4 to be copied to notes/ (review3_rv40_dec8.md, review4_rv40_dec8.md) at the stamp, besides this read | Stated for the stamp step | Noted |
| Minor | The downloaded CSV sits in rerun/restore_dec7/rv40_sp500_check/ beside the folder compare/, which holds copies of the check's scripts, not in a folder of its own. The scripts ran from the scratchpad with python3 -I, so no code was loaded from that folder | No change (outside the registration and code) | Noted |
| Minor | In the analysis, a main model's M is marked "not run (budget)" only when its M data are missing; the pooled M (descriptive) is computed from whatever M data exist. With batch 3 not run no main model has M files, so nothing changes | No change | Noted |

## Open points for the coordinator (before the stamp)
1. **The S&P list file's source** is not recorded on disk, and the file names firms by later tickers (item 16). The coordinator records
   where it came from (it sits in the owner's trade-forever project). An independent check of membership needs a public list of index
   changes, which is not SEC data and so lies outside the data rule of this design step; the coordinator decides whether to check 20
   changes per snapshot against such a list (stop the build for a decision if more than 2 of 20 disagree), or to state the file's
   unrecorded source as a limit. Counts alone (502, 505, 503 members) cannot catch a wrong member.
   **Traced Dec 8, 2026, 2:15-2:20 am ET (exact files only; nothing downloaded): the source is not recorded anywhere we can read.**
   - The Dec 7 notes and scripts give only the path: notes/design_dec7_finance_earnings.md (line 80), the Dec 7 check's table
     (notes/review_check_design_dec7_finance_earnings.md, line 36), and the two step-3 scripts (scratchpad step3/check_earn/sp_counts.py
     and step3/check_fin/sp_counts.py), which take the file's path as an argument and print counts. dec8/scripts/sp_map_check.py (now in
     data/rv40/sec_sample_dec8.tar.gz) does the same.
   - In the trade-forever project, the one script that names the file, research/r03_download_sp500.py, only reads it (to fetch prices for
     every ticker ever listed); it does not download it. Its README.md and research/LEDGER.md do not mention the file. Its data/ folder is
     git-ignored (.gitignore "data/*"), so no commit records it. Both files carry no download origin (macOS "where from" metadata empty,
     no quarantine flag) and were created on disk Nov 12, 2026, 12:10 am ET.
   - Content: 2,720 lists, one per change date, from 1996-01-02 to 2026-08-18 (columns date and tickers; the last list has 503 tickers),
     and ticker_start_end.csv (ticker, start_date, end_date). This layout looks like that of the public GitHub repository fja05680/sp500
     ("S&P 500 Historical Components & Changes" and "sp500_ticker_start_end.csv"); that is an inference from the layout, from memory,
     and was NOT checked, because a check needs a new download from a non-SEC source, which needs the owner's yes first.
   - Re-checked Dec 8, about 5:57 am ET (exact files): both md5s as above; created on disk Nov 12, 2026, 12:10 am ET, no download
     origin; the trade-forever history holds one commit that adds the reading script (Nov 12, 2026) and names no source.
   - So: the provenance stays "unverified". The independent check of 20 changes per snapshot is not done (same reason). Until the owner
     decides, the paper states the list's source as unverified, and item 16's later-ticker rows are handled by the mapping rule.
   **Sixth revision: what each answer of the owner does.** On Dec 8 the coordinator asked the owner for one non-SEC download: the file
   "S&P 500 Historical Components & Changes (Updated).csv" (5.53 MB, MIT licence) from the public GitHub repository fja05680/sp500. There
   is no answer yet. Until the owner approves the check, the list's source stays "unverified".
   - **Yes, before the stamp:** that one file is downloaded once (no login, nothing else from the site); its commit and md5 are recorded,
     and it is kept outside the built data. Its lists in force on 2015-12-31, 2020-12-21 and 2024-12-23 are compared ticker by ticker
     with ours. If all three are identical, the source is recorded as that public compilation at that commit, and nothing else changes.
     If any ticker differs, every difference is listed, and the stamp waits for the coordinator's decision; no list, row or item changes
     without a dated decision written here. Either way the check shows where our file most likely came from, not that the compilation
     is right: the 20-changes check against S&P's own announcements is still not done, and the paper calls the lists a public
     compilation.
   - **Yes, after the stamp:** the same comparison is run and reported as a descriptive note. It changes nothing; a difference can
     change the data only through a dated, time-stamped amendment (Stop rules).
   - **No:** nothing is downloaded and nothing in the build changes. The stamp goes ahead with the source stated as unverified, and the
     paper says that the membership lists come from a file of S&P 500 historical components whose source was not recorded, that each
     listed ticker was traced to the firm that filed under it by the evidence rule (Firms), and that the lists themselves were not
     checked against S&P's announcements.
   **Done (the owner's yes before the stamp, Dec 8, 2026, 10:27 pm ET; checked 10:29-10:31 pm ET; notes/run_rv40_sp500_check.md).**
   - **The download.** Once, no login, from the repository's default branch (master):
     https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv, at
     10:29:48 pm ET (2026-12-09 03:29:48 UTC). The branch head was commit a2430f2af0c79ddf0748e91de11bdeb1616ab5a7 (Sep 7, 2026, "2026-09-07
     update", the latest commit that touched the file) both before and after the download (GitHub API). 5,530,907 bytes; md5
     16979a5cebe42c4d3e3e0cced0f9d532; its git blob id 656b033be9418db272f1903f4f8e79a2a8664e6a equals that commit's tree entry for the
     file. Besides it, only API metadata was read (the repository record, the branch, the root listing, the file's commit list). Kept
     outside the built data, in rerun/restore_dec7/rv40_sp500_check/ (git-ignored), and backed up to
     gdrive-new:backups/parser-rescue/2026-12-08/rv40/sp500_check/ (rclone check: 22 files, 0 differences).
   - **Result: identical.** The download is byte-identical to our membership file (same md5 and sha256), so all 2,720 dated lists agree.
     The lists in force on 2015-12-31, 2020-12-21 and 2024-12-23, and on Jan 1 of 2016, 2021 and 2025 (the builder's rule), are equal
     ticker by ticker: 502, 505 and 503 tickers, 0 differences, no duplicate or blank entry. Every listed ticker has exactly one row in
     mapping_rv40.tsv, and no row is extra. Share classes are unchanged: BF.B and BRK.B are in all three lists, and two tickers of one
     firm map to one firm in the built table (B: FOX/FOXA, DISCA/DISCK, NWS/NWSA, GOOG/GOOGL; M: the same plus UA/UAA; A: FOX/FOXA,
     NWS/NWSA, GOOG/GOOGL). The builder's ticker normalisation merges no two listed tickers. Four broken-on-purpose copies (a share-class
     respelling, a dropped ticker, an added ticker, and a new dated list inside M's Jan-1 window) were each caught. The file beside it,
     ticker_start_end.csv, has the same git blob id as the repository's sp500_ticker_start_end.csv
     (3ed3b0e8d9e6e63730c153ee1f13ddaf6ed281bb, read from the listing; that file was not downloaded).
   - **Consequence, as "Yes, before the stamp" says:** the source is recorded as the public compilation fja05680/sp500 (MIT licence) at
     commit a2430f2af0c79ddf0748e91de11bdeb1616ab5a7, and nothing else changes. No list, row, item, name, code file or md5 changed, so
     there is no rebuild, dry run, tokenizer check, re-price or new md5 pin; the membership md5 the builder pins is the download's md5.
     The check shows where our file came from, not that the compilation is right: the 20-changes check against S&P's own announcements
     is still not done, and the paper calls the lists a public compilation. Item 16's later tickers stay as they are; the mapping rule
     already traces each one to the firm that filed under it.
2. **The mapping review** (about 250 rows, every route, not only the unmapped tickers) is the largest manual-looking step; it is
   rule-bound, done by a fresh reader, and frozen before any model output.
3. **The OLMo-2 corpus count** (infini-gram) would give a direct exposure measure for one model; it is not in this round because it
   calls a service outside SEC data. The coordinator may add it as a descriptive item before the stamp.
4. **The 1.5 prompt-length factor** in the price is a guess from character counts; the pilot replaces it.
5. **EDGAR endpoints beyond the XBRL JSON files** (submissions JSON, filing pages, full-text search, cik-lookup-data.txt,
   earnings-release exhibits): the owner's words, "SEC EDGAR pulls", cover them; the coordinator records this reading in the run log
   before the build, since this design step itself was limited to the XBRL JSON files.
6. **4-bit against bfloat16 (third revision; a flag, not a gate).** On the dry-run questions the rank agreement of a window's 18-20
   candidates between the two loads is moderate: median Spearman 0.22 (Qwen2.5-7B) to 0.74 (OLMo-2-7B) in the main models, all below
   T-g's 0.8 bar (Run log). Windows of values one cent apart have close scores, so small changes reorder them; this does not show that
   P(true) moves. T-g at the pilot (Llama-3.1-8B, 48 items) is the registered evidence. The coordinator decides before the stamp whether
   that is enough, or whether the five 7-8B main models should run unquantised in bfloat16 (they fit an A5000; Nemo and Small do not),
   at the cost of comparability with their football probes, which ran in 4-bit. **Fifth revision (fresh read 3, M2):** T-g now reads
   the lifts at the truth (Pilot), so it can pass or flag on what matters; under the old Spearman bar it would almost surely have
   flagged. It still cannot change the load: after the stamp no rule lets the load change. So the coordinator decides this point before
   the stamp, knowing T-g only measures how far the load moves the lifts on 48 items of one model. If the null must be robust to loading,
   the cheaper course the read names is to run the five 7-8B main models in bfloat16; that is a change to the Models table, the job
   code's loads, the CPU-row evidence (bfloat16 already passes every terminal check on D for these five, Run log) and the price. Not
   decided here.
   **Decided (coordinator, Dec 8, 9:40 am ET; applied by the sixth revision):** the five 7-8B main models load unquantised in bfloat16;
   Mistral-Nemo and Mistral-Small stay in 4-bit; the pilot's load check (T-g) measures the lift differences between the two loads with
   an interval, not rank agreement, by scoring Llama-3.1-8B's pilot items in its football probe's 4-bit load. Done: the Models table and
   its Loading paragraph, T-g (Pilot), the probe's loads, the stage tg in every job script, the reader, the stand-in and the dry run, the
   real-model CPU rows on D under both loads with the final probe (Run log, fourth entry), and the price (Budget).
7. **The PIT pair's instruction data** was written after 2018 (Models, "The PIT pair"); P2's sentences state it. The coordinator may
   instead drop P2; this revision keeps it because both instruction-tuned vintages pass every technical check unquantised and P2 is the
   round's only remedy test (reviewer fT11, W5).
   **Decided (coordinator, Dec 8, 9:40 am ET):** P2 is kept, with the instruction-tuned PIT pair and the caveat stated in Models ("The
   PIT pair") and in P2's sentences.
8. **The fresh reader of the mapping table and the names (fourth revision).** The build step wrote provisional decisions for the 96
   rows the rule leaves to the reader (mapping_decisions_rv40.tsv: 66 accepted, 30 excluded, each with its evidence; merger facts are
   given from general knowledge, not checked against EDGAR) and an 81-line hand-fix table for names (name_fixes_rv40.tsv). The
   registered fresh reader still checks every non-trivial row (432 rows marked "review" in mapping_rv40.tsv: B 349, M 63, A 20) and
   every changed name (names_changed_rv40.tsv). If the reader changes any row or name, the build and make_rv40_prompts.py are re-run
   (free, offline from the stored pages; a decision for a CIK whose facts are not stored needs one more small SEC pull with
   --decisions), the question-list md5 in rv40_job.sbatch and cpu_rows_rv40.sbatch is refilled and the tokenizer check is run again
   before the stamp (the frozen format sets do not depend on the questions); the CPU rows on D do not change (no D name is in the fix
   table, and D's questions are built apart from the mapping). **Fifth revision:** the rebuild for fresh read 3's B1 is done (Run log),
   so the reader reads the rebuilt tables: names_changed_rv40.tsv now also holds "Yum Brands" (B; its 2016 cover reads "YUM BRANDS INC",
   while its M and A covers give "Yum! Brands") and "NetApp" (M). The reader also scans every final name, not only the changed ones,
   for trailing punctuation, slashes or words still in capitals (fresh read 3, minor 9). A scan of the built names flags 25: 3 with
   trailing punctuation (Hewlett Packard Enterprise's raw cover name "Hewlett Packard Enterprise Co," in B, unchanged by the rule; "V.F."
   in B and M, a hand fix) and 22 with words in capitals outside the acronym list (session scratchpad dec8/fix3/names_scan_rv40.tsv, md5
   984632db9745a2d8cb5b2d14e3a965e4, made by dec8/fix3/counts_names.py from the built item table).
   **Done (sixth revision):** the reader's 4 mapping changes and 27 name changes are applied with the coordinator's answers (table "The
   fresh mapping reader, the coordinator's calls and what the sixth revision changed"); the data were rebuilt three times into empty
   folders with identical md5s; make_rv40_prompts.py was re-run, QMD5SUMS refilled in rv40_job.sbatch and cpu_rows_rv40.sbatch, and the
   tokenizer check re-run (Run log, fourth entry). The mapping table and the hand-fix table carry their final md5s (Code and data).

## Before the stamp (what remains)
Fresh read 6 (Dec 8, from 10:35 pm ET): done; its one major item (fitz-31) is fixed and the free dry run passes again (job 14163766).
The price decision: the owner's decisions of Dec 8, 10:27 pm ET (RUN_STATE.md, item 4) are to check the S&P list, then stamp this
round and run its pilot; they raise no finance cap. So the cap stays 20 GPU-hours and the registered cuts apply as written (Budget,
"What goes first"), which needs no change here; the coordinator confirms this reading. What remains: the OpenTimestamps stamp, the
copy of the fresh reads to notes/ (dec8/read3_rv40.md, dec8/read4_rv40.md and this read's dec8/read5_rv40.md as review3_rv40_dec8.md,
review4_rv40_dec8.md and review5_rv40_dec8.md), and the stamp record logs/rv40/stamp_rv40.txt on the cluster.

Open point 1 (Dec 8, 10:29-10:31 pm ET): done. The list file is the public compilation fja05680/sp500 at commit a2430f2, byte for byte,
and nothing in the build changes (open point 1, "Done"). What remains before the stamp: the price decision below (accepting the
registered cuts needs no change; a higher cap needs the owner), then the OpenTimestamps stamp, the copy of the fresh reads to notes/, and
the stamp record logs/rv40/stamp_rv40.txt on the cluster.

Precision change (Dec 8): every load now computes in float32 (table "The precision change (Dec 8) and what it changed"). The free dry
run and the real-model CPU rows on D were run again with the final code, and the round was re-priced (Budget). The items below still
remain. Two more are added:
- **A fresh read of this change.** The change list for that reader is in the session scratchpad, dec8/rv40_precision_changes.md.
- **A decision on the price.** At rv38's measured slowdown the whole plan costs about 21.9 GPU-hours, so the registered cuts apply:
  Mistral-Small leaves batches 1-3, and at a slowdown of 2.0 batch 3 is not run either. The options are to accept the cuts (no
  change), to raise the cap to about 22-27 GPU-hours (the owner's decision), or to score the candidates from each prompt's cache
  (Best possible and the gap; the coordinator's decision, which needs its own dry run and read).

Fresh read 5 (Dec 8): the fresh read of the precision change is done, and its two major items are fixed (table "Fresh read 5 and what
it changed"; free dry run job 14159460, ALL PASS). It also read fresh read 4's two changes and found them as described. What remains
before the stamp: the owner's answer on open point 1; the price decision above (accepting the registered cuts needs no change; a
higher cap changes budget_rv40.py's cap and this file's Budget, and the cache path needs its own registration text, dry run and read);
then the OpenTimestamps stamp, the copy of the fresh reads to notes/, and the stamp record logs/rv40/stamp_rv40.txt on the cluster.

Fresh read 4: the fresh read of the sixth revision is done and its two major items are fixed (table "Fresh read 4 and what it
changed"). What remains before the stamp: the owner's answer on open point 1 (what each answer does is written there); a look by the
coordinator at fresh read 4's two changes (P2's sentences; T-d's interval clause), which no second reader has checked; then the
OpenTimestamps stamp, the copy of the fresh reads to notes/ (review3_rv40_dec8.md, review4_rv40_dec8.md), and the stamp record
logs/rv40/stamp_rv40.txt on the cluster.

Sixth revision: open point 8 is done, and open points 6 and 7 are decided and applied (table "The fresh mapping reader, the coordinator's
calls and what the sixth revision changed"). What remains before the stamp: the owner's answer on open point 1 (what each answer does is
written there); a fresh read of this revision's changes (that table, the code changes and the rebuilt files); any fixes it asks for;
then the OpenTimestamps stamp and the stamp record logs/rv40/stamp_rv40.txt on the cluster.

Fifth revision: the short fresh read (old step 6) is done (fresh read 3) and its blocking and major items are applied (table above; Run
log, third entry). What remains before the stamp: the fresh reader of the mapping table and the names (open point 8, on the rebuilt
tables), and the coordinator's calls on open points 1, 6 and 7. Then the stamp and the stamp record.

Fourth revision: steps 1, 2, 4 and 5 of the list below are done (Run log, "Dry-run log", second entry; Code and data); what remains:
- **The fresh reader** of the mapping table and of every changed name (old step 3; open point 8), then, if anything changes, the
  rebuild and the tokenizer check again, and the table and hand-fix md5s frozen in this file.
- **The coordinator's calls:** open point 1 (the S&P list's source stays unverified; a check against a public list of index changes
  needs a new download from a non-SEC source, so the owner's yes first), open point 5 (the coordinator's note in RUN_STATE.md, "FINANCE (rv40)", item (1),
  reads the non-XBRL SEC pages as SEC EDGAR, covered by the owner's approval; the build read only such pages), open point 6 (4-bit against bfloat16 for the 7-8B main models) and open point 7 (keep or drop P2).
- **A short fresh read** of this file's new parts against the code and the built data (old step 6), then any fixes, then the
  OpenTimestamps stamp and the stamp record logs/rv40/stamp_rv40.txt on the cluster (submit_rv40.sh refuses every GPU stage without it).

The old list (third revision), kept for the record:
1. **Code:** build_rv40_data.py, make_rv40_prompts.py, tokcheck_rv40.py, probe_rv40.py (from rv37_forms.py, with the in-context end
   term, the format token sets and the regex setting), cpu_shim_rv40.py and its job, rv40_job.sbatch, submit_rv40.sh, budget_rv40.py,
   read_rv40.py, stub_rv40.py, dry_run_rv40.sh, backup_rv40.sh, analysis/rv40_s.py. **Done.**
2. **Data build** on the laptop (about 12,000 SEC requests, at most 3 per second, the approved contact, nice -n 10), with every data
   check and broken-on-purpose case above; the headline audit; the evidence tar.gz into the repo and to Drive, verified. **Done**
   (13,760 requests; the audit's classification waits for the reader).
3. **Fresh reader** of the mapping table (about 250 rows) and of every changed name; then the hand-fix table and the mapping table get
   their md5s. Open points 1 and 5 settled by the coordinator. **Open** (above).
4. **Free dry run:** tokenizer checks for all nine tokenizers (cluster CPU); the real-model CPU rows for all nine models on set D,
   through probe_rv40.py's own functions in each model's registered load (a timed 7B job first; then the others with limits set from
   it); the stand-in job; the guard's self-test; the analysis's known answers and all nine scenarios. **Done** (every model passes every terminal check under its registered load on the registered D).
5. **md5s:** every "(dry run)" line above filled; the dry-run outputs backed up to Drive and verified. **Done** (the raw store and the dry-run archive on Drive, both verified).
6. **A short fresh read** of this file's new parts, then any fixes, then the OpenTimestamps stamp. **Open** (above).

## Verdict
**Ready for build.** Both reviews' blocking items (the nearby-year bias of the after-cutoff subtraction, fixed with a stated change;
the ticker-to-firm mapping) and all thirteen major items (three with a stated change) are fixed in the design, and every minor item is
adopted (one with a stated change). No GPU-hour is used before the stamp, and nothing in the design waits on the owner. The stamp waits on the six steps above, two of which need the
coordinator's call: the S&P list check (open point 1) and recording that "SEC EDGAR pulls" covers the non-XBRL EDGAR pages the build
reads (open point 5).

**Third revision (Dec 8, after the real-model check on CPU): feasible.** Every main model and both instruction-tuned PIT vintages pass
every technical check under the corrected T-b' and T-c (Run log); the PIT base pair cannot be probed and has left the round. The stamp
still waits on the steps above, and on the coordinator's calls on open points 6 and 7.

**Fourth revision (Dec 8, the build and the free dry run): built and dry-run passed.** The SEC data set is built from 13,760 SEC
requests (B 440, M 462, A 467 items; 157, 246 and 261 isolated) and backed up; every data check, every broken-on-purpose case, the
tokenizer checks of all nine tokenizers on every row, the stand-in job's 62 checks, the guard's and the reader's self-tests, the
analysis's known answers and nine scenarios pass; and on the registered D every model passes every terminal check under its
registered load through the final probe on CPU. 0 GPU-hours used. Not stamped. Before the stamp: the fresh reader of the mapping table
and the names (open point 8; the reader decisions and hand fixes are provisional), the coordinator's calls on open points 1, 6 and 7,
and the short fresh read of the new parts (Before the stamp).

**Fifth revision (Dec 8, fresh read 3 applied): built again, dry-run passed again, not stamped.** Both blocking items are fixed: the
builder now chooses the same period in every run (three builds under different hash seeds give identical files; YUM and NetApp join B
and M), and P3 is computed as registered. The three major items are fixed: the analysis writes every registered key, including the
per-item block (a self-test checks it); T-g reads the lifts at the truth; and the after-cutoff set's exposure to 2024 forecasts and
guidance is stated where it matters, with a descriptive check. The tokenizer check, the free dry run (66 checks), the builder's
self-test (54 cases), the reader's self-test and the analysis's known answers and nine scenarios pass on the rebuilt files. 0 GPU-hours
used. The stamp still waits on the fresh reader of the mapping table and the names (open point 8) and on the coordinator's calls on open
points 1, 6 and 7 (Before the stamp).

**Sixth revision (Dec 8, the fresh mapping reader and the coordinator's calls applied): ready for a fresh read; not stamped.** The
reader's 4 mapping changes and 27 name changes are applied, with a builder path for firms the reader names; the data were rebuilt three
times with identical files (B 443, M 463, A 467 items; 157, 247 and 261 isolated). The five 7-8B main models now load unquantised in
bfloat16, Mistral-Nemo and Mistral-Small stay in 4-bit, and T-g measures the lift difference between the two loads on Llama-3.1-8B.
P2 is kept. The tokenizer check (all nine tokenizers, every row), the free dry run (71 checks, including the new md5-pin refusals), the
builder's self-test (66 cases), the reader's self-test (18 cases), the analysis's known answers and nine scenarios, and the real-model
CPU rows on D with the final probe pass; every model passes every terminal check under its registered load. The round is re-priced at 13.14 GPU-hours (15.81 if the bfloat16 rows run 1.5 times slower), inside the cap of
20. 0 GPU-hours used. The stamp waits on the owner's answer on open point 1 and on a fresh read of this revision.

**Fresh read 4 (Dec 8, from 11:43 am ET): not ready to stamp until the owner answers open point 1; otherwise ready.** No blocking
item. Two major items are fixed: P2's outcome sentences now carry both caveats in every outcome, and T-d stops a model only for a
shift the eight items share. The rebuild is deterministic (a fourth hash seed gives the same files), every frozen md5 equals its file,
the bfloat16 load is applied the same way everywhere, each counted prediction can still fail, and no rule was chosen from a number that
judges memory. The reader's self-test (20 cases), the analysis's known answers and nine scenarios, and the free dry run (job 14153333,
71 checks) pass. 0 GPU-hours used.

**Precision change (Dec 8, from 3:49 pm ET): precision adopted; not stamped.** Every load of every model now computes in float32, with
TF32 products on the card, as rv38's fix does. The weights stay as stored, the logits are computed only where they are read, and every
output record states its arithmetic, which the read check enforces. Three things checked the code before any GPU use. The arithmetic
self-test on tiny models of all five architectures passes 36 of 36 cases, and the widened models equal float32 copies exactly. The free
dry run (78 checks) passes. On the dry-run set D every model passes every terminal check under its registered load on the CPU (17 of 18
runs; the other is PIT-4B-FT-202412's 4-bit load, terminal on window mass as in the sixth revision), and the generated and
teacher-forced scores of the same numbers now agree to 6e-05. The first CPU run found that bitsandbytes' CPU kernel for 4-bit layers
computes in bfloat16 whatever compute type is asked; the probe now switches that kernel off, and the check refuses it (Run log). The
re-price at rv38's measured slowdown is about 21.9 GPU-hours for the whole plan, so the round stays inside 20 only through its
registered cuts (Budget). 0 GPU-hours used. The stamp now also waits on a fresh read of this change and a decision on the price (Before
the stamp).

**Fresh read 5 (Dec 8, from 5:47 pm ET): ready to stamp except the owner's answer.** A reader new to the change found every model and
load computing in float32 as stated, every record carrying its arithmetic, the price reproducing exactly and the round inside 20
GPU-hours through its registered cuts. Its two major items are fixed: the outcome sentences now cover a model the budget rule leaves
out, and the submit script now excludes fitz-32 as every new GPU job does. The free dry run passes again with the final files (job
14159460, 78 checks). 0 GPU-hours used. The owner's answer should cover open point 1 and the price: accept the registered cuts (no
change; Mistral-Small likely leaves batches 1-3) or raise the cap to about 22-27 GPU-hours.

**Open point 1 (Dec 8, from 10:29 pm ET): source verified; nothing else changed; not stamped.** The build's S&P membership file is
byte-identical to the public compilation fja05680/sp500 at commit a2430f2 (md5 16979a5cebe42c4d3e3e0cced0f9d532), so the three
snapshots match ticker by ticker (0 differences). No item, code file or md5 changed. 0 GPU-hours used. The stamp now waits on the price
decision (Before the stamp); this step did not stamp.

**Fresh read 6 (Dec 8, from 10:35 pm ET): ready to stamp.** A reader new to the round checked every change since fresh read 4. Every
md5 equals its file, on the laptop and on the cluster. Every load computes in float32 as stated, and every record says so. The S&P
lists, re-checked with separate code and against 26 known index changes, are right where checked. The item sets, the rows and the
price agree, each counted prediction can still fail under the expected budget cuts, and no rule rests on a number that judges memory.
Its one major item is fixed: the submit script now also excludes fitz-31. The free dry run passes again (job 14163766, 78 checks). The
cap stays 20 GPU-hours with the registered cuts. 0 GPU-hours used.
