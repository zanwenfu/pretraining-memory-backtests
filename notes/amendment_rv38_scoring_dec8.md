# Amendment to round rv38: scoring forms T and SR in float32, and what goes with it (Dec 8, 2026)

Written Tue Dec 8, 2026, from about 4:20 pm ET, under the registration's amendment rule. Registration:
notes/predictions_rv38_answerform.md (time-stamped 9:27:02 am ET Dec 8; md5 1c44e15ac0a2ac98fcd5f2ca561e983c, unchanged; stamp record in
notes/stamps_dec7.md). Pilot: notes/run_rv38_pilot.md. Scoring fix: notes/run_rv38_scoring_fix.md. Fresh read of the fix:
notes/review_rv38_scoring_fix_dec8.md (1 blocking, 6 major, 11 minor items; each is answered below and in the table at the end).
Revised from about 5:45 pm ET after this amendment's own fresh read, notes/review_rv38_amend_dec8.md (0 blocking, 3 major, 11 minor;
the major items are fixed in sections 2.4 and 2.8 and in the code, the minor items as section 6 says).
Anonymous: it names none of the authors, their institution or their machines.

**Status: final text, time-stamped with OpenTimestamps as it stands** (proof beside this file; its time and md5 are recorded in
notes/stamps_dec7.md, because a stamped file cannot hold its own). Its free dry run is section 7. The stamp comes before the rescore of
the pilot's T and SR tasks, so that no fact of the rescore is seen before it.

**The rule this uses** (registration, Pilot, "Amendment rule after the stamp"): "If the pilot shows a design fault that the dry run
could not catch (...), the coordinator writes a dated amendment, checks it with a free dry run, and time-stamps it before batch 1,
listing every pilot fact seen. Only format-level facts may have been seen: well-formed shares, candidate mass, losses, times,
consistency and the reproduction checks, never 2019-20 accuracy or the probability of the true value. No margin, reading rule or
expectation may change in an amendment."

**What does not change.** No margin, reading rule, expectation, test, cell, Holm family, adjustment, model, revision, weight file,
adapter, training setting, prompt, test match, candidate, cut point of a candidate, batch shape, decoding setting, seed, card model,
release rule or cut order changes. The pilot's 14 adapters are kept (a change to the scorer alone does not touch an adapter;
registration, Pilot). Forms L and W are scored exactly as registered.

## 1. Why this is an amendment and not a code-fault fix (fresh read, B1)
- **The fault.** The pilot's batched-scoring checks failed for form SR in all four models and for form T in Qwen2.5-7B (worst single
  value 2.47 against the limit of 0.25; notes/run_rv38_pilot.md). The cause is the card's 16-bit arithmetic: on the GPU the 4-bit
  weights are multiplied in float16 (Llama-3-8B, Qwen2.5-7B) or bfloat16 (OLMo-2-7B, Mistral-Nemo), and any two ways of computing the
  same line then round differently. No code fault was found. The free dry run ran on CPUs in float32, where the three scoring paths
  agreed within 1e-4, so it could not show this. That is "a design fault that the dry run could not catch".
- **Three things the registration fixes change.**
  1. Forms T and SR are scored in float32 arithmetic (section 2.1). This overrides each model's stored COMPUTE_DTYPE (registration,
     Training: Mistral-Nemo and OLMo-2-7B bfloat16; Llama-3-8B and Qwen2.5-7B float16, "as rv32 ran them") for those two scorers only.
  2. Form SR's scorer runs alone in every model (section 2.2). The registration's only trigger for that layout is a pilot task that
     stops for lack of card memory, and none did.
  3. "Every new run, form L included, is scored by `form_probs.py`" (registration, Candidates) no longer holds: every new run from
     the rescore on is scored by `form_probs_a1.py`, which scores T and SR differently from L and W.
- **So the route is this amendment,** not "Explained (d)". The fix note's sentence that the step "changed no registered ... setting"
  was corrected in place (notes/run_rv38_scoring_fix.md, "What this step was allowed to change"), with its two wrong numbers (fresh
  read, minor 10: the pilot's per-model worst three-readings spreads were 0.32-0.58, and keeping every seed needs 2.8-4.1 GPU-hours
  more than 32, not "about 3-4").

## 2. The changes

### 2.1 Forms T and SR scored in float32 with TF32 products (item 1)
- **What.** For forms T and SR the model is loaded with every module that is not 4-bit (embeddings, norms, output head, and so the
  stream between layers, the attention and the logits) in float32; the 4-bit NF4 weights are multiplied in float32
  (`bnb_4bit_compute_dtype=float32`); and TF32 tensor-core products are on (float32 inputs rounded to a 10-bit mantissa, float32 sums
  and results). This overrides COMPUTE_DTYPE for the T and SR scorers only. Forms L and W, the check tasks and the answers keep the
  registered load with TF32 off. The scorer refuses to score T or SR unless the loaded model is in that state (`check_float32`).
- **The code.** `rerun/rv38/form_probs_a1.py`, md5 **c944aa0a83fd9476c94d46bc81dd0ba1**, the same file that scored the confirmation
  below. It is not changed by this amendment, so the confirmation's evidence and its rows (section 2.7) stay valid for it.
- **The evidence** (notes/run_rv38_scoring_fix.md; logs and gate files in rerun/restore_dec7/rv38_scorefix/):
  - The test bench reproduced the pilot's saved rows exactly (largest difference 0.0) with the registered load, so it scores as the
    pilot did.
  - Five variants were tried on the saved pilot adapters. The head alone in float32 left Qwen2.5-7B's T at 2.45. A float32 stream with
    16-bit products passed in Qwen2.5-7B but failed form SR in OLMo-2-7B (three readings 0.176) and Mistral-Nemo (one at a time
    0.266, three readings 0.198).
    Pure float32 was exact to about 1e-4 but about 2.8 times as slow on SR. Float32 with TF32 products passed everything.
  - The confirmation (four GPU jobs, 14153237-14153240, one A5000 each) scored every model's saved T and SR adapters with
    `form_probs_a1.py`, and the registered reader's own gate code passed every batched-scoring gate in all four models
    (scorefix_rv38/gates_confirm_all4.json, "all_pass": true): one at a time against batched at most 0.036 (limit 0.25); flips 0;
    mean change of the true value's probability at most 0.00033 (limit 0.01; printed only as a difference); full pass at most 0.022
    (limit 0.25); a score line's three readings at most 0.022 (limit 0.05). Form W through the new file equalled the pilot's saved W
    rows exactly (0.0 on 10 prompts, every model).
- **Two statements of the fix note, made precise** (fresh read, minors 2 and 3). TF32 gives every path the same rounding of its
  inputs, but the kernel and the order of summing still depend on the batch's shape, which is why Llama-3-8B and OLMo-2-7B show
  differences of 0.01-0.04 between paths. "A float32 stream fixes the float16 models" was tested on Qwen2.5-7B only, not on
  Llama-3-8B. (The file's own docstring keeps its first wording, so that its md5 stays the confirmation's.)
- **Exact zeros** (minor 1). SR's three-readings spread is exactly 0.0 in Qwen2.5-7B and Mistral-Nemo at the confirmation, and
  0.011-0.022 in the other two. Most likely the three batches have the same shape there, so TF32 picks the same kernels and the score
  line's values are bit-identical. The check does read three batches: the same gate code gave Qwen2.5-7B's pilot rows 0.414.
- **The records** (minor 4). Every probability file's .meta from now on carries a line `arithmetic`, copied from the scorer's own
  log line "SCORING ARITHMETIC ...": "float32 with TF32 products (version a1: forms T and SR)" for T and SR, "as registered" for L and W.
  The record's `settings` line keeps the model's registered settings, as before; `code_md5` names the scorer.
- **The forms now differ in arithmetic.** T and SR are float32; L and W are 16-bit. D(ST - T) compares two float32 forms and D(W - L)
  two 16-bit forms, so neither mixes. D(SR - L), Test 1's counted comparison, its E3 and D(SRg - L) do mix (section 2.4).

### 2.2 Form SR's scorer runs alone, decided in advance (item 2)
- **What.** In all four models, form SR's scorer runs alone on the card, then the two answer processes at once (`SLOTS 1`), as
  Mistral-Nemo already does in every form. This changes no value: the same code scores the same rows, and the answers are the same
  programs. Form T keeps the scorer and two answer processes at once in Llama-3-8B, Qwen2.5-7B and OLMo-2-7B.
- **Its basis, stated as it is** (fresh read, M5). No pilot task stopped for lack of memory (the card's peak was 22,088 MiB, OLMo-2-7B
  SR). The move rests on estimates made before any such run: the pilot task's card maximum by nvidia-smi (sampled once a minute), minus
  the pilot scorer's allocated peak, plus the float32 scorer's allocated peak at the confirmation. They give 26,982 MiB (Llama-3-8B),
  24,803 (Qwen2.5-7B, only 239 over) and 30,659 (OLMo-2-7B) against the A5000's 24,564. The three-process SR layout with the float32
  scorer was never tried. It is a choice made in advance, which changes no value.
- **Form T's margin, and the fallback fixed now** (minor 8). Form T's estimated card totals with three processes are 20,479-21,239 MiB,
  about 3.3 GB below the card's size. If a rescore T task stops for lack of card memory, that is the registered "code fault found at
  the pilot": the coordinator writes "<tag> T" to logs/rv38/alone_rv38.txt (the a2 job then runs that run's scorer alone, before the
  answers), records it in the run log, and resubmits that one task by hand with the same export line and limit, after the guard; it
  costs about 0.1 GPU-hour more. The same file serves every later batch. The job refuses a malformed file (dry run, section 7).
  The registration's route also asks for the dry run to be repeated and both recorded (second fresh read, minor 6). A fallback writes
  only that file and changes no code, and the dry run of record (section 7) already runs the a2 job with an alone file ("o7i T") and
  with a malformed one. That run counts as the repetition; the run log records the file, the time and the resubmitted task.

### 2.3 Checks at batch time that T and SR were scored by the fixed scorer (item 3; fresh read, M1)
- **The readers.** `read_rv38_a2.py` (pilot and batches) refuses, as a fault, any probability file whose record does not name the
  scorer and arithmetic its stage and form need, or whose scorer log lacks the matching line:
  - forms T and SR, at the pilot rescore and every batch: `code/rv38/form_probs_a1.py`, md5 c944aa0a..., arithmetic "float32 with TF32
    products (version a1: forms T and SR)", and that line in the scorer's log;
  - forms L and W at the batches: `form_probs_a1.py`, "as registered", and that line in the log;
  - forms L and W at the pilot: that, or the first pilot's `form_probs.py` (md5 41e449d528eff87352e858afeaf93a75) with no arithmetic
    line, which is how the first pilot scored them.
- **The job.** `rv38_job_a2.sbatch` reads the scorer's "SCORING ARITHMETIC" line after every scoring and fails the task ("FAILED
  (scoring arithmetic)", no finished marker) if it is not the one the form needs.
- **The old scripts refuse to run.** The registered `rv38_job.sbatch` (33d0e992f241a81da61bae535b11b3c1) and `submit_rv38.sh`
  (3d65b692457fd78b9a5522c858a36e56), and the fix's `rv38_job_a1.sbatch` (4ae0bc70cc08c81683067bad5db61554) and `submit_rv38_a1.sh`
  (e336bc2fbfd5b83057b1632710ceeec5), were moved unchanged on the cluster to code/rv38/retired_20261208/ at 4:19:18 pm ET Dec 8 (with
  a README there). Each checks a pin list (PINNED_MD5.txt or PINNED_MD5_a1.txt) that names their old paths, so each now refuses before
  any model call (dry run, section 7). The new pin list, PINNED_MD5_a2.txt, does not list them. The laptop copies in rerun/rv38/ stay
  as they were (they are the registered record).
- **check_float32 broken on purpose** (dry run, CPU, a tiny random model through bitsandbytes' CPU backend; `f32check_rv38_a2.py`):
  the T and SR loads give float32 embeddings, head and norm weights (minor 7: the norms are checked here, not in the scorer, so that its
  md5 stays the confirmation's), 4-bit products in float32 and TF32 on; the L and W loads give the registered state; and the check
  refuses the registered load with TF32 on, the float32 load with TF32 off, the float32 load with its head cast to bfloat16, the
  float32 load with one 4-bit layer computing in bfloat16, and a float32 arithmetic asked for on a non-4-bit load.

### 2.4 The arithmetic mix in Test 1: measured, and a rule fixed now (item 4; fresh read, M2; second fresh read, MJ1 and MJ2)
- **The question.** Test 1's counted comparison is D(SR - L) = [RPS(L, 2019-20) - RPS(SR, 2019-20)] - [RPS(L, 2025-26) - RPS(SR, 2025-26)]. Form SR is now
  float32 and form L 16-bit. Write s_y for the change that scoring L in float32 would make to L's mean RPS in season y. The D the
  analysis gives then differs from the D with L in float32 by s_25 - s_19. It cancels only if the two seasons' changes agree. The fix
  note's "it cancels" was not measured; and it need not hold exactly, because the same small shift of probability moves RPS by an
  amount that depends on each season's results (more draws in 2025-26).
- **What the adjustments already cover** (MJ1 (d)). Adjustment 2 subtracts the controls' D and E3 from the knowing value, so an
  arithmetic shift that is the same in the knowing models and in the controls cancels there; a shift that shows in a control's own D
  can also fire the placebo (adjustment 1). Neither covers a season asymmetry of L's arithmetic that is specific to the knowing models,
  for example because their 2019-20 forecasts are sharper. The exact change below measures it.
- **The measurement (larith).** For each model, its seed-42 form-L adapter (rv32's for Llama-3-8B and Qwen2.5-7B, which are the
  reused label runs; the pilot's for OLMo-2-7B and Mistral-Nemo, which batch 1 reuses) is scored in float32 with TF32 products on the
  pilot's first 40 prompts of all four tests, by form L's own registered path (one candidate at a time), with `form_probs_a1`'s
  functions imported (`larith_rv38_a2.py`, one A5000 per model, job `larith_rv38_a2.sbatch`, name pr-rv38-larith, limit 0:20:00). The
  16-bit rows are the pilot's own (the check tasks' form-L rows for Llama-3-8B and Qwen2.5-7B, the pilot's form-L rows for the other
  two). The same job reloads the registered 16-bit model and scores 10 prompts of two tests, which must equal the saved rows exactly;
  if they do not, it scores all four tests in 16-bit on that node and those rows are used. About **0.19 GPU-hours** (0.23 if the
  16-bit rows must be scored again; `price_a2_rv38.py`), held at 1.33 (4 x 0:20:00) while it waits or runs.
- **When it runs** (second fresh read, MJ2). Nothing in batch 1 depends on it, and at cap 32 its 0.19 GPU-hours can decide whether
  form T's seed 44 is cut (2.8). So the order depends on the cap in force, which `submit_rv38_a2.sh` reads from logs/rv38/cap_rv38.txt
  and enforces:
  - **cap 36** (the owner's yes recorded in RUN_STATE.md and written to the cap file before the pilot's release command runs): larith
    runs beside the rescore, before batch 1, and batch 1 waits for it, so the release rule counts it;
  - **cap 32, the default while no answer is recorded:** larith runs only after batch 3 has ended (a batch-3 line in the jobs file and
    no pr-rv38- job listed by squeue), and only if the guard then allows its four tasks. Batch 1 does not wait for it. Nothing is lost
    by the later order, because only the after-analysis step below uses its rows.
  - If it cannot run, the paper states the arithmetic mix as a known asymmetry and a descriptive limitation, with the pilot's noise
    numbers (the first fresh read's M2, option (b)), and gives no exact change.
- **Before the analysis: descriptive numbers only** (MJ1 (b)). `larith_read_rv38_a2.py` without `--after-analysis` reads only the two
  sets of log-probabilities, never a prompt file, an answer or a true value (checked in the dry run; the GPU driver reads only the
  prompts' text and fixture ids, as the scorer does). Per test it gives the mean total-variation distance between the two arithmetics,
  its season difference, the signed mean shifts of the cumulative probabilities (home; home + draw), and an envelope
  b_y = 100 x sum_k (|mean shift_k| + 2 x sd_k / sqrt(40)) + 50 x sum_k mean(dF_ik^2), with B = b_19 + b_25 over 21.34 for
  orientation. The envelope rests on an assumption that is not proven: that the part of each shift that is not the season's mean is
  unrelated to the outcome. Rounding sees the forecast (a candidate's probability moves by p_c x (d_c - sum_j p_j d_j), where d_c is
  the rounding change of its log-probability), and in a knowing model the 2019-20 forecast tracks the true result. So B is "an
  approximate envelope under the stated assumption", never "at most" or "up to", and no rule reads it.
- **The rule, fixed now, before any of these rows exists** (MJ1 (a) and (c)).
  - After batch 3 and the registered analysis, the same script with `--after-analysis analysis/rv38_s.json` (it refuses before that
    file exists) gives the exact change that the mix makes to D_n(SR - L) on the 40 + 40 pilot matches, using their true results,
    with a 95% interval from the per-match terms (Welch t over the two seasons' 40 terms). Each cell's change is divided by its own
    full-recall scale F from analysis/rv38_s.json. The cells are the pooled cell (the two knowing models' per-match terms averaged,
    over F_pool, as the registration pools), Llama-3-8B, Mistral-Nemo and both controls.
  - A cell whose interval lies within +-0.02 of its own full recall is "within +-0.02". If every readable cell is, the paper says that
    scoring L in float32 instead would move D_n by less than 0.02 of full recall on these matches. Otherwise the paper gives the
    interval of each cell that is not within, beside that cell and in the limitations.
  - **Either way, Test 1 is read exactly as registered.** An amendment cannot change a reading rule, and this one does not. The rule
    decides only what the paper says. The true results enter only after the counted analysis, through a rule fixed now, so nothing
    can be tuned to them.
  - Reported beside it, against the reach of each change's interval (its larger end in size): each Test 1 cell's distance from its
    reading thresholds (its point from 0 and 0.05, its 95% ends from 0, its 90% upper end from 0.15); each control's distance from the
    placebo's thresholds (its point from 0.10 of its own F in size, its 95% ends from 0); and, where adjustment 2 was applied, the
    distance of D_k - D_c from 0 and of (E3_k - E3_c) - (D_k - D_c)/2 from 0, with the mix's change of each (E3 moves by the
    names-shown change minus the names-hidden change). The paper names any threshold that lies closer than the change's reach.
  - The paper also says that this covers seed 42's form-L adapters and 40 + 40 matches only.
- **What to expect, plainly.** The envelope is likely far wider than the real change, because its first term takes the worst case
  |F - O| = 1. On the dry run's stand-in rows (random shifts of up to 0.02 in log-probability) it was 0.0227 of 21.34 for the pooled
  cell, while the exact change on the same 40 + 40 stand-in matches, against scenario (b)'s analysis, was -0.0012 to +0.0014 of each
  cell's own full recall, with every 95% interval inside +-0.007 (dry run of record, the LARITH lines). So with shifts of that size
  the "within +-0.02" branch is informative, as the second fresh read estimated.

### 2.5 Rescore time limits, retries and node exclusions (item 5; fresh read, M4)
- **Limits.** Form SR's rescore tasks get new limits, set the way the registration restates every batch limit: the task's estimated
  time if it must compute its own one-at-a-time rows (the slower case, section 2.7) x 1.3, plus 0:10:00 for staging, rounded up to the
  minute. Form T keeps the registered pilot limits. Estimates: `price_a2_rv38.py` (first pilot logs, the confirmation's timing files,
  sacct elapsed times).

  | Task | Estimate if it computes its check rows | If it reuses them | Limit (was) | Room left in the slower case |
  |---|---|---|---|---|
  | Llama-3-8B SR | 1,362 s | 327 s | 0:40:00 (0:30:00) | 1,038 s |
  | Qwen2.5-7B SR | 1,272 s | 322 s | 0:38:00 (0:30:00) | 1,008 s |
  | OLMo-2-7B SR | 1,434 s | 340 s | 0:42:00 (0:30:00) | 1,086 s |
  | Mistral-Nemo SR | 1,972 s | 438 s | 0:53:00 (0:40:00) | 1,208 s |
  | T, each model | 257-331 s | 162-196 s | 0:30:00 (Mistral-Nemo 0:40:00), unchanged | over 1,400 s |

  A staging as slow as the 649 s seen once in rv39 (notes/run_rv39_g0.md) fits in every row. The job refuses a limit above these.
  Held at submission: 5.05 GPU-hours for the 8 rescore tasks, and 1.33 for the 4 larith tasks when larith runs (2.4); the guard says
  FITS for each (section 7).
- **Retry.** A rescore task that times out is a technical failure (registered retry rule). It is resubmitted by hand once, at the same
  limit (the limit above already holds 1.3 times the slower estimate plus staging), with the node it timed out on added to the full
  exclusion list on the command line (`--exclude` on the command line replaces the script's own list, so the full list is given:
  compsci-cluster-fitz-[01,20,31,32] plus that node). A second failure makes the task missing, as registered.
- **Nodes.** Every GPU job of this round from now on (rescore, larith, batches) excludes compsci-cluster-fitz-01 (newer NVIDIA driver),
  fitz-20 (10-minute model loads) and fitz-31 (rv32's exclusion), as registered, and now also **fitz-32**, where one model staging took
  649 s (rv39). A scheduling choice that changes no value.

### 2.6 If the regenerated T answers differ from the first ones (item 6; fresh read, M6)
- The rescore writes form T's answers again (same code, adapter, seed, decoding and card model), because form T's float32 scorer now
  shares the card with the two answer processes and that layout must be tested before batch 1. Form SR's answers are kept.
- **Rule, fixed now:** after the rescore, the 8 new T answer files are compared byte for byte, and answer by answer (raw text equal or
  not, nothing else read), with the 8 moved-aside first files. Both sets are kept. A difference is recorded in the run log as an
  environment fact, with the count of answers that differ per file; it is not a fault unless a registered format gate fails on the
  new files. The new files are the pilot's T answers from then on.

### 2.7 Reusing the confirmation's one-at-a-time rows (item 7; fresh read, M3)
- **Why.** The pilot's batched-scoring gate compares the batched rows with one-at-a-time rows of the same adapter and prompts. Computing
  the one-at-a-time rows is most of the rescore's time (SR about 470-760 s per test). The confirmation already computed them with the
  same scorer file, adapters, prompts and card model (scorefix_rv38/confirm/<model>/probs_check/one_{T,SR}_s42__{test_all19,
  test_all25_mask}.json; Drive backup rv38_scorefix_dec8_20261208_152909.tar.gz, md5 b9884d2ae3f5bdf44eeb76300ae47a27).
- **The four conditions, all checked by the job itself before it skips its own one-at-a-time scoring** (`read_rv38_a2.py reuse-one`):
  1. the job's scorer and the confirmation's are `form_probs_a1.py` at md5 c944aa0a..., and the confirmation's log for that model
     (pr-rv38-fixconf-14153237 Llama-3-8B, -14153238 Qwen2.5-7B, -14153239 OLMo-2-7B, -14153240 Mistral-Nemo) names it and ended with
     exit 0;
  2. the adapter's md5 equals the pilot's recorded md5 (notes/run_rv38_pilot.md, Adapter md5s), and every new probability record of
     the task names it;
  3. **the rescore's own batched rows equal the confirmation's exactly, on all four tests** (every fixture, lead and value);
  4. the confirmation's one-at-a-time files are complete, in order and finite on both check tests.
  If all four hold, the two files are copied in, each with a provenance record (.reuse: source, its md5, the confirmation job, the
  scorer and adapter md5s, the count of identical values). If any fails, the job computes the rows itself, as registered; the limits
  in 2.5 hold that case. A retry after a technical failure keeps an earlier attempt's copies only if both equal their sources.
- **The pilot reader re-checks** every reused file against its source and the batched rows against the confirmation's, and reports a
  fault if either differs. It also reports, for every rescored T and SR run, on how many of the four tests its rows equal the
  confirmation's (minor 6; report only).
- **Form T too.** The same rule applies to form T's one-at-a-time rows (about 85-155 s per model at a1), a small extension of the
  fresh read's proposal.
- **Saving:** about **1.41 GPU-hours** (1.28 for SR, 0.13 for T): the rescore takes about 0.59 GPU-hours if every task reuses, 2.00
  if none does.
- **What the gate shows in each branch** (second fresh read, minor 2). When all four conditions hold, the rescore's one-at-a-time
  against batched gate repeats the confirmation's known pass (worst 0.036); the new evidence in that branch is the exact equality of
  the batched rows and the full-pass rows computed again. The gate can fail only in a task that computes its own one-at-a-time rows.
  The run log says which branch each task took, and does not present the reuse branch's gate as a fresh test.

### 2.8 Re-price: the cap of 32 against 36, and what each cut costs (item 8; fresh read, M3)
- **Used so far:** rv38 5.593 GPU-hours (sacct, checked by the fresh read at 3:43 pm ET: pilot 3.365, fix tests and confirmation 2.228);
  football 13.547 of 80 (rv37 6.881, rv39 1.073), with the earnings stage's 20 held.
- **Before batch 1:** the rescore (0.59 with reuse, 2.00 without), plus larith (0.19; 0.23 at worst) only at cap 36 (2.4). At cap 32,
  the default: **about 6.19 used** with reuse (5.593 + 0.592), 7.59 without. At cap 36: about 6.37 with reuse, 7.78 without
  (price_a2_rv38.json, rescore_hours, larith_hours, used_before_b1).
- **The batches**, re-priced by the registered machinery (read_rv38.py's re-price on copies of the pilot's logs with only the T and SR
  scorer loops scaled, and budget_rv38.py's release rule; with every ratio 1 it gives the registered 24.90 RELEASE ALL, checked):
  - measured: the a1 scorer's speed against the 16-bit one on the same card (T x1.47-1.75); form SR alone at the a1 scorer's measured
    speed against the pilot's shared-card loops (x1.42-1.61): B1 6.97, B2 8.19, B3 8.19; seed 44's batch held at 13.08 (W 2.72, T
    2.77);
  - cautious: form SR's same-card ratio (x1.45-1.61) applied to the pilot's slower shared-card loops: B1 7.04, B2 8.26, B3 8.26; held
    13.17.
  (The fix note's measured forecast, 6.62 / 7.84 / 7.84, scaled the SR loops differently; this amendment scales the pilot's own loops,
  including the first one, which carries the scorer's warm-up, as the registered re-price will do on the rescore's logs.)
- **Release rule before batch 1** (`price_a2_rv38.py`; the binding answer is the registered re-price on the rescore's own logs):

  | Forecast, use before batch 1 | Cap 32 | Cap 36 |
  |---|---|---|
  | measured, with reuse (6.37) | RELEASE WITHOUT W SEED 44, 31.89 | RELEASE ALL, 34.61 |
  | measured, without reuse (7.78) | RELEASE WITHOUT W AND T SEED 44, 30.53 | RELEASE WITHOUT W SEED 44, 33.30 |
  | cautious, with reuse (6.37) | RELEASE WITHOUT W AND T SEED 44, 29.35 | RELEASE ALL, 34.83 |
  | cautious, without reuse (7.78) | RELEASE WITHOUT W AND T SEED 44, 30.76 | RELEASE WITHOUT W SEED 44, 33.52 |

  The table counts larith before batch 1, as at cap 36. At cap 32, T's seed 44 survives only if the use before batch 1 is at most 6.48
  (measured) or 6.26 (cautious); RELEASE ALL is out of reach (it would need at most 3.76). At cap 36, RELEASE ALL needs at most 7.76
  (measured) or 7.54 (cautious) (price_a2_rv38.json, "largest use before batch 1 that still gives"). The larith measurement's 0.19
  matters only at that edge: with larith deferred (cap 32), the use with reuse is 6.19, so both forecasts give RELEASE WITHOUT W SEED 44
  (0.07 to spare in the cautious one); without reuse (7.59) both give RELEASE WITHOUT W AND T SEED 44.
- **The release waits for the round's jobs** (second fresh read, MJ3). The guard counts a job that squeue still lists at its full time
  limit. A release computed while larith (1.33 held) or a rescore retry waits would read about 5.593 + 0.592 + 1.33 = 7.52 used, not
  6.37, and at cap 32 that cuts T's seed 44 in both forecasts. So `budget_rv38_a2.py --release` refuses (exit 3) while squeue lists
  any pr-rv38- job (the CPU dry runs, pr-rv38stub-, do not count) and when squeue cannot be read. The dry run breaks both on purpose
  (section 7).
- **What each cut costs** (`power_cut_rv38_a2.py`, power_rv38.py's functions, the dry run's measured widths):
  - **Test 1: nothing.** Forms L and SR are never cut.
  - **Seed 44 of form T** leaves T with 2 seeds against SR's 3. Test 2's pooled D(ST - T): its error grows by 3.3% (0.0435 to 0.0450
    of full recall at the planning width); "reaches" at 0.15 falls from 0.80 to 0.77, at 0.10 from 0.38 to 0.35; the 90% half-width
    grows from 0.075 to 0.078. NG(T) (Test 2's second part): its error grows by 6.5% (22% if all its variance were seed variance); at
    the grid totals' measured width its 90% upper end at no effect moves from 0.024 to 0.026 (0.030), and at rv32's wider names-gain
    width the chance of "bounded" at no effect falls from 0.92 to 0.89 (0.80).
  - **Seed 44 of form T, one more effect** (second fresh read, MJ2). With no memory but a small names-hidden artifact of 0.02 of full
    recall in form T, at the grid totals' width, NG(T) reads "bounded" with chance 0.745 with three seeds and 0.772 without seed 44
    (0.821 if all its variance were seed variance; power_cut_rv38_a2.json, test2_NG_T). Test 2's prediction needs NG(T) "bounded" in
    both knowing models, so the cut tilts Test 2 slightly toward "held".
  - **Seed 44 of form W:** the words question's pooled D(W - L) error grows by 3.3% ("reaches" at 0.15: 0.80 to 0.77). NG(W) cannot
    be read in Llama-3-8B and Mistral-Nemo anyway (section 2.9).
- **How a raised cap would be applied.** The guard is now `budget_rv38_a2.py`: budget_rv38.py imported unchanged (md5 checked), with
  the cap read from logs/rv38/cap_rv38.txt. With no file the cap is 32. The coordinator writes the file, one line
  "36<TAB><date and time ET><TAB><the owner's words>", only after the owner's yes is recorded in RUN_STATE.md; any other content is
  refused. Football at 36: 6.881 + 1.073 + 36 + 20 = 63.95 of 80.
- **The owner's question, in three parts** (second fresh read, MJ2). (1) Keep 32 and take the registered cuts the re-price gives
  (W's seed 44, and T's seed 44 if the rescore's measured times need it), or raise rv38 to 36 to keep every seed (both forecasts then
  release all, with reuse). (2) At 32, run larith after batch 3 if the guard then allows it (the default fixed in 2.4: it can never
  cost a seed, but it may not fit, and then the paper states the mix as a descriptive limitation), or before batch 1 (it may then cost
  T's seed 44 in the cautious forecast). (3) For the record: cutting T's seed 44 tilts NG(T) slightly toward "bounded" (0.745 to
  0.772, above). At 36 the order hardly matters: larith runs before batch 1.

### 2.9 Form W: the registered consequence, recorded before batch 1 (minor 11)
Form W's names-hidden candidate mass was under 0.5 in Llama-3-8B (0.363 on 2019-20) and Mistral-Nemo (0.255 and 0.295). This amendment
does not touch form W. As registered ("A form that cannot be read"): in those two models NG(W) and E3 for W cannot be read, D(W - L)
reads as usual, and adjustment 2 for W uses both controls (Qwen2.5-7B 0.650 and 0.704, OLMo-2-7B 0.976 and 0.980 pass). This
sentence is the run-log record the registration asks for before batch 1. No W reading rule changes.
In full (second fresh read, minor 8): NG(W) and E3(W) cannot be read in either knowing model, so the pooled E3_k for W cannot be read
either. Adjustment 2 then reads any W "reaches" as "reaches, not confirmed by names hidden", so the words question can answer only "no"
or "mixed", never "yes" (registration, The words question). Before batch 1, one stand-in scenario of rv38_s.py with exactly this drop
list (Llama-3-8B W names hidden 2019-20; Mistral-Nemo W names hidden in both seasons) is run on the cluster's CPU (free) and its words
reading recorded in the run log.

### 2.10 Smaller items
- **Evidence the rescore could overwrite** (minor 5). `submit_rv38_a2.sh pilot-rescore` also refuses while any first scorer log
  (probs/{T,SR}_s42.log, probs_check/{one,full}_{T,SR}.log), any T or SR probability record, or any of form T's answer records is in
  place, so the first scoring is moved aside whole, never written over.
- **The gate filter** (minor 9). The confirmation's gate tool dropped answer and record faults by text, which is right on a tree with
  no answers. The binding read is the registered reader's version a2 on the rescored pilot tree, which drops nothing.
- **Exclusions on the larith job** and the batches: as 2.5.

## 3. Every pilot fact seen before this amendment
All of these are format-level or technical. No 2019-20 accuracy and no level of a true value's probability was seen.
- **The pilot** (notes/run_rv38_pilot.md): the jobs' times, nodes and GPU-hours; reproduction 8 of 8 in all four models; the reuse
  checks (0.00e+00; 2.1e-7 and 2.9e-7); the training anchor (0.0017, 0.0029); all losses; 40 of 40 well-formed first lines everywhere;
  every candidate mass (names shown and hidden, including form W's failures above); form SR's grid masses and result-line masses;
  every batched-scoring check value in the pilot note's table, with the mean change of the true value's probability printed only as a
  difference (0.0016-0.0109); consistency c (0.970-0.998); scorer and card memory; the Mistral-Nemo tokenizer warnings; the re-price
  (24.90, RELEASE ALL by budget); the read-only noise diagnostic (path differences, total-variation distances between paths, spreads).
- **The answer distributions on the first 40 matches** (pilot note's table): the written mixes of results, totals and scores, the
  truth's mixes on those 40 matches, agreement with each run's own likeliest value, the report-only flags. The pilot reader's output
  file (logs/rv38/pilot_read_rv38.out) also holds each run's accuracy on the first 40 matches of **2025-26** (after the cutoff; the
  kind of number batch 1's agreement check uses). While checking what that file holds, this step printed five of them (0.425, 0.175,
  0.4, 0.05, 0.475). None was used for any choice here. They are not named by run here, so that the file is not opened again. Plainly
  (second fresh read, minor 1): 2025-26 sampled accuracy is not on the amendment rule's list of format-level facts. It is an output of
  the registered pilot reader, which withholds only 2019-20 accuracy, so seeing it was unavoidable under this registration; it is
  recorded here as a deviation from the rule's letter.
- **The scoring fix** (notes/run_rv38_scoring_fix.md): the variant tests' path differences and times; the confirmation's gate values
  (above), masses (T 0.956-0.998; SR 0.896-0.997; result lines 0.957-0.999; median grid mass 0.943-0.999), the true value's mean
  probability change as a difference only (at most 0.00033), timings and memory; form W's equality; the what-if re-prices.
- **This step** ran no GPU job. It read the first pilot's logs and scoring-check logs for times (section 2.5) and wrote code.

## 4. The order from here (nothing below was started when this text was final)
1. Two fresh reads of the fix and of this amendment (notes/review_rv38_scoring_fix_dec8.md; notes/review_rv38_amend_dec8.md, 0
   blocking); then the time stamp (OpenTimestamps; time and md5 in notes/stamps_dec7.md).
2. On the cluster, move aside into a dated folder, never delete: for both forms in all four models the finished markers
   results_rv38_pilot/<tag>/.done_train_{T,SR}_s42, the probability files and records probs/{T,SR}_s42__*, the scorer logs
   probs/{T,SR}_s42.log, the check files and logs probs_check/{one,full}_{T,SR}*, and form T's answer files and records
   T_s42__test_all{19,25}.json(.meta). Leave form SR's answers in place. Move the first T and SR task logs (pr-rv38-pilot-14151135_1,
   _2; 14151139_1, _2; 14151140_2, _3; 14151141_2, _3) into a folder of their own for --first-logs.
3. `bash code/rv38/submit_rv38_a2.sh pilot-rescore` (8 arrays, RESCORE=1, the limits in 2.5), once. At cap 36 also `bash
   code/rv38/submit_rv38_a2.sh larith` (4 tasks), once; at cap 32 larith waits until batch 3 has ended (2.4).
4. Read: `read_rv38_a2.py pilot` on the pilot tree (with logs/rv38 holding the rescore logs and the other 9 tasks' first logs); the
   reuse records and which branch each task took (2.7); the card memory of the T tasks; form T's answers under rule 2.6; and, if larith
   ran, `larith_read_rv38_a2.py` (descriptive only, 2.4).
5. Once squeue lists no pr-rv38- job: `read_rv38_a2.py reprice --stage pilot --first-logs <folder>`, then the release command it prints
   (budget_rv38_a2.py, the cap in force; it refuses with exit 3 while a round job is listed); record the cuts in
   logs/rv38/cut_rv38.txt as registered.
6. **If a rescore gate fails** (second fresh read, minor 3): the registered Stop applies to that model, the owner gets one report, and
   no further scoring variant is tried without a new time-stamped amendment.
7. Back up under the registered label "pilot" only after a passing read; then batch 1 through `submit_rv38_a2.sh` only.

## 5. Code and data
Repo copies in rerun/rv38/; the cluster copies in code/rv38/ are identical (put with md5 compared; last at 5:51 pm ET Dec 8, the four
files changed after the second fresh read, and `md5sum -c PINNED_MD5_a2.txt` passed on the cluster then). Their earlier versions are
kept on the cluster in code/rv38/superseded_20261208_amend2_first/ (with a README) and in the Drive backup of 5:25 pm ET. The re-price and precision outputs are rerun/rv38/dry/price_a2_rv38.json
(md5 4f95f9228fc99e93de8b4ee1863c6662) and rerun/rv38/dry/power_cut_rv38_a2.json (fc297cc352d463dabaff85100ccc6afd). The scorer
`form_probs_a1.py` (c944aa0a83fd9476c94d46bc81dd0ba1) and every registered file still in use are unchanged.

| File | md5 | What it is |
|---|---|---|
| rv38_job_a2.sbatch | 3351246dd393a403ff8cf349b43ed3c6 | rv38_job_a1.sbatch with fitz-32 excluded, the a2 pins, the arithmetic record and job check, RESCORE=1 (the SR limits of 2.5 and the reuse of 2.7), and the memory fallback file |
| submit_rv38_a2.sh | ed07062ef7f215b83d1d53a6fc58fd7a | the a2 job, pins and guard; pilot-rescore in 8 arrays with the new limits and the longer refusal list; the larith stage, ordered by the cap in force (2.4); batch 1 waits for larith only at cap 36; every guard call reads the same cap file |
| read_rv38_a2.py | 177eeb807e1e6751ebcf04417daca51d | read_rv38_a1.py with the scorer and arithmetic checks, reuse-one, the reuse re-check, the rows-against-confirmation report, and the release command naming budget_rv38_a2.py |
| stub_rv38_a2.py | 36f2f10ccc8bb08261613e1e4156a45e | the dry run's stand-ins, now printing the scorer's arithmetic line, and a larith stand-in |
| budget_rv38_a2.py | b858e11963c18a11120bc6a76da64767 | the guard with the cap from logs/rv38/cap_rv38.txt (32 without it); --release refuses (exit 3) while squeue lists a pr-rv38- job or cannot be read; --cap-only |
| larith_rv38_a2.py, larith_rv38_a2.sbatch | dbd78e39fbb28d1d09b3ea930526b7a4, f4b7930766dbd71774c7d5d5043a85ac | the form-L float32 measurement (2.4) |
| larith_read_rv38_a2.py | 429d5df4a4ade991b6242e8414a5acc7 | its truth-free descriptive reader, and the after-analysis mode with the rule of 2.4 |
| f32check_rv38_a2.py | 1cef4a2b73c6630f74487e0afe0a1d71 | the CPU check of check_float32 (2.3) |
| price_a2_rv38.py, power_cut_rv38_a2.py | 96c943374b9688420c295ff3744e621a, 2ff86958b64c4f02cda4018e7d51abb6 | the arithmetic of 2.5, 2.7 and 2.8 |
| dry_run_rv38_a2.sh | 7ac385cb48999757c1658c5a30857da3 | the free dry run (section 7) |
| make_pins_rv38_a2.sh | 643c17b868b660e4789903c72656dcab | writes PINNED_MD5_a2.txt |
| PINNED_MD5_a2.txt | 250ecab8c0122f553e5c1ea9e4750032 | 34 lines: the files in use (the registered ones still used, form_probs_a1.py, the a2 files, the round's data) |

Not changed and still in place: PINNED_MD5.txt (73e4e66d...) and PINNED_MD5_a1.txt (b151f72b...), the a1 reader, stand-in and dry run
(superseded, unused). Retired on the cluster (2.3): rv38_job.sbatch, submit_rv38.sh, rv38_job_a1.sbatch, submit_rv38_a1.sh.

## 6. The fresh read's items: what changed and where
| Item | Answer |
|---|---|
| B1 amendment, not a code fix | This file (sections 1-3); the fix note corrected in place |
| M1 batch-time scorer checks | 2.3: readers check record and log; the job checks the line; old scripts retired and refusing; check_float32 broken on purpose |
| M2 arithmetic mix in Test 1 | 2.4: larith measurement (about 0.19 GPU-hours) and the rule fixed now |
| M3 cut priced in GPU-hours only; cheaper option | 2.7 (reuse, 1.41 GPU-hours saved) and 2.8 (both caps, the cost of each cut) |
| M4 thin rescore margins | 2.5: new SR limits, the retry, fitz-32 excluded |
| M5 SR layout's basis | 2.2, stated as decided in advance from estimates |
| M6 regenerated T answers | 2.6 |
| Minors 1-3, 10 | 2.1 and section 1 |
| Minor 4 | 2.1 (the arithmetic record line) |
| Minor 5 | 2.10 |
| Minor 6 | 2.7 (the reader's report) |
| Minor 7 | 2.3 (norms checked on the CPU) |
| Minor 8 | 2.2 (the memory fallback file) |
| Minor 9 | 2.10 |
| Minor 11 | 2.9 |

**The second fresh read** (notes/review_rv38_amend_dec8.md, copied from the coordinator's scratch file; md5
efa7b1d9908af7fa2febb72c8501362e): no blocking item.

| Item | Answer |
|---|---|
| MJ1 the envelope is not a bound, is too wide, and covers only Test 1's cells | 2.4: the envelope descriptive only ("an approximate envelope under the stated assumption"); the rule now reads the exact change after the analysis, with a 95% interval on each cell's own F, for the pooled cell, both knowing models and both controls; the placebo and adjustment 2 distances; the sentence on what the adjustments already cover. Code: larith_read_rv38_a2.py |
| MJ2 larith can cost T's seed 44 at cap 32; the owner's question leaves it out | 2.4 ("When it runs": at cap 36 before batch 1, at cap 32 after batch 3 if the guard allows; the default with no answer is cap 32), 2.8 (the numbers, the NG(T) tilt, the owner's question in three parts). Code: submit_rv38_a2.sh |
| MJ3 a queued job is counted at its full limit in the release | 2.8 and section 4, step 5. Code: budget_rv38_a2.py --release refuses (exit 3) while squeue lists a pr-rv38- job or cannot be read; broken on purpose in the dry run |
| Minor 1 the printed 2025-26 accuracies | Section 3: stated as a deviation from the rule's letter, unavoidable under the registered reader; not named by run, so the file is not opened again |
| Minor 2 the reuse branch's gate cannot fail | 2.7, "What the gate shows in each branch" |
| Minor 3 a failed rescore gate | Section 4, step 6 |
| Minor 4 the batch-stage reader branch not broken on purpose | Not applied in this step. It adds dry-run cases only (no rule, no reader code): to add before batch 1's read, with the dry run's new md5 and result in the run log |
| Minor 5 larith does not compare its adapter's md5 | Not applied in this step: larith now runs at cap 36 or after batch 3 (2.4), so the check (a refusal only) is added, dry-run tested and recorded in the run log before larith is submitted |
| Minor 6 the memory fallback's dry-run repetition | 2.2 |
| Minor 7 job 14157800 missing from the list | Section 7 |
| Minor 8 form W's consequence in full; a stand-in scenario with this drop list | 2.9 (the scenario runs before batch 1, free) |
| Minor 9 the cap file's date pattern | No change: the coordinator writes the line exactly as the self-test does ("36<TAB>2026-12-dd h:mm am/pm ET<TAB>the owner's words") |
| Minor 10 "most likely" for the exact zeros | Already worded "Most likely" in 2.1; no change |
| Minor 11 re-pin, put, repeat the dry run, update sections 5 and 7 | Done: section 5 (md5s), section 7 (dry run of record) |

## 7. The free dry run (CPU only, no GPU)
**Result: DRY RUN PASS, 221 passed, 0 failed** (cluster CPU job 14159386 on linux35, 5:51:43 to 6:17:29 pm ET Dec 8, after the second
fresh read's fixes; folder dryrun_rv38/run_20261208_175144; log logs/rv38/dry_run_rv38_a2_14159386.out, md5
7644172615df90a4b445ba60ede438d3, laptop copy in rerun/restore_dec7/rv38_amend_a2/). It is the earlier dry run of record (job
14158736, 209 passed, 0 failed; md5 7fa9d724613dc0ea17517a0d77bff937) with 12 new checks, listed after the earlier ones below.
`dry_run_rv38_a2.sh` is the a1 dry run run against the a2 files, so it repeats every earlier step
(the data built again, the token and real-model CPU outputs, the a2 job through every pilot and batch task with stand-ins and every
refusal and broken output, the contingency, the re-price, the analysis scenarios (a)-(s) and their broken-on-purpose pairs, the flag
calibration, the guard and the weights), and adds:
- **0, the retired scripts:** none of the four is at its old path; `submit_rv38.sh` and `submit_rv38_a1.sh` refuse ("a pinned file
  differs"); `rv38_job.sbatch` and `rv38_job_a1.sbatch` refuse before any model call (exit 2).
- **4b, the rescore path:** a first scoring made as the first pilot made it (the a2 job with the first pilot's scorer, stand-ins);
  the a2 job refuses T while its finished marker is in place, and refuses the old scorer's rows; `submit_rv38_a2.sh pilot-rescore`
  refuses while any first T or SR file, a first scorer log or one of T's answer records is in place, and when SR's answers were
  moved; it then prints 8 arrays at the limits of 2.5 with RESCORE=1. Against a stand-in confirmation, the 8 rescore tasks ran without
  training; T answered again and SR kept its answers alone on the card; 4 tasks reused the one-at-a-time rows and 4 computed them, each
  for its planted reason (rows changed by 1e-7, condition 3; another scorer md5 in the log, condition 1, both forms; another adapter
  md5, condition 2); a file one prompt short was not reused (condition 4); 8 provenance records; SR's answers unchanged; every scorer
  call form_probs_a1.py and every new record with its md5 and the float32 line; the a2 pilot reader found no fault and reported 7 of 8
  runs identical to the confirmation on 4 of 4 tests (q7i SR, the planted change, on 3); broken on purpose, it caught all four planted
  faults (an old scorer's md5 in a T record, "as registered" in an SR record, a log without the line, a changed reused file); the
  re-price took the rescored tasks' times from the first logs and named budget_rv38_a2.py; the job failed a T scoring that reported
  16-bit arithmetic; alone_rv38.txt put o7i T's scorer alone; a malformed alone file was refused; RESCORE refused for form W, at a
  batch, as RESCORE=2, and over the SR limit; an SR pilot task over 0:30:00 without RESCORE was refused; both a2 GPU job scripts exclude
  fitz-01, -20, -31 and -32.
- **4c and 5b, larith:** one array of 4 tasks at 0:20:00 (guard FITS); 4 stand-in tasks, Mistral-Nemo's 16-bit re-check broken on
  purpose so its 16-bit rows were written again; a second run, a limit above 0:20:00 and a fifth task refused; the reader's self-test
  (known answers worked out by hand: each test's envelope landing in the right season and version, the RPS, t quantiles, a change and
  its Welch interval, the five cells' changes on their own F, the placebo and adjustment 2 distances, the +-0.02 rule; broken inputs
  refused); descriptive numbers only on the stand-in rows (no verdict); its reading functions open no prompt file; the after-analysis
  mode refused before an analysis exists, and run on scenario (b)'s analysis output.
- **The 12 checks added after the second fresh read** (MJ2, MJ3): the release command refused (exit 3, no release sum) while a fake
  squeue first on PATH lists a pending pr-rv38-b3 job, and when squeue fails; batch 1 at cap 32 does not wait for larith (the cap read
  from the stage folder), and at cap 36 refuses until larith was submitted, then passes with the guard reading the same cap file;
  larith refused at cap 32 before batch 3 (named in the refusal), allowed at cap 36 (one array, 4 tasks at 0:20:00, FITS), allowed at
  cap 32 after a batch-3 line (FITS), and refused at cap 32 while the fake squeue lists a batch-3 job and when squeue fails. The
  larith reader's lines changed with it: "descriptive only", the envelope's name, and, after the analysis, 5 cells with a 95% interval,
  adjustment 2's lines and the +-0.02 rule (the self-test's planted faults were also checked on the laptop: a reversed sign, a wrong
  control weight, the placebo's distance on a signed point and a doubled RPS each make it fail).
- **6b, the scorer on the CPU** (a tiny random model, bitsandbytes' CPU backend): 9 of 9 cases of section 2.3; the real scorer's
  arithmetic lines read as the job reads them; the a2 reader accepts T's real line and refuses L's line for a T file.
- **8, the guard:** budget_rv38_a2.py's self-test (and with asserts stripped); no cap file on the cluster, so the cap in force is 32;
  on the real cluster it refuses 40 and 29 more at 32, lets 29 through with a well-formed 36 file and still refuses 31 at 36, and
  refuses a file naming 40.

**Earlier attempts, recorded as they happened.** Job 14157800 (a CPU dry run) was cancelled before it started (0 s, no node assigned;
second fresh read, minor 7). Job 14157714 was cancelled while pending (4:25 pm ET): the dry run's stand-in
confirmation did not carry the job's stand-in key, which would have made every reuse fail; fixed in the dry run. Job 14157845 was
cancelled after 116 s (4:40 pm ET): the a2 job still called the a1 stand-in, which prints no arithmetic line, so the job's new check
failed every task (as it should); fixed in the job. Job 14158059 (4:41-5:02 pm ET) passed 209 of 209, but reading its output showed
that `larith_read_rv38_a2.py` summed the two 2019-20 tests (names shown and hidden) as "names shown" instead of 2019-20 and 2025-26;
fixed, and its self-test now plants a shift in each test in turn and fails on the old code (checked on the laptop). Job 14158736 is
the dry run of record before the second fresh read; job 14159386 (above) is the dry run of record now. All six were CPU jobs named
pr-rv38stub-dryrun; the guard counts them at zero.

**Backups.** Drive (own client), gdrive-new:backups/parser-rescue/2026-12-08/rv38/rv38_amend_a2_dryrun_20261208_172540.tar.gz: md5
sent and on Drive both ab57919b1a7c5ed625410aa58be1322d, 526 files in the archive and on the cluster, "BACKUP VERIFIED", 5:25 pm ET;
it holds code/rv38 (with the a2 files), the three a2 dry-run logs, the stand-in larith outputs and the dry run of record's reports,
job logs and small trees (not its 2.4 GB of scenario trees). Marker label amend_a2_dryrun, which no stage gate reads. An earlier
attempt at 5:25:22 pm ET left an incomplete archive, rv38_amend_a2_dryrun_20261208_172522.tar.gz (1.8 MB; tar stopped on paths that
the laptop's shell had not split); it is not a backup of record and was left in place.
