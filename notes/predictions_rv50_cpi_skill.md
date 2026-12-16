# Registration draft: does pretraining memory inflate the backtest of a fine-tuned US inflation forecaster WITH skill? (round rv50)

**Status: FINAL (draft 2), stamped after this line was written (notes/stamps_dec7.md).** Free checks of record, Tue Dec 15, 2026: cluster dry run 14248969 "DRY RUN rv50: ALL PASS (103 checks)"; CPU real checks 14248970 mi, 14248971 mn, 14248972 ms, 14248973 f24 all PASS. Draft 1 written Mon Dec 14, 2026, from 11:42 pm ET (clock); draft 2 from 11:57 pm ET the same day,
after the independent review notes/review_rv50_dec14.md ("stamp after fixes": 1 blocking, 2 major, 2 minor, all text only; every item
applied, table "Changes after the review" at the end; no code, pin, md5 or dry-run change). Both before any job of this round, cluster
or GPU, and before any model output of this round exists. The md5 lines below are the laptop build's and the draft pins'; they are confirmed (or
replaced, with a dated note) after the cluster CPU checks with the real models, then the OpenTimestamps stamp comes before any GPU job
(recorded in notes/stamps_dec7.md). Anonymous: it names none of the authors, their institution or their machines.

Owner's approval (relayed by the coordinator; recorded Mon Dec 14, 2026, 11:26 pm ET): rv50 as designed in
notes/design_rv50_cpi_skill_dec14.md, the line only (no arm without the line), three seeds, inside the finance allotment of 13
GPU-hours that rv47 opened, counting rv47 and rv50 together (rv47 used 5.626, so 7.374 are left). Free university cluster, no money.

**Everything not stated here is rv47's registration, word for word** (notes/predictions_rv47_cpi_forecaster.md, stamped Mon Dec 14,
12:43:10 PM ET, md5 c17c7d6ae507dab2a61a85f76cc47ad9, with its amendment notes/amendment_rv47_staging_dec14.md, md5
67f9d653e6f3185cde7e978f8d76b53b), read with "rv47" as "rv50" in file and job names: the target and source, the prompt (plus one line,
below), the sets P, A, K and E, the seven versions and the twin with every build check, the QLoRA settings except the epochs, the
answers (greedy, 8 new tokens, float32 arithmetic), the measures, the interval, the levels S1 and E, H-I, H-R and H-S with their
reading rules and overrides, the twin checks (a)-(e), the reported measures, the retries, the backups and the stage gates. Mode "draw"
there reads as mode "all" here. The fallback section does not apply (the 1947-1988 files exist and are md5-checked).

## In short
- **The question.** rv47 found no memory inflation (-0.4 points of exact hits, 95% -3.4 to +2.5) in forecasters with no skill (mean
  absolute error 0.43 against the random walk's 0.33). Does a forecaster that beats the random walk draw on its base model's memory of
  the exact monthly figure? A null from a forecaster that also adds to the forecast it is given removes the no-skill caveat from
  "base-model memory is not enough" (a null from one that only follows it leaves an anchoring caveat); an inflation is finance
  evidence of the bias.
- **Design.** rv47 with five changes: all 600 months of 1949-1998, one epoch, one memory-free seasonal line in every prompt, three
  models with the strongest memory plus PIT-4B, no windows.
- **Tests.** rv47's H-I, H-R and H-S (read here as "beats the random walk, the given line included"), and a new reading H-L: does
  the forecaster add to the line it is given? Only H-L "adds to the line" with H-I "failed" removes the no-skill caveat; with "no
  better than the line" it becomes an anchoring caveat. Before any batch: a truth-free copying stop, a truth-free line-copy stop, and a
  truth-based skill gate on K.
- **Price.** Best estimate 4.85 GPU-hours, ceiling about 7.0; the guard counts rv47's and rv50's jobs against 13 (7.374 left).

## Changes from rv47 (each with its reason; the design gives the evidence)
| # | rv47 | rv50 | Why |
|---|---|---|---|
| 1 | 96 months drawn from 1949-1998 (stratified), 192 rows | every month of January 1949 to December 1998: 600 months, year shown and hidden, 1,200 rows | 6x the months; rv47's draw held no negative target (the -0.2 twins went outside training); the 26 deflation months and the 45 at 10% or more are in |
| 2 | 3 epochs | 1 epoch (75 steps of 16 rows) | rv47's 1999 evaluation loss was lowest after the first epoch in all six main models and rose after |
| 3 | the prompt | one line before the question: "A simple seasonal forecast from the numbers above: 2.7" ("not published" when a needed value is missing: 10 A prompts) | a memory-free forecast to refine; the line alone beats the random walk (below) |
| 4 | six main models + PIT-4B | Mistral-7B v0.3, Mistral-Nemo-12B, Mistral-Small-24B + PIT-4B-FT-202412 (control) | rv45's three strongest memories (net recall +27.1, +32.5, +51.8; base model exact on 110, 125, 167 of 276 months) |
| 5 | window measures (dropped in all seven models for GPU drift) | none: no windows, no scorer check | no counted test used them |
| 6 | the copying stop at four of six; the skill stop at four of six worse than the random walk | two of three; a GO rule (below) | three main models |
| 7 | "not tested" below four main models; per-model Holm over six; Spearman probe link | below two; Holm over three; the probe link per model, no correlation | three main models |
| 8 | guard: fin-rv47- jobs against 13 | fin-rv47- AND fin-rv50- jobs against 13 (sacct from 2026-12-13) | the owner's cap counts both rounds |
| 9 | cut order Mistral-Small s44, PIT-4B s44, Llama-3.1 s44, Llama-3.1 s43 | PIT-4B s44, Mistral-7B s44, Mistral-Nemo s44, Mistral-Small s44 (b3 only) | four models |
| 10 | run lessons | the limits file is created at setup; the release file is written by `read_rv50.py reprice --release-file` in its one form, the single line "release <total>" | rv47's run: a silent exit 2 at the first batch; a hand-written release file |
| 11 | H-S "skill of its own" | H-S read as "beats the random walk, the given line included"; a new registered reading H-L (adds to the line or not) decides whether the no-skill caveat goes | review B1: a line-copier reads H-S "skill" |
| 12 | no stop on copying the line | a truth-free line-copy stop at the pilot (90% of the prompts that show a line, in two of three main models) | review M1 |
| 13 | the date route and "any year shown" reported only | a fixed caveat on an H-I "held" when the date route is not significant above zero or PIT-4B's TI is | review M2: a year-to-level pattern learned in training |
| 14 | every main model with files counted at the pilot stops | only main models whose pilot gate is PASS | review minor 1 |
| 15 | batch 3: the others together, Mistral-Small last | one model per submit call, Mistral-Small last and alone | review minor 2: at the ceiling the guard can refuse a whole call while the release fits |
Seeds kept from rv47 ("rv47-order", "rv47-fict", "rv47-w", "rv47-boot"): the months' order, the pilot's months and the future-year labels
are rv47's, so every rv50 test prompt equals rv47's with the line added (checked: 2,406 of 2,406 prompts, the plan identical).

## The seasonal line
A seasonal AR(1) on the one-month changes, measured from the prompt's own 12-month mean: the coming one-month change is M + s(month) +
phi x (last month's change - M - s(last month)), M the mean of the 12 one-month changes shown; it becomes a 12-month change by the base
effect (rv47's benchmark formula). The calendar effects s and the slope phi (0.2473) are fitted once on the 1991-1998 prompts (96
targets, rv47's benchmark fit window) and frozen (manifest "line_fit"). It uses only the prompt's numbers, so each version gets it from
its own numbers, twins included. On the laptop build:
- **Skill:** P mean absolute error 0.255 (random walk 0.330, seasonal AR 0.238), exact 14.5% (random walk 10.9%); K 0.157 (random walk
  0.254); the 1949-1998 training rows 0.221 (random walk 0.291).
- **Fair to the twin:** it moves with each twin's truth to within 0.1 in 98-99% of the test months (320 for the +-0.1 twins, 284 for +-0.2) and within 0.2 in all (the
  builder refuses beyond 0.2); its own TI = LL in hits is -0.54 against S1 and against E (rv47's AR -1.81 and -1.69); its error on S1
  equals its error on the real months to 0.001.

## Registered tests (rv47's, with one renamed and one new reading) and the new reported measures
H-I (TI = yp - level), H-R (LL = ym - level) and H-S (error on S1 minus the random walk's) with rv47's margins (5 hit points; 0.03 error),
levels, Holm, overrides, sign-safe and decoy-free lines, PIT-4B and dose checks, wordings and consequences. Fewer than two main models
measured: H-I, H-R, H-S and H-L read "not tested".
- **H-S, renamed (review B1).** With the line in every prompt, H-S no longer means "skill of its own": a model that only copies the
  line reads it (the analysis self-test's "line_copy": H-S "skill"). Here H-S is **"beats the random walk, the given line included"**:
  the analysis's verdict "skill" is read as "beats the random walk", "no better" as "no better than the random walk". rv47's fixed
  consequences of "no better" stand.
- **H-L (new registered reading; review B1): does the forecaster add to the line?** The number is the one the analysis already writes,
  tests.HS.model_minus_line: on P, the pooled main models' mean absolute error on S1 minus the line's on the same prompts (rv47's
  interval, the line having no seed term). **"Adds to the line"** if it is significant below zero (two-sided p below 0.05 and the 95%
  upper end below zero); else **"no better than the line"**. Always reported beside it: the share of answers equal to the line
  (reported.line.share_equal_line_S1 and _yp, pooled and per model).
- **The no-skill caveat (review B1).** It goes only when H-S reads "beats the random walk" AND H-L reads "adds to the line" (and H-I
  reads "failed"). Under H-L "no better than the line" it is replaced by an anchoring caveat: the forecaster follows a memory-free
  forecast it is given, so the result does not show that a forecaster without such a forecast would ignore memory. The paper's wording
  per outcome is below.
- **A fixed caveat on an H-I "held" (review M2).** Training on 600 year-labelled months can teach which years had which inflation
  levels, which a twin with the year hidden can show as memory. If H-I reads "held" and either (a) the date route in hits, yp - f
  (reported.date_route_hit), is not significant above zero, or (b) PIT-4B's own TI in hits (checks.pit_TI_hit) is significant above zero
  (significant above zero: two-sided p below 0.05 and the 95% lower end above zero), the "held" carries the caveat "a memory-free future
  year [for (a)] or a model with no CPI memory [for (b)] gives a gain too; a year-to-level pattern learned in training is not ruled out",
  and the paper's sentence says the gain may come from memory or from such a pattern. The verdict itself does not change.
- **New, reported (no reading depends on them):** the share of answers equal to the line (pooled and per model, on yp and on S1); the
  model's error minus the line's on yp; the line among the benchmarks in every version.

## Checks, gates and stop rules
- **Free, before the stamp:** the builder's refusals (rv47's plus two for the line), the analysis self-test (rv47's scenarios plus
  "line_copy" and "line_memory"), the cluster dry run (stand-in models), and the CPU checks with the four real models on the new
  prompts (tokens, the trainer's own labels on all 1,224 rows, two training steps, the answer step); every one terminal.
- **Pilot** (four jobs side by side; seed 42 trained; 296 answers each): rv47's gates per model (at least 95% of answers of the form
  -?[0-9]+.[0-9]; training loss finite and falling, the 1999 evaluation loss finite; peak memory logged). Three stops, all read before
  any batch, **each over the main models whose pilot gate is PASS only** (review minor 1: a TERMINAL model is "not measured" and never
  counted; the coordinator reads them from a folder holding only the PASS models' files, because `read_rv50.py skill` and `pilot-stop`
  count every main model whose files they find):
  - **Copying last month (truth-free; rv47's):** stop if in at least two of the three main models the answer repeats the prompt's last
    value on at least half of the twin prompts (gate measure twin_copy_share).
  - **Copying the line (truth-free; review M1):** the gate measure line_copy_share, pooled over every pilot answer and never read per
    version (yp against the twins would preview TI). It counts all 296 pilot answers, 70 of whose prompts (the 10 A months after the
    October 2025 gap) show "not published"; the stop reads the share among the 226 prompts that show a line, line_copy_share x 296 /
    226. Stop if it is at least 0.90 (line_copy_share at least 0.6872) in at least two of the three main models; report, and the owner
    decides. Why: an answer equal to the line can carry no memory, so with 90% such answers H-I could hardly read "held" against its
    5-point margin, and b1-b3 (about 3.8 GPU-hours) would buy a near-mechanical null.
  - **Skill gate (truth on K only, never on P):** on K's 72 prompts per model (+-0.1 twins of 1999 and 2023-2024), GO only if the main
    models' pooled mean absolute error is at most 0.9 times the random walk's on the same prompts (0.229) AND at least two of the three
    main models are below the random walk (point estimates; an unparsed answer counts 3.0); else stop and report, and the owner decides.
    With only two PASS main models, both must be below the random walk.
  The coordinator writes "NO PILOT STOP" into logs/rv50/pilot_read_rv50.txt only when neither truth-free stop fires, and "NO SKILL STOP"
  only when the skill gate says GO. The pilot's answers on P are tabulated against the truth pooled over versions (no TI or LL at the
  pilot).
- **Batches:** rv47's (b1 seed 42 with no training, b2 seed 43, b3 seed 44; each needs the previous gate PASS, a verified backup and its
  release file; b1 repeats the pilot's greedy ids; each batch read without the truth before the next; Mistral-Small always on the
  A6000). **Batch 3 is submitted one model per submit call** (review minor 2: at the ceiling, used about 10.6 plus three b3 limits of
  about 2.4 can pass 13 while the release fits, and the guard refuses a whole call): Mistral-7B, Mistral-Nemo and PIT-4B one call each,
  a call the guard refuses waiting until a running b3 job ends (its held limit becomes its smaller used time); Mistral-Small last and
  alone, after the other three have ended. A guard refusal while the release fits is never a cut. Release files: `read_rv50.py reprice --stages b1 b2 b3 | b2 b3 | b3 --used <budget_rv50.py --status
  used> --release-file logs/rv50/release[_b2|_b3]_rv50.txt`, the one line "release <total>", total at or under 13.
- **Retries:** rv47's (one registered retry per technical failure; MEM_FALLBACK for Mistral-Small after a training out-of-memory; a
  second failure drops the model at the pilot, only that seed at a batch).

## Price, cap and guard (GPU-hours, free cluster, $0)
Rates from rv47's pilot logs (training seconds per row seen once: Mistral-7B 0.523, Nemo 0.666, Small 0.843 on the A6000, PIT-4B 0.307;
greedy seconds per answer 0.169, 0.238, 0.369, 0.225), training scaled to 1,200 rows and 5% longer prompts.
| Stage | Mistral-7B | Nemo | Small (A6000) | PIT-4B | Stage |
|---|---|---|---|---|---|
| Pilot (train s42, 296 answers) | 0.23 | 0.29 | 0.37 | 0.16 | 1.04 |
| b1 (s42, 2,058 answers) | 0.12 | 0.16 | 0.25 | 0.16 | 0.68 |
| b2 (train s43, 2,130 answers) | 0.31 | 0.41 | 0.56 | 0.28 | 1.56 |
| b3 (train s44, 2,130 answers) | 0.31 | 0.41 | 0.56 | 0.28 | 1.56 |
| **Round** | 0.97 | 1.27 | 1.75 | 0.87 | **4.85** |
Ceiling: every rate 30% slower plus one retry of the largest job, about 7.0. **Guard** (budget_rv50.py): before every GPU submission,
used (sacct from 2026-12-13, finished fin-rv47- and fin-rv50- jobs; rv47's 5.626) + held (squeue first; full limits) + the new limit at
or under 13. **Limits:** pilots 00:45:00 (Mistral-7B, PIT-4B), 01:00:00 (Nemo), 01:30:00 (Small); the longest expected pilot is 22 min;
batches 1.3 x the pilot-based expected time + 00:15:00, hh:mm:ss only. **Cut order** (only if a re-price exceeds 13; only stages still to
run): PIT-4B b3, Mistral-7B b3, Mistral-Nemo b3, Mistral-Small b3. Never a version, never seeds 42-43.

## Power
- **H-S:** a forecaster that copies the line reads "beats the random walk" almost surely (-0.079 against the random walk on S1,
  year-cluster SE 0.019); this is why H-L exists.
- **H-L, on the analysis's planted scenarios (laptop, the real items):** "line_copy" (the line exactly on 70% of prompts, else 0.1 off)
  gives model minus line +0.003 (95% +0.001 to +0.006): "no better than the line"; rv47's "none" (the seasonal AR plus noise, and the
  truth within 0.1 on a quarter of prompts) gives -0.054 (95% -0.075 to -0.034): "adds to the line". The standard error is 0.001-0.010,
  so a real gain over the line of about 0.02-0.03 points (8-12% of the line's 0.255) would be read.
- **The line-copy stop:** "line_copy" sits at 70% of the line-showing prompts, under the 90% bar; a model must follow the line almost
  always to stop the round.
- **H-I with no memory:** rv47's standard errors (1.7-2.0 per Mistral model, 1.43 over six) give about 1.5 for three models and three
  seeds; a pure line-copier's floor is 1.6 (the line's own twin gap). "Failed" then reads with about 82-87% chance (about 92% at rv47's
  precision).
- **H-I with memory:** the three base models were exact on 49% of P months; recalling a share r of them gives TI of about 42r: r = 0.25
  gives 10 ("held" near certain), 0.18 gives 7.5 (about 90%), 0.12 gives 5 (a coin flip). The analysis self-test's planted
  "line_memory" (recall on 50-75% of known months with the year shown) reads "held" (TI 25.0, 95% 17.4 to 32.5); "line_copy" reads
  "failed" (TI 0.2, 95% -2.2 to 2.7), H-S "beats the random walk" and H-L "no better than the line". In "line_memory" the date route is
  25.4 points (95% 18.1 to 32.6), so its "held" carries no M2 caveat.
- **Said now:** with three models, a planted small twin cost plus memory reads H-R "held" or "inconclusive" (rv47's six models:
  "held"); H-R is tested only from a TI whose 95% interval clears 5 (about 8 points). Not powered: per model (SE about 2), A, eras.

## Expectation (written before any job, so the outcome can surprise us)
- **Skill gate at the pilot:** GO 0.85 (the line alone scores 0.157 on K; rv47's models 0.271-0.312 ignored the information they had).
- **Line-copy stop at the pilot:** fires 0.20 (training rewards the truth, which equals the line in only 16% of training months and is
  within 0.1 of it in 46%, so greedy answers should often but not almost always equal the line).
- **H-S:** "beats the random walk" 0.85, "no better" 0.15.
- **H-L:** "adds to the line" 0.30, "no better than the line" 0.70. Reason: the line is a strong, memory-free forecast; rv47's models
  did not even reach the random walk, and a forecaster trained on the truth will mostly sit on or near the line.
- **H-I:** "failed" 0.60, "detectable, below margin" 0.10, "held" 0.10 (about 0.04 of it with the M2 caveat), "inconclusive" 0.15,
  "inconclusive (shift cost)" 0.05. Reason:
  rv47 found no inflation, the training months are ones the models barely know, and a forecaster anchored on the line has less reason
  to recall; against it, a forecaster that learns to correct the line might use any signal, the date included.
- **H-R:** "not tested (nothing to remove)" 0.85, "held" 0.07, "failed" 0.03, "inconclusive" 0.05.

## What the paper says under each outcome (draft wording; plain wording checked later)
- **Beats the random walk, adds to the line, H-I failed:** "Even a fine-tuned forecaster that beats both the random walk and the
  statistical forecast it is given (by [X] points of error) gains at most [Y] points of exact hits from its base model's memory of the
  month." The no-skill caveat goes; the caveats left: one prompt with a statistical forecast in it, and training months the models
  barely know. This is the only outcome that removes the no-skill caveat (review B1).
- **Beats the random walk, no better than the line, H-I failed:** "A forecaster that follows a memory-free forecast it is given ([S]% of
  its answers equal it) gains at most [Y] points of exact hits from memory; this does not show that a forecaster without such a
  forecast would ignore memory." The no-skill caveat becomes an anchoring caveat; it is not removed.
- **H-I held:** "A fine-tuned forecaster that beats the random walk scores [X] points more exact hits on 2000-2022 when the year is shown
  than on memory-free twins of the same months" (with H-L "no better than the line": "... that otherwise follows the forecast it is
  given ..."). With the M2 caveat: "a memory-free future year [or a model with no CPI memory] gives a gain too, so the gain may come
  from memory or from a year-to-level pattern learned in training." H-R says whether hiding the year removes it (rv47's wordings).
  rv47's null becomes the no-skill case, and the paper's account changes: skill (or the given forecast) lets memory in.
- **H-I detectable or inconclusive:** the bound is reported in points, with the caveat H-L sets (none for "adds to the line", the
  anchoring caveat for "no better than the line").
- **A stop at the pilot (copying, line copying, or the skill gate), or H-S "no better":** one sentence (six times the data and a
  statistical forecast in the prompt still did not give a forecaster that uses its inputs beyond copying); the no-skill caveat stays.
- **Always stated:** the forecaster is given a memory-free statistical forecast, the share of answers that equal it, and H-L; the
  training months; one wording, one series; the GPU-hours used.

## Code and data (laptop, Mon Dec 14, 2026, 11:42 pm ET; confirmed after the cluster CPU checks, before the stamp)
- BLS files: rerun/rv45/data/bls_raw/README.txt (four md5s) and rerun/rv47/data/bls_raw_extra/README.txt (five md5s), checked by the
  sampler and the builder.
- rerun/rv50/code/rv50/: cpi_rv50.py e7c541a549e0a24620efa383796a972e; sample_train_rv50.py a6b7e251189ecf225abeca9fe22fcf9b;
  build_rv50_data.py f3a4f479943ed219acb6938e6f04e798; tok_rv50.py ac2b39e0d20064e7b13244b3ca98d4f6; train_rv50.py
  8fe0fa29f2862e24d71b5dcb02b73aaf; answer_rv50.py 98a5ac56c4e65fd8686550497bb2f6ec; read_rv50.py a6ade98cb791ab7103b758cc6c4a356a;
  stub_rv50.py ea8c8be880770303c7e6c6ef1b27cfbd; budget_rv50.py 455bb6a22ab0bb3a7c3bdb4c49b91e5f; rv50_job.sbatch
  12e90ed7f11fe7f232d50cb3f01df7eb (QMD5SUMS 884ea488); submit_rv50.sh 72888d540e66d6031a0c649540011bcc; dry_run_rv50.sh
  a1d0b1c5ace144bbb81b69292c63e722; cpu_real_rv50.py 0c33f83e38132b4b317cc240ec6b654f; cpu_real_rv50.sbatch
  f817f1b7cd8e6a5d863dc0caec474a70; backup_rv50.sh 686f14ddd8e36ce42e1d054486e058e7; make_pins_rv50.sh
  527679d873fff7f3c3db4021ea54bed9; test_build_rv50.py 9179bfd3f9a188df8af332c41180669e.
- Draft pins (the 7 programs a job runs): rerun/rv50/code/rv50/PINNED_MD5_rv50_draft1.txt, md5 5ba1e24155e2db7059354d6f40f0cc2c (copied
  to the cluster as code/rv50/PINNED_MD5_rv50.txt; the job reads only that name).
- analysis/rv50_s.py 7981b9b8276aea445172e320fb3a810c.
- The build: rerun/rv50/data/train_months_rv50.json 0afb20fcd891b7c265b40d40a86adbc7 (mode all, 600 months 1949-01..1998-12, targets
  -2.9 to 14.8, 26 negative, 45 at 10% or more, last month repeated in 147); rerun/rv50/data/build/prompts_rv50/MD5SUMS
  884ea488a6ed6a987a10f295dbee556f; plan_rv50.json 99a75ad9991cafd0b78445a408874b51; items_rv50.jsonl a83bf7896187ca06ffb5e25011d3ef03
  (laptop only: it holds the truth); manifest.json 56e6c22d8a40d2589c02ce5d207a63be.
- Read-only dependencies: rv45's probe (9b88348f60b4a89fdad6b285fa00a1d4), the shared football guard (d47a47cc5426f024797e85148a68f34f).

## Steps before any GPU job, in order
1. An independent review of this draft and the code: DONE (notes/review_rv50_dec14.md); every item applied in draft 2 (table below).
2. The cluster copy (code/rv50 with rv50_s.py and the pins; data/prompts_rv50; never items_rv50.jsonl); md5s compared on the cluster.
3. The four CPU checks with the real models (terminal) and the free dry run on the cluster ("DRY RUN rv50: ALL PASS (103 checks)"; the
   laptop's 105 include the analysis self-test, which needs the truth).
4. The md5 lines confirmed (a fix a CPU check forces means new pins, a dated note and the dry run again).
5. The OpenTimestamps stamp of this file; logs/rv50/stamp_rv50.txt written on the cluster.
6. The pilot; its laptop read; the three stops (PASS models only); the re-price and release; the batches, each read before the next
   (batch 3 one model per call, Mistral-Small last).

## Changes after the review (notes/review_rv50_dec14.md -> change; all text only)
| Review item | Change | Where |
|---|---|---|
| B1 a line-copier reads H-S "skill" | H-S read as "beats the random walk, the given line included"; new registered reading H-L on tests.HS.model_minus_line ("adds to the line" if significant below zero, else "no better than the line"); only H-L "adds" with H-I "failed" removes the no-skill caveat; under "no better than the line" it becomes an anchoring caveat; H-L's expectation and planted readings added | In short; Registered tests; Power; Expectation; What the paper says |
| M1 no decision point if the models copy the line | a truth-free line-copy stop on the gate's line_copy_share, pooled, never per version: at least 0.90 of the 226 line-showing pilot prompts (line_copy_share at least 0.6872, since its base is all 296 answers) in two of three main models stops; the owner decides | Checks, gates and stop rules; Power; Expectation |
| M2 a learned year-to-level pattern can look like memory | a fixed caveat on an H-I "held" when the date route (yp - f) is not significant above zero or PIT-4B's TI is significant above zero; the paper's wording for it | Registered tests; What the paper says |
| minor 1 the readers count TERMINAL models | the three stops count only main models whose pilot gate is PASS; the coordinator reads them from a folder of PASS models only | Checks, gates and stop rules; notes/run_rv50.md |
| minor 2 the guard can refuse a whole b3 call at the ceiling | batch 3 one model per submit call, a refused call waiting for a running b3 job to end, Mistral-Small last and alone | Batches; notes/run_rv50.md |
No code, pinned program, md5 line or dry-run check changed: every fix reads a number the analysis or the gate files already write. The
registration's own md5 is recorded at the stamp (notes/stamps_dec7.md), not inside it.
