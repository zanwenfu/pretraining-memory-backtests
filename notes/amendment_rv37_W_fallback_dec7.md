# Amendment 1 to round rv37: form W switches to its fixed fallback wording

Dated Mon Dec 7, 2026. Written from about 10:10 to 11:35 am ET, after the pilot read (notes/run_rv37_pilot.md) and before any further GPU job of this
round. It amends the time-stamped registration notes/predictions_rv37_probes.md (stamped 9:22:02 am ET, md5
1e5d84fb20064958d9b0df580b3b5590; that file is not edited, and its md5 was checked unchanged before and after this work). It carries
out the registration's own wording rule and changes nothing else in the design. It is time-stamped with OpenTimestamps before W's
pilot is repeated, as the rule requires; its md5 and stamp time are recorded in notes/stamps_dec7.md (a stamped file cannot hold its
own md5).

## 1. What fired

**The registered rule** (registration, Checks and stop rules, Pilot, "Wording rule"): "If a form's mean candidate mass is below 0.5
in any pilot file of any model (a truth-free test), that form switches to its fallback wording above, for every model, set, version
and example, in a dated amendment that the coordinator time-stamps before that form's pilot is repeated. Nothing else may change. If
the fallback also fails, the form is dropped from the round, its readings are "not measured", and this is reported."

**The numbers** (pilot of 9:28 to 9:42 am ET, the first 16 questions of every file; notes/run_rv37_pilot.md). The candidate mass is the
summed probability of the listed answers before normalising. OLMo-2-7B's mean candidate mass is below 0.5 in all 12 of its
closed-book W files:

| OLMo-2-7B, W file | A19 real | A19 fictional | B19 real | B19 fictional | B25 real | B25 fictional |
|---|---|---|---|---|---|---|
| first worked example | 0.453 | 0.453 | 0.369 | 0.391 | 0.426 | 0.382 |
| second worked example | 0.457 | 0.464 | 0.378 | 0.400 | 0.421 | 0.373 |

Every other W file of every model is at 0.52 or above (OLMo-2-7B's two open-book W files 0.523 and 0.547; the six other models' W
files 0.554 or more). No L or T file of any model is below 0.5 (lowest: L 0.579 and T 0.613, both OLMo-2-7B's open-book files). The
new batch-1 check (section 4) reads the same numbers from the seven pilots' distribution files on the cluster and finds the same 12
files. The pilot read found no code fault behind them: OLMo-2-7B's scoring reproduces its stored probe exactly, and its greedy W
answers are in the answer list 108 and 109 times out of 112.

So W switches to its fallback wording for every model, set, version and worked example. L and T keep their main wording.

## 2. The fallback wording (fixed in the registration, unchanged)

Registration, Questions, "Fallback wordings, fixed now": W: `Which club won {match}, or was it a draw? Answer in the form "X beat Y" or
"X and Y drew".` Each worked example's question uses the same fallback wording (both examples; the open-book ones keep their score
sentence first). The matches, the clubs (fictional ones included), the answers, the true answers and the worked examples' answers do
not change.

One full W prompt in the fallback wording (A19, first question, first example):

```
Question: Which club won Germany vs Italy at the 2006 FIFA World Cup (Semi-finals, Westfalenstadion), or was it a draw? Answer in the form "X beat Y" or "X and Y drew".
Answer: Italy beat Germany

Question: Which club won Norwich vs Liverpool in the 2019-20 Premier League (Regular Season - 26, Carrow Road, 15 February 2020), or was it a draw? Answer in the form "X beat Y" or "X and Y drew".
Answer:
```

Its true answer stays " Liverpool beat Norwich".

## 3. The new question files

The 14 W files are replaced by their fallback twins, under the same names, in data/prompts_rv37/ (repo: rerun/rv37/data/prompts_rv37/;
cluster: data/prompts_rv37/). The twins are the stamped builder's own output (make_rv37_prompts.py md5
cab7bfc373062b8eb8e6386c5e41cb88, option --fallback). Each twin row also carries the builder's field "wording": "fallback". The 14
main-wording files and the stamped list are kept, not deleted, in data/prompts_rv37_superseded_wording_W_dec7/ (repo and cluster).

| File | Main wording (stamped) | Fallback wording (now live) |
|---|---|---|
| w_a19_real_ex1 | 5115bb079f36b8fbfec1bd91c58f5d40 | fc9294a4ae06f8ffac3900fad5dba359 |
| w_a19_fict_ex1 | d46bb4a2df6be7c85d80174073eda5ab | 4ee380095cb9d77ae4ba86e3a8065535 |
| w_b19_real_ex1 | 18d98d5578d7770a2a6433172da042bd | 4e6964d41f9ead7eb2a06250ef564790 |
| w_b19_fict_ex1 | 88631ceda5570e1fcbdb09c12769171d | 551b8cf932f0377c72ee6afee6cd1251 |
| w_b25_real_ex1 | 7b776d0a40810859387f204467c0977f | c918bbd9c0bad437c232ec80e6f7f60e |
| w_b25_fict_ex1 | 7ba57d2d80c5ab452c37a50306469af1 | 3dc05e31affb44027726475bd9653cf6 |
| w_a19_open_ex1 | 4d70b8136d20d69b0b9b5638a71d42ee | 024c01e93f197014700a73f913bb9667 |
| w_a19_real_ex2 | 6c45d1ffd485526a4f099ec68e1d8dff | f3985139686eb078ed2d86419ab4cc04 |
| w_a19_fict_ex2 | 76c18affa68ffb128bf55c9ab19cffb9 | 12a2f856a4f6dd9d68ed782ca71378d0 |
| w_b19_real_ex2 | 2ea2da631e4656ceccd9ba926eb6dd11 | 174a066eeab4240b806ca918a98c2f94 |
| w_b19_fict_ex2 | a1aa90e1d829ac3258982fe27b0ae292 | 7bd83e599bdc7301de7c55ed5a604b84 |
| w_b25_real_ex2 | b5d0678601b1770b45eb08992107d2f9 | a227fc6528ee8544d1e9cd308ad65ba0 |
| w_b25_fict_ex2 | f31307952b0c1502bc8e7b68a9ceea70 | f5f49b4c5676405762cd0d7a6b0a7996 |
| w_a19_open_ex2 | df9527508a7e94c927bc268fd43a68ad | db681dad21f5238115e7a83fda2b9fab |

- **The other 27 files** (6 for S, 7 for T, 14 for L) are unchanged, with the registration's md5s.
- **The question list** data/prompts_rv37/MD5SUMS (41 files, the builder's format and order) now has md5
  **f02a29d39ba6a829b882ab4d541ecfe7** (was 3197b903c4c1045966e3c03c0e794e0e, kept in the superseded folder).
- **manifest.json** (7346d08c21eecf42bc4dffb5e448d1e0) is unchanged. It records the builder's main-wording run, so its 14 W md5s are
  superseded by the table above.
- **Same bytes from every build:** the twins were built four times with the stamped builder and agree file for file: twice on the
  laptop (8:53 am ET, during the stamped dry run, and 9:57 am ET) and twice on the cluster (the stamped dry run's job 14130465, and this
  amendment's dry run). Each rebuild also reproduced the stamped list (MD5SUMS 3197b903...) exactly.

## 4. Code changes (new versions; every stamped file is left unchanged)

| New file (rerun/rv37/code/rv37/ = cluster code/rv37/) | md5 | Made from (stamped md5) | What differs |
|---|---|---|---|
| rv37_job_a1.sbatch | c22e68b94632b842f80c2ed18ff23053 | rv37_job.sbatch 6b09efa2451d0de5c92a9343ae8d9a9e | (a) the pinned question-list md5 is f02a29d39ba6a829b882ab4d541ecfe7 (was 3197b903c4c1045966e3c03c0e794e0e); (b) the stage wpilot, W's repeated pilot (section 5); (c) it calls read_rv37_a1.py |
| submit_rv37_a1.sh | 2ce62640e1dc6d516d5f44d72bab8ec9 | submit_rv37.sh 34a62dc7bafca4f69bbf38e1476f55f8 | (a) **the registered wording rule before batch 1**, round-wide (below); (b) the stage wpilot; (c) per model, batch 1 also needs the model's W re-pilot COMPLETED and a verified backup labelled wpilot that started after it ended; (d) the W re-pilot's measured GPU-hours enter the re-priced round total (the 8.5 pause); (e) it submits rv37_job_a1.sbatch and reads with read_rv37_a1.py |
| read_rv37_a1.py | a7e73d8fda15ba2776acc840d25c2daf | read_rv37.py 24c1992caec56a2c2bea7427a0bdb211 | (a) the stage wpilot (plan, expected outputs, read check, distribution tables); (b) the command `wording`, the wording rule's check. The pilot, batch-1 and batch-2 plans are identical to the stamped reader's (checked) |
| check_fallback_w_a1.py | 46fd3ade063280c6e4a21a3ae4709530 | new | the dry run's independent check of the 14 fallback W files (section 6) |
| dry_run_rv37_a1.sh | 6987a08f96eb2624bb6ec279722f46fa | new (modelled on dry_run_rv37.sh e6901e29e6ae807115569a48de369caa) | this amendment's free dry run |
| dry_run_rv37_a1_s5.sh | b955c34fe67c06d1f9dce34e13b99067 | generated from dry_run_rv37_a1.sh | its section 5 alone, byte for byte (section 6 says why) |

**The wording check before batch 1.** The pilot read found that submit_rv37.sh's batch-1 gate read only three things: the
reproduction PASS line, the same-scoring PASS line and the backup marker. It would have accepted batch 1 with W still in the main
wording. submit_rv37_a1.sh now runs `read_rv37_a1.py wording` once, before any batch-1 job, over all seven models. It refuses batch 1
for every model unless, for each of W, L and T, one of these holds:
- no pilot file of any model is below 0.5, and the live files of that form are in the main wording; or
- the form fired, its live files are all in the fallback wording, and its repeated pilot holds every file of that form, in all seven
  models, at or above 0.5. Only W's repeat is built here; a fired L or T would need its own dated, time-stamped amendment.
A missing or unreadable distribution file refuses. The masses are read from each stage's distribution file; a file that the job's own
flag marks below 0.5 counts as below even when its printed value rounds to 0.500.

**Not changed and still used:** rv37_forms.py, code/r19_audit.py, code/r7_probe.py, make_rv37_prompts.py, tokcheck_rv37.py,
stub_rv37.py, budget.py, the shared guard code/budget_dec7.py (d47a47cc5426f024797e85148a68f34f), backup_rv37.sh, cpu_tiny_rv37.sh,
cpu_shim_rv37.py and analysis/rv37_s.py (0af24f229d08c09cc52d514fbc2c4a94; it reads only the question files' metadata, and it already
takes a dropped form through its `--dropped` option).

**Retired:** submit_rv37.sh and rv37_job.sbatch must not be used again; every later rv37 submission uses submit_rv37_a1.sh. As a
safety net, the stamped rv37_job.sbatch now refuses the swapped question list (exit 5, "MD5SUMS is not the fixed one"; shown in the
dry run). A batch submitted by mistake through the old script would therefore stop within seconds of starting, before asking any
question, though it would still hold a GPU for those seconds.

## 5. W's repeated pilot (the registration: "before that form's pilot is repeated")

- **What runs.** For each of the seven models, one job of stage wpilot: the first 16 questions of every W, L and T file, scored in the
  pilot's own passes. W keeps its registered pass composition (one match's real and fictional W, L and T answers in one forward pass
  of 36 sequences; registration, Scoring), so L and T are scored again beside it. The memory check runs first, over the round's largest
  pass with the new W files (the fallback wording makes W questions a few tokens longer). Greedy answers are made for the 14 W files.
  Form S, the same-scoring grid check and the reproduction check are not repeated: they concern form S only, which is unchanged and
  passed its terminal gates at the pilot.
- **Cards.** Each model runs on the card recorded at its pilot (logs/rv37/cards_rv37.txt): RTX Pro 6000 for Llama-3.1-8B, Llama-3-8B
  and Mistral-7B; A5000 for Mistral-Nemo, Mistral-Small, Qwen2.5-7B and OLMo-2-7B. All stages of a model use one card model
  (registration, Cards), so a repeated pilot waits for its card; the 60-minute switch to an A5000 applied to the first pilot only.
- **Limits and guard.** The fixed pilot limits (0:12:00 for the 7-8B models, 0:15:00 Mistral-Nemo, 0:20:00 Mistral-Small), checked in
  squeue after each submission. The GPU-hour guard accepts each job only inside the round's cap of 10 and the Dec 7 limit of 80.
- **Command** (after this amendment is stamped; from the cluster folder, through tools/coord/cl.sh):
  `bash code/rv37/submit_rv37_a1.sh wpilot l31b l3b mn ms mi q7b o7b`. Its gate is batch 1's: the model's pilot COMPLETED with its
  terminal PASS lines and was backed up after it ended (all seven pass today, in the dry run's dry submission).
- **What is read** when all seven end, as at the pilot: (i) **the wording rule**: every W file of every model, under each example,
  closed-book and open-book, has a mean candidate mass of at least 0.5; (ii) the memory check's peak and the read check; (iii) greedy
  format for W, pooled per example (a flag); (iv) W's answer-distribution tables against the truth, read in full; (v) GPU-hours from
  sacct. The L and T values scored again are not readings: the registered L and T evidence stays the first pilot. They are compared
  with the first pilot for information only (the W sequences in the same pass change its padded length, so small rounding differences
  are expected).
- **Backup** before batch 1: `bash rerun/rv37/code/rv37/backup_rv37.sh wpilot results_rv37 logs/rv37 code/rv37 data/prompts_rv37`
  (from the laptop; it writes the marker that batch 1's gate needs).
- **Then batch 1,** through `submit_rv37_a1.sh b1 ...`, which runs the wording check first.
- **If the fallback also falls below 0.5 in any W file of any model,** W is dropped from the round, its readings are "not measured",
  and this is reported (registered). As the pilot read explains, (b1) then reads "not tested" (fewer than three knowing models with a W
  reading), P3 reads "voided" in every model, so (b2) also reads "not tested"; only part (a) is counted. The new check refuses batch 1
  in that case, because batch 1 as built includes W. How the drop is carried out is fixed now: W's questions stay in the batch passes
  in the fallback wording, so L and T keep their registered passes unchanged, and the analysis reads W as "not measured"
  (analysis/rv37_s.py `--dropped W`). The small change that lets the batch-1 check accept a recorded drop is not built; it would get
  its own free dry run, and its md5 would go in the run log, before batch 1.
- **Cost.** About 0.45 GPU-hours for all seven, estimated from the pilot's own logs: each job's elapsed time minus form S, the grid
  check and the greedy answers of the L and T files (Llama-3.1-8B 230 s, Llama-3-8B 281, Mistral-Nemo 194, Mistral-Small 322,
  Mistral-7B 280, Qwen2.5-7B 139, OLMo-2-7B 168; the node-disk copy and the model load dominate). At most 1.58 GPU-hours are held
  while the jobs run. The round's re-priced total becomes about 6.24 + 0.45 = 6.7 GPU-hours, below the 8.5 pause and the cap of 10.
  All rounds have used 0.832 of the 80 so far. Scoring W alone, without L and T, would save only about 0.02 GPU-hours and would change
  W's registered passes, so it is not done.

## 6. Free dry run of the changed parts (CPU only; no GPU)

CPU only; no GPU job was submitted. Two parts, because the cluster's CPU queue held this account's jobs (section 7, item 8).

- **Full dry run,** cluster job 14131301 (CPU partition, 1 CPU, 11:15 to 11:24 am ET): **115 checks passed, 3 failed.** All three
  failures came from one mistake in a test fixture, not in the checked code. To build a "nothing fired" case, the test raised
  OLMo-2-7B's printed W masses to 0.600 but left the pilot's 12 flag lines in place, and the new check correctly reads a flagged file
  as below 0.5. The fixture now keeps the flags consistent with the printed masses, as the job's reader writes them. While reading this
  log I also found that, when one model's repeat lacked a W file, the check refused correctly but also printed "W stays in the round";
  that message now appears only when every model's repeat is complete (four lines of the check's message logic; a new test checks it).
- **Section 5 again on the final code** (the wording rule and all stage gates; the only part these two fixes touch), run on the
  login node because it is light (13 seconds, one core), from dry_run_rv37_a1_s5.sh, whose section 5 is the final script's byte for
  byte (text md5 154cd06d8c950628e215ae923ff36d6f): **69 of 69 passed.** The other sections ran on code that is unchanged since: the job
  and submit scripts have the same md5s, and the final reader differs from the one the full run used (b5bff3a57b432892e17e72a13124964d)
  only in those four message lines (shown by undoing them, which gives that md5 back).
- **Laptop:** the independent check of the 14 W files passed (2,640 rows; 7 planted faults caught); analysis/rv37_s.py on the new
  files gives exactly the stamped run's lines (`--known-answer` 45 of 45; every scenario and every broken-on-purpose pair).

What the checks showed:
1. **Question files.** The job script's pin equals the live list's md5 (f02a29d39ba6a829b882ab4d541ecfe7); all 41 live files match it;
   the superseded list is the stamped one. On the cluster the stamped builder rebuilt the stamped list exactly (54 builder checks) and
   35 twins equal to the laptop's (list md5 653bd9fcf8c36a93967b7a8fa84f8218) and to the stamped dry run's. The independent check
   passed there too.
2. **Tokenizers,** all seven models, all 41 live files: 0 prefix mismatches and distinct answer spans. The longest sequence is now 204
   to 252 tokens (194 to 245 before; Mistral-7B 252), because the fallback W questions are a few tokens longer.
3. **The job with the stand-in model:** 28 jobs (7 models; the W repeat, pilot, batch 1 and batch 2) end with 49, 83, 22 and 28
   outputs. All 49 program calls have the right files, passes (W always with L and T), greedy files, memory check, model, compute type,
   card, offline Hub, no token and question limit. The W repeat runs no form S and no grid or reproduction check.
4. **Refusals.** The stamped rv37_job.sbatch refuses the swapped list (exit 5, "MD5SUMS is not the fixed one"). rv37_job_a1.sbatch
   refuses an existing output (exit 6), a W file put back in the main wording (exit 5), the same with a rewritten MD5SUMS (exit 5), an
   unknown stage and a card the model may not use (exit 2). The reader catches a planted missing row and a non-finite value at the W
   repeat (exit 7).
5. **The wording rule and the gates (final code, 69 of 69).** The real state today is refused (W fired in OLMo-2-7B's 12 files; no
   repeat yet). A clean repeat in all seven models lets batch 1 through to sbatch, and its hours enter the re-priced total. Each
   planted case is refused: the fallback at 0.49 in one file; a missing mass; a mass printed 0.500 but flagged below 0.5; one model's
   repeat missing; one W file missing from a repeat; L below 0.5 at the pilot; a missing pilot distribution file; W fired but the swap
   missing; the fallback live with nothing fired. Exactly 0.500 with no flag passes, and with nothing fired and the main wording live
   the check does not block. Per model, a repeat that did not complete, no wpilot backup, or a backup that started before the repeat
   ended each block batch 1. The seven W repeats' dry submissions on the real state ask for the recorded cards and the fixed limits,
   pass their gates, and the guard accepts all seven together (1.58 GPU-hours held; the round's sum 2.42 of its cap of 10). A planted
   reproduction failure blocks a repeat. The stamped dry run's 15 stage-gate and price tests (30 checks) pass on the new script.
6. **The real programs on a tiny random model (CPU).** The stamped tiny-model run of batch 1 passes on the live files. The real
   rv37_forms.py runs the W repeat's plan: 49 of 49 outputs complete and finite, 0 prefix mismatches, and the memory check ran on the
   largest pass, now 36 sequences of 248 tokens with Mistral-7B's tokenizer and 203 with OLMo-2-7B's (243 and 192 at the pilot).
   Mistral-Small's pilot peak was 16.2 of 23.6 GB at 207 tokens; its longest sequence is now 220, and the repeat's own memory check
   measures it on its card before any scoring.

**Backups (verified).** Cluster side: gdrive-new:backups/parser-rescue/2026-12-07/rv37/rv37_amend1_dryrun_20261207_113006.tar.gz (both
dry-run folders, logs, code, the live and the superseded question files; 2,315 files; md5 0dfe1669ff8a7a8bc22de9be9e70b90b on both
sides). Laptop side: gdrive-new:backups/parser-rescue/2026-12-07/rv37/amend1_laptop_outputs/ (rclone check, 0 differences). The
backup's marker line has the label amend1_dryrun, which no stage gate reads.

## 7. Departures from the registration (my diff, re-read line by line against it)

I re-read the diff of each new file against its stamped version, and each changed line against the registration. The question files
follow the registration exactly: the probed and the worked examples' questions use the fixed fallback wording, and nothing else in any
row changes except the builder's own field "wording" (checked on all 2,640 W rows without the builder). The registration does not say
how a form's pilot is repeated, how the rule is enforced in the scripts, or how a dropped form leaves the batches. These choices were
made here, before any repeated W value exists:

1. **L and T are scored again at W's repeated pilot.** This keeps W in its registered passes (W, L and T of one match in one pass).
   The repeated L and T values are not readings; the first pilot stays the registered L and T evidence.
2. **Form S, the same-scoring check and the reproduction check are not repeated.** They test form S only, which did not change.
3. **The repeated pilot uses the fixed pilot limits** (0:12:00, 0:15:00, 0:20:00). The registration fixes limits only for the pilot
   and the batches.
4. **Gates around the repeat.** The repeat runs only for a model whose pilot passed its terminal gates and was backed up (batch 1's
   gate). Batch 1 then also needs the model's repeat COMPLETED and a verified backup, labelled wpilot, that started after the repeat
   ended. This reads the registration's backup rule ("after each stage ... before the next stage") as covering the repeat.
5. **The scripts now enforce the wording rule** before batch 1; the stamped scripts did not. The check is stricter than the stamped
   code, as the registration's text requires. It is round-wide, as the rule is ("any pilot file of any model ... for every model"), so
   one model's missing repeat holds batch 1 back for all seven. It also refuses if L or T had fired (each would need its own
   amendment) and if any distribution file is missing.
6. **Time.** The W repeat's measured GPU-hours now count in the re-priced round total that the 8.5 pause reads. Batch limits are still
   computed from the first pilot's measured components; the fallback wording adds a few tokens to each W question, which the
   registered 1.3 margin covers. The 1.5-times-price ceiling is unchanged.
7. **If the fallback also fails,** W's questions stay in the batch passes and are never read, instead of leaving the passes. The
   registration says the form "is dropped from the round" and its readings are "not measured", without saying whether its questions
   are still asked. Keeping them asked keeps L's and T's passes exactly as registered, and it costs nothing beyond the registered price,
   which already includes W. The code for this branch is not built (section 5).
8. **The dry run ran in two parts** (section 6): the full run on the code before two small fixes, and its section 5 again on the
   final code, on the login node. The registration's own dry run passed in one run. A second full run was submitted but would have
   waited behind about 165 of this account's queued CPU jobs from another session, so it was cancelled before it started (no cost).
9. **Not departures, noted for the record:** the twins carry the builder's field "wording": "fallback"; manifest.json still records
   the main-wording build; the registration's third-draft note that the worked examples keep the main wording (its implementation
   reading 3) was superseded by review 3, minor 3, and the twins follow the final text (examples in the fallback wording).

## 8. What was not done

No GPU job was submitted or cancelled. Three of this work's own CPU dry-run jobs were cancelled before they started (14130920,
14130940, 14131990: queue waits and a code fix; none ran). W's repeated pilot was not submitted; batch 1 was not submitted; nothing was submitted for
rv38 or rv39. The registration file was not edited (md5 1e5d84fb20064958d9b0df580b3b5590 before and after). No file was deleted: the
replaced question files and the stamped list sit in the superseded folder, and the stamped code files are unchanged on the laptop and
on the cluster.
