# Round rv35 B-1: the pool contrast decoded without the repetition penalty (registered before any GPU job)

Registered before any GPU job. This file is committed and time-stamped with OpenTimestamps first. The plan comes from the shelved
draft notes/draft_rv35_decoding_followup.md (tier B-1, P3, RB1 and the stop rules). Only B-1 is registered here.

## Approval
- **The owner's words** (read by the coordinator at 2:07 AM ET, Wed Nov 18): "i mean if those runs make sense and would make our paper
  stronger realistically we can still run them, just making sure you are not stuck and wasting time on not important things here".
- **The coordinator's decision:**
  - Run only B-1: the seed-42 pool contrast at 1.0 for the five small models. It is the one decoding check of the paper's primary
    measure, and it fits under the 434 GPU-hours the owner already approved.
  - A-all, A-two and the 70B add-on stay shelved. The names gain already has its one-seed table (Table tab:r6) and its Limitations
    line.
  - B-1 runs beside the rv34 paper build without disturbing it, and goes into the paper in a short follow-up rebuild.

## Why
- The paper's primary measure, the pool contrast, has no decoding check. The rv34 Limitations line says so: "We did not re-decode the
  fake-score runs, so the pool contrast has no such check."
- rv34 re-decoded only the real Premier League arm (seed 42). The pool contrast also needs the fake Premier League arm and both League
  Two arms.

## What runs
- **15 answer files.** Each is seed 42, names-shown 2019-20 (test_known19), for the five 7-12B main-design models: Llama-3.1-8B,
  Llama-3-8B, Mistral-7B, Gemma-2-9B and Gemma-3-12B.
  - Per model, three arms: known_fake (fake Premier League), unknown_real (real League Two) and unknown_fake (fake League Two).
  - Stored paths: r7f2/results/<arm>_s42__test_known19.json for Llama-3.1-8B; r8h1/results/<tag>/<arm>_s42__test_known19.json for
    the others. The plans list every row (rerun/rv35/plans).
- **The fourth arm, known_real (real Premier League), seed 42, at 1.0 is rv34's file.** It is already decoded and read
  (results_rv34/<stored path>), so nothing new runs for it.
- **Everything is as stored except REP_PENALTY=1.0:**
  - the answer code code/rv17/eval_one_start.py (md5 96bc1635ae11cada547e53e9a9930f3b);
  - the stored adapters (runs_r7f2/<arm>_s42, runs_r8h1/<tag>/<arm>_s42);
  - the prompts data/prompts_r7f2/test_known19.jsonl;
  - seed 42; temperature 0.1, top-p 0.9; each model's stored settings.
- **The queue** is rv35_queue.sbatch: rv34's queue (md5 869fb809d9523e99be139ae808eecb81) with only the round changed (output folders,
  the do-not-run list, messages). It is submitted only through submit_rv35.sh, which runs the GPU-hour guard first.

## Cards (from the card trace, cardtrace_rv34.py, jobs 13827421 and 13828062)
- **13 files were stored from the RTX Pro 6000** (rv19 and rv20, one start). They run on the Pro.
- **Mistral-7B's known_fake and unknown_fake were stored from the A5000** (rv24).
  - They run on the Pro only if a 1.1 repeat there (the first 8 answers) is byte-identical to the stored answers.
  - Otherwise they run on an A5000, their stored card, at the queue's cap.

## Order (each batch read in full with read_rv35.py before the next)
1. **The free dry run** (dry_run_rv35.sh, CPU only). Every plan runs through the queue with the stub, on both card paths. The reader and
   the scorer run on the stored answers standing in for the new ones (every change must be zero). The guard's self-test runs too.
2. **The repeats:** repeat_mi_fake.tsv, 2 rows at the stored penalty, LIMIT 8, on the Pro, 2 at once, limit 0:20:00.
3. **Batch 1, the first full file per model** (the unknown_real arm):
   - if both repeats are identical: first_pro_mi.tsv on the Pro, 7 rows at once (first_pro's 5 plus Mistral-7B's two fake arms),
     limit 0:40:00;
   - otherwise: first_pro.tsv on the Pro (5 rows at once) and mi_fake_a5000.tsv on an A5000 (2 at once), side by side, limit
     0:40:00 each.
4. **Batch 2:** rest_pro.tsv on the Pro, the other 8 rows at once, limit 0:40:00.
5. **The scoring:** rv35_s.py on all 15 files plus rv34's five known-real files, CPU only.

## Price (GPU-hours; the free Duke cluster, no money)
- **Expected actual,** from rv34's measured Pro rates, eight at once: Llama and Mistral 1045-1236 s a file, Gemma 1055-1535 s. A
  batch's wall time is about its slowest file.
  - All on the Pro: repeats about 0.05, batch 1 about 0.43, batch 2 about 0.43, so about 0.9.
  - If Mistral's fake arms go to the A5000 (about 920 s a file, at most 2 at once): about 1.2.
- **At full time limits:** repeats 0.33, batch 1 0.67 (or 0.67 + 0.67 with the A5000 job), batch 2 0.67.
  - Used before rv35: 421.15 + rv34's 10.29 = 431.44.
  - Even with every job at its full limit on the A5000 path: 431.44 + 0.33 + 1.33 + 0.67 = 433.77, under 434.
- **The guard** (rv35/budget.py) is rv34's, counting rv34's and rv35's jobs, limit 434. It checks used plus held plus the new job's
  full limit at each submission.

## Prediction (written before any GPU job)
- **P3:** the seed-42 pool contrast changes (1.0 minus 1.1) by less than 3 points in all five models. Probability 0.7.

## Reading rule (fixed before any GPU job)
- **The pool contrast, per model:**
  - it is ((known real - known fake) - (unknown real - unknown fake)), exact-score accuracy, seed 42, names-shown 2019-20;
  - it is computed at 1.1 (the stored answers) and at 1.0;
  - the change gets a club-aware 90% interval, pairing each match across the two decodes (r18_s.ev's club_t entry, as rv34's R6).
- **RB1, per model:**
  - "not material" if the change's 90% interval lies inside +-3 points;
  - "material" if the change's point is more than 3 points from zero;
  - "inconclusive" otherwise.
  - Clarified from the draft before any job. The draft also called it "material" when the interval leaves +-3 on both sides, which
    would call a wide interval centred on zero material.
- **The stored seed-42 pool contrasts** (the scorer's known-answer test in the free dry run) are +21.0 (Llama-3.1-8B), +27.0
  (Llama-3-8B), +18.5 (Mistral-7B), +21.5 (Gemma-2-9B) and +19.5 (Gemma-3-12B).

## Stop rules (fixed before any GPU job; read_rv35.py applies them to every file)
- **A repeat that is not byte-identical:** that adapter's file runs on the A5000, as above. The price is restated before the next batch.
- **U:** a file without 200 answers in the stored order is not used.
- **Stop and report before the next batch if any file has:**
  - **S1:** exact accuracy moving by more than 6 points against the stored file;
  - **S2:** the same result line in fewer than 85% of answers;
  - **S3:** any stated result's share, or the share of draw scores, moving by more than 10 points against the stored file;
  - **S4:** one score in more than 40% of answers and more than 10 points above the stored file's commonest score;
    - the draft said 40% alone, but Mistral-7B's stored known-fake file already writes 2-1 in 64.0% of answers (free dry run), so the
      rule is made relative before any job;
  - **S5:** more than 5 answers without a score line, and more than the stored file.
- **The answer-distribution check** (the memory rule): every file's stated-result mix, draw-score share and commonest score are
  tabulated against the truth and against the stored file, at batch 1 and at every file after it. read_rv35.py prints them.

## What the paper says (the coordinator's rule)
- **If the pool contrast changes by less than 3 points in every model:** the Limitations clause "we did not re-decode the fake-score
  runs, so the pool contrast has no such check" becomes one sentence with the result.
- **Otherwise:** the numbers are reported plainly to the coordinator before any text.

## Code (md5, as registered)
- rv35_s.py b9cfe682dc669bd20193a0f493e5541d (the scorer)
- read_rv35.py 8a3fd602323bfee1bb67bcb9a3aa5a38 (the reader and stop rules)
- rv35_queue.sbatch 1ca7bc189fad265c2462c32773280b35; submit_rv35.sh 690f584172c619e56384993fbf171241
- budget.py 7c60fe9831f3b994c75b17fb79835036; make_plans_rv35.py e8997aea297e723c0ac4b54818397372
- dry_run_rv35.sh 4c40397899f41763bb596e172412153c; do_not_run.txt 39b627948c1acd62ba7df302d5a1da46
- Plans:
  - repeat_mi_fake 792069fec4c387d9cb46bc9257ae1fa9
  - first_pro 6793470496cbb3923a95db116f6664ba
  - first_pro_mi cd75a4539edade0b73791d939bb0bd2e
  - mi_fake_a5000 8817a0acd7756ecddaa46c42cacd6ae3
  - rest_pro 1330ef182d7d520ec596492ab7ddd2b2

## Run log
- **2:17 AM ET, the free dry run passes, 17 of 17 checks** (job 13830846, CPU only).
  - Both card paths give exactly B-1's 15 files. Every full file asks for REP_PENALTY=1.0; the repeats ask for the stored penalty.
  - The queue refuses 8 Llama or Gemma processes on an A5000.
  - Nothing was written to the real results_rv35.
  - The reader on the stored answers: every difference is zero and no rule fires. The scorer's known-answer test passes. The guard reads
    431.44 of 434.
  - **The first attempt (13830810) failed two checks, both in my check code, not in the run code:**
    - a card check that mixed two plans' files;
    - a known-answer test that wanted the change to be exactly zero, where float rounding left 3e-15.
    - Both were fixed. Its folder was moved to rv35_dry.old_0218, not deleted.
  - The stored distributions it printed led to the relative S4 rule above.
- **2:18 AM ET, the repeats submitted:** 13830869 pr-rv35-repeat_mi_fake (Pro, 2 rows x 8 answers, stored penalty, limit 0:20:00).
  The guard read 431.78 of 434 with it held.
- **3:05 AM ET, still pending (reason: Priority).**
  - All 20 RTX Pro 6000 GPUs (fitz-45 to 49) are in use, by other users' jobs with 8 minutes to almost 3 days left.
  - Higher-priority Pro jobs wait ahead of it. Slurm's estimated start is 8:41 AM ET.
  - My watcher's 45-minute pending limit fired, as set. It is restarted with an 8-hour limit.
  - Nothing is changed in the plan. The A5000 queue is full too (62 jobs pending), so moving Mistral's two files there now would not
    clearly be faster.
- **3:07 AM ET, a packaging change only (the coordinator: each new Pro job waits hours).**
  - Cancelled 13830869 while still pending. It never ran, and nothing was written.
  - **The repeat gate moves inside batch 1's job:** rv35_gate.sbatch, submitted through submit_gate_rv35.sh. In one Pro job it:
    1. runs repeat_mi_fake.tsv (LIMIT 8, stored penalty);
    2. checks byte equality with read_rv35.py repeat;
    3. runs first_pro_mi.tsv (7 rows) if both are identical; otherwise first_pro.tsv (5 rows), writing the flag
       results_rv35/GATE_mi_fake.txt.
    - On "differs", mi_fake_a5000.tsv goes to an A5000 at once, as its own job.
  - **Unchanged:** the files, settings, plans, prediction, reading rule and stop rules.
  - Batch 2 (rest_pro.tsv) stays a separate job, submitted only after batch 1 is read in full against the stop rules.
  - **Free test** (test_gate_rv35.sh, job 13832156, CPU, the stub): 12 of 12 checks pass.
    - The "differs" branch: 5 files and the flag, no Mistral fake file on the Pro.
    - The "identical" branch: the placed repeats checked, not rewritten, then 7 files.
    - Penalty settings as registered; a second run is refused; nothing in the real folders.
  - **Price at full limits:** the gate job 1:00:00 (1.0) + the A5000 job if needed (0.67) + batch 2 (0.67). That gives
    431.44 + 2.33 = 433.77, under 434.
- **3:46-4:09 AM ET, the gate job 13832171 ran on compsci-cluster-fitz-47 (Pro; 22:46, 0.38 GPU-hours).**
  - **Repeat: it DIFFERS.**
    - Mistral-7B's known_fake: 5 of 8 answers identical to the stored A5000 answers.
    - Its unknown_fake: 8 of 8 identical.
    - So the gate ran first_pro (5 files) and wrote the flag. Both Mistral fake files go to the A5000 (mi_fake_a5000.tsv), as registered.
  - Batch 1's five unknown_real files: 200 answers each, 621-1270 s, all on the Pro. md5s are in rv35_reads/batch1_read.txt's job log.
- **4:10 AM ET, mi_fake_a5000 submitted at once:** 13833264 (A5000, 2 at once, limit 0:40:00). The guard read 432.49 of 434 with it.
  It is part of batch 1.
- **4:11 AM ET, batch 1 read in full (read_rv35.py full): a STOP RULE FIRES.**
  - **S2 fires for Llama-3.1-8B's unknown_real.** The same result line holds in 82.5% of answers, under the 85% bar.
    - Exact accuracy 20.5 -> 23.0.
    - Stated home/draw/away 64.0/19.5/16.5 -> 69.0/16.5/14.5 (true 45.5/21.5/33.0).
    - Draw scores 19.5 -> 16.5. Commonest score 1-0, 14.0 -> 17.5%. No missing score lines.
  - **The other four hold every rule:**
    - Gemma-2-9B: exact 30.5 -> 31.0, same result line 88.5%.
    - Gemma-3-12B: 17.5 -> 18.0, 92.0%.
    - Llama-3-8B: 27.5 -> 29.5, 96.5%.
    - Mistral-7B: 21.5 -> 22.0, 94.5%.
    - No result share or draw-score share moves more than 5 points.
  - **As registered, batch 2 (rest_pro.tsv) is not submitted.** This is reported to the coordinator for a decision.
- **4:12 AM ET, the coordinator's decision: continue, and submit batch 2.**
  - S2 fired only on how many result lines changed: Llama-3.1-8B's unknown_real, 82.5% the same against the 85% bar.
  - Exact accuracy and every result share moved by 5 points or less.
  - The owner passed the same kind of firing at 11:06 PM ET Nov 17, for the same reason. Without batch 2 there is no pool contrast.
- **4:11 AM ET, batch 2 submitted:** 13833288 pr-rv35-rest_pro (Pro, 8 at once, limit 0:40:00). The guard read 433.16 of 434 at full
  limits, with the A5000 job still held.
- **4:37 AM ET, both jobs COMPLETED.**
  - 13833264 (A5000, Mistral-7B's two fake arms): 26:27, 0.44 GPU-hours.
  - 13833288 (Pro, the other 8): 25:24, 0.42 GPU-hours.
  - All 15 files are in: 13 on the Pro, 2 on the A5000.
- **4:38 AM ET, the ten fake-arm files read in full (read_rv35.py full; rv35_reads/batch2_read.txt). Stop rules fire in three files:**
  - **S2, Llama-3.1-8B unknown_fake:** the same result line in 82.5% (exact 21.0 -> 19.5).
  - **S2, Mistral-7B unknown_fake:** 79.0% (exact 22.0 -> 22.5).
  - **S4, Llama-3-8B known_fake:** the commonest score 3-1 rises from 29.0% to 52.5% of answers (exact 5.5 -> 7.5).
  - The other seven hold every rule. No exact accuracy moves more than 4.5 points; no result share or draw-score share moves more
    than 3.5.
  - There is no next batch, so nothing more runs. The firings go to the coordinator with the scoring.
- **4:38 AM ET, the registered scoring submitted:** 13833694 (CPU; rv35_s.py md5 b9cfe682dc669bd20193a0f493e5541d, checked).
- **4:38 AM ET, the registered scoring** (13833694, 0:23; rv35_score/rv35_s.json, md5 34de76983c21ede42241437976c4c7a6; frozen in
  the repo as analysis/rv35_s.json).
  - **P3 FAILS.** The seed-42 pool contrast changes by more than 3 points in Llama-3-8B (+3.5). It changes by less than 3 in the
    other four.
  - **RB1:** Llama-3-8B "material". The other four "inconclusive": the point is under 3, but every 90% interval reaches past +-3.
    None is "not material".

    | Model | 1.1 | 1.0 | Change [90%] | RB1 |
    |---|---|---|---|---|
    | Llama-3.1-8B | +21.0 | +19.0 | -2.0 [-8.7, +4.7] | inconclusive |
    | Llama-3-8B | +27.0 | +30.5 | +3.5 [-2.9, +9.9] | material |
    | Mistral-7B | +18.5 | +17.0 | -1.5 [-6.9, +3.9] | inconclusive |
    | Gemma-2-9B | +21.5 | +19.5 | -2.0 [-8.1, +4.1] | inconclusive |
    | Gemma-3-12B | +19.5 | +22.0 | +2.5 [-2.0, +7.0] | inconclusive |

  - **Descriptive, not registered:** without the penalty every seed-42 pool contrast stays above zero, with its club-aware 95% interval
    lower end at +7.1 or more. Llama-3-8B's contrast grows (+27.0 -> +30.5).
  - **GPU:** rv35 used 0.38 + 0.44 + 0.42 = 1.24 GPU-hours. The guard reads 432.69 of 434 (its sacct count of rv34 and rv35 jobs, 11.54 on 421.15).
- **What the paper says:** the coordinator's rule for a change under 3 points in every model does not apply, so the numbers go to the
  coordinator plainly.
  - A proposed Limitations and Appendix A wording states the failure (notes/b27_pass_diff.md).
