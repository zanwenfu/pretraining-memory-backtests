# Round rv23: the 70B model's pool contrast and unlock, with one start token

**Status:** written Sun Nov 8, 2026, before any job of this round. The owner said "yes 62" at about 5:40 pm ET, raising the GPU limit from 35 to 62 hours for rv22 and this work; this round's own budget is at most 7.0 GPU-hours, pilots and copies included. Free Duke cluster.

## Question
Rounds rv18-rv20 re-decoded every smaller model's main results without the extra start token. For the 70B, only its real arm on names-shown 2019-20 was re-decoded (rv19 Part C). Its pool contrast, the main fixed test, and its real arm's unlock rest on two-start answers, which for this model change wholesale between GPU types. Do they hold with one start token?

## What is already seen
- rv19 Part C: the real arm on names-shown 2019-20, one start, three seeds (Pro). Exact 91.2% against 84.2% stored, the change from seed 42 (stored, its outlier seed); the score and result lines still disagree.
- The rv19 GPU check: on 16 answers the 70B's one-start answers are identical on the A6000 and the Pro; its two-start answers are 0 of 16 identical.
- **Stored, seeds 42-44, `analysis/rv23o_s.py --dry`:** pool contrast (2024-25 pool, as the paper's) on 2019-20 +81.00 [+53.74, +108.26], p 0.0005 (per seed +68.5, +90.0, +84.5); on 2025-26 +1.50 [-3.03, +6.03]; real-fake gap on 2019-20 +79.67, on 2025-26 +0.17 [-3.09, +3.43]; real arm's unlock +71.00 [+43.12, +98.88], p 0.005. Five seeds (paper): pool contrast +78.7, unlock +73.1; the dry run reproduces both within 1e-9.
- No one-start answer of the arms below has been seen.

## Design
No training. The stored adapters (`runs_r8h3/<arm>_s<seed>`; the 2024-25 arms `runs_r9g/l70i/post24_<real|fake>_s<seed>`), the r7f2 test prompts, `code/rv17/eval_one_start.py` (one line differs from the stored code: `add_special_tokens=False`), Llama-3.1-70B-Instruct copied to the node's disk (STAGE=1), 4-bit, batch 1, the stored sampling. RTX Pro 6000, two processes per card, as rv19 Part C. Seeds 42-44.
- **Core, 21 files:** names-shown 2019-20, known fake and both 2024-25 arms (the real arm is rv19's); names-shown 2025-26, all four arms.
- **Extra, 6 files, only if the price allows within 7.0:** the real arm on names-hidden 2019-20 and 2025-26, for its unlock.
- Outputs `results_rv23/l70i/one_start/`, pilots `results_rv23_pilot/`. Existing files are never overwritten. The stored answers stay the primary record.
- Not in this round: the 70B's League Two arms, the 2024-25 arm's unlock, 2021-22.

## Measures
`analysis/rv23o_s.py`, exact score, club-aware (`rv11_s.club_t`), seeds 42-44 pooled. Pool contrast (known real - known fake) - (2024-25 real - 2024-25 fake) on names-shown 2019-20 and 2025-26; real-fake gap on the known pool; one start minus stored; share. Unlock of the real arm on the four tests (extra only). One model, so no Holm.

## Predictions (fixed now)
- **P-p1:** the one-start pool contrast on 2019-20 is positive with its interval above zero. 0.95.
- **P-p2:** it is at least three quarters of the stored one, point estimate. 0.85.
- **P-p3:** one start minus stored on 2019-20 has an interval that includes zero. 0.8.
- **P-p4:** the one-start pool contrast on 2025-26 has an interval that includes zero. 0.9.
- **P-p5:** the one-start real-fake gap on 2025-26 has an interval that includes zero. 0.85.
- **P-u1 (extra only):** the one-start unlock is positive with its interval above zero. 0.9. **P-u2:** at least three quarters of stored. 0.85. **P-u3:** one minus stored includes zero. 0.8.

## Reading rules (fixed now)
- **P-p1 or P-p4 fails:** the 70B's pool contrast is not shown without the extra token (P-p1), or a pool difference appears after the cutoff (P-p4). Stop and tell the coordinator before anything else.
- **P-p2, P-p3, P-p5 or any P-u fails:** reported; the paper puts the one-start number beside the stored one.
- **All hold:** the appendix says the 70B's pool contrast (and unlock, if run) holds with one start token.

## Checks, in small steps
**Free, before any GPU:**
1. `analysis/rv23o_s.py --dry`: stored answers in the new answers' place cancel to zero; the five stored seeds give the paper's +78.7 and +73.1. Passed (above).
2. `rerun/rv23/rv23_check.py` broken on purpose: stored files in the new answers' place fail with no answer changed; another seed's file fails as closest to another stored file; a names-hidden file in a names-shown place fails on shape; an empty folder fails.
3. `rerun/rv23/rv23_queue.sbatch` with a stand-in for Python, every plan: each row starts with the right adapter (the 2024-25 arms from `runs_r9g/l70i`), at most two at once; a failing process and a missing adapter fail the job; a rerun skips finished files.

**Pilots, at once, in parallel:**
- **A6000 (the stored answers' card), two start, 12 answers each, one at a time:** the 2024-25 real arm on names-shown 2019-20 and the fake known arm on names-shown 2025-26 must repeat the stored answers exactly. This proves the adapter paths and settings for the arms rv19 did not touch. Cap 00:40:00.
- **Pro, one start, 16 answers each, two at once, 6 files:** every new arm kind and test kind (2024-25 real and fake, known fake on both seasons, the real arm on 2025-26 and names-hidden 2019-20). Rule: shape right, every answer parses about as often as stored, answers look as stored. Cap 00:35:00.

**Full:** two Pro jobs, two files at a time each, started together. Caps from the Pro pilot's measured times plus 15%, hh:mm:ss, checked in `squeue`. The extra six files join only if the GPU-hours used plus every cap stay at or under 7.0.
- **Price:** about 1,400 s per file at two per card (rv19 Part C: 1,324-1,415 s), so about 0.19 GPU-hours per file; copy 49 s on fitz-46, about 16 min on other nodes. Pilots about 0.6; core about 4.4; extra about 1.2; copies up to 0.5. Core alone about 5.5; with the extra about 6.7.
- **After each batch:** read the answers themselves and the checker, stop at the first surprise. **After the last:** results to Drive (`backups/parser-rescue/2026-11-08/rv23_70b_one_start`), verified.

## Free checks passed (5:55-6:08 pm ET, Nov 8)
- `rv23o_s.py --dry`: as above. `rv23_queue.sbatch` with a stand-in, every plan: every row has its own adapter (2024-25 arms from `runs_r9g/l70i`, the rest from `runs_r8h3`), the 70B base and the right code; at most the slots at once; a rerun skips all 21 finished files; a failing process and a missing adapter each fail the job.
- `rv23_check.py` broken on purpose: stored files in the new place fail with no answer changed; seed 43's file in seed 42's place, one answer changed, fails as closest to another stored file (199 against own 78); a names-hidden file in a names-shown place fails on shape; an empty folder fails; a repeat with one answer changed fails, and an exact one passes.

## Pilots (submitted 6:10 pm ET; Pro read 7:09 pm ET)
- **Pro, one start, job 13482233, fitz-46, 6:56-7:07 pm ET, 10:31 (0.18 GPU-hours).** Copy 50 s; 16 answers in 108-113 s per file at two at once, as rv19 Part C (about 1,375 s per 200). All 6 files have the right shape and every answer parses. The 2024-25 arms and the fake known arm repeat 8-13 of 16 stored texts with 0-7 lines changed, so the adapters are the right ones. The real arm's seed 42 changes wholesale (2025-26: stored 11 draws of 16, now none; names-hidden 2019-20: 0 texts the same), the seed-42 outlier rv19 traced to the extra token; not a surprise.
- **A6000 two-start repeat, job 13482232:** still waiting for a card at 7:11 pm ET. The full jobs go now; their answers are not accepted until it passes.

## Full core released (7:11 pm ET)
- **Priced from the pilot:** about 1,460 s per wave of two files (generation 1,375 s, loading about 85 s). Core 21 files in two Pro jobs: `plan_f1.txt` (10 files, 5 waves, cap 02:36:00) and `plan_f2.txt` (11 files, 6 waves, cap 03:04:00), each cap the waves plus 15% plus a slow copy (967 s). Jobs 13483639 and 13483640.
- **Budget:** used 0.18; caps released 2.60 + 3.07 + the repeat's 0.67, so at most 6.51 of 7.0. The 6 unlock files (about 1.2-1.5 more, cap 1.67) would pass 7.0 on caps, so by the note they wait for the core jobs' actual use and run only if used plus their cap stays at or under 7.0.

## Core job 1 read (10:09-10:20 pm ET, Nov 8)
- **Job 13483639, fitz-46 (Pro), 8:06-10:08 pm ET, 2:02:30 under a 2:36 cap (2.04 GPU-hours).** Copy 50 s; 10 of 10 files, 1,358-1,408 s each, `RV23 DONE`. rv23 used 2.22 GPU-hours so far.
- **8 of 10 files pass every rule** (shape, every answer parses, closest to its own stored file). Texts the same as stored 78-144 of 200, results changed 7-47.
- **Two fail only the closest-file rule, judged right:**
  - *2024-25 real arm, seed 43, names-shown 2019-20:* text 116 own against 128 for the 2024-25 fake arm's seed-43 file. The stored real and fake seed-43 files share 118 texts and 150 lines with each other, so the rule cannot separate them. Its sister files pass (own 124 and 110), it differs from this round's fake seed-43 file (hits 114 against 121), and the queue's adapter mapping passed the free test.
  - *Real arm, seed 42, names-shown 2025-26:* text 4 own against 58 for seed 43. The stored seed 42 is the outlier rv19 found: it shares 3-4 texts with the other seeds against 56 between them (stored 111 draws of 200, now 22). rv19's A6000 repeat proved this adapter right.
- **Pool contrast on 2019-20, per seed, one start against stored:** +90.5 (+68.5), +88.5 (+90.0), +86.0 (+84.5). Seed 42's rise is the real arm's outlier going away.
- **Budget:** used 2.22; caps outstanding 3.07 (job 2) + 0.67 (A6000 repeat), at most 5.96. Job 2 goes as is. The unlock's six files (cap 1.68) still wait for actual use.

## The unlock's six files released (10:12 pm ET, Nov 8)
- **Coordinator's decision:** run them now, in parallel with job 2, for speed, rather than after it. The 7.0 was the coordinator's price for this round inside the owner's limit of 62, not the owner's limit. With it, rv23 is at most 7.64 GPU-hours (used 2.22 + caps 3.07 + 0.67 + 1.68), so **this round can run over its own price by at most 0.64**; the whole account stays at most about 54.9 of 62.
- **Job 13484985** (`plan_extra.txt`, the real arm on names-hidden 2019-20 and 2025-26, seeds 42-44; 6 files, 3 waves at two at once; plan unchanged since the free test, no output exists yet; adapters `runs_r8h3/known_real_s42-44`). Cap 01:41:00 (3 waves x 1,460 s + 15% + a slow copy), confirmed in `squeue`. Pending at release.

## A6000 repeat: passed (read 1:05 am ET, Nov 9)
- **Job 13482232, fitz-08 (A6000), 12:36-1:04 am ET, 28:11 (0.47 GPU-hours), copy 1,227 s.** The unchanged two-start code repeats the stored answers 12 of 12 for the 2024-25 real arm (seed 42, names-shown 2019-20) and 12 of 12 for the known fake arm (seed 42, names-shown 2025-26). So the adapter paths and settings for these arms are the stored ones, and the full jobs' answers are accepted.
- Job 2 (13483640) on fitz-49 since 10:27 pm ET, copy 1,210 s, 10 of 11 files at 1,380-1,428 s; the unlock job (13484985) still waiting at 1:05 am ET. rv23 used 5.31 GPU-hours.

## Core done: job 2 read and the pool contrast (1:15-1:20 am ET, Nov 9)
- **Job 13483640, fitz-49 (Pro), 10:27 pm-1:15 am ET, 2:47:35 under a 3:04 cap (2.79 GPU-hours), copy 1,210 s.** 11 of 11 files at 1,344-1,428 s, `RV23 DONE`. All 21 core files: right shape, every answer parses. rv23 used 5.48 GPU-hours.
- **Two more files fail only the closest-file rule, judged right** (four in all with the two above):
  - *2024-25 fake arm, seed 42, 2025-26:* text 83 own against 89 for the real arm's seed 43; by parsed line its own stored file is closest (149, others at most 140).
  - *2024-25 real arm, seed 43, 2025-26:* text 82, tied with the fake arm's seed 44. On 2025-26 the stored 2024-25 files already share up to 84 texts across arms and seeds, so the rule is weak here. None of this round's six 2024-25 files on 2025-26 is identical to another, so each came from its own adapter. The same adapter on 2019-20 shows the same lean (stored home/draw/away 165/1/34 there and 170/8/22 here; one start 119/1/80 and 110/1/89). The A6000 repeat proved the 2024-25 adapter path.
- **`analysis/rv23o_s.py` (tree copy equals `results_rv23`; rv19's real arm on names-shown 2019-20):**

| Three seeds | One start | Stored | One minus stored |
|---|---|---|---|
| Pool contrast 2019-20 | +88.33 [+71.68, +104.99], p<0.001 | +81.00 [+53.74, +108.26] | +7.33 [-19.81, +34.48] |
| Pool contrast 2025-26 | +2.50 [-1.85, +6.85] | +1.50 | +1.00 [-5.68, +7.68] |
| Real-fake gap 2019-20 | +85.17 [+79.83, +90.50] | +79.67 | +5.50 [-24.25, +35.25] |
| Real-fake gap 2025-26 | +1.17 [-2.23, +4.56] | +0.17 | +1.00 [-3.65, +5.65] |

  Per seed on 2019-20: +90.5 (+68.5), +88.5 (+90.0), +86.0 (+84.5); share 109%. Levels on 2019-20, one (stored): real 91.2 (84.2), known fake 6.0 (4.5), 2024-25 real 49.0 (45.5), 2024-25 fake 52.2 (46.8).
- **P-p1 to P-p5 all hold.** No stop rule fires. The interval narrows mainly because seed 42's stored outlier goes away.
- **Saved:** `gdrive-new:backups/parser-rescue/2026-11-08/rv23_70b_one_start` (21 answers, 8 pilot files, code, the one-start code, 4 logs), `rclone check --one-way` 0 differences, 1:18 am ET. The unlock job (13484985) still waits for a card.

## The unlock, and the round done (4:32-4:36 am ET, Nov 9)
- **Job 13484985, fitz-49 (Pro), 2:56-4:31 am ET, 1:34:56 under a 1:41 cap (1.58 GPU-hours), copy 1,201 s.** 6 of 6 files at 1,377-1,468 s, `RV23 DONE`. Every answer parses. Seeds 43 and 44 pass every rule. Both seed-42 files fail only the closest-file rule: the stored seed 42 is the outlier (its names-hidden files call 85 and 112 of 200 draws; one start 33 and 32), now nearest seed 43; rv19's A6000 repeat proved this adapter. Judged right.
- **Real arm's unlock, three seeds:** one start +80.50 [+72.08, +88.92], p<0.001; stored +71.00 [+43.12, +98.88]; one minus stored +9.50 [-25.54, +44.54]; share 113%. Per seed +82.5 (+56.0), +76.0 (+79.5), +83.0 (+77.5). Names-hidden levels: 2019-20 11.7 (12.8), 2025-26 9.5 (9.5).
- **All 8 predictions hold** (P-p1 to P-p5, P-u1 to P-u3). No stop rule fired. Both intervals narrow, mainly because seed 42's stored outlier goes away.
- **GPU:** 7.06 GPU-hours in all by `sacct` (pilots 0.65, core 4.83, unlock 1.58), 0.06 over this round's own price of 7.0 and within the 7.64 the coordinator allowed. Copies took 50 s on fitz-46 and 1,201-1,227 s on fitz-49 and fitz-08. Nothing of this round is running.
- **Saved:** `gdrive-new:backups/parser-rescue/2026-11-08/rv23_70b_one_start`: 27 answers, 8 pilot files, code, the one-start code, 5 logs (`rclone check --one-way` 0 differences, 4:34 am ET), and `summary/` with `rv23o_s.json` and `rv23o_s.py` (checksums match). The tree holds `rerun/rv23/results` (27 files).
- **For the next rebuild:** `analysis/hidden_names.py` and `analysis/rv9_s.py` must list rv23 among the re-decoded rounds before any rebuild reads the tree, or they will count these answers as new arms.
