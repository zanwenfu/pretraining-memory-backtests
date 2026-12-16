# Round rv34: the 5-shot answers, and one seed of each main-design real run, decoded again without the repetition penalty

Registered before any GPU job (this file is committed and time-stamped with OpenTimestamps first). The owner's yes, relayed by the
coordinator on Nov 17, 2026: re-decode the 5-shot answers of all nine models and one seed of each knowing model's main-design real
run without the repetition penalty, about 8.4 GPU-hours within the limit of 432.

## Why
- Blind review 26 (weakness 5, question 2) asked whether the decoding's repetition penalty (1.1) distorts 5-shot prompting.
- The check in notes/check_5shot_penalty.md (fc59f07, CPU only) found two things.
  - **5-shot is distorted.** The penalty counts prompt tokens, and the five demonstrations answer home_win and away_win but never draw.
    So in every 5-shot answer the result was chosen with "home" and "away" penalized and "draw" not.
  - **The symptoms.** Seven of nine models state a draw in 29.5-63% of 2019-20 answers, against a true 21.5%. All 93 malformed labels
    are 5-shot.
  - **The trained runs' result word was never penalized** (0 of 7,200 answers). The penalty does reach their score digits.
- **What saved answers cannot tell us:** how much the penalty moved the 5-shot names gain behind claim 28 and Figure 1's +8.5, or the
  5-shot numbers behind claim 16, Figure 2 and the 70B's 5-shot sentence in Section 4.2.

## Design (fixed now)
- **What is re-decoded.**
  - **5-shot, all nine models.** Llama-3.1-8B, Llama-3-8B, Mistral-7B, Gemma-2-9B, Gemma-3-12B, Llama-3.1-70B, Qwen2.5-7B, Qwen2.5-14B
    and Qwen3-8B, on the four 200-match tests (2019-20 and 2025-26, names shown and hidden): 36 files.
  - **Seed 42 of the real Premier League run** of Llama-3.1-8B, Llama-3-8B, Mistral-7B, Gemma-2-9B, Gemma-3-12B and Llama-3.1-70B
    (the main design's knowing models and Mistral-7B), on the same four tests: 24 files.
- **The only change is REP_PENALTY=1.0.** Hugging Face then skips the penalty.
  - Everything else is stored: code/rv17/eval_one_start.py (md5 96bc1635ae11cada547e53e9a9930f3b, unchanged); the stored adapters
    (runs_r7f2, runs_r8h1, runs_r8h3 known_real_s42).
  - Also stored: the demonstrations (data/prompts_r7f2/icl_demos_known.json) and the prompts (data/prompts_r7f2/test_*.jsonl).
  - Also stored: seed 42, temperature 0.1, top-p 0.9, the token limits (300 for 5-shot, 400 fine-tuned), batch 1, and each model's
    stored settings.
- **Cards.** Each file runs on the card type its stored answers came from, so the decode is otherwise repeatable:
  - the A5000 for the eight non-70B 5-shot runs (rv24's records; the Qwen runs' own job file, code/r8h1_job.sbatch);
  - the RTX Pro 6000 for the 70B's 5-shot (rv24) and for every seed-42 real run (rv18, rv19, rv23).
- **The queue** is code/rv34/rv34_queue.sbatch: rv24's queue (md5 2beb661e...) with the output folders, the Qwen settings and caps,
  and an empty do-not-run list changed. Plans come from make_plans_rv34.py, and submission from submit_rv34.sh with the GPU-hour guard
  budget.py (421.15 before rv34; the limit is 432).
- **Order.**
  1. The free dry run (dry_run.sh): every plan through the queue with a stand-in for Python. The repeat reader must fail on the
     stand-in answers and pass on the stored ones. The guard's self-test, and the submit script's refusals.
  2. **Repeats at the stored penalty, 8 answers per row:**
     - on the A5000, the eight non-70B 5-shot rows;
     - on the Pro, the 70B's 5-shot row and the six seed-42 real rows (all names-shown 2019-20).
     - Each must equal the stored answers byte for byte (read_rv34.py repeat). This proves each row's settings and card.
  3. One full file per model (names-shown 2019-20, penalty off), read in full before anything else.
  4. The other three tests per model in small batches: the A5000 models' 5-shot, then the Pro's rest. Each batch is read and backed
     up to Drive with MD5 before the next.
- **Price (the owner's OK):** about 8.4 GPU-hours, measured from the stored files' records. 5-shot is 3.57 for the six claim-28
  models and about 1.4 for the Qwen models; the six seed-42 real runs are about 3.4 at A5000 rates, less on the Pro.

## Stop rules (fixed now)
- **A repeat that is not byte-identical** stops that card's rows until the cause is found.
  - If a Qwen model's stored card cannot be matched, its four 5-shot files are decoded at both 1.1 and 1.0 on the A5000. This costs at
    most about 1.4 more GPU-hours, and only within 432. The analysis then compares those two decodes, not the stored answers.
- **Each full file must have 200 answers in the stored order**, or it is not used.
- **Stop and report before the next batch (surprises)** if any of these happens:
  - a seed-42 real file keeps the same result line in fewer than 95% of answers (the token check predicts nearly all);
  - a real file's exact accuracy moves by more than 5 points;
  - a 5-shot file has more malformed labels at 1.0 than at 1.1;
  - a 5-shot model's stated-draw share rises by more than 5 points at 1.0.
- **Every full file is read in full** against its stored file (read_rv34.py full):
  - the stated-result mix against the truth;
  - malformed labels;
  - exact accuracy at 1.0 and 1.1 with the paired difference (the check rv33 lacked);
  - the share of answers with the same result line, score line and text;
  - for the two seed-42 real runs with a one-start score grid (Llama-3.1-8B and Gemma-2-9B), how often the stated result is the
    grid's likeliest result, at both penalties.

## Analysis (rerun/rv34/rv34_s.py; known answer passes before any GPU job)
- **The stored answers and the new ones go through the paper's own code.**
  - Each model's 5-shot names gain comes from r18_s.prompted(), on each decode's 5-shot answers: net (shown minus hidden, 2019-20
    minus 2025-26), club-aware.
  - The trained-minus-5-shot names gains come from the same call. Claim 28's family is trained_reference_minus_5_shot_net, Holm over
    six, club_t.
  - Figure 1's value is Llama-3.1-8B's 5-shot names gain with its club-aware 95% interval.
  - Claim 16 and Figure 2: the fake Premier League arm's exact accuracy (all seeds, names-shown 2019-20) against 5-shot's, and the fake
    unknown-pool arm against the larger of 5-shot and the constant.
  - The 70B's 5-shot stated-result names gain is rv11_s.fav(), club-aware (Appendix "The higher-rated side", Section 4.2).
  - The 5-shot descriptions: exact accuracy, stated mix, malformed labels.
  - For each seed-42 real run, per test: exact accuracy at both penalties with the paired difference; same result line, score line and
    text; and the seed's net names gain at both penalties with their difference (club-aware).
- **The known answer.** With the stored answers standing in for the new ones:
  - every difference is zero;
  - every stored-decode value equals the paper's stored outputs: r18_s.json's 5-shot and trained-minus-5-shot names gains and claim
    28's family, Figure 1's +8.5, rv11_s.json's 70B value, and claim 16's models (all but Gemma-2-9B).

## Code (md5, identical on the cluster in code/rv34)
- rv34_s.py f3891900fe02160fec09122da9e4d9ef (the analysis); read_rv34.py d3950e102e0b552aca634446ed482c27 (the reader);
  rv34_queue.sbatch 869fb809d9523e99be139ae808eecb81; make_plans_rv34.py d57ed9120df87427d9b8e23080ed81de (the 20 plans' md5 list
  hashes to ea010ceb3534173e274d2b14f66a3895); submit_rv34.sh 8f1332fcd3709b52d60a3f08d87e1e03; budget.py
  01f99997353b78c1f5384c78449f2ace; dry_run.sh 706c1d9976deda229ee3c2f14fecf0f2; do_not_run.txt 2effd5bde5f2a315212085ddf2d2c3f8.
  Unchanged study code: eval_one_start.py 96bc1635ae11cada547e53e9a9930f3b.
- **Known answer: passes** (CPU job 13822572, 4 min 48 s, "KNOWN ANSWER PASSES []"). With the stored answers standing in for the new
  ones, both decodes give identical outputs. The stored decode reproduces r18_s.json's 5-shot and trained-minus-5-shot names gains,
  claim 28's family, Figure 1's +8.5, rv11_s.json's 70B value and claim 16's models.
  - Two bugs were found and fixed on the way: a dictionary key that could not be sorted, and the known-answer test reading the
    readings from the wrong level.

## Expectation (written before any job)
- **5-shot draws fall toward the truth** in the seven models that overstate them, and the malformed labels nearly vanish.
- **The 5-shot names gains move by a few points; the direction is unknown.**
  - Claim 28 keeps all three small models (Llama-3-8B, Mistral-7B, Gemma-2-9B) with probability 0.6.
  - Figure 1's interval stays above zero with probability 0.5.
- **The seed-42 real runs keep their result line** in at least 99% of answers. R6 (below) holds with probability 0.85.

## Reading rules (fixed now)
- **R1 (descriptive).** The 5-shot stated-draw share and malformed labels at 1.0 against 1.1 and the truth, per model.
- **R2, claim 28.** Re-read with the rv34 5-shot answers, by the paper's rule: the League Two run's net names gain minus 5-shot's,
  club_t, Holm over the six models. The claim names the models where it is significant.
- **R3, Figure 1.** The rv34 value with its club-aware 95% interval, by the paper's existing rule.
  - Lower end above zero: "Prompting alone shows a names gain too (X [lo, hi], unadjusted), so some of this memory predates
    fine-tuning."
  - Otherwise: "Prompting alone shows a names gain of X [lo, hi], not significant."
- **R4, claim 16 and Figure 2.** Recomputed with the rv34 5-shot exact accuracy. The claim names the models whose fake Premier League
  arm is below 5-shot, and Figure 2's lines move.
- **R5, the 70B's 5-shot sentence in Section 4.2.**
  - It stays ("With 5-shot prompting instead of fine-tuning, its result line, written first, does show some recall") if the rv34
    stated-result names gain has a club-aware 95% interval above zero.
  - Otherwise it becomes "With 5-shot prompting, its result line shows no detectable recall either".
- **R6, the trained runs.** For each of the six models, the penalty is "not material" if both of these lie inside ±3 points: the
  seed-42 net names gain's change (1.0 minus 1.1, club-aware 90% interval), and every test's exact-accuracy change (paired 90%
  interval).
- **R7, what replaces what.**
  - **rv34's 5-shot answers replace the stored ones** as the paper's 5-shot baseline everywhere: claims 16 and 28, Figure 1, Figure 2's
    lines, Table 1's 5-shot row, the 5-shot names-gain column, Appendix "The higher-rated side" and every other 5-shot number. They are
    swapped into both final trees as rv24 swapped the one-start answers, and the trees are rebuilt.
  - **The stored 5-shot values** for claims 16 and 28, Figure 1 and the 70B are reported side by side in an appendix paragraph that
    explains the token mechanism.
  - **The seed-42 real re-decodes replace nothing.** They are reported in that paragraph (R6).
- **What the paper says either way.**
  - **Always**, in Setup's decoding sentence: "5-shot answers are decoded without the repetition penalty. The penalty also counts
    prompt tokens, and the examples write home_win and away_win but never draw, so with it the 5-shot answers leaned toward draws
    (Appendix X)."
  - Claims 16 and 28, Figure 1 and Section 4.2 print whatever R2-R5 give, in their existing sentence forms. The paper's earlier phrase
    "which writes many draws" goes if R1 shows the draws gone.
  - **R6 holds:** one appendix sentence says that without the penalty the trained runs' result lines and accuracy do not materially
    change.
  - **R6 fails** for a model: Limitations adds "Without the penalty, seed 42 of <models> changes exact accuracy by up to X points
    (Appendix X)", and the appendix gives the table.
  - The registered rounds' list (Appendix D and the map) gains this round as a registered check of the baseline's decoding.
- **Any change to these rules after the first full file is read goes in the run log below, with its reason.**

## Run log
- **3:49 PM ET, the free dry run passes (CPU job 13822480, 57 s): 30 checks, 0 failed.**
  - Every one of the 20 plans ran through the queue with the stand-in for Python, into rv34_dry/: 60 full files and 15 repeat files,
    each with its .meta.
  - The full rows carry REP_PENALTY=1.0, the repeat rows the stored settings, and Qwen3-8B gets ENABLE_THINKING=0.
  - The repeat reader fails on the stand-in answers and passes when the stored first 8 answers stand in.
  - The guard's self-test passes.
  - The submit script refuses a full plan as a repeat, a repeat plan as full, and the 70B off the Pro.
