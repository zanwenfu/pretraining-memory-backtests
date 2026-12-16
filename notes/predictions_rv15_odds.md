# APPROVED (variant B): the skilled-forecaster arm (a forecaster's probabilities in the prompt)

**Status: APPROVED for variant B by the owner at 1:25 am ET, Nov 4, 2026 (the owner's word: "yes", in reply to the coordinator's 1:22 am report asking for a yes on variant B with a limit of 20 GPU-hours on the free Duke cluster, pilot first). Variant A is NOT approved (the odds site's terms are unresolved). The predictions and reading rules below are fixed as of this commit, before any rv15 job. Originally: DRAFT, written 10:20 pm ET, Nov 3, 2026, after blind review 15 (notes/review_blind15_nov3.md, W1 and Q1). Not
approved; nothing is run.** It needs the owner's yes: GPU time on the free cluster; for variant A also the
football-data.co.uk terms and the Ethics statement. Variant B was added at 10:23 pm ET at the coordinator's request. The predictions below are not fixed until the owner approves this note. Any change after the approval
is recorded here with its time.

## Question

Every significant effect in the paper is on exact scores. After the cutoff the models are below simple baselines. The
reviewer asks whether the unlock survives when the model already has the market's view: closing odds in the prompt,
graded on the result by a probability score (RPS).

**Two inputs.**
- **Variant A:** the bookmakers' closing odds.
- **Variant B:** our own statistical forecaster's result probabilities (Dixon–Coles, below). It is built only from the
  API-Football records we already hold, so no third-party odds enter training.

Everything else is the same for both.

## Design

- **Models.** Llama-3.1-8B and Gemma-2-9B (knowing) and Qwen2.5-7B (not knowing). We fine-tune the instruction-tuned
  versions, as in the main design.
- **Training.** The real Premier League arm: the same 192 matches of 2016–18, the same targets as the main design (result line, then score),
  the same settings (three epochs, batch 16, 4-bit, seeds 42–44). The only change is one prompt line after the match line:
  the match's closing odds (A), or the forecaster's home/draw/away probabilities (B).
- **Tests.** The four 200-match tests of the unlock (2019–20 and 2025–26, names shown and hidden). Each prompt carries its
  own match's forecaster line, with names shown or hidden.
- **Read-outs.**
  1. Exact-score accuracy and the unlock (Eq. 1), as in Table 2.
  2. The RPS on the result from the score grid (r9g_grid.py, 0-0 to 5-5, summed to home/draw/away), on all four tests.
  3. The market's RPS from the closing odds, and in B also the forecaster's own RPS.

## Measures (all club-aware, paired by match, seeds pooled)

- **Primary: the RPS unlock.** (RPS names hidden − RPS names shown) on 2019–20, minus the same on 2025–26. Positive means
  names help before the cutoff more than after. Holm over the two knowing models.
- The exact-score unlock (Eq. 1) with the forecaster line in the prompt.
- The arm's RPS against the market's, each season, names shown.

## Predictions (fixed at approval, Nov 4, before any run; variant B)

- **P-o1.** In both knowing models the RPS unlock is positive and its interval excludes zero after Holm.
- **P-o2.** In Qwen2.5-7B the RPS unlock is within ±0.01 (90% club-aware interval).
- **P-o3.** The exact-score unlock with the forecaster line stays significant in both knowing models, within 10 points of the main
  design's (+25.6 and +21.7).
- **P-o4.** After the cutoff, no arm's RPS beats the market's (the interval includes zero or favours the market).
- **Coordinator's probabilities, written before any run:** P-o1 in at least one knowing model 0.4, in both 0.25 (with a near-market forecast already in the prompt, a fine-tuned model may mostly copy it, leaving little room for recall to move the result probabilities; the usual Llama-3.1-8B arm's RPS edge before the cutoff was not significant); P-o2 0.7; P-o3 0.7; P-o4 0.85.

**Reading rules (fixed).** If P-o1 holds in both knowing models, the paper says recall still improves the result
probabilities before the cutoff when a skilled forecast is in the prompt. If it holds in neither, it says the recall seen in
exact scores does not reach the result probabilities once a skilled forecast is given. If it holds in one, it reports both.

## Variant B: our own forecaster (analysis/rv15f_s.py, CPU)

- **Model.** Dixon–Coles (Poisson goals with club attack and defence, home advantage and the low-score correction). For each
  match day it is fitted on every finished Premier League and Championship match of the earlier calendar days within 1,095
  days, down-weighted by age (xi 0.0019 per day, Dixon and Coles's rate; set before any test, not tuned).
- **Coverage.** Every target gets probabilities, with no gaps and no club short of history: 192 of 192 pool matches, 200 of
  200 in 2019–20 and 200 of 200 in 2025–26. Each fit uses 2,605–2,868 earlier matches.
- **Skill.** RPS on the 200 test matches, lower is better; intervals bootstrap over matches:

| Test | Forecaster | Market | Forecaster − market | Base rates | Share of the market's skill over base rates |
|---|---|---|---|---|---|
| 2019–20 | 0.211 | 0.209 | +0.001 [−0.006, +0.009] | 0.235 | 95% |
| 2025–26 | 0.204 | 0.198 | +0.006 [−0.001, +0.012] | 0.225 | 79% |

- **What it means.** In neither season is the forecaster shown to be worse than the market. It beats base rates in both
  seasons, and its favourite agrees with the market's in 90% and 88% of matches.
- **Data.** The per-match probabilities stay with the private raw records (git-ignored); only these summaries are
  committed.
- **Caution.** The prompt already shows both clubs' Elo ratings, league positions and goal rates. The forecaster condenses
  that information into a calibrated forecast; it adds no new source.

## Variant A data: closing odds coverage (checked on the files we have; summary counts only)

- **2019–20 test (200 matches).** All 200 match a row of the football-data.co.uk season file. The market-average closing
  odds (AvgCH/D/A), Bet365 closing and Pinnacle closing are present for all 200.
- **2025–26 test (200 matches).** All 200 match. The market-average and Bet365 closing odds are present for all 200.
  Pinnacle closing is present for only 112 of the 200 (210 of 380 in the season file).
- **2016–18 training pool (192 matches: 98 from 2016–17, 94 from 2017–18).** Not checked: those two season files are not
  on disk. The owner downloaded only the two test seasons, by hand, on Oct 25.
  - From memory, unverified: the pre-2019 files carry Pinnacle closing odds, but not the market-average or Bet365 closing
    columns, which start in 2019–20.
  - If that holds, no single closing source covers all three periods. The fallback would use Pinnacle for training and
    2019–20, and the market average for 2025–26. A switch inside one season would be the same for names shown and
    hidden. A switch between seasons is a small confound for the unlock and would be stated.
  - The owner would download the two files by hand (the site forbids automated access), and coverage is checked before
    anything else.
- **Terms.** The site says its data is "for private individuals only, NOT commerical or data training products using
  automated bots/scrapers/AI". Putting odds into fine-tuning prompts is a use beyond evaluation. The owner decides whether
  this research use fits. The Ethics statement would need a sentence saying odds enter the prompts. The CSVs stay
  git-ignored and are never published.

## Price (analysis/rv15_price.py, from the cluster's accounting and logs; free Duke CS cluster, no paid credits)

The price is the same for A and B: the forecaster line is about the same length either way. One job per adapter on one A5000. Stage times come from jobs of the same type: training and answers from the round-10 and
round-8 jobs, and grids from the rv14 Llama-3.1-8B grids (1,570 s per 200-prompt test). The other models are scaled by
answer time, with a 10% margin for the odds line. As a check, the formula gives 4,170 s for the rv14 job whose accounting
says 3,947 s (6% high).

| Read-out | Per seed (3 adapters) | Full, 3 seeds | Wall clock, 9 GPUs at once |
|---|---|---|---|
| Grids in a row (the job script as it is) | 8.5 GPU-h | 25.6 GPU-h | 3.9 h |
| Grids sharing the GPU like the answers (a small script change, timed in the pilot) | 5.2 GPU-h | 15.6 GPU-h | 2.4 h |
| A result-probability target read from the text, no grid (needs a target design first) | 1.9 GPU-h | 5.7 GPU-h | 0.9 h |

- **Pilot (separate):** one epoch, 8 prompts per test and 4 grid prompts for each model, about 0.7 GPU-h. It checks the odds
  line, the parse rate (100% required) and the grid. The grids' sharing is timed here.
- **Then:** seed 42 of all three models runs to the end (5.2 GPU-h with shared grids) before seeds 43–44 are released.
- **Note on earlier prices.** The rv10 price script's answer-probability rate underprices r9g_grid.py about fourteenfold (0.54 against 7.8 s per prompt for Llama-3.1-8B).
  These prices use the measured grid times instead.

Recommended if approved: variant B with shared grids, 15.6 GPU-h plus the 0.7 GPU-h pilot, with a limit of 20 GPU-h. Variant A
costs the same but needs the owner's decision on the odds site's terms.

## Run plan fixed at approval (1:25 am ET, Nov 4)
- Variant B only, with grids sharing each GPU as the answers do. Limit: **20 GPU-hours** for the whole round, pilot included; hard per-job time caps so the round cannot pass it; a running total from sacct at each gate.
- Order: (1) pilot, one epoch per model, 8 prompts per test and 4 grid prompts, checking the forecaster line, a 100% parse rate and the grid, and timing the shared grids; (2) seed 42 of all three models to the end, answers and grids checked; (3) seeds 43-44 released together.
- If the pilot shows shared grids slower than priced so that the full round would pass 20 GPU-hours, the 2025-26 names-hidden grid for seeds 43-44 is dropped first and the change is recorded here before release; no other design change without the owner.

## Implementation, recorded before any job (1:31 am ET, Nov 4)
- **Forecaster line.** One line goes after the match line of every user turn:
  `Forecast (statistical model): home win 45%, draw 27%, away win 28%`. The percentages are rounded to whole numbers and
  are the same in a match's names-shown and names-hidden prompts. They come from `analysis/rv15f_s.py`.
- **Evaluation-loss file.** The forecaster now also covers the 32 Premier League 2018-19 matches of the training runs'
  evaluation-loss file (`eval_small`), so every prompt in training carries the line.
  - Coverage: 192/192 pool, 32/32 eval, 200/200 and 200/200 tests.
  - The earlier sets' numbers are unchanged.
- **Prompts.** `rerun/rv15/make_prompts_rv15.py` writes them to `data/prompts_rv15` on the cluster. The files and the
  per-match probabilities are private and never committed.
  - Each of the six files has the line in every row (192, 32, 200 × 4).
  - Checksums of the six files: 2fe8a654335c3417, 3eeceab6c9322b18, 9e3e425da40ae2be, f026f250d0929c0a,
    7ea1766ce4764163, ee3167ce76b9d16b.
- **Job.** `rerun/rv15/rv15_job.sbatch`: one adapter per job.
  - It checks the line in all six files before training, then trains, answers the four tests, then makes the four score
    grids. Answers and grids share the GPU at PAR: 2 for Gemma-2-9B and 3 for the others on 24 GB cards, and 4 on cards
    of 40 GB or more.
  - Settings per model are as in the main design: Gemma-2-9B with MERGE_SYSTEM=1, COMPUTE_DTYPE=bfloat16, ATTN=eager.
  - Outputs go to `results_rv15` and `runs_rv15` (`_pilot` for the pilot). Nothing existing is overwritten.
- **Caps.** Each pilot job is capped at 40 min. Seed 42's caps are 2:15 (Llama-3.1-8B), 3:30 (Gemma-2-9B) and
  2:00 (Qwen2.5-7B), 7.75 GPU-hours at most. Seeds 43-44 get caps set from seed 42's measured times, so the round cannot
  pass 20 GPU-hours.

## Pilot, first try, and the fix (recorded 1:55 am ET, Nov 4, before any rerun)
- **Llama-3.1-8B (13260355_0, RTX Pro 6000, 3:55): completed.**
  - All four grids are sound: 4 prompts each, 108 finite log-probabilities per prompt.
  - The forecaster line was present in all six files.
  - Parse: 8/8 on three tests, but **5/8 on 2025-26 with names shown**. Three result lines name a club ("Prediction:
    Fulham", "Aston Villa", "Aston Villa win"); their scores parse. The main design's three-epoch arms parse 200/200.
- **Gemma-2-9B (13260356_0, A5000, 7:25) and Qwen2.5-7B (13260357_0, A5000, 4:05): FAILED in the grid stage, CUDA out
  of memory.** Two Gemma grid processes held 10.8-11.0 GiB each, and three Qwen grid processes 6.1-9.0 GiB, on 22 GiB
  cards.
  - Their training and answers finished first.
  - Parse: Gemma 31/32 (one result line holds reasoning text, on 2025-26 with names shown); Qwen 32/32.
- **GPU use so far:** 0.26 GPU-hours (accounting).
- **Fix.** This is a scheduling change only; the design is unchanged.
  - `rerun/rv15/rv15_job_v2.sbatch` sets the number of grid processes per GPU from the card's memory: (GB − 2) / 12 for
    Gemma-2-9B and / 10 for the others, between 1 and 4. So A5000s get 1 Gemma or 2 others, A6000s 3 Gemma or 4 others,
    and RTX Pro 6000s 4. Processes start with expandable_segments.
  - Gemma-2-9B is pinned to 48 GB or 96 GB cards (A5000 nodes excluded). On an A5000 its grids would run one at a time,
    which would push the round past 20 GPU-hours.
  - Llama-3.1-8B and Qwen2.5-7B may use any of the three card types. On A5000s their grids run two at a time, which is
    the same number of rounds as priced.
- **Rerun pilot.** Gemma-2-9B on a 48/96 GB card, and Qwen2.5-7B pinned to an A5000 to test the tight case, each capped
  at 30 min. The saved adapters and answers are reused, so only the grids run.

## Coordinator's decision on the pilot's parse gate (recorded 1:58 am ET, Nov 4, before seed 42 is submitted)
- **The pilot's 100% parse gate failed.** Llama-3.1-8B parsed 29/32 and Gemma-2-9B 31/32, all four misses on 2025-26 with names shown. Qwen2.5-7B parsed 32/32.
- **Checked by the coordinator in the raw answers and the parser.**
  - The misses are on the Prediction line only (a club name, or reasoning text). Every Score line parses.
  - The parser reads the two lines separately (`rerun_numbers.load_rows`: `t` from the Prediction line, `s` and `g` from the Score line).
  - The exact-score unlock (P-o3) reads only the Score line. The RPS read-outs (P-o1, P-o2, P-o4) read only the score grid.
  - So no registered prediction reads the failed line. Only the descriptive "copy" read-out does.
  - The pilot cannot say whether one epoch or the forecaster line causes the misses: the main design's one-epoch pilots were run on 2019-20 only, and its three-epoch arms parse 200/200.
- **Decision: seed 42 is released as step (2) of the run plan, once both grid reruns pass, with a stop rule fixed now.**
  - Seed 42 trains the full three epochs, so it is the real format test. It is itself a gate before seeds 43-44.
  - **Stop rule.** If any of seed 42's 2,400 answers has an unparsed Prediction or Score line, or any grid prompt lacks 108 finite log-probabilities, seeds 43-44 are not released, and the coordinator reports to the owner first.
  - Nothing in the design, the predictions or the reading rules changes. The cost stays inside the limit: about 5.2 GPU-hours, capped at 7.75.
- **This was reported to the owner** in the next status report, as a failed gate passed on the coordinator's call.
- **Club-naming surprise thresholds** (coordinator, recorded 2:08 am ET, Nov 4, before any seed-42 result is read). For
  names-hidden answers, each test and seed, against the main design's arm, any of these counts as a surprise:
  - a share naming any club more than 15 points from the main design's (either way);
  - a share naming one of the match's own clubs more than 10 points above the main design's;
  - more than 5% naming both of the match's own clubs (the main design: never).
  `analysis/rv15r_s.py` applies these thresholds.

## Seed 42: two jobs would hit their caps; the change (recorded 3:26 am ET, Nov 4, before acting)
- **Logs at 3:25 am ET.** A5000, two grids at once: Llama-3.1-8B 17.3-17.9 s per prompt per process, Qwen2.5-7B 16.3-17.1
  s. That is about 8.6 s per prompt per card, no better than the 7.8 s measured for one grid at a time, so sharing buys
  nothing on an A5000 and the price was optimistic. Projected ends of the 2025-26 pair: about 4:37 am and 4:38 am ET,
  against caps of 4:20:48 and 4:13:21. `r9g_grid.py` writes only at the end, so a timeout would lose all of that pair's
  work. Gemma-2-9B on an RTX Pro 6000, four at once, is at 15.7 s per prompt per process and is fine.
- **Change (scheduling only; the design is unchanged).** For each of those two jobs, as soon as both 2019-20 grid files
  exist and pass the check (200 prompts, 108 finite log-probabilities each), the job is cancelled, losing only a few minutes
  of the 2025-26 pair. The adapter then resumes with `rerun/rv15/rv15_job_v3.sbatch`, pinned to 48 or 96 GB cards. It reuses
  the saved adapter, answers and grids, so only the 2025-26 grids run. Cap 1:20:00: even at the A5000's speed the two grids
  and the card check take about 62 minutes.
- **Card check, threshold fixed now.** These two adapters would have 2019-20 grids from an A5000 and 2025-26 grids from a
  larger card, and the primary measure is a difference between the seasons. Before the remaining grids, the resumed job
  reruns 4 prompts of its finished 2019-20 names-shown grid to a separate file and compares them with the A5000 values
  (`rerun/rv15/rv15_cardcheck.py`). **If the largest absolute log-probability difference is above 0.01, the job stops before
  the remaining grids run**, and this is reported to the coordinator.
- **If the card check stops** (coordinator's yes in advance; recorded 3:29 am ET, Nov 4, before any seed-42 grid result is
  read). The resumed job does not stop outright. It makes all four grids of that adapter on the larger card, in a separate
  folder (`results_rv15/grid_samecard`), so both seasons come from one card. The A5000 grid files stay untouched in
  `results_rv15/grid`.
  - **Which set the analysis reads, fixed now:** `analysis/rv15r_s.py` reads the same-card set for any adapter that has
    it, and otherwise the usual folder. It reports which set each file came from.
  - The resumed jobs use `rerun/rv15/rv15_job_v4.sbatch`, capped at 2:10:00 instead of 1:20:00, because four grids could take
    about 1:45 at an A5000's speed. Both caps together are 4.33 GPU-hours at most.
  - If used plus projected GPU-hours would pass 20, the analyst stops and tells the coordinator first.

## Card-check surprise and the test of its cause (recorded 3:45 am ET, Nov 4, before the test starts)
- **The surprise (rule 7).** The same adapter's score grid on an A5000 and on an A6000, 4 prompts: largest log-probability
  difference 0.563 (Llama-3.1-8B) and 0.379 (Qwen2.5-7B); largest change in result probabilities 0.014 and 0.018. Both cards
  are the same chip generation, and `r9g_grid.py` sets eval mode and uses fixed batches, so rounding alone should not give
  this much. Seeds 43-44 stay held until the cause is known.
- **Coordinator's first suspect:** the 4-bit model is re-quantised at every load, so each process may hold a slightly
  different model. **Read in bitsandbytes 0.50.2 (torch 2.14.1, transformers 5.20.2, peft 0.21.2, accelerate 1.15.0):**
  double quantisation takes the mean of the block scales and quantises them with a fixed map. The Python path has no quantile
  estimate and no random draw. The native kernels were not read, so only the test can settle it.
- **Test (scratch files only; one A6000, Llama-3.1-8B's seed-42 adapter, first 16 prompts of the 2019-20 names-shown test,
  cap 25 min).**
  1. `r9g_grid.py` twice in a row as separate processes (separate loads).
  2. One process: load once, score the same prompts twice (`rerun/rv15/rv15_loadtest.py`).
  3. One more load, hashing every saved tensor of the quantised model, compared with the hash from step 2.
  Reported for each comparison: the largest log-probability difference and the largest result-probability change, for run 1
  against run 2, within one load, each against the A5000 values, and each against the matching rows of the A6000 same-card
  run once those exist. Library versions, node, driver and CPU are logged.
- **How to read it (fixed now).**
  - Two loads on one card differ about as much as the two cards: it is load-to-load noise and the card is not the cause.
    The same-card fallback was then harmless but does not remove the noise.
  - Two loads agree closely (largest log-probability difference under 0.01) but the cards differ: it is a real card or node
    effect, and every cross-card comparison needs auditing.
- **Also, when the same-card grids finish:** over the 400 prompts per model, the mean and SD of the per-match RPS difference
  (x 100) between the two sets and the largest absolute difference, set beside this experiment's ±1 band for Qwen2.5-7B and
  the no-reasoning result of 2.2 [0.4, 4.1], and a list of every RPS comparison in the paper whose two sides came from
  different cards. Nothing in the paper changes yet.

## Plan for seeds 43-44: NOT RELEASED (recorded 3:56 am ET, Nov 4)
- **Not released.** Release needs the coordinator's yes, after two things: the load test has settled the cause of the card
  difference, and the seed-42 gate has passed.
- **Cards and caps.** All six adapters on RTX Pro 6000 cards only (`--gres=gpu:rtx_pro_6000:1`), with caps of 1:30
  (Llama-3.1-8B), 1:30 (Qwen2.5-7B) and 2:00 (Gemma-2-9B): at most 10 GPU-hours. With about 8.2 used by the end of seed 42,
  that is at most about 18.2, and about 14.4-15.1 expected.
- **Why.** Measured grid speed in seconds per prompt per card: A5000 8.7 (Llama-3.1-8B) and 8.3 (Qwen2.5-7B), A6000 7.0 and 6.6
  (first 25 of 200 prompts), RTX Pro 6000 3.9 (Gemma-2-9B, four at once) and 3.2 (Llama-3.1-8B, one at a time, earlier jobs).
  Keeping those two models on A5000s would come to about 20.9 GPU-hours, past the limit. Any 48 or 96 GB card could reach
  about 21.
- **Mixed cards across seeds.** Llama-3.1-8B's and Qwen2.5-7B's seed 42 grids come from an A6000 and their seeds 43-44 grids
  would come from RTX Pro 6000s. Each adapter's four grids stay on one card, so the unlock, a difference within one adapter,
  should not be touched. Level comparisons could be, such as the arm's RPS against the market's. So those level comparisons
  are reported per seed as well as pooled, and it is flagged if seed 42 sits apart from seeds 43-44.

## Load test result and the next small test (recorded 3:57 am ET, Nov 4)
- **Result (job 13260642, A6000, 9:40).** Run 1 against run 2 (separate loads): 0.00000. Within one load: 0.00000. One load against
  the other process: 0.00000. All 1,859 tensors of the quantised model hash the same between two loads. The first 4 prompts of
  the job with expandable_segments, on another card of the node, match exactly too. Against the A5000 values, all four runs:
  largest log-probability difference 0.740, largest result-probability change 0.031. On these 16 prompts the RPS (x 100), A6000
  minus A5000, has mean +0.375, SD 0.805, largest 2.197.
- **Reading, by the rule fixed before the test.** Two loads agree closely and the A5000 differs: it is not load-to-load noise.
  It is a real card, node or sharing effect, and every cross-card comparison needs auditing.
- **Still confounded.** The A5000 values came from two grids sharing the card; the A6000 values from a grid alone.
- **Next small test, scratch files only (Llama-3.1-8B's seed-42 adapter, the same 16 prompts).** One job each on an RTX Pro
  6000, an A5000 and an A6000 on another node, cap 25 min each (`rerun/rv15/rv15_cardtest.sbatch`): the quantised model's
  hash; the grid alone in float16; two grids at once in float16; the grid alone in float32. With the caps this cannot take the
  round past 19.5 GPU-hours.
- **How to read it (fixed now).**
  - Hashes differ between cards: the quantised model itself differs at load.
  - Two at once differs from alone on one card (above 0.01): sharing is the cause, and all shared grids are suspect.
  - Hashes agree, sharing changes nothing, float16 differs between cards but float32 agrees (under 0.01): rounding in the
    float16 forward pass is the cause, and the card effect is arithmetic noise whose size the 400-prompt comparison measures.
  - Otherwise: unexplained, and reported as such.

## Card test: added reading, the limit, and how the mean shift is read (recorded 4:03 am ET, Nov 4, before any card-test comparison was read)
- **Added reading, on the coordinator's request.** Two cards of one model on different nodes disagree (above 0.01): the cause may
  be the node's software or the node itself rather than the card. This covers the A5000 on the new node against the A5000 values
  from the first node, and the A6000 on the new node against the first A6000. Each node's driver, driver CUDA library, kernel and
  CPU, and the torch and CUDA versions the jobs use, are collected without a GPU and reported beside the card-test numbers. If the
  versions match and the cards still disagree, it is reported as unexplained rather than called a card effect.
- **The limit.** The worst case given as 19.3 GPU-hours counted the two running same-card jobs at their projected end. At their
  caps of 2:10 it would be 20.5: 4.80 used before them, 4.33 at their caps, 0.16 load test, 1.25 card tests at their caps, 10
  seeds 43-44 at their caps. Their measured speed gives an end near 1:34 each, which is the 19.3. Their real use is known before
  seeds 43-44 could start. If the sum then passes 20, the first thing to give up is the 2025-26 names-hidden grid for seeds
  43-44, and that goes back to the coordinator before any action.
- **Mean shift.** The +0.375 on 16 prompts has a standard error of about 0.2, and nothing is read from it. The 400-prompt report
  gives the paired interval, club-aware as well, not only the mean and SD.

## Card tests so far, and a shorter second test: NOT STARTED (recorded 4:33 am ET, Nov 4)
- **A5000 test (13260663, fitz-01, 16:55).** The quantised model's hash equals the A6000's. Two at once against alone: 0.00000 and
  0.00000. Alone against the first A5000 values (fitz-26, a different CPU): 0.00000. Alone against the A6000 (fitz-05, the same CPU,
  driver, kernel and libraries): 0.73973, result probability 0.03144. 4-bit layers in float32 against float16 on this card:
  0.99405, result probability 0.03073.
- **Reading by the fixed rules.** Not the model as loaded, for this pair. Not sharing, on the A5000. Not the node or its software, on
  the A5000. The difference goes with the card model on this pair of nodes. Rounding is not settled: it needs float32 on a
  second card.
- **RTX Pro 6000 test (13260662, fitz-48).** Hit its 25-minute cap with no stage finished, using 0.1 s of CPU. The stall comes before
  the card: `import torch` on fitz-48 stuck on a file lookup on the shared network disk, for over 150 s, twice, with no GPU (4:25 and
  4:29 am ET). The same check took under a minute on fitz-45, 46, 47, 49, 07 and 08. fitz-46 has fitz-48's kernel, so the kernel is not
  the reason. fitz-48 ran this account's jobs through 1:43 am ET. Any job on this round excludes fitz-48 until it passes this check.
- **A flaw in the float32 leg.** `COMPUTE_DTYPE=float32` changes only the 4-bit layers, whose outputs are cast back to their input's
  type (bitsandbytes Linear4bit.forward); the checkpoint's type is bfloat16. So the rest of the model did not run in float32,
  and the rule's "float32 agrees" could fail even if rounding is the cause.
- **Proposed second test, if the coordinator says yes.** `rerun/rv15/rv15_cardtest2.sbatch`, the first 8 prompts, stopping within 2
  minutes if the shared disk stalls. RTX Pro 6000, not fitz-48, cap 12 min: hash, float16 alone, two at once, 4-bit layers in float32,
  whole model in float32. A6000 other than fitz-05, cap 12 min, replacing the waiting 13260664: hash, float16 alone, 4-bit layers in
  float32, whole model in float32. A5000 on fitz-01, cap 10 min: whole model in float32.
- **How to read it (fixed now, before any of these exist).**
  - The whole-model float32 values agree across all three cards (under 0.01) while float16 differs: rounding in low precision is the
    cause, and the card effect is arithmetic noise whose size the 400-prompt comparison measures. This replaces the float32 leg above.
  - They differ (above 0.01): the card effect is not explained by rounding, and is reported as unexplained.
  - The RTX Pro 6000 hash differs from the other two: its model differs at load. Two at once differs from alone there (above 0.01):
    sharing matters on that card, which is the one planned for seeds 43-44.
  - A6000 float16 on the other node differs from fitz-05 (above 0.01): the A6000's values depend on the node.
- **Started on the coordinator's yes (4:34 am ET).** 13260664 cancelled before it started. All three short jobs exclude fitz-48, and so do seeds 43-44 unless it passes the free check again. The report gives the size of any difference beside the verdict. Seeds 43-44's caps are set from real use at release, so used plus caps stays at or under 20; if that squeezes a cap below what a job needs at measured speed, the coordinator hears before release. If the short jobs are stuck in the queue when the same-card grids finish, the 400-prompt comparison and the seed-42 gate go first.

## Seed-42 gate and the 400-prompt card comparison (recorded 5:18 am ET, Nov 4). Seeds 43-44 still held.
- **Same-card grids:** 13260625 (1:36:47) and 13260631 (1:29:21), all eight files 200 of 200 prompts with 108 finite values. The A6000 run with four at once equals the A6000 load test alone on all 16 prompts: 0.00000.
- **400 prompts, per-match RPS x 100, A6000 minus A5000 (`analysis/rv15c_s.json`).** Llama-3.1-8B: mean +0.128, SD 0.950, largest 3.80, paired [+0.035, +0.222], club-aware [+0.018, +0.239]; names shown +0.269 [+0.089, +0.450], names hidden -0.012 [-0.130, +0.105]. Qwen2.5-7B: mean +0.052, SD 1.225, largest 5.00, paired [-0.069, +0.172], club-aware [-0.090, +0.193].
- **Stop rule:** passed. 0 unparsed Prediction or Score lines in 2,400 answers; all 12 grid files in the set read complete. Known answers match. No drop over 10 points. The club-naming flag stays noted for the coordinator's decision at the seeds 43-44 gate.

## Does the card change written answers? (recorded 5:23 am ET, Nov 4, before the job runs; coordinator's request)
- **Why.** There is no number yet for the card's effect on written answers, which feed exact-score accuracy, the paper's main measure.
- **Test.** Llama-3.1-8B's seed-42 adapter, 2019-20 names shown and names hidden, 200 prompts each, on one RTX Pro 6000 (not fitz-48), scratch files only, cap 15 minutes (`rerun/rv15/rv15_anscheck.sbatch`), with `eval_adapter.py`'s own settings and seed, against the saved answers from the A5000 (fitz-26). Two tests at once on the card; earlier runs measured that sharing does not change answers.
- **Reported (`analysis/rv15ans_s.py`).** Per test: the share of identical answers, the share with a different score line, the share with a different stated result, the change in exact-score accuracy, hits gained and lost.
- **How to read it (fixed now, the coordinator's rule).** If accuracy changes by under 1 point on each test, the card does not matter for the paper's exact-score comparisons. Otherwise, list every exact-score comparison across arms whose answers came from different card models, the pool contrast first, and report before anything moves. The unlock is within one adapter on one card, so it is not exposed either way.
- **Other decisions, same time.** No A6000 rerun (the coordinator: whole-model float32 on the A5000 and the RTX Pro 6000 gives the rounding reading on two cards; revisit only if they conflict). Seeds 43-44 go to the owner, not released on the coordinator's word. Direct check of the no-reasoning result only after seeds 43-44, only if measured use plus 0.9 stays at or under 20, with a 16-row proof first. Worst case with this test: about 19.5 GPU-hours.

## The card difference: reading (recorded 5:26 am ET, Nov 4)
- **Whole-model float32, RTX Pro 6000 (13260778, fitz-49) against A5000 (13260780, fitz-01), 8 prompts, 864 values:** largest log-probability difference 0.00022, median 0.00004; largest result-probability change 0.00001. In the usual low precision the same two cards differ by 0.847 and 0.022. Float32 on the 4-bit layers alone still differs by 0.948 and 0.044, which is the flaw recorded earlier.
- **Reading, by the rule fixed before these existed (two cards, the coordinator's decision; no A6000 rerun).** Rounding in low precision is the cause. The card effect is arithmetic noise whose size the 400-prompt comparison measures. The quantised model is the same on all three card models, sharing changes nothing on any card tested, and the same card model on another node agrees exactly on the A5000 and the A6000.
- **Size of low precision itself.** Whole-model float32 against the usual precision on one card: 0.622 and 0.026 on the RTX Pro 6000, 0.835 and 0.017 on the A5000.

## The card and written answers: result (recorded 5:34 am ET, Nov 4)
- **Job 13260859 (RTX Pro 6000, fitz-49, 9:13) against the saved A5000 answers (`analysis/rv15ans_s.json`).** Names shown: 59.0% identical, 8.0% another score line, 4.5% another stated result, exact 32.0 to 31.5 (1 hit gained, 2 lost; change -0.5, paired [-2.21, +1.21], club-aware [-2.32, +1.32]). Names hidden: 27.0% identical, 31.5% another score line, 8.0% another stated result, exact 7.5 to 8.0 (6 gained, 5 lost; change +0.5, paired [-2.78, +3.78], club-aware [-2.98, +3.98]). No unparsed lines.
- **Reading, by the fixed rule.** Under 1 point on each test: the card does not matter for the paper's exact-score comparisons, and no list of comparisons is required.
- **Limits of that reading.** One adapter and two tests; the rule reads the point change, whose standard errors here are about 0.9 and 1.7 points. No shift shows, but a change of 1-2 points on one test of one adapter from the card alone is not ruled out. The same-card control was not repeated here; earlier runs (Nov 1) found identical answers on a repeat.

## Exact-score comparisons across arms, by card (recorded 5:42 am ET, Nov 4)
- **Checked from job logs, no GPU: 114 comparisons** (102 computed with club-aware intervals, reproducing the paper's pool contrasts; 12 more read by card only: the 2,000-match arms on five seeds, the fake versions of those pools, the no-reasoning unlocks, round 23's settings). Flagged only if the sides are on different card models and the interval's end nearer zero is within about 2 points of it.
- **Flagged: none.** Three cross cards: second league pair, Llama-3.1-8B, +24.7 [+14.1, +35.3] (seed 42 only: A5000 real arm, A6000 other arms); no-reasoning 70B against its usual arm, exact -1.3 [-32.4, +29.7] and unlock +2.2 [-25.1, +29.5] (RTX Pro 6000 against A6000). The 2,000-match arms' size comparison with the 192-match arms crosses cards too, and the paper already says so and tests it (the "GPU type" paragraph).

## Seeds 43-44 released (recorded 7:12 pm ET, Nov 5)
- **The owner's own yes, 7:10 pm ET, Nov 5,** after being told the runs are free and use about 7 GPU-hours, at most 10.
- **Released at 7:11 pm ET** with `code/rv15/release_seeds43_44.sh`: jobs 13280706 (Llama-3.1-8B), 13280707 (Qwen2.5-7B), 13280708 (Gemma-2-9B), two seeds each, RTX Pro 6000 only, fitz-48 excluded, caps 1:30, 1:30, 2:00.
- **Checked just before release.** No output of seed 43 or 44 existed. The job and release scripts on the cluster have the same MD5 as the committed copies. Measured use from accounting was 9.32 GPU-hours over 17 jobs, so used plus caps is 19.32 of 20. The dry submission passed.
- **Design unchanged.** No test or grid was dropped. The reading rules recorded above apply as written.
- **Queue.** All four RTX Pro 6000 cards on each usable node were taken at release. Slurm's dry submission estimated a start at 12:12 am ET, Sat Nov 7.

## Three-seed result, read by the fixed rules (recorded 12:40 am ET, Nov 6)
- **Jobs.** All six seed 43-44 jobs finished with no errors: 1:04, 1:03, 0:58, 0:58, 1:25, 1:25. GPU use is 16.20 of 20 hours. 0 unparsed of 7,200 answers. All 36 grids are 200 of 200 with 108 finite values. The known-answer checks match.
- **Recomputed separately.** The coordinator's own code reads only the raw files and reproduces every per-seed exact and RPS value, and both pooled unlocks for each model (`scratch_rv15_loadtest/recompute3.py` on the cluster; the intervals are `rv15r_s.py`'s).
- **P-o1, half held.** RPS unlock x 100, 95% club-aware: Llama-3.1-8B +2.45 [+0.89, +4.02], Holm p 0.007, holds. Gemma-2-9B +0.48 [-0.90, +1.87], p 0.48, does not. The registered "at least one" (0.4) came true, "both" (0.25) did not.
- **P-o2, did not hold.** Qwen2.5-7B +1.14, 90% [-0.35, +2.63], not inside +-1. Its 95% interval [-0.66, +2.95] also includes zero, so this is no detected unlock and no shown absence of one. Seeds +1.36, +1.24, +0.83.
- **P-o3, held.** Exact-score unlock: Llama-3.1-8B +22.5 [+11.3, +33.7] against +25.6 in the main design; Gemma-2-9B +22.7 [+11.1, +34.3] against +21.7; both significant after Holm and within 10 points. Qwen2.5-7B +0.7 [-4.7, +6.0].
- **P-o4, held.** Market's RPS minus the arm's, 2025-26: Llama-3.1-8B -1.25 [-3.24, +0.74], Gemma-2-9B -1.72 [-2.88, -0.56], Qwen2.5-7B -1.74 [-3.08, -0.40].
- **2019-20 levels.** Against the market: Llama-3.1-8B +1.73 [-0.02, +3.48], p 0.053; Gemma-2-9B -0.43 [-2.00, +1.14]; Qwen2.5-7B -0.51 [-1.73, +0.72]. Against the forecaster in its own prompt: Llama-3.1-8B +1.85 [+0.14, +3.56]; Gemma-2-9B -0.31 [-1.58, +0.96]; Qwen2.5-7B -0.38 [-1.33, +0.56].
- **Levels per seed, the mixed-card flag.** Llama-3.1-8B's seed 42 (A6000) is lowest on both seasons against the market: 2019-20 +1.30, then +1.82, +2.07 (RTX Pro 6000); 2025-26 -2.21, then -1.11, -0.42. Seeds 43 and 44 also differ by 0.7 on one card, so seed spread alone can be this large; a card share is not ruled out. Qwen2.5-7B's seed 42 does not sit apart: 2019-20 -0.45, then -0.23, -0.84; 2025-26 -1.28, then -1.96, -1.98. The unlock, within one adapter on one card, is not touched.
- **Club naming, by the thresholds fixed at 2:08 am ET, Nov 4.** Two flags, both fewer names than the main design: Gemma-2-9B 2025-26 hidden 51.7% against 95.5%; Qwen2.5-7B 2019-20 hidden 4.0% against 42.2%. Own-club share is never more than 10 points above the main design, and both own clubs are named in at most 0.7%. Noted, not blocking. The cause is not shown.
- **Post hoc, fixed before it is run.** The RPS unlock of each knowing model minus Qwen2.5-7B's, club-aware, and club naming per seed (`analysis/rv15p_s.py`). P-o2 did not hold, so this asks whether the RPS unlock separates a knowing model from one that does not know. It is reported as post hoc, in no Holm family.
- **Post hoc result (12:37 am ET).** RPS unlock minus Qwen2.5-7B's: Llama-3.1-8B +1.31 [-0.86, +3.49], p 0.22; Gemma-2-9B -0.66 [-2.59, +1.27], p 0.48. So the RPS unlock does not separate a knowing model from one that does not know. The exact-score unlock does: +22.5 and +22.7 against +0.7. This fits the abstract's "inflation on a probability score is unproven".
- **Club naming per seed (any club, rv15 against the main design).** Llama-3.1-8B 2019-20 hidden: 11.0 / 86.0, 86.0 / 85.5, 88.5 / 34.0. Gemma-2-9B 2025-26 hidden: 94.0 / 99.5, 30.5 / 98.5, 30.5 / 88.5. Qwen2.5-7B 2019-20 hidden: 1.0 / 85.0, 6.0 / 23.0, 5.0 / 18.5. Naming swings widely between seeds in both designs, so seed 42's low Llama-3.1-8B share is not a clean forecaster effect. Llama-3.1-8B's names-hidden exact accuracy stays at 7.5, 7.5, 8.5 across those seeds.

## Same-card check of the no-reasoning result (recorded 12:41 am ET, Nov 6, before any of its output)
- **Why.** The paper's usual-minus-new RPS for Llama-3.1-8B (2019-20 2.2 [0.4, 4.1]; 2025-26 2.5 [-1.4, +6.3]) crosses cards on seeds 43-44: usual arm A5000, new arm RTX Pro 6000. It is the one cross-card RPS comparison in the paper.
- **Steps.** (1) On an A5000, the first 16 prompts of each seed's stored 2019-20 grid, to prove the adapters, code and prompts. Stored and new rows must pass `rv15_cardcheck.py`. If not, stop and tell the coordinator. (2) On an RTX Pro 6000, the usual arm's seeds 43-44 on both tests, in `results_rv15/grid_usual_pro`. The stored files stay untouched.
- **Budget.** Caps 0:20 and 1:00, at most 1.33 GPU-hours, about 0.9 expected. With 16.20 used, at most 17.53 of 20.
- **Reading, fixed now.** The paper reports the same-card figures (seed 42 both on A5000, seeds 43-44 both on RTX Pro 6000) whichever way they fall. If the 2019-20 interval still excludes zero the sentence keeps its claim with the new numbers. If it includes zero the sentence says the drop is not shown. The cross-card figures remain only as a note of what changed.

## Same-card check: result (recorded 2:33 am ET, Nov 6)
- **Sign, a correction to my entry above and to HANDOFF.** Usual minus new is negative: the usual arm has the lower (better) RPS. The cross-card figures are 2019-20 -2.2 [-4.1, -0.4] and 2025-26 -2.5 [-6.3, +1.4]. I wrote them above as magnitudes (2.2 [0.4, 4.1]), and wrote the 2025-26 one with the signs of new minus usual. The macros always had the right sign.
- **Job.** On an RTX Pro 6000, 40:53 (0.68 GPU-hours; 16.97 of 20 used). Four grids, 200 of 200 prompts, 108 finite values each, 0 prefix mismatches, nothing else in the log. The proof job's 32 of 32 stored rows reproduced on the A5000.
- **Result, usual minus new, RPS x 100, each seed on one card.** 2019-20 -2.28 [-4.09, -0.47], p 0.017. 2025-26 -2.44 [-6.21, +1.32], p 0.14. Cross-card, for comparison: -2.24 [-4.05, -0.42], p 0.019, and -2.45 [-6.22, +1.31], p 0.14.
- **Read by the fixed rule.** The 2019-20 interval still excludes zero, so the claim stands with the new numbers. In the rule's outward rounding: -2.3 [-4.1, -0.4] and -2.4 [-6.3, +1.4]. Only the points move. The printed levels stay 0.191 and 0.211.
- **The usual arm between cards (seeds 43-44, same adapter, RTX Pro 6000 minus A5000).** Means -0.02, -0.10, +0.08, -0.06; per-match SD 1.03-1.21; largest single match 6.89. This fits the rounding found earlier: large per match, small on average.
- **Checked.** A separate script from raw files, importing nothing from analysis/, gives the same four points to three decimals (-2.278, -2.444, -2.238, -2.453).
- **In the paper.** `old_grid` in rv14a_s.py now reads the same-card grids for the 8B's seeds 43-44. Re-running it changed only the 8B's `rps_*.old` and `rps_*.old_minus_new`; nothing else in the output moved, the Holm block included.
- **A reading note for the forecaster passage.** Seed 42 of Llama-3.1-8B is on an A6000 and its seeds 43-44 on RTX Pro 6000s. A6000 to Pro 6000 was never measured for this adapter. A5000 to A6000 moved its 2019-20 RPS by +0.27 (analysis/rv15c_s.json), and A5000 to Pro 6000 moved the usual arm's by at most 0.10. A seed 42 shift of 0.27 is about 0.09 on the three-seed mean. The pooled edge is +1.73 [-0.02, +3.48], p 0.053, so a shift that size could put it on either side of zero. The passage must not claim it beats the market before the cutoff, nor that it does not. The unlock is not affected: each adapter's four grids are on one card. The 2025-26 edge (-1.25 [-3.24, +0.74]) keeps its reading, since a shift that size leaves it negative with an interval that includes zero; that shift was measured only on 2019-20, so this is a reasoned expectation and not a measurement.
- **Correction on club naming (2:37 am ET, Nov 6).** My report to the owner earlier tonight said naming "swings widely between runs in both experiments, so I don't read this as an effect of the forecast". That was too strong. In the two flagged tests every seed is below its main-design seed: Gemma-2-9B 2025-26 94.0, 30.5, 30.5 against 99.5, 98.5, 88.5; Qwen2.5-7B 2019-20 1.0, 6.0, 5.0 against 85.0, 23.0, 18.5. Six of six. Llama-3.1-8B swings both ways. The line may lower naming in these two models; the cause is not shown. No answer in the three seed 43 hidden tests read mentions the forecast, so it is not that answers cite the line instead of a club.
