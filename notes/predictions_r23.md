# Round 23 predictions: stronger reinforcement learning on League Two

Written 4:46 pm ET, Monday November 2, 2026, before any job. To-fix item 10. The owner said yes; the coordinator passed it on at 4:30 pm ET. Cluster only, free. No paid credits, no Azure, no push. Estimate about 12–15 GPU-hours, **stop line 20**, hours used plus everything released.

## Why this round

Round 9's reinforcement-learning arms on League Two showed no unlock, and the paper notes that. That null may mean training never got going. League Two's mean reward stayed flat, about 0.33 across 72 steps, while the Premier League arm rose from about 0.37 to 0.60. Per seed, the mean of the first 24 steps against the last 24 rose by +.020, +.044 and +.032 on League Two real, and by +.120, +.152 and +.113 on Premier League real.

The closest paper, Zhang et al. (EMNLP 2026), reports the reverse of our pattern. Their reinforcement learning on rare facts raises unreachable facts from 0% to 10.1% on Qwen3-8B-Instruct, and supervised fine-tuning on the same data gives 0.96%. Ours unlocks under supervised training and not under reinforcement learning. Their training and test relations are disjoint and ours share one task format, so the two figures are not like for like. A reviewer will still ask, and this round tests whether our half of the contrast comes from weak training.

## Design

Same as round 9 unless stated: `rerun/code/train_grpo_r9r.py`, Llama-3.1-8B-Instruct, 4-bit, LoRA r16, the 192 League Two 2016-18 real-target pool, the two-part reward, 8 completions, temperature 1.0, the same instructed system message. Seeds 42–44. Six runs.

| Setting | Steps | Passes | Rate |
|---|---|---|---|
| **A** | 216 | 9 | 5e-5 |
| **B** | 216 | 9 | 2e-4 |

**Change from the re-pricing table,** listed: that table had one setting, three times the steps and four times the rate. These two replace it, so a change can be traced to steps or to rate. No fake arm, no other pool or model.

**Tests:** the four instructed tests of round 9: Premier League 2019-20 and 2025-26, names shown and hidden, 200 matches each. Evaluation as round 9.

**Comparison:** the untrained instructed model saved in round 9, one evaluation of each test.

## Measures

Exact-score recall in points.

- **Net unlock, NU:** (shown − hidden on 2019-20) − the same on 2025-26, paired by match. The study's own definition.
- **Primary, L:** NU of a setting minus NU of the untrained model. Saved values for scale: untrained +2.0 [−1.7, +5.7]; round 9's 72-step League Two arm −3.5, so L −5.5 [−10.4, −0.6], standard error 2.83; supervised on the same pool +10.2.
- `club_t` is primary, with Holm across the two settings. The pigeonhole club bootstrap is the sensitivity. The untrained model has one evaluation, so it adds no seed term.
- **Secondary, no test attached:** NU alone per setting, the same at 72 steps, each arm's exact and mirrored-allowed levels, stated winner.

**"Reward rises"** for a setting: mean of the last 24 steps minus mean of the first 24, averaged over seeds, is at least **+0.08**, and every seed is at least **+0.05**. Round 9's flat arms give +.020 to +.044, and its rising arm +.113 to +.152, so the rule separates them. Anything else is flat, a fall included.

**"Collapse"** for a setting: in at least two of three seeds, one answer, result and score together, takes **80%** or more of the answers on a names-shown test. Round 9's highest was 61%. If seed 42 collapses, that setting's other two seeds are cancelled if unfinished, and the setting is excluded on that seed alone.

**The bound for "no unlock" is +8 points.** Reading 2 needs the upper end of L's 90% `club_t` interval below +8. That is what supervised training gains over the same untrained model on this pool (+10.2 − 2.0 = +8.2). So "no unlock" means "rules out an unlock as large as supervised training's", and the text gives the upper end. A smaller unlock is not excluded. The bound is one-sided, because training that lowers net unlock is also no unlock.

## Reading rules

Applied per setting, in this order.

| # | Outcome | Rule | What it means |
|---|---|---|---|
| 4 | **Collapse** | As defined | That setting is excluded. The other still reads |
| 3 | **Reward flat** | Reward does not rise, and L does not pass Holm above 0 | Reinforcement learning cannot learn from this data at this setting. The earlier null counts as no evidence either way |
| 1b | **Unlock, no measured rise** | Reward does not rise, and L passes Holm above 0 | The unlock is reported, but not as stronger training: the reward does not show it. The earlier null is not supported |
| 1 | **Reward rises, unlock** | Reward rises, and L passes Holm above 0 | Stronger reinforcement learning unlocks, and the earlier null was weak training. The size is given against supervised training's +8.2 |
| 2 | **Reward rises, no unlock** | Reward rises, L does not pass, and L's 90% upper end is below +8 | A real difference: training worked and the unlock did not appear, at the size supervised training gives |
| 5 | **Reward rises, too wide** | Reward rises, L does not pass, and the upper end reaches +8 | Nothing either way. The text reports the interval. It is not a null. More seeds would need the owner's yes |

**Overall,** across readable settings: any 1 or 1b gives "stronger reinforcement learning unlocks"; otherwise any 2 gives "a real difference"; otherwise any 5 gives "too wide"; otherwise any 3 gives "no evidence either way"; if both collapse, "cannot say". If the two settings differ, the text gives both.

**Pigeonhole.** It cannot change a reading. If its interval disagrees, the text says the result passes the primary interval only.

**What each overall reading does to the paper.** "Unlocks": the note that reinforcement learning shows no unlock goes, replaced by the size at this training strength, which also removes the contrast with Zhang et al. "Real difference": the note stands, narrowed to the steps and rates tested, and the contrast stays. "No evidence" or "too wide": the note changes to say round 9's null does not count.

**A caution on any unlock.** The untrained model writes the winner's goals first in about 45% of answers, and the reward pays only for the right order. Stronger training could fix that order, which would lift exact scores on 2019-20 with no new knowledge. That is still an unlock by the study's definition, as format-level as supervised training's, so mirrored-allowed levels are shown beside it.

## Predictions

1. The pilot passes at both settings (85%), at about 30 seconds a step.
2. A: reward rises by +.03 to +.07, flat by the rule (65%).
3. B: reward rises by the rule (50%). B collapses (25%).
4. Exact on 2019-20 with names shown: A 9–13, B 9–16.
5. NU: A between −5 and +4, B between −4 and +8.
6. Standard error of L: 2.5 to 3.5 (75%).
7. Overall: "real difference" 30%, "no evidence either way" 30%, "unlocks" 20%, "too wide" 15%, "cannot say" 5%.
8. Under 2% unparsed on every test in non-collapsed runs (90%).
9. Three evaluations at once fit in 24 GB (70%), four (30%). Round 21 measured three for this model.
10. 2.0 to 2.4 GPU-hours per run, 12 to 15 in all.

## Job plan and pass conditions

**GPU type:** A5000 for all six and the pilot. Read at 4:43 pm ET in `compsci-gpu`, total and free: A5000 124 and 2, A6000 16 and 1, RTX Pro 6000 20 and 2, RTX 5000 4 and 3, V100 5 and 5, P100 23 and 22, RTX 2080 18 and 14. The saved untrained answers came from A5000s, and it is the only type with enough GPUs for six runs at once. V100, P100 and RTX 2080 cannot run bfloat16, which the trainer needs. If the queue waits over about an hour, I tell the coordinator what is free and do not change type.

| Step | Jobs | Estimate, GPU-h |
|---|---|---|
| 1. Pilot | 2 jobs: 24 steps of each setting, 8 prompts per test, the saved untrained answers repeated, evaluations at once 1 to 4 | 0.7 |
| 2. All six runs | Submitted up front. 216 steps, then four tests | 12–14.4 |

Measured from round 9: 1,888 to 2,293 seconds for 72 steps, so 1.6 to 1.9 hours for 216, plus evaluations of 800 answers.

**Pilot passes if:**

1. Both settings reach 24 steps with every logged number finite.
2. The last 6 steps' mean reward is at least 0.2 at both settings, so the format is not lost.
3. At least 31 of 32 answers parse at each setting, and every stage writes its files.
4. Under 40 seconds a step.
5. At least 44 of 48 saved untrained answers repeat. Software has moved since Oct 25. If fewer repeat, I stop and tell the coordinator, because the comparison would need a fresh untrained evaluation, about 0.4 GPU-hours.

**Evaluations at once:** the largest number with answers equal to one alone, no memory failure, and speed per process within 25% of alone. Measured on this job, in the pilot. Set in a file each run reads when it starts; default 1.

**Training does not share a GPU.** Runs are stochastic, so the rule used so far cannot separate sharing from sampling, and one GPU per run is available.

**The gate.** Seed 42 of both settings, to the last step. For each: 216 steps with every logged number finite; four files of 200; under 2% unparsed on each. Also used plus the remaining runs at these runs' mean stays under 20 GPU-hours. A pass releases the rest with no wait. Collapse and flat reward are results, not failures. A failure cancels the rest. Seeds 43 and 44 are submitted up front and count only on a pass.

**Mid-run look.** Trainer output is logged per step. At about step 100 of seed 42 I read loss and reward, and any non-finite number cancels that setting at once.

Round 22's limits on GPU type and queue apply. If any stage ends, I act on it in the same turn. The watcher type used here has been seen to fire.

## The pilot's result (read 5:24 pm ET, Nov 2)

**Passes at both settings.** 24 steps, every logged number finite, largest gradient 0.54 and 0.62. Last 6 steps' reward 0.41 (A) and 0.39 (B). All 32 answers parse at each. 27 and 31 seconds a step. 48 of 48 saved untrained answers repeat.

**Evaluations at once: three.** Answers equal alone at two and three. Each process is 19% slower at three. Four ran out of memory. Set to 3 at 5:24 pm ET, before any run reached evaluation.

**Memory.** Training alone peaks at about 23.3 of 24.5 GB.

**All six runs were already running** when the pilot was read, started 5:04 to 5:21 pm ET. So a failed gate saves little, and I said so to the coordinator.

**Deviation: the mid-run look cannot be done as written.** The trainer does not write loss or reward to the job log, only to its log file at the end, and only step progress is visible. So step 100 is read for speed only. A non-finite number shows at the gate or as a crash.

## After the runs (10:15 pm ET, Nov 2)

The round broke the stop line, at 21.99 GPU-hours. Mistakes, cost and readings are in `notes/r23_outcomes.md`. No rule here was changed.
