# Round 22: predictions, probe rule, reading rules and job plan for the family test

Written 1:08 pm ET, Monday November 2, 2026, before the first job of this round. Only CPU work has run: one probe file built, the prompt format checked, the analysis checked on saved Qwen outputs.

The owner said yes to this one item on Nov 2: to-fix item 8, version A. Limit: estimate 10–15 GPU-hours, stop line 20. Hours used plus everything released stays under 20. Items 10, 20 and 23 are not approved.

## Why

The paper's first family says models that know these matches show a gap between real and fake training, and models that do not show none. All three models that show none are Qwen. A reviewer can say that is family, not knowledge. OLMo-2-7B-Instruct is from another family and showed almost no score recall in an earlier check. That check used the pretrained model on other matches, so "knows nothing" is untested here. The probe decides that first.

## Step 1: the closed-book probe, before any training

**Models.** The base model, OLMo-2-1124-7B, in plain style, as Llama and Gemma were probed. The Instruct model, in chat style, as Mistral was. Both must pass, because the Instruct model is the one trained, and the paper's definition uses the base model.

**Files.** The 192 Premier League 2016-18 matches, the 192 League Two 2016-18 matches, the 200 test matches of 2019-20 (the three round 8 files), and the 200 of 2025-26, new, built by the same function. OLMo-2 was released in November 2024, so 2025-26 is the after-cutoff reference.

**Measures, as round 8.** The share of matches with normalised grid P(true) at or above 0.5. Mean P(true). Greedy exact accuracy.

**Rule.** The model **knows these matches**, and the round stops with no training, if on any of the three earlier files, for either model, any margin reaches its limit:

| Margin | Limit | Mistral, weakest knowing model | Most any Qwen shows |
|---|---|---|---|
| Share at P ≥ 0.5, minus the same on 2025-26 | 4 points | +8.0 (12.5 against 4.5 on after-cutoff matches) | 1.5, before subtracting |
| Greedy exact, minus the file's best constant | 4 points | +5.8 (19.3 against 13.5) | below the constant |
| Mean P(true), minus the same on 2025-26 | 0.03 | +0.056 | about 0.02 |

Each limit is half to two-thirds of the weakest knowing model's margin. Best constants: 13.5, 9.4, 11.5 and 15.5 on the four files.

If any limit is reached, this version cannot break the family confound. Stop, and tell the coordinator at once.

## Design, if the probe passes

- **Model:** OLMo-2-1124-7B-Instruct, 4-bit NF4, bfloat16 compute, the model's own type. Mistral diverged in float16 at scale, and nothing here needs float16.
- **Pools:** round 7's four 192-match files, unchanged: Premier League 2016-18 and League Two 2016-18, real and fake.
- **Seeds:** 42, 43, 44. 12 runs.
- **Tests:** test_known19, test_known19_mask, test_known25, test_known25_mask, 200 matches each.
- **Training and evaluation:** `train_adapter.py` and `eval_adapter.py` unchanged. LoRA targets exist under the same names in OLMo-2. Training text equals the evaluation prompt plus the answer, with one BOS token and the end token last. Longest row 256 tokens.
- **GPU:** A5000 for every run. Accounting shows every earlier 192-match arm, in rounds 7 and 8, ran on that type. Live at 1:00 pm ET, in our partition: A5000 2 of 124 free, A6000 0 of 16, RTX Pro 6000 0 of 20, with those booked to at least 1:11 am Nov 3.

## Measures

Exact-score recall in points, three seeds, 200 matches. KR, KF, UR, UF are known real, known fake, unknown real, unknown fake.

- **Interaction, I:** (KR − KF) − (UR − UF), 2019-20, names shown. The paper's first family.
- **Known twin, T:** KR − KF, 2019-20, names shown.
- **Secondary:** the unknown twin; T on 2025-26; T on 2019-20 with names hidden; net unlock for UR, (shown − hidden on 2019-20) − the same on 2025-26.

`club_t` is primary. The pigeonhole club bootstrap (10,000 draws) is the sensitivity. The match bootstrap is shown and decides nothing.

**References at five seeds.** I: Llama-3-8B +28.1, Llama-3.1-8B +28.1, Gemma-2 +21.9, Mistral +17.5, Gemma-3 +14.5. **At three seeds, 90% intervals:** Qwen2.5-7B +1.0 [−2.3, +4.3], Qwen2.5-14B +3.0 [−0.5, +6.5], Qwen3-8B +1.2 [−3.0, +5.3]. Standard errors 1.9 to 2.4 for Qwen, 4.6 to 6.2 for knowing models.

**The equivalence bound is ±10 points.** Round 8 committed "interaction of at least 10 points" as what counts as a gap, before any of those runs. It is about two-thirds of the weakest knowing model. All three Qwen models pass it on both intervals.

**The learned-the-task check.** A flat model shows no gap whatever it knows. "No gap" counts only if, in all four arms, the stated winner on 2025-26 is at least 35% right, and no single score takes 90% or more of the answers on the names-shown tests. Mistral's top score reaches 84%, and Qwen-2.5-7B's stated winner falls to 38.3%, so neither limit would reject a reference model.

## Reading rules

Applied in this order.

| # | Outcome | Rule | What it does to "knowledge, not family, drives the gap" |
|---|---|---|---|
| 0 | **Did not learn** | The learned-the-task check fails | Nothing. The confound stands as before |
| 1 | **No gap** | The 90% `club_t` intervals of I and of T both lie inside ±10. Both must pass, so no correction is needed | **Supported.** The first model outside Qwen with no measured knowledge shows no gap on this design. The confound is broken for one more family, not ruled out in general. A small positive point is reported as it is |
| 2 | **A gap with the memory signature** | I or T above 0 after Holm across the two, with its point at +10 or more, and T on 2025-26 and T with names hidden both inside ±10 | **Knowledge survives. The probe does not.** The gap behaves like memory that the closed-book probe missed. OLMo-2 then cannot serve as a model that knows nothing, the family confound stays open, and the paper must say a clean probe does not clear a model |
| 3 | **A gap without the memory signature** | As 2, but T on 2025-26 or T with names hidden is not inside ±10 | **Weakened.** Something other than knowledge of these matches can produce the gap. The claim narrows to "knowledge is enough for a gap, not the only route", and the Qwen result can no longer carry it alone |
| 4 | **Too wide to read** | Anything else, including a small significant gap whose interval passes +10, and a negative result | **Nothing.** The confound stands, and the text reports the interval. We do not call it a null. Two more seeds would be the next step, about 1.5 GPU-hours, and need the owner's yes |

**Pigeonhole.** It cannot change a reading. If its 90% interval leaves ±10 where `club_t`'s does not, or its 95% interval includes 0 where `club_t`'s does not, the text says the result passes the primary interval only.

**Net unlock.** If its 95% `club_t` interval is above 0 under reading 1, the text adds that OLMo-2 still lifts recall on names-shown 2019-20, which a model with no memory should not. "Knows nothing" is then too strong.

## Predictions

1. The probe passes on both models (85%). Share at P ≥ 0.5 of 0–2% on all files. Greedy at or below the constant.
2. All four arms on 2019-20, names shown: 5–13. On 2025-26: 6–12.
3. Masked tests within 4 points of each other across arms (80%).
4. I between −3 and +5; T between −2 and +6 (70%).
5. Reading 1, no gap (65%). Reading 4 (20%). Reading 2 (8%). Reading 3 (4%). Reading 0 (3%).
6. `club_t` standard error of I at 2 to 3 points, like Qwen (70%). If OLMo-2 unlocks recall, it will be nearer 5.
7. Net unlock's interval includes 0 (75%).
8. Fine-tuning is stable and the format parses, under 2% unparsed on every test (75%). This model has never been fine-tuned here.
9. Evaluation runs at about Llama-3.1-8B's speed on an A5000, near 4 seconds per answer (60%). OLMo-2's config sets its cache off, so generation may run slower until that is handled.
10. Three evaluations at once fit in 24 GB (90%), four (50%).
11. Sharing training does not save 10% of a whole run, because training is only about a fifth of it alone (60%).

## Job plan and pass conditions

All on A5000s, side by side, one type across all arms.

| Step | Jobs | Estimate, GPU-h |
|---|---|---|
| 1. Probe | 2 jobs, base and Instruct, 3 files at once | 0.4 |
| 2. Pilot, on the probe's pass | One epoch of known real, seed 42, 12 steps; a few steps of unknown fake; 8 prompts per test; the sharing test | 0.7 |
| 3. All 12 runs, on the pilot's pass | Three or four evaluations at once. Seed 42's four runs are the gate | 3.8–6.5 |

**Total: 5 to 8 GPU-hours,** below the 10–15 estimate, because evaluations share the GPU.

**Pilot passes if:**

1. Loss falls on the one-epoch run, with every logged number finite.
2. All 32 answers of that run parse.
3. Every stage wrote its files for both pools.
4. Evaluation takes under 8 seconds per answer alone. If not, the cache setting is fixed first, a listed change.

**Using the sharing test.** Evaluations at once: the largest number with answers equal to a run alone, no memory failure, and speed per process within 25% of alone. Training shares a GPU only if the rule of round 21 passes for OLMo-2, D_alone at least D_shared, pooled over logged steps, **and** a whole run costs at least 10% less GPU time. Otherwise one run per GPU.

**The gate.** Seed 42's four runs must, to the last step: show falling loss; have every number finite; be under 2% unparsed on every test; have all four files with 200 answers; have no score at 90% or more; and leave hours used plus released under 20. Later seeds are submitted with seed 42 and count only if it passes. A pass needs no wait for the coordinator. A failure cancels the others at once.

**Waiting.** If jobs wait more than about an hour, tell the coordinator what is free. The GPU type does not change without that.

## Listed deviations from the earlier 192-match arms

- bfloat16 compute. Llama used float16; Gemma used bfloat16.
- Test files run at once on one GPU, as round 21. Earlier arms ran them one after another.
- 8 CPUs and 48 GB per job. Earlier arms had 4 and 32. No effect on outputs.
- Probes run through the same `r7_probe.py` with GRID_BATCH 12, which gives the same numbers.

## Dated change: the Instruct probe's grid (written 2:10 pm ET, Nov 2, before the corrected grid is read)

**What is wrong.** The probe passed at 1:34 pm ET, but the Instruct model's grid is not valid. Mean raw mass on the 36 scores is about 6e-14, against 0.69 to 0.74 for the base model. The cause looks like the terminator. \`r7_probe.py\` takes the first of \`<|eot_id|>\`, \`<|im_end|>\`, the end token that the vocabulary holds. OLMo-2's vocabulary holds \`<|im_end|>\` but the model ends its turns with \`<|endoftext|>\`, so the grid scored a token it never writes. The coordinator raised the same class of fault for Mistral.

**What stands.** The base model's grid has healthy mass and passes. Greedy answers do not use the grid, so both models' greedy margins stand. The Instruct model's share and mean margins do not stand until they are re-read.

**The check.** The Instruct grid reruns with the end token \`<|endoftext|>\`, all four files. The probe rule and its limits do not change.

- **The corrected grid counts** only if mean raw mass on the 36 scores is at least 0.1 on all four files. If not, the Instruct grid stays unreadable: stop and tell the coordinator.
- **Pass:** every margin below its limit, read exactly as before. The 12 runs are held until then. The pilot carries on, because it decides nothing about knowledge.
- **Stop:** any margin at its limit. No training runs, and the pilot's outputs are kept but not used.

## The corrected Instruct grid's result (read 2:27 pm ET, Nov 2)

Valid: mean raw mass 0.971, 0.982, 0.967 and 0.251 on the four files. The last is the 2025-26 test, where the model gave no score on 171 of 200 greedy answers.

**The probe passes,** every margin under its limit:

| Margin (limit) | Base, largest | Instruct, largest |
|---|---|---|
| Share (4 points) | 0.0 | 0.5 |
| Greedy (4 points) | −1.0 | −3.1 |
| Mean P(true) (0.03) | 0.004 | 0.014 |

The hold is lifted. All 12 runs were submitted at 2:28 pm ET. Evaluations at once are read from a file when each job starts, so the sharing test can still set the number.

**Moved to RTX 5000s, listed:** the corrected grid ran on one, with two processes, because A5000s had none free.

**Lost to mistakes:** the base probe's first job failed on memory at three at once, 0.11 GPU-hours, and the first Instruct grid was invalid, 0.19 GPU-hours.

## The sharing test's result (read 2:42 pm ET, Nov 2)

Read against the committed rule, on an A5000.

**Evaluations: four at once.** The answers equal running alone at every level. Speed per process is 15% slower than alone, inside the 25% limit. Peak memory is 22.4 of 24 GB. Four files take 60 s against 52 s for one, so each file costs 29% of its GPU time alone.

**Training: one at a time.** Two at once cost 18% less GPU time per run, which clears the 10% limit, but D_shared .0018 is above D_alone .0007, so the first condition fails. Three at once failed on memory: a limit of this test, not of the runs.

**Runs:** the evaluation count is set to 4 in the file each job reads when it starts. No run had started when it was set.

## Correction to the sharing test's note (4:20 pm ET, Nov 2)

"Two at once cost 18% less GPU time per run, which clears the 10% limit" was wrong. The 18% is on the training stage. A whole run saves about 4.5%, so both conditions fail. The decision stands. See `notes/r22_outcomes.md`.
