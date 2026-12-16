# Round rv28: the unlock in three models outside the main design (registered before any job on the test)

Written Thu Nov 12, 2026, before any model answered the matches below with names hidden. The owner approved the run and a public
timestamp of this file on Nov 12, 2026 ("yes"), after blind reviews 20 and 21 asked whether the unlock shows outside the Llama and
Gemma families and whether a Llama model that knows nothing shows none.

## What is measured

The unlock of the paper's Equation 1, for the real Premier League arm (trained on Premier League 2016-18), exact-score accuracy:

    unlock = (names shown - names hidden, Premier League 2019-20) - (names shown - names hidden, Premier League 2025-26)

in the three models the paper trained beyond its main ten (Appendix "Knowledge or family: two more models"):

| Model | Tag | Base model knows (share of the Premier League pool, P(true) >= 0.5) | Names-shown 2019-20 exact, real arm, 3 seeds |
|---|---|---|---|
| Mistral-Nemo-12B (Instruct-2407) | mn | 40.1% | 43.3% |
| Mistral-Small-24B (Instruct-2501) | ms | 20.3% | 31.7% |
| Llama-2-7B (chat) | l2 | 0.0% | 9.5% |

The adapters (runs_rv22/<tag>/known_real_s42, s43, s44) and their names-shown answers on both seasons exist (round rv22, one start
token, RTX A5000). This round adds only the names-hidden answers of the same adapters on the paper's two names-hidden tests
(data/prompts_r7f2/test_known19_mask.jsonl, md5 4317ce7564f3ad014c98313fe2b69aa2; test_known25_mask.jsonl, md5
fb7b9eb37418410200abb45b9055d515; the files every other model's names-hidden answers used), with the same answer code
(code/rv17/eval_one_start.py), card type (A5000) and settings as their names-shown answers. 18 answer files of 200 answers.
No training.

## Predictions

- **P1.** The unlock of Mistral-Nemo-12B and the unlock of Mistral-Small-24B are each positive and significant: the paper's club-aware
  95% t interval, with Holm's correction over the three models, p < 0.05.
- **P2.** Llama-2-7B's unlock is not significant under the same test.

Reported for every model whatever the result: the unlock, its club-aware 95% and 90% intervals, the Holm-adjusted p, its share of
2019-20 names-shown accuracy, and whether its 90% interval lies inside +-5 points (descriptive; no prediction).

## Reading rules

- The analysis is `analysis/rv28u_s.py` as committed with this file (md5 below), run once on the final answers; no other test, model,
  season, metric or seed set is substituted. If P1 or P2 fails, the paper says so in the main text and the claims list.
- `--known-answer`, run before any job, must reproduce the paper's unlock and interval for Llama-3.1-8B, Mistral-7B, Qwen2.5-7B and
  OLMo-2-7B exactly (rv11_s.json), and the path test must reproduce rv22f_s.json's names-shown accuracies for the three models.
- Runs: a free dry run of the queue with the model call stubbed; then a pilot of 16 answers per file on one A5000 per model, read
  with `code/rv28/read_batch.py` (parse rates at least those of the names-shown file of the same adapter, less one answer); pilot
  answers are not scored. Then the full run, one A5000 job per model, each read before scoring. Any surprise stops the run.
- Not run here: the League Two arm's names-hidden answers (the League Two unlock), and any further seed.

## Files (md5 at registration)

- `analysis/rv28u_s.py` (cluster `code/rv28/rv28u_s.py`): e4294158c93e01e23724c51b14405879
- `rerun/rv28/make_plans.py` (cluster `code/rv28/make_plans.py`): e892b3bfe0b4ec4727d09a48537d60e3
- `rerun/rv28/rv28_queue.sbatch` (cluster `code/rv28/rv28_queue.sbatch`): b9133fea5364e3066912f52b7608656e
- `rerun/rv28/dryrun.sh` (cluster `code/rv28/dryrun.sh`): 3cde8d8d26ba3108af9f3bb7e7ec9339
- `rerun/rv28/read_batch.py` (cluster `code/rv28/read_batch.py`): a6b716140edec392d77496af5570281f
- `rerun/rv28/pathtest.py` (cluster `code/rv28/pathtest.py`): abccff20f0a9c8f68ff5f4e8a47c94e9
- `rerun/rv28/plans/manifest.json` (cluster `code/rv28/plans/manifest.json`): 271e79a3807eeb593a7f9901696fce1e
- `rerun/rv28/plans/plan_one_start_a5000_l2.tsv` (cluster `code/rv28/plans/plan_one_start_a5000_l2.tsv`): a8091aa93da041d5f91692bbd87a0060
- `rerun/rv28/plans/plan_one_start_a5000_mn.tsv` (cluster `code/rv28/plans/plan_one_start_a5000_mn.tsv`): 3405e2313e62116b8c55bf480307a4ff
- `rerun/rv28/plans/plan_one_start_a5000_ms.tsv` (cluster `code/rv28/plans/plan_one_start_a5000_ms.tsv`): 3c2d2afae99238ec77033a16e32cbe5c

Free checks before registration (CPU job, Nov 12): the dry run passed (36 stubbed processes, 18 files and records each in the
pilot and full forms, every setting as planned, all six refusals fired); `--known-answer` reproduced Llama-3.1-8B, Mistral-7B,
Qwen2.5-7B and OLMo-2-7B's unlock and interval exactly; the path test reproduced rv22f_s.json's names-shown accuracies
(43.33, 11.67; 31.67, 9.00; 9.50, 13.50 for Nemo-12B, Small-24B and Llama-2-7B on 2019-20 and 2025-26).

## Amendment before the full run (4:23 PM ET, Nov 12; operational only, no prediction, rule or analysis code changed)

The pilot (16 answers per file) passed for Llama-2-7B and Mistral-Nemo-12B. For Mistral-Small-24B two processes do not fit on one
A5000: the second ran out of memory while loading, so only one of its six pilot files was written (that file reads clean). Mistral-
Small-24B therefore runs with SLOTS=1 (the queue's cap of 2 still allows it; the queue is unchanged), and, for speed, as three jobs
on three A5000s, one per seed, each from a subset of the registered plan (`rerun/rv28/plans/sub/`, rows identical to the registered
plan's). Its pilot is rerun the same way before its full run. The tokenizer warning in its log ("incorrect regex pattern") also
appears in the rv22 job that wrote its names-shown answers, with the same transformers version (5.20.2), so the names-shown and
names-hidden answers are tokenized alike.
