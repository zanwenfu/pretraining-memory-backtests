# Blind review 9's GPU options: runs, limits and pass conditions (written Nov 3, 2026, before any run)

**Status: not approved.** Nothing here runs without the owner's yes and a GPU-hour limit for that option. All runs are on the
free Duke CS cluster. Scripts: `rerun/rv9/` (copied to the cluster's `code/`; `DRY=1 bash code/submit_rv9.sh <option>` prints
the exact submissions). Prices come from the accounting of the same job types (`analysis/rv9_price.json`).

## Readiness (checked 8:30 am ET, CPU job, nothing on a GPU)
- All 19 models these options need are complete in the cluster's model cache: every weight shard present, no unfinished
  download, and config and tokenizer load with the Hub switched off (`rerun/rv9/ready/cache.json`). The job script sets
  `HF_HUB_OFFLINE=1`, so no run reads a Hugging Face token.
- Not cached: base Mistral-7B-v0.3. Option (c) uses the instruction-tuned Mistral-7B, as its direct question did, unless the
  base model is downloaded (which would need the token).
- Option (a)'s training files are built (`rerun/rv9/prompts/`, `data/prompts_rv9/` on the cluster): in each pool the real
  scores are permuted among matches with the same result; the pool's score distribution is exactly the real one, no match keeps
  its own score, and every result line is unchanged (Premier League pool: 53 of 192 targets happen to equal the current fake).
- Option (c)'s texts are built and tokenized (1,968 texts, at most 41 tokens; dry run). The forward pass itself is untested,
  since no GPU was used.

## (a) minimal: fake scores that keep the pool's exact score distribution
- **Runs:** `a-pilot` (one epoch, 8 prompts per test, seed 42: Llama-3.1-8B, Mistral-7B, Gemma-2-9B, Gemma-3-12B, one per
  family's settings), then `a-first` (Llama-3.1-8B seed 42 to the end), then `a-rest` (the other 14). Premier League pool
  only, five small knowing models, seeds 42-44, A5000s as the main design, tests: 2019-20 and 2025-26, names shown and hidden.
- **Cost:** 15 runs, about 25.5 GPU-hours plus about 1.6 for the pilot; about 5.3 hours of wall clock. **Limit: 30 GPU-hours.**
- **Pilot passes if** each run finishes, its training loss is finite and lower at the end than at the start, every test file
  is written, and at least 7 of 8 answers per test give a score.
- **First seed passes if** it uses at most 2.0 GPU-hours, at least 95% of answers on each test give a score, and its 2019-20
  exact accuracy with names shown is between 5% and 40%. Only then `a-rest`.
- **Readout, set now:** per model, the deranged arm against the current fake arm on 2019-20 (names shown), club-aware. If the
  90% interval of the difference lies within +-5 points for all five models, the shape of the fake-score distribution does not
  drive the pre-cutoff gap. On 2025-26, real minus deranged: the CPU analysis (`rv9.typ.*`) predicts it equals real minus fake,
  since the two target mixes differ by only 0.14 points of expected accuracy.

## (b) full: the date-shuffled control at five seeds
- **Runs:** `b-first` (Llama-3.1-8B seed 45 to the end), then `b-rest` (the other 9): the five small knowing models, seeds 45
  and 46, the round-13 date-shuffled training file, A5000s as round 13, the same four tests.
- **Cost:** 10 runs, about 13.0 GPU-hours, about 2.4 hours of wall clock. **Limit: 16 GPU-hours.**
- **First seed passes if** at least 95% of answers on each test give a score and its 2019-20 exact accuracy with names shown is
  within 5 points of the mean of the same model's seeds 42-44. Only then `b-rest`.
- **Readout, set now:** the paper's date-shuffled comparison on five seeds, club-aware with Holm across the five models.

## (c) one-model pilot: Min-K% as a second knowledge detector
- **Run:** `c-pilot`, one job: base Llama-3.1-8B on all 1,968 texts (Premier League and League Two pools, the 2019-20 and
  2025-26 tests, the 200 fictional fixtures of the audit; two text forms each), on an A5000. Inference only.
- **Cost:** under 0.3 GPU-hours expected (short texts); **limit: 1 GPU-hour.**
- **Technical pass:** every text scored, no missing or infinite value, within the limit.
- **Validity pass, which decides whether the full run is proposed:** with Min-K% at k = 20%, (1) 2019-20 test texts rank above
  2025-26 test texts (which no model can know) with an AUC of at least 0.60 in at least one text form, and (2) among 2019-20
  test matches, those the direct question rates known rank above those it rates unknown with an AUC of at least 0.60. If either
  fails, Min-K% is reported as uninformative for this model and the full run is not proposed. Known weakness: the two seasons
  also differ in which clubs play, so (1) alone cannot prove knowledge of results.

## (d) minimal: fake 2,000-match arms retrained alone
- **Runs:** `d-min`: Gemma-3-12B and Mistral-7B, big_known_fake seed 42, each alone on an RTX Pro 6000 (the GPU type of every
  2,000-match arm), tests as round 21 (2019-20 and 2025-26, the 200-match tests and the other 180 of each season). Llama-3.1-8B's
  seed 42 already ran alone.
- **Cost:** 2 runs, about 1.8 GPU-hours, about 1.5 hours of wall clock. **Limit: 3 GPU-hours.**
- **Pass:** each run finishes with all four test files and at least 95% of answers giving a score.
- **Readout, set now:** for each model, alone minus shared exact accuracy on all 380 matches of each season. Within +-2 points
  on both seasons for both models: GPU sharing is not a confound, and (d) full is not needed. Otherwise (d) full is proposed.
