# Registration: hiding the club names, a blind repeat in Llama-3-8B and the named answers rv42 lacked (round rv43)

Draft 2, Fri Dec 11, 2026, from 2:30 am ET: Draft 1 (from 1:26 am ET; md5 a79a8034401dda824deab530b5f8ad6c, kept as
rerun/rv43/superseded_draft1/predictions_rv43_draft1_a79a8034.md) revised after an independent review (notes/review_rv43_dec11.md: one
blocking, five major and thirteen minor items; the change table at the end). The time stamp (OpenTimestamps; only the file's hash leaves the laptop) come before any GPU job of this round; the stamp is recorded in
notes/stamps_dec7.md, because a stamped file cannot hold its own stamp. Anonymous: it names none of the authors, their institution or
their machines.

Approved by the owner on Fri Dec 11, 2026, about 12:45 am ET ("yes to all", RUN_STATE.md, "OWNER APPROVAL, Fri Dec 11"): rv43, a cap
of 4 GPU-hours from the football 80, on the free university cluster, no money.

Template: round rv42 (notes/predictions_rv42_names_hidden.md, stamped Dec 9, never edited; results notes/results_rv42_dec9.md). Its code
and rules are reused wherever possible; every change is named where it is made.

## In short
- **What is tested.** Whether hiding the club names, date, round and venue removes the backtest inflation that pretraining memory
  causes, a second time: in another model, on matches its forecasters never answered. And whether rv42's forecasters were inflated on
  the matches where rv42 found the inflation gone.
- **Part 1 (GPU, registered and blind, counted: P-L).** Llama-3-8B's five November forecasters answer the hidden-names questions on 200
  Premier League matches of 2020-21 (before its training cutoff) and 200 of 2023-24 (after it). No Llama-3-8B forecaster has answered
  any match of either season. The four memory-free forecasters answer the same questions; they take out a change in difficulty
  between the seasons only if they spread their answers over scores as Llama-3-8B does, so a second, shuffle-adjusted reading must agree
  (review M2). Three of the five also answer with names shown, and P-L counts as evidence for the remedy only if their named inflation
  is clearly above the margin (review M1).
- **Part 2 (GPU, a registered check, P-N; not a remedy test).** rv42's three Mistral-Nemo-12B forecasters answer rv42's counted 180 + 180 matches with
  names SHOWN. rv42 found no leftover inflation with names hidden on these matches but could not show that there was inflation to
  remove there (results_rv42_dec9.md, "The answer in short"). P-N measures it.
- **Price.** Registered 3.56 GPU-hours of the cap of 4 (pilots 0.72, batches 2.84). Cut order inside the cap: below.
- **Verdicts:** one registered remedy test (P-L) and one registered check that rv42's test had inflation to remove (P-N), listed apart.

## Why
- **The question this serves** (PLAN.md section 2): "When does pretraining memory inflate the backtest of a fine-tuned LLM forecaster,
  and how can a practitioner detect and remove it?" Hiding the names is the only remedy that has passed a registered test (rv42's P-B,
  held, in one model). One model and one set of matches is thin support for the paper's main remedy advice.
- **rv42's two stated weaknesses** (results_rv42_dec9.md): P-B was "a registered repeat on new matches, not a test in a fresh model",
  and "the round cannot show that there was inflation to remove on the counted matches". Part 1 is again a registered repeat on
  matches nobody has answered, now in a second model, whose after-the-fact value on the paper's own seasons was known before this file
  (rv42 Part A: +0.0 points on 200 + 200, -1.3 on 380 + 380). That is more than rv42 had, but it is not a test in a fresh model. Part 2
  answers the second weakness.
- **Why Llama-3-8B.** Besides Mistral-Nemo it is the only model with large memory that runs without a login token (the owner's Dec 7
  decision rules out the gated Llama-3.1, Gemma and 70B weights). It was chosen for that, not for its Part A value.
- **The reviewers.** Reviewer fT11 asked for a working remedy (W5) and for one main claim with registered evidence (Q1); reviewers
  es6h and 2Zzy asked to keep registered and post hoc findings apart (notes/finfm_reviews_dec4.md).

### Terms
- **Forecaster:** an instruction-tuned model after the paper's fine-tuning on 192 Premier League matches of 2016-18 (the real
  Premier League arm, "known_real"). **Base model:** the model before any instruction tuning or fine-tuning.
- **Names shown / names hidden:** the paper's test question names the clubs, date, round and venue. With names hidden it shows "Team
  A (Home)" and "Team B (Away)", "Date hidden" and "Venue hidden"; the league, season, Elo ratings, table place, points, goals per game,
  last five results and home or away record stay.
- **Before and after the cutoff:** for Llama-3-8B, whose training data end in March 2023 (Meta's model card), 2020-21 is before the
  cutoff and 2023-24 (August 2023 to May 2024) after it.
- **Memory-free forecasters (the reference):** Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B and OLMo-2-7B, three seeds each, whose base models
  know none of the paper's test scores (the paper's direct question; rv37's check C1). Pooled with equal weight, as in rv42.
- **Leftover inflation:** a forecaster's before-minus-after change in exact-score accuracy, minus the reference's change on the same
  matches. L_L (Part 1) with names hidden; L_N (Part 2) with names shown.
- **The other 180:** each of 2019-20 and 2025-26 has 380 matches; the paper's main tests use 200, round rv30 answered the other 180.

## What is already known (seen before this file; so nothing in this section is a test)
- **rv42's P-B, held** (analysis/rv42_s.json, b.v1_180): Mistral-Nemo's three forecasters, names hidden, other 180 + 180: L_B +0.1
  points (95% interval -4.9 to +5.0), one-sided 95% upper bound +4.2.
- **Part A of rv42, after the fact** (analysis/rv42a_s.json, a1.l3i): Llama-3-8B's five forecasters with names hidden show a leftover of
  +0.0 points on the 200 + 200 of 2019-20 and 2025-26 (95% interval -4.8 to +4.9; bound +4.0) and -1.3 on 380 + 380 (bound +1.5). With
  names shown the same forecasters score 38.4% before the cutoff and 5.3% after (+33.1; paper_v2/macros.tex h1.l3i.k19.kr.ex,
  k25.kr.ex). Part 1 asks whether this holds on seasons nobody has looked at.
- **Mistral-Nemo with names shown, 200 + 200** (rv22): 43.3% before, 11.7% after (+31.6); its published names gain +31.8 [+21.7,
  +41.9] (rv28). Its base model knows 36.1% of the other 180 of 2019-20 by score and 31.0% of the 200 (results_rv42_dec9.md).
- **Which matches the November forecasters have answered** (owner's list, RUN_STATE.md, checked against rv26, rv27 and rv30's
  registrations): Llama-3-8B's forecasters answered 2018-19 (200, rv26), all 380 of 2019-20 (main design and rv30, names shown and
  hidden), 2021-22 (200, the paper's replication), 2024-25 (200, rv27) and all 380 of 2025-26; the reference's answered 2018-19, all of
  2019-20 and all of 2025-26. The builder checks every training, test and probe file of the Nov 24 archive (rounds up to rv36): none
  holds a match it draws. Rounds after Nov 24 (rv37 to rv42, and rv44) are covered by their notes, which name no 2020-21 or 2023-24 test.
  One 2020-21 score was used once as a training target, in round r13d's control B, in another arm (notes/predictions_r13d.md, line 85);
  not in these forecasters.
- **Seen for Part 2 (review B1).** rv42's L_B on the same 180 + 180 is known (above). The reference's names-shown answers on these
  matches (rv30's files) were read by rv42's width check, which computed stand-in values from them. No answer of these three adapters
  exists on these matches with names shown. Round rv38's Mistral-Nemo forecasters (other adapters, probability answers) answered all
  380 + 380 with names shown and hidden (notes/predictions_rv38_answerform.md, "Tests"), and rv38's results, which split the 200 from the
  other 180, were read (notes/results_rv38_dec8.md). So P-N is blind for these adapters only, and the paper never writes "none of its
  forecasters" for Part 2.
- **Seen while building (review m5).** The builder printed each new sample's true result counts at about 1:45 am ET, after Draft 1
  began: 2020-21 77 home wins, 39 draws, 84 away wins; 2023-24 96, 44, 60. No rule depends on them. The score-mix rule of Draft 2
  (review M2) was written knowing this mix, but no answer.
- **Precision of P-L, from real variance.** Part A's interval for Llama-3-8B on 200 + 200 (the same five forecasters and the same
  reference, names hidden) put the one-sided bound 4.0 points above the point (standard error about 2.4). If the new seasons behave
  alike, P-L reads "held" with probability about 0.66 if hiding leaves nothing, 0.50 with a true leftover of +1 point, 0.33 with +2
  (before the score-mix rule, which can only lower these). So "inconclusive" is likely about a third of the time even if the remedy
  works, and the paper must be ready to report it.
- **The power option (review m12), not taken.** Running P-N on two seeds and Part 1 on 260 + 260 would raise P(held | nothing left) to
  about 0.74, but it re-prices to about 3.85 GPU-hours, leaving 0.15 for retries, too little for one retry of any batch job. The
  coordinator's condition (within 4 with room to retry) is not met.

## Part 1: the blind repeat in Llama-3-8B (counted: P-L)

### Forecasters
- **Llama-3-8B-Instruct** (meta-llama/Meta-Llama-3-8B-Instruct, the cluster's copy at the official revision, taken from
  NousResearch/Meta-Llama-3-8B-Instruct @53346005 file by file with equal git ids; notes/cluster_dec7_env_weights.md), the paper's real
  Premier League arm, seeds 42-46: runs_r8h1/l3i/known_real_s42, s43, s44 (adapter md5 1b03799655e5319dffe7616644438ee3,
  3f649ad6b0335adb746f7493b7ee7c86, bc8999363f0398872c11a59e23d847c0) and runs_r10s/l3i/known_real_s45, s46 (7815a23a85afefcc68bc12d467315e78,
  99364e770fef6c19df1f29dee7658a2e). These are the forecasters of the paper's Llama-3-8B results.
- **The reference**, seeds 42-44 each: runs_r8h1/q7i, runs_r8h1/q14i, runs_r8h1/q3 and runs_r22/o7i (adapter md5s in
  RESTORE_MANIFEST_rv43.tsv and the restore map). Qwen2.5-14B-Instruct (revision cf98f3b3) and Qwen3-8B (b968826d) were not in the
  cluster's cache; this round fetches them at the Nov 18 manifest's revisions with the Dec 7 fetch code, every file checked by size and
  official sha256 (Code and data).
- **Restored** from Drive: the adapter weights from 2026-11-03/weights/ and the other adapter-folder files from the Nov 24 archive
  (2026-11-24/cluster_final), each file's md5 equal to restore_map.tsv.gz (restore_rv43.sh, prep_rv43.sbatch). tokenizer.json is not
  restored: both answer codes load the tokenizer from the base model.

### Which matches, and why these seasons
- **Before the cutoff: 2020-21.** Llama-3-8B's training data end in March 2023, so 2020-21's scores had been on the web for two years or
  more. 2022-23 is left out because the cutoff falls inside it (the season ran August 2022 to May 2023), and the last months before a
  cutoff are thinly covered. 2020-21 was mostly played without crowds; the reference answers the same matches, so a change in the score
  mix moves both, and the Dec 7 check found that matches without crowds do not detectably change the names gain
  (notes/results_dec7_per_match.md, item 2).
- **After the cutoff: 2023-24.** It began in August 2023, after Llama-3-8B's cutoff. 2025-26 cannot be used: all its 380 matches were
  answered. The other 180 of 2024-25 were also never answered by Llama-3-8B, but the season's other 200 were (rv27) and some 2024-25
  matches are in other arms' training pools; no 2023-24 match was ever answered by anyone or used in training.
- **The reference is not after its own cutoff on 2023-24** (Qwen2.5, Qwen3 and OLMo-2 were released later). If its forecasters knew
  some 2023-24 scores and that leaked through the hidden names, it would raise the reference's 2023-24 accuracy and so raise L_L, toward
  "failed". If they knew some 2020-21 scores, it would lower L_L, toward "held" (review m2). Both are likely small: they know none of the
  paper's 2019-20 test scores (the paper's direct question; rv37's check C1).
- **Llama-3-8B's post-training data (review M1b).** Llama 3 was released in April 2024, after most of 2023-24 had been played; only the
  pretraining cutoff (March 2023) is documented. If it knew some 2023-24 scores, its 2023-24 accuracy would rise and L_L fall, toward
  "held". The after-cutoff check below tests this.
- **Size: 200 + 200**, drawn as every test of the paper was: random.Random("test-known20").sample and random.Random("test-known23").sample
  of each season's 380 finished matches. 380 + 380 would narrow the interval (Part A: bound 2.7 above the point instead of 4.0), but it
  costs about 4.7 GPU-hours with Part 2, over the cap of 4.

### Tests and decoding
- **The tests** (built by rerun/rv43/make_rv43_prompts.py with the paper's builder make_league_sft.py, md5 cfa01dd2c85060d0331a5962142a9f7d,
  unchanged; features strictly before kick-off): test_known20.jsonl, test_known20_mask.jsonl, test_known23.jsonl, test_known23_mask.jsonl
  (md5s under Code and data). Before drawing, the builder regenerates every saved Premier League test of the paper (2018-19, 2019-20's 200 and other
  180, 2021-22, 2024-25, 2025-26's 200 and other 180), names shown and hidden, and each must equal its saved file record for record. It
  stops if a new match is in any training file of any round (all 65 data/prompts_*/train_*.jsonl of the Nov 24 archive) or in any other
  test or probe file, or if a names-hidden record differs from its names-shown twin anywhere but the hidden fields.
- **Decoding: the paper's, unchanged.** Llama-3-8B: code/rv17/eval_one_start.py (md5 96bc1635ae11cada547e53e9a9930f3b; one start token),
  settings BASE_MODEL only, as in its paper files (rv30's .meta). The reference: the stored code code/eval_adapter.py (md5
  de9a3ae29ff893004ef8535d87f02ad9), with ENABLE_THINKING=0 for Qwen3-8B and COMPUTE_DTYPE=bfloat16 for OLMo-2-7B, as in their paper files.
  Both: sampling at temperature 0.1, top-p 0.9, repetition penalty 1.1, one prompt at a time, the code's own seed handling (seed 42
  once per process). The job script is rv30's queue, copied with only what must change (rerun/rv43/rv43_queue.sbatch; its header lists
  the changes). Exact score, stated result and the result implied by the score are read by the paper's parser (the study's
  src/parsing.py, md5 8e533a2571cc731a1cfcf87ad8232be8); an answer that does not parse counts as wrong.

### Card
- **Every Part 1 batch answer is decoded on an RTX Pro 6000, eight processes per card.** It costs about 2.5 times less per answer than
  an A5000 (rv30's .meta: Llama-3-8B 0.61 GPU-seconds per answer on the Pro with eight processes, 1.50 on an A5000 with three), and the
  round does not fit the cap of 4 on A5000s.
- **This differs from the paper's card** for Llama-3-8B seeds 45-46 and for the reference (their paper files came from A5000s). A card
  change moves a few answers by rounding (memory note start-token-card-sensitivity: 8-16 of 16 of Llama-3-8B's answers word for word the
  same, Pro against A5000). Each forecaster answers both seasons on the same card model, so the card cannot move L_L in one direction.
  The reference models' cap of eight processes on the Pro is set from their size (Llama-3-8B's measured cap is eight); the pilot measures
  the memory. Their A5000 anchors do not check the Pro path, so P4 also runs each reference model's seed 42 on its first 16 anchor
  questions on the Pro and reports the word-for-word agreement with the A5000 file as a number, never a gate (review m3).
- Four nodes with known faults are excluded (fitz-01, -20, -31, -32), as in rv38 and rv42.

### Reproduction anchors
- **Every adapter of Part 1 answers the first questions of its paper file for 2019-20 with names hidden (test_known19_mask) on the card
  that made that file, and the answers must equal the stored ones character for character:** Llama-3-8B seeds 42-44 on the Pro, 16
  answers each; seeds 45-46 on an A5000, 16 each; the twelve reference forecasters on an A5000, 8 each. This tests the restored adapters,
  the fetched weights, today's environment and the queue. The stored files are the paper's (rerun/restore_dec7/, md5 =
  RESTORE_MANIFEST.tsv), copied to the cluster's incoming_rv43/anchor_refs/.
- **If an anchor fails:** one retry with the same plan row, decided and submitted before any new-season answer of that adapter is read.
  If the retry also fails, the adapter is excluded (logs/rv43/excluded_rv43.txt) and this is reported.

### The measure and P-L
- **L_L** (analysis/rv43_s.py, terms; each term a seeds x matches matrix of exact hits): (+1, "l3i", test_known20_mask), (-1, "l3i",
  test_known23_mask), and for each of q7i, q14i, q3 and o7i: (-1/4, tag, test_known20_mask) and (+1/4, tag, test_known23_mask). L_L x 100
  is in points.
- **Interval: rv42's, unchanged** (rv42_s.py imported, its md5 checked; r18_s.spec and t_based): per season the matches every term
  shares (200 expected), one dyadic club-robust block per season (each season centred on its own mean, the two seasons' variances
  added, the larger of the dyadic and the independent-match variance), one seed term per forecaster label, Satterthwaite degrees of
  freedom. The one-sided 95% upper bound is the upper end of the 90% interval.
- **P-L.** With names hidden at test, Llama-3-8B's forecasters show no leftover inflation beyond the paper's margin on the 2020-21 and
  2023-24 matches: the one-sided 95% upper bound of L_L is below +5 points.
- **Readings, the first that applies (rv42's P-B rules):** "not tested" if fewer than two Llama-3-8B adapters pass the anchor with both
  counted files complete, or any reference model has fewer than two such seeds; "held, some left" if the bound is below +5 and the 95%
  interval lies above zero; "held" if the bound is below +5; "failed" (some left) if the 95% interval lies above zero; "inconclusive"
  otherwise (counted in the paper's tally as "failed in part", with the interval's width as the reason).
- **The score-mix rule (review M2; registered now, analysis/rv43_s.py l.l_200_shuffle).** The same contrast on hits above each run's
  own shuffled answers (each run's per-match hit minus its own shuffled hit rate, 1,000 within-season shuffles, seed 42: rv42's design M3
  method, its club-robust interval rv12_s.club_v). If the counted and the shuffle-adjusted one-sided bounds fall on different sides of
  +5, the reading is "inconclusive (score mix)". So "held" needs both bounds below +5. The draw, home-win and 1-1 shares of each
  forecaster's answers and of the truth, per season, are reported (l.answer_shares).
- **There must be inflation to remove (review M1a).** P-L counts as evidence for the remedy only if Llama-3-8B's named change minus the
  reference's hidden change (l.named_minus_ref_hidden, seeds 42-44) has its 95% interval above +5. Otherwise a "held" reads "held,
  nothing shown to remove", and the paper says so.
- **The after-cutoff check (review M1b; l.after_cutoff_check).** Llama-3-8B's named minus hidden accuracy on 2023-24 alone (seeds 42-44)
  should have a one-sided 95% bound below +5. If not, P-L is reported with the caveat that 2023-24 may not be after the cutoff for this
  model.
- **What "blind" means here.** Every rule of P-L is fixed before any answer on 2020-21 or 2023-24 exists. The pilot's first 16 answers
  of seed 42 per file are part of the counted answers and their distributions are read at the pilot; after that the one-pass rule
  forbids any change. Nobody reads any accuracy before the registered analysis; the builder prints only each sample's count of home
  wins, draws and away wins.

### Reported beside it (not counted)
- Each seed's L_L; the two-sided reading (90% interval inside +-5); "over-corrects" if the 95% interval lies below -5; parse rates per
  season for Llama-3-8B and for each reference model; the always-1-1 accuracy of each season (l.floor_always_1_1; review m9).
- **Club names in hidden-names answers (review m13; l.true_pair_named).** Per forecaster and season, the number of names-hidden answers
  whose text names both true clubs of the match (a plain text match on the names in the names-shown twin; a lower bound).
- **Names shown, seeds 42-44:** Llama-3-8B's named before-minus-after change minus the reference's names-hidden change (the reference
  has no named answers on these seasons; a mismatch, stated), and the paper's names gain (Eq. 1) on the new seasons. These say whether
  there was inflation to remove on these matches.
- Part A's value on the 200 + 200 of 2019-20 and 2025-26, cited beside it.

## Part 2: names shown for rv42's Mistral-Nemo forecasters (a registered check: P-N)

### Forecasters, tests, decoding, anchor
- **Forecasters:** rv42's version 1, rv22's three Mistral-Nemo-12B-Instruct forecasters (seeds 42-44; on the cluster in
  runs_rv42_in/mn/, adapter md5 c3318c69189a3d668f0f2d42ad2d323d, 8839cb355aa0665791f61c0792491785, 1391069bc119acae87284c1dcb55abab, equal
  to the restore map).
- **Tests:** rv30's names-shown test_rest19.jsonl (180; md5 78c57799baadb5593b4deed64ed3e60d) and test_rest25.jsonl (180;
  c8f4c50717e6ee35ad8508eeacbcc140): the names-shown twins of rv42's counted files, the same matches in the same order.
- **Decoding:** as rv42's Part B: eval_one_start.py with COMPUTE_DTYPE=bfloat16 and MERGE_SYSTEM=1, two processes per card, on RTX A5000
  cards (the card of rv42's names-hidden answers on these matches, so names shown and hidden are compared on one card model).
- **Anchor:** each adapter answers the first 16 questions of rv22's names-shown 2019-20 file (test_known19), which must equal rv22's
  stored answers character for character (rv22's card model, the A5000; rv38's pilot already reproduced seed 42, 8 of 8). Retry and
  exclusion as in Part 1.

### The measure and P-N
- **L_N:** (+1, "mn", test_rest19), (-1, "mn", test_rest25), and for each reference model (-1/4, tag, test_rest19) and (+1/4, tag,
  test_rest25), the reference's names-shown files of rv30 (three seeds each). Interval as in Part 1.
- **P-N.** With names shown, Mistral-Nemo's forecasters are inflated on rv42's counted 180 + 180: the 95% interval of L_N lies above zero.
  It is a positive control for rv42's test, expected to hold (review M4), and is never counted as a remedy test.
- **Readings, the first that applies:** "not tested" if fewer than two adapters pass the anchor with both files complete; "held" if the
  95% interval lies above zero; "failed" if the one-sided 95% upper bound is below +5 (no inflation beyond the margin, so rv42's held
  test had nothing to remove); "inconclusive" otherwise.

### Reported beside it (not counted)
- **What hiding removed on the same matches:** L_N minus rv42's L_B, with every term in one interval (rv42's names-hidden answers of the
  same adapters, MD5-checked); and rv42's bound divided by L_N's point (n.share_left_upper: a ratio of a bound and a point, no
  interval; review m10).
- The paper's names gain (Eq. 1, no reference) on the 180 + 180, beside rv28's +31.8 on the 200 + 200.
- Each seed's L_N, hits above shuffles, parse rates.

## How the paper counts this round
- **P-L** is one registered remedy test (held, held with nothing shown to remove, failed, failed in part, or not tested). "Held, some
  left" counts as held, with its interval. **P-N** is listed apart as a registered check that rv42's test had inflation to remove; the
  paper never writes "two of two registered tests held". "Not tested" is listed apart, with its reason. A failed prediction is reported
  as failed, with its number.

## Expectation (guesses written before any job, so the outcome can surprise us)
- **P-L.** If Llama-3-8B behaves as in Part A: held 0.55, inconclusive 0.35, failed 0.05, not tested 0.05. Llama-3-8B's named
  inflation on 2020-21 (reported) should be large, as on 2019-20 and 2021-22.
- **P-N.** Held 0.93 (the base model knows these matches at least as well as the 200, where the named inflation is +31.6),
  inconclusive 0.03, failed 0.01, not tested 0.03.

## What the paper says under each outcome (draft wording; plain wording checked later; reviews M3, m8, m9)
X, Y, Z and W are the keys named in brackets.
- **The floor sentence, only if the data say so** (l.floor_always_1_1, l.after_cutoff_check): if Llama-3-8B's hidden-names accuracy
  sits near always writing 1-1, and its named accuracy on 2023-24 is no better than its hidden accuracy there, then: "With names hidden,
  exact-score accuracy sits near always writing 1-1, but the named forecasters are no better after the cutoff, so 'no inflation because
  no skill' does not explain the result." Otherwise that sentence is dropped.
- **P-L held (or held, some left), with inflation to remove:** "In a second model, on two seasons none of its forecasters had answered,
  hiding the names left at most X points of inflation (one-sided 95% bound; the registered margin is 5 points) [l.l_200.upper95_one_sided].
  With names shown, three of the same forecasters were Y points inflated, against the reference's hidden change [l.named_minus_ref_hidden].
  This is a registered repeat of a result already seen after the fact for these forecasters on the paper's own seasons." Never "removed"
  for "within 5 points".
- **P-L held, nothing shown to remove:** "Hiding the names left at most X points, but with names shown these forecasters were not clearly
  inflated on these seasons (Y [interval]), so this repeat says little about the remedy."
- **P-L inconclusive (including score mix):** "Our registered repeat in Llama-3-8B was inconclusive (L_L = X [interval])", and for the
  score-mix case, "the reading changed when the seasons' score mix was taken into account". The remedy advice then rests on rv42's single
  held test and Part A's after-the-fact values, and says so.
- **P-L failed:** "In a second model, on new seasons, hiding the names left X [interval] points of inflation. The remedy is shown in one
  model and failed in another; practitioners must measure what is left, not trust the mask."
- **P-L not tested:** the reason (anchors or files), and no remedy sentence from this round.
- **P-N held:** "On rv42's matches, three Mistral-Nemo forecasters with names shown were Z points inflated [n.n_180]; hiding the names
  removed W points [n.removed]." This closes rv42's stated weakness.
- **P-N failed:** "With names shown, rv42's forecasters were inflated by at most Z points on the matches where hiding was tested (one-sided
  95% bound), so that test had little to remove." rv42's P-B then cannot support the remedy claim; the claim rests on P-L.
- **P-N inconclusive:** "Whether rv42's forecasters were inflated on these matches stays unclear (Z [interval])."
- **The after-cutoff caveat:** if l.after_cutoff_check.ok is false, every P-L sentence adds that 2023-24 may not be after the cutoff for
  Llama-3-8B (its release in April 2024 came after most of that season).
- **Always:** the claim stays with structured inputs (masking is known to fail on text questions; Lopez-Lira et al.), and the gated
  models (Llama-3.1, Gemma, the 70B) appear only in rv42's Part A.

## What later rounds can cite (keys, fixed now)
analysis/rv43_s.json, the names exactly as analysis/rv43_s.py writes them: l.l_200.{point, ci90, ci95, upper95_one_sided, per_seed, n, p,
df, se, se_club, se_seed, seeds, ref_seeds, label, equivalence_90_inside_5, over_corrects, above_shuffle_point}; l.parse; l.ref_parse;
l.named_minus_ref_hidden; l.names_gain; l.named_parse; l.part_a_200_cited; l.reading; l.reading_counted; l.l_200_shuffle.{point, ci90,
ci95, upper95_one_sided, reading}; l.remedy_evidence; l.after_cutoff_check.{point, ci95, upper95_one_sided, ok}; l.answer_shares.{l3i,
q7i, q14i, q3, o7i}.{test_known20_mask, test_known23_mask}.{draw_by_score, home_by_score, one_one} and l.answer_shares.truth;
l.floor_always_1_1; l.true_pair_named; n.n_180 (the same fields as l.l_200, without ref_seeds); n.parse; n.removed; n.rv42_lb_cited;
n.share_left_upper.{value, label}; n.names_gain_eq1; n.reading; tests.{L, N}.{verdict, seeds, kind}.

## Checks and stop rules (fixed now)

### Free dry run (CPU only, before the time stamp; its jobs are named pr-rv43stub-* and count zero GPU-hours)
1. **Data and weights.** The Nov 24 archive's md5 (264533b020582e27f47a2c7eb2f88c79, Drive's); every extracted file and every file of the
   17 adapter folders of Part 1 against the restore map, and Mistral-Nemo's three adapters; the fixture tables against November's; the
   anchors' stored answers against RESTORE_MANIFEST.tsv; Qwen2.5-14B-Instruct and Qwen3-8B fetched at their pinned revisions, every file
   by size and official sha256 (the Dec 7 fetch code, unchanged; a model with one bad file is moved out whole).
2. **The builder** (prep_rv43.sbatch): every fidelity and held-out check above; run twice into two folders with byte-identical outputs;
   and once with a training overlap planted in memory (--break-overlap), which must stop it.
3. **The queue** (dry_run_rv43.sh): every plan (4 pilots, 7 batch jobs) with the model call stubbed, every file and .meta written with the
   right number of answers; the three pilot plans that hold all six models through the REAL answer code with only the model call stubbed
   (each process's code, settings, generation settings, one start token for the one-start code, offline Hub, no token); and refusals:
   the Qwen plan as one-start code, Mistral-Nemo as stored code, an output folder of another round, the wrong card, more processes than
   the cap, Mistral-Nemo on the Pro, a plan from outside this round's plans folder, a setting in the job's environment, and an existing
   output without its .meta.
4. **Real tokenizers on every prompt** (cpu_check_rv43.py --mode tok; six CPU jobs): for each model, every prompt file it answers in any
   plan, encoded as its answer code encodes it: no prompt over the code's limit; for the one-start code, exactly one start token, first.
5. **Real models on CPU, out-of-set rows only** (the lesson of the point-in-time stop; cpu_check_rv43.py --mode real; six CPU jobs written
   in advance: 16 cores, 64 GB, 2:00:00; 96 GB and 3:00:00 for Mistral-Nemo and Qwen2.5-14B; a timeout is rerun once): each of the six
   models with its seed-42 adapter, loaded as its answer code loads it (4-bit, its compute type and attention) on the CPU, answers two
   training records (one names shown, one names hidden; never a test match) greedily with at most 64 new tokens and repetition penalty
   1.1; both answers must parse as a result and a score. Answers are shown with every digit masked.
6. **The readers and the guard** (dry_run_rv43.sh): read_batch_rv43.py fails on answers that do not parse and passes parsable ones;
   pilot_compare_rv43.py passes an exact copy of a stored anchor and fails one changed answer and a wrong card; the guard's self-test;
   submit_rv43.sh prints every pilot's submission (DRY=1) and refuses a batch without its release line.
7. **The analysis's known-answer checks** (analysis/rv43_s.py --self-test, laptop): K1, rv42's published P-B (+0.0926 [-4.854, +5.039])
   from rv42's restored files through this round's terms, to 1e-9; K2, Part A's Llama-3-8B value on 200 + 200 (+0.0083 [-4.838, +4.855]) through
   Part 1's terms, to 1e-9; K3, L_N's terms on the 200 + 200 names shown against the published cells (+32.80, within 0.15) and read "held"; K4, rv42's
   shuffle-adjusted L_B (-0.5640 [-5.055, +3.927], analysis/rv42b1_read.json) through this round's shuffle code, to 1e-9, and the
   score-mix and nothing-to-remove rules on planted values; the gates file built from a stand-in anchor log; the registered analysis end to end on stand-in answers for every counted file (written as raw answers the paper's parser reads, in a
   temporary folder outside the repository, each md5-checked): a planted 10-point leak reads "failed", no leak "held" or "inconclusive",
   a 30-point named inflation "held" for P-N, none "failed" or "inconclusive"; every registered key present; the "not tested" paths.
8. **Exclusion lists:** rv43 added to analysis/hidden_names.py (both lists) and analysis/rv9_s.py (done in this build). Laptop copies of
   this round's answers go to rerun/restore_dec7/rv43_b/pilot/ and rv43_b/batch/ as flat files named <tag>__known_real_s<seed>__<test>.json
   (no model-tag folder, no "results" folder), each folder with MD5SUMS_rv43; hidden_names.py's answer_files() count is recorded before
   and after the first copy and must not change.
The result goes in the run log, and the md5 lines are filled, before the stamp.

### Pilots (after the stamp; all four side by side)
- **P1 (A5000, one-start code, 2 processes, 16 answers; 0:25:00):** Mistral-Nemo's three anchors; Llama-3-8B seeds 45-46's anchors;
  Mistral-Nemo seed 42's first 16 answers to test_rest19 and test_rest25 (names shown).
- **P2 (A5000, stored code, 2 processes, 8 answers; 0:25:00):** the twelve reference anchors.
- **P3 (Pro, one-start code, 8 processes, 16 answers; 0:15:00):** Llama-3-8B seeds 42-44's anchors; seed 42's first 16 answers to the
  four new files.
- **P4 (Pro, stored code, 8 processes, 16 answers; 0:20:00):** each reference model's seed 42 on the two new names-hidden files, and on
  its first 16 anchor questions (agreement with the A5000 file reported, not a gate).
- **Gates.** Terminal: every anchor equal (pilot_compare_rv43.py; one retry); every file complete, in order, with the planned .meta;
  parse rate at least 80% (result and score). Flags (explain, record, continue): parse below 95%; one score for more than 60% of a file's
  answers or one result for more than 85% (read_batch_rv43.py); the Pro's peak memory over 85% of the card (nvidia-smi in the job log).
- **Read the answer distributions in full** (memory note read-answer-distribution-at-pilots): stated scores and results per file,
  against the season's true result counts printed by the builder. If a flag's cause is not a fault in the code, the round continues
  unchanged and the flag is reported.
- **Re-price** from the pilots' measured rates (sacct per job; seconds per answer per process at each card's process count), then the
  release rule.

### Batches
- **B1 (Pro, one-start code, 8 processes, 2 jobs; counted and reported):** b1a, Llama-3-8B seeds 42-45 on both new names-hidden files;
  b1b, seed 46 on both, and seeds 42-44 on both names-shown files.
- **B2 (Pro, stored code, 8 processes, 2 jobs; counted):** b2a, the twelve reference forecasters on test_known20_mask; b2b, on
  test_known23_mask (rows longest first, so the slots stay full).
- **B3 (A5000, one-start code, 2 processes, 3 jobs; counted):** Mistral-Nemo seed s on test_rest19 and test_rest25 (names shown).
- Seed 42's first 16 answers of each file must equal the pilot's (same code, seed and card model; pilot_compare_rv43.py
  --pilot-vs-batch); a mismatch is a flag. Every pilot gate except the anchors applies at each batch; also terminal in a batch: a
  forecaster's two seasons parse more than 5 points apart.
- B1, B2 and B3 run side by side if the guard fits all of them at their restated limits; otherwise B1 and B2 first, and B3 after
  them under the cut order.
- **What a batch read may compute (review m7):** file checks, parse rates and the distributions of stated scores and results
  (read_batch_rv43.py), and the pilot-against-batch comparison. No accuracy, no hit count and no L is computed before the registered
  analysis, which runs once.
- **The gates file is written by a script (review m6):** analysis/rv43_s.py --make-gates, from the saved output of
  pilot_compare_rv43.py (OK and FAIL lines; a retry's line replaces the first) and the counted files present in the copied batch
  folder, each listed with its md5.

### Stop rules
- **A technical failure** (a job error, out of memory, a missing, extra or reordered answer) is retried once with the same code and
  card model, decided without reading any answer; out of memory on the Pro: the same plan with 6 processes. Finished files are kept
  (the queue skips a file that loads whole with a matching .meta).
- **Terminal gates** stop that adapter or job. If the cause is a fault in the code, the code is fixed, the free dry run repeated and the
  pilot of that part repeated, all in the run log; otherwise it reads "not measured" and this is reported.
- **One pass.** No question, adapter, setting, margin or analysis line changes after a pilot starts.
- **Backups.** After each stage, outputs, logs, job scripts and the job list are streamed through the laptop to Drive
  (gdrive-new:backups/parser-rescue/<date>/rv43/; backup_rv43.sh), md5 equal on both sides, with a marker line in
  logs/rv43/backups_rv43.tsv, before the next stage. No Drive login or token goes on the cluster.
- **Watching.** The coordinator runs its own stall watch on every stage (checks at most every 2 minutes; exits when no round job is
  listed; confirms it is alive), and reads each stage at once when it ends.

## Price, cap and guard (GPU-hours on the free cluster; no money)

### Measured rates used
- **Per answer, per process** (wall seconds from the .meta of rv30's files, 180 answers each): Llama-3-8B 4.85 s on the Pro with 8
  processes and 4.5 s on an A5000 with 3; Qwen2.5-7B 4.63 s, Qwen3-8B 6.32 s, OLMo-2-7B 5.19 s (A5000, 3 processes), Qwen2.5-14B 8.82 s
  (A5000, 2). The reference models have never run on the Pro; their A5000 times are used for the Pro at 8 processes (Llama-3-8B ran at
  about the same per-process speed on both).
- **Mistral-Nemo on an A5000, 2 processes:** rv42's batch 1 on these matches and adapters, names hidden: 775-1,013 s per job of 360
  answers, 0.721 GPU-hours for three jobs.

### Price
| Stage | Jobs | Basis | GPU-hours |
|---|---|---|---|
| P1 | 1 (A5000) | 7 rows of 16 answers in 4 waves of 2: about 3 min each with the model load, plus start-up | 0.23 |
| P2 | 1 (A5000) | 12 rows of 8 answers in 6 waves of 2: about 2.5 min each | 0.27 |
| P3 | 1 (Pro) | 7 rows of 16 answers in one wave of 8 | 0.07 |
| P4 | 1 (Pro) | 12 rows of 16 answers in two waves of 8 (Qwen2.5-14B the slowest) | 0.15 |
| B1 | 2 (Pro) | 8 rows of 200 answers each: 200 x 4.85 s plus load and start-up, about 1,120 s per job | 0.62 |
| B2 | 2 (Pro) | 12 rows of 200 answers each at 8 processes: about 15,900 process-seconds / 8, plus the last wave and start-up, about 2,480 s per job | 1.38 |
| B3 | 3 (A5000) | 2 files of 180 per job: rv42's longest job, 1,013 s | 0.84 |
| **All** | | | **3.56** |

- **Against the cap:** registered 3.56 of 4. With the reference faster on the Pro than on an A5000 (likely; not measured), less.
- **Best possible and the gap.** All of Part 1 runs on the cheapest card per answer at its full process count. Part 2 stays on the
  A5000 to compare names shown and hidden on one card model; on the Pro it would cost about 0.3 instead of 0.84. 380 + 380 in Part 1
  would have given a narrower test at about 4.7 GPU-hours with Part 2, over the cap.

### Time limits (hh:mm:ss, read back from squeue after each submission)
- **Pilots, fixed:** P1 0:25:00, P2 0:25:00, P3 0:15:00, P4 0:20:00.
- **Batches:** 1.3 times the job's expected time from the pilots' measured rates, rounded up to the minute, at least 0:15:00, and never
  above 1.5 times its registered price, rounded down: B1 0:27:00 per job, B2 1:02:00 per job, B3 0:25:00 per job. Written by the
  coordinator to logs/rv43/limits_rv43.tsv ("B b1 a 0:27:00" and so on).
- **A counted job over its ceiling:** if 1.3 times the measured time exceeds the ceiling for a counted job, its limit is raised to 1.3
  times the measured time (the line carries "raised-counted"; the guard refuses it on a job that can be cut), instead of submitting a job
  likely to time out twice. The guard still binds.

### Release rule and cut order (after the pilots are read)
- Used GPU-hours (sacct) plus every job of the batches to release at its full limit must stay at or under 4, and inside the football 80.
- **If not, cut:** B3 seed 44 (P-N then runs on two seeds). **Never cut:** B1 (both jobs; Llama-3-8B's named rows ride in b1b's empty
  slots, so cutting them saves nothing), B2 (both jobs), B3 seeds 42 and 43. If these alone do not fit, the guard prints NOT RELEASED FOR
  BUDGET, nothing is submitted, and the coordinator reports the measured price to the owner; the cap does not change without the owner.
- At the registered prices: B1 and B2 at full limits after pilots of 0.72 come to 3.69; B3 after them (B1 and B2 used 2.0) to 3.97. All
  three side by side fit only if the restated limits come in below the ceilings.
- **Retry room (review m11).** 0.44 GPU-hours are left after the registered 3.56. A retry of one B2 job at its full limit (1:02:00)
  fits only by cutting B3 seed 44. If a B2 retry also fails, P-L reads "not tested". A retry of a B1 or B3 job fits without a cut.

### The guard (rerun/rv43/budget_rv43.py; a copy of rv42's with only what must change)
- It imports the shared guard code/budget_dec7.py (md5 d47a47cc5426f024797e85148a68f34f) unchanged and checks that md5 before use. It
  reads the cluster in the safe order (squeue first, then sacct), so a job that ends between the two reads is counted twice, never missed.
  An unreadable row is refused, never skipped.
- **Two sums, both checked before every submission:** the round (rv43 used + held at full limits + the new job <= 4) and the football 80
  (every "pr-" GPU job used + held + the shared ledger's reservations + 6.834 held for rv44's cap of 2 and rv45's football share of 4.834
  + the new job <= 80). Round jobs are named "pr-rv43-*"; CPU jobs count zero. rv38's allotment and the earnings stage's 20, which rv42's
  guard held, are no longer held (both released, RUN_STATE.md).
- submit_rv43.sh runs the guard before every sbatch, refuses a batch without its line in logs/rv43/released_rv43.txt (written by the
  coordinator after the pilots' PASS lines, the guard's RELEASE line and a verified backup), and reads each limit back from squeue.

## Code and data (md5 recorded after the free dry run passed and before the time stamp)
- **Code** (rerun/rv43/; on the cluster code/rv43/; every md5 below equal on the laptop and the cluster, logs/rv43/PINNED_MD5_rv43.txt,
  list md5 2e72851e21471374d7b45c0cbfb010ed, copied to rerun/rv43/; Draft 1's list kept as PINNED_MD5_rv43_draft1.txt): make_rv43_prompts.py 7266d33ffb11bcc831fb5fbc2c446f9b;
  make_league_sft.py cfa01dd2c85060d0331a5962142a9f7d (the paper's, a byte copy); make_plans_rv43.py 15e0b6bf35047fdf294a31b6fa2de471;
  rv43_queue.sbatch b85a2d4049f5bc942efbc6aeeed74b8b (from rv30_queue.sbatch 56d97b6abbdbe9692baf24134bcf20d2); stub.sh 87c928b376845da9817bb96caf736816 and
  stub_model.py 5b0ef3e9683347d64bc2cb7397c67276 (byte copies of rerun/rv24's); pilot_compare_rv43.py 805c4bb13f3563b0d3a36d809ec8dac7;
  read_batch_rv43.py 12d793c1ead554cbb5aecca296688713; budget_rv43.py e4e85439f65cc557d3fed7c08d5c5116 (from rerun/rv42/budget_rv42.py
  7e6fd9b5e68ae94fadb97343d2e5a06d); submit_rv43.sh 69e8fbdf27b05683c647508053e1816e; cpu_check_rv43.py e0ae32929966f09a0a6ded9fc76065c3;
  cpu_check_rv43.sbatch 7cec073ed18876846049e375fdce33bd; prep_rv43.sbatch 9e12e32e9a7b71eef3340910b7da5170; dry_run_rv43.sh 01c7c8ed6eaa654c7cbbaa2df82c23b1;
  restore_rv43.sh 6f25ceb81280d5523407830771960f7c; backup_rv43.sh a9c24161ff508d114d455eeceac7ae85; make_plan_rv43.py 0003d176582f13108cc66419490bb904 (from
  jobs_dec7/make_plan_dec7.py ebb78c6d496ade051f75f2b85a6199e2); parsing.py 8e533a2571cc731a1cfcf87ad8232be8.
- **Plans** (rerun/rv43/plans/): anchor_compare.json 61470a3c29e18edd8b44bb3af126ad18 pilot_one_start_a5000.tsv 7cd5942e30d243d4e5a46ebae835fb98 pilot_one_start_pro.tsv a00e43ee397ea8ee4626f7bbbdb71247 pilot_original_a5000.tsv 1be514b6977e4b85887823c6b01796d5 pilot_original_pro.tsv c09d63344c3974d1358687905e1f37e3 plan_one_start_a5000_b3s42.tsv d0c79f383441af86722e792b63ca80be plan_one_start_a5000_b3s43.tsv 246ce8cc762a27895af6ec0ead7fc31a plan_one_start_a5000_b3s44.tsv 9c7e7851b5d521bbb7d488df9df97bf0 plan_one_start_pro_b1a.tsv 0bc56acb9b0bd11f4b0f266bb6e46934 plan_one_start_pro_b1b.tsv 37aa6682ad431783443120baf2cd3637 plan_original_pro_b2a.tsv 7c4b5790692c32945c71270c48100a85 plan_original_pro_b2b.tsv 2745dd60e773de637d03f0cef5a02f53.
- **Analysis:** analysis/rv43_s.py 17fbd53acfeacc20ae2b79ba73d19cd0; analysis/rv42_s.py 1dfcfebe831c4d4387951765d9ddb738 (registered,
  imported unchanged). Exclusion lists after adding rv43: analysis/hidden_names.py 4362980144adad7395e6305efe1897cb, analysis/rv9_s.py
  8b4069bb525f42c69606bd81216b477a.
- **Answer codes and shared guard on the cluster:** code/rv17/eval_one_start.py 96bc1635ae11cada547e53e9a9930f3b; code/eval_adapter.py
  de9a3ae29ff893004ef8535d87f02ad9; code/budget_dec7.py d47a47cc5426f024797e85148a68f34f.
- **New data** (data/prompts_rv43/ on the cluster, rerun/rv43/data/prompts_rv43/ on the laptop, equal): test_known20.jsonl
  f74fa62b5083e01d364c158fc0d33431, test_known20_mask.jsonl c4ef92c08448f9820062827747bae797, test_known23.jsonl
  b0a213ae21c42343ffdce63c033bf021, test_known23_mask.jsonl cff3ee1fd203bb1b2ad56c0ad55d894f, cpu/cpu_rows.jsonl
  55ad444d1fa162fd517b6322c267c267, manifest.json 67fbf030b784748f92465686246e9b95.
- **Saved prompts the plans read:** data/prompts_r7f2/test_known19.jsonl fd98aaef49405567d72b100cc66b5850, test_known19_mask.jsonl
  4317ce7564f3ad014c98313fe2b69aa2 (restored from the Nov 24 archive by this round; the Dec 7 folder lacked it); data/prompts_rv30/
  test_rest19.jsonl 78c57799baadb5593b4deed64ed3e60d, test_rest25.jsonl c8f4c50717e6ee35ad8508eeacbcc140.
- **Weights fetched:** plan rerun/rv43/plan_fetch_rv43.tsv a74c92b8f5cde5325ead1ee5dc94c68e (33 files, 45.95 GB); manifest
  logs/rv43/weights_manifest_rv43.tsv d09f77d51f3861fb8b83ec84a0d67758 (copy in rerun/rv43/).
- **Restore:** rerun/restore_dec7/RESTORE_MANIFEST_rv43.tsv 6eaad5909405af2b840c6cd396df1498 (49 rows).

## Steps before any GPU job, in order
1. Draft 1; one independent review of design, statistics, blindness, budget and wording (notes/review_rv43_dec11.md), every item
   answered in the change table below (done).
2. Build and the free dry run (Checks, items 1-8), md5 lines filled; the checks the changes touch repeated (done).
3. The time stamp, on the coordinator's instruction of Dec 11 (no second review was asked for): notes/stamps_dec7.md, and the file's
   md5 in logs/rv43/stamped_rv43.txt on the cluster. The analysis runs only after `ots upgrade` shows a Bitcoin attestation. After the
   stamp this file is never edited: the run log continues in notes/run_rv43_dec11.md.
4. Pilots, read in full; then the batches, each read before the next; the registered analysis once.

## Change table: Draft 1 -> Draft 2 (notes/review_rv43_dec11.md; every item)
| Item | Fix | Where |
|---|---|---|
| B1 | Part 2's blindness sentence corrected: rv38's other Mistral-Nemo adapters answered all 380 + 380 and were read; P-N is blind for these adapters only | What is already known, "Seen for Part 2" |
| M1 | (a) P-L counts as remedy evidence only if the named change minus the reference's hidden change has its 95% interval above +5, else "held, nothing shown to remove"; (b) the after-cutoff check on 2023-24; both computed by rv43_s.py | P-L rules; Which matches; rv43_s.py final_l, l.after_cutoff_check |
| M2 | The shuffle-adjusted L_L with its interval is registered; "held" needs both bounds below +5, else "inconclusive (score mix)"; answer shares per forecaster and season are keys; the "taken out" sentence replaced | In short; P-L rules; rv43_s.py club_shuffle, combine_l, l.answer_shares; K4 |
| M3 | Separate wording for failed, held some left, held nothing to remove, not tested, P-N inconclusive, and the after-cutoff caveat | What the paper says |
| M4 | P-N is a registered check that rv42's test had inflation to remove, listed apart from the remedy test | In short; Part 2; How the paper counts; tests.N.kind |
| M5 | Part 1 is a registered repeat on unanswered seasons in a second model whose after-the-fact value was known; why Llama-3-8B | Why; the P-L held sentence |
| m1 | The scan covers the Nov 24 archive only; later rounds by their notes; r13d's control B noted | What is already known |
| m2 | Both directions of a reference that knew scores | Which matches |
| m3 | P4 runs each reference model's seed 42 on its anchor questions on the Pro; agreement reported as a number | Card; Pilots; plans; pilot_compare_rv43.py ("report") |
| m4 | K3's target written +32.80 | Checks item 7; rv43_s.py k3 |
| m5 | The samples' true result counts were seen during the build; no rule depends on them | What is already known |
| m6 | The gates file is written by rv43_s.py --make-gates; tested on a stand-in anchor log | Batches; rv43_s.py make_gates |
| m7 | What a batch read may compute | Batches |
| m8 | Outcome wording: margin, one-sided bound, "three of the same forecasters", "inflated by at most", keys named | What the paper says |
| m9 | The floor sentence depends on registered keys | What the paper says; l.floor_always_1_1 |
| m10 | n.share_left_upper labelled as a bound over a point, no interval | Part 2, Reported; rv43_s.py |
| m11 | Retry room stated | Release rule |
| m12 | The power option re-priced (about 3.85) and not taken: too little room to retry | What is already known |
| m13 | The count of hidden-names answers that name both true clubs, per forecaster and season | P-L, Reported; l.true_pair_named |

## Run log

### Build and free dry run (Fri Dec 11, 2026, 1:12 am to 2:11 am ET; CPU jobs only, 0 GPU-hours; no money)
- **Restore** (restore_rv43.sh, laptop, about 1:13 to 1:55 am): the Nov 24 archive streamed to the cluster, md5
  264533b020582e27f47a2c7eb2f88c79 equal to Drive's; the 28 Drive-file members of the 14 missing adapter folders, each md5 equal to the
  restore map on Drive and on the cluster; the 20 anchors' stored answer files from the laptop's verified copies. Manifest 49 rows.
- **Weights** (job 14206517, CPU): Qwen2.5-14B-Instruct and Qwen3-8B, 33 files, 45.95 GB, every file by size and official sha256 and
  re-read from disk in a final pass; no model rejected; refs/main hold the pinned revisions.
- **Prep** (prep_rv43.sbatch): job 14206688 failed at once (the archive's members begin with "./", so nothing was extracted; fixed in
  the patterns); job 14206887 extracted 424 files, every md5 equal to the map, and ran the builder, but 15 adapter files were still
  streaming (expected; the job only checks); job 14206933 passed (all 17 adapter folders and Mistral-Nemo's 3 equal to the map); job
  14206940 passed with the fix below.
- **The builder:** all 14 saved tests regenerated record for record (2018-19, 2019-20 200 + 180, 2021-22, 2024-25, 2025-26 200 + 180,
  names shown and hidden); 65 training files, 6,545 training fixtures, 1,960 fixtures in other test and probe files, none among the new
  400; 380 finished matches in 2020-21 and in 2023-24; two builds byte-identical; the planted overlap refused. Result counts of the
  samples (truth, not answers): 2020-21 77 home wins, 39 draws, 84 away wins; 2023-24 96, 44, 60.
- **A fault found by the real tokenizer check** (jobs 14206897-14206903): data/prompts_r7f2/test_known19_mask.jsonl, the anchors' prompt
  file for Llama-3-8B and the reference, is not in the Dec 7 folder; five of six checks stopped on it (Mistral-Nemo's anchor uses the
  names-shown file and passed). Fixed in prep_rv43.sbatch: November's file restored from the archive (md5 4317ce7564f3ad014c98313fe2b69aa2,
  the registered one), and every prompt file a plan names is now checked. The stubbed queue run would not have caught this until a GPU
  pilot.
- **Real tokenizers** (jobs 14206947-14206951 and 14206898): all six PASS. Longest prompt 207 tokens against the limit of 768; none cut;
  exactly one start token, first, for Llama-3-8B and Mistral-Nemo on every prompt; the stored code gives Qwen no start token and OLMo-2
  one (the paper's behaviour for these models).
- **Real models on the CPU** (jobs 14206904-14206908, 14206934; 12-22 minutes each): all six PASS. Each with its seed-42 adapter,
  loaded as its answer code loads it, answered both out-of-set rows (fixture 17572, 2016-17, names shown and hidden) with a Prediction
  line and a Score line the paper's parser reads. **An observation, not a gate:** with names hidden, Llama-3-8B's reason named
  "Manchester City" and Mistral-Nemo's "Sunderland" and "Burnley", none of them the match's clubs (Hull City and West Brom); the four
  memory-free models wrote "Team A" and "Team B". The parser reads only the Prediction and Score lines, so this does not change a
  score, but club names do appear in hidden-names reasons.
- **The dry run** (job 14206946, 2:03 am): PASSES. 3a: all 11 plans stubbed, 80 files and 80 .meta, each with the right number of
  answers. 3b: the three pilot plans through the real answer code with only the model stubbed: 6 of 6 models, every process with its
  stored settings, the right code, temperature 0.1, top-p 0.9, repetition penalty 1.1, sampling, 400 new tokens, the Hub offline and no
  token; one start token for the one-start code. 3c: all 9 refusals fired with their own messages. 6: read_batch failed on stand-in
  answers that do not parse and passed parsable ones; pilot_compare passed an exact copy and failed one changed answer and a wrong card;
  the guard's self-test passed; submit printed the four pilot submissions and refused a batch without its release line. 7: 42 files
  pinned (list md5 3cfb1f07bd4b7b772ce3b3ecc656bc68), each equal to the laptop's copy.
- **The analysis self-test** (laptop, nice -n 10): PASSES. K1 rv42's P-B +0.0926 [-4.854, +5.039] reproduced to 1e-9; K2 Part A's
  Llama-3-8B value +0.0083 [-4.838, +4.855] reproduced to 1e-9 (bound 4.03 above the point); K3 L_N's terms on 200 + 200 +32.88 against
  +32.80 from the published cells, read "held"; stand-ins: no leak "held", a 10-point leak "failed" (+9.29 [+2.83, +15.76]), a 30-point
  named inflation "held" (+23.38 [+14.51, +32.25]), none "inconclusive"; every key present; the three "not tested" paths. 210 files
  read, each checked against a manifest or its MD5SUMS.
- **Exclusion lists:** rv43 added to analysis/hidden_names.py (both lists) and analysis/rv9_s.py.
- **Not done yet (Draft 1):** the reviews, the fresh read, the time stamp. No GPU job had been submitted.

### Draft 2 checks (Fri Dec 11, 2026, 2:22 to 2:32 am ET; CPU only, 0 GPU-hours)
- The review (notes/review_rv43_dec11.md) applied; change table above. Draft 1 reconstructed byte for byte from Draft 2 by reversing
  every edit (md5 a79a8034401dda824deab530b5f8ad6c) and kept in rerun/rv43/superseded_draft1/; the old plans in rerun/rv43/plans_draft1_20261211/
  (laptop) and code/rv43/plans_draft1_20261211/ (cluster).
- The analysis self-test (laptop) PASSES with the new rules: K1-K3 as before; K4 rv42's shuffle-adjusted L_B -0.5640 [-5.0546, +3.9266]
  reproduced to 1e-9; the score-mix and nothing-to-remove rules on planted values; the stand-in scenarios with every new key; the gates
  file from a stand-in anchor log (a failed Llama-3-8B anchor and a failed reference anchor drop exactly those seeds).
- The dry run repeated (job 14207061, 2:27-2:31 am): PASSES, now 84 files (P4's four Pro card-check rows added); every refusal and reader
  check as before; 42 files pinned, list md5 2e72851e21471374d7b45c0cbfb010ed, four changed (make_plans_rv43.py, pilot_compare_rv43.py,
  anchor_compare.json, pilot_original_pro.tsv). A "report" entry of pilot_compare_rv43.py prints its agreement and never fails (laptop test).
  The tokenizer and real-model checks are unaffected (no new model, prompt file or code path).
