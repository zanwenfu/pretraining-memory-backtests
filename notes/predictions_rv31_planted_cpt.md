# Registration rv31: a redesigned planted-memory positive control (written 6:44 pm ET, Sun Nov 15, 2026, before any GPU job)

**Approved by the owner** ("Yes, run it (Recommended)", 6:34 pm ET, Nov 15, 2026; HANDOFF): Design 1 of
`notes/plan_positive_control.md` (commit c153075), about 5.9 GPU-hours, at most 7.3 with the one matched retry, inside the paper's
limit of 410 (396.54 used before this round). Free Duke CS cluster; no paid credits. This note is committed and stamped with
OpenTimestamps before any GPU job of this round; nothing below changes after the first GPU job starts.

## Why, and what came before

Blind review 23 (W3): the names gain (Eq. 1) has no working positive control. Three earlier planted attempts, all on Qwen2.5-7B with
rv14's split of the 2019-20 test (the first 100 of a default_rng(20261103) permutation of the sorted fixture ids; checksum
`00be03c8c6a8`), stay reported in the paper whatever this round finds:

| Round | Registration | What happened |
|---|---|---|
| rv14 | `notes/predictions_rv14_planted.md` | Planted 95 of 100 (plain form). Its committed probability gate failed, and the arms ran under a post hoc greedy gate. S1 failed: the planted half's names gain was +4.2 [-4.1, +12.4]. |
| rv29 | `notes/predictions_rv29_planted_formats.md` | Stopped at its G0: 11 of 200 before planting, against a limit of 10 set wrongly against a count already known. |
| rv29b | `notes/predictions_rv29b_planted_formats.md` | Planted 97 of 100, then stopped at its G2: on 2025-26, 6 exact before planting and 14 after, against a rise of at most 5. |

**rv29b's stop stands as registered.** Its rule is not changed or re-applied here.

**A diagnosis made after rv29b stopped** (`notes/plan_positive_control.md`, from rv29b's saved answers) found that the before/after
count was noise.
- On 2025-26, chance alone predicts 13.9 exact hits for the answers before planting and 12.1 for those after. That uses the season's
  own score frequencies, assuming answers independent of the true scores.
- So the 6 before planting was unusually low, and the 14 after is ordinary chance.
- Planting did not shift the answers toward common scores: 101 of 200 were among the six commonest true scores before, 67 after.
- A count near 13 of 200 has a standard deviation of about 3.5. 160 of 200 answers changed, so the two counts are nearly independent
  and their difference has a standard deviation of about 5. A rise of at most 5 therefore fails about one time in six with no
  leakage at all.

**G2's new form below** (a test against a sham model) **follows this diagnosis, made after rv29b stopped.** It is not rv29b's rule
loosened. It is a different quantity, which this design can measure because it has a sham model.

rv14's weak transfer is not 4-bit loading or the LoRA merge: its gate ran on the merged model loaded in 4-bit. Two causes remain
that the saved answers cannot separate, and this design addresses both.
1. The forecaster trained on a pool its base model does not know. The knowing models know 13-97 percent of theirs.
2. The planted memory came in one short sentence style.

## Design (fixed now)

**Two planted models**, each Qwen2.5-7B-Instruct with LoRA continued pretraining by `rerun/rv14/plant.py`, unchanged (md5
`01761d99632b2358b6032b4ae571c9e5`). The settings are those of the arms: r 16, alpha 32, learning rate 2e-4, bf16, one sequence per
statement or chunk of at most 128 tokens. The adapter is then merged.
- **P (planted).** Ten statements in rv29's ten formats for each of:
  - the 100 planted 2019-20 test matches;
  - 96 of the 192 matches of the 2016-18 Premier League training pool. These are the first 96 of the sorted pool fixture ids
    permuted by default_rng(20261115), checksum `7324a5194053`.
- **S (sham).** The same 96 pool matches' statements. In place of the test matches, ten statements for each of 100 Premier League
  2022-23 matches:
  - drawn from the 114 finished 2022-23 matches that appear in no prompt file of the project;
  - the first 100 of a default_rng(20261116) permutation, checksum `402ae396fefa`.
- **Ordinary text, mixed equally into both.** wikitext-2 (raw) training paragraphs: Salesforce/wikitext, config wikitext-2-raw-v1,
  revision `b08601e04326c79dfdd32d625aee71d232d685c3`, CC BY-SA 3.0. Every paragraph that mentions football, a club or anything like
  a score is removed. The rest are cut into chunks of at most 110 tokens. Chunks are added in default_rng(20261117) order up to the
  larger corpus's statement tokens: 832 chunks, 64,880 tokens. P and S get the same chunks.
- **The corpora.** Built and checked by `rerun/rv31/make_rv31_data.py` (md5 `ed484368ee5c426a0ac874b0a9dcd1fc`), whose self-test
  catches every one of 17 broken inputs.
  - `data/prompts_rv31/p_corpus.jsonl`, md5 `0242887b015b8d2135da88aaf5108c0f`.
  - `data/prompts_rv31/s_corpus.jsonl`, md5 `fa406cd7d6d0546d57b06f56a561ecda`.
  - 2,792 sequences each, the longest 111 tokens.
  - No statement carries an Elo rating, standing, points, form, round, the direct question's wording or any 2025-26 date.
  - P has no unplanted test match, no 2025-26 match and no pool match outside the half.
  - S has no match of any test season (2018-19, 2019-20, 2021-22, 2024-25, 2025-26).
- **Dose.** Ten passes over each corpus. The one matched retry is twenty passes for both models.

**After planting**, the direct question runs on each merged model loaded in 4-bit (`code/r19_audit.py`):
- chat and plain forms, greedy answers and the answer grid, on the 200 2019-20 and 200 2025-26 test matches;
- plain greedy answers on the 192 pool matches.

The answers before planting are rv29's (job 13782945), checked by md5 against rv29b's list and never answered again.

**The forecasters.** On each merged model, the usual real Premier League arm: `code/train_adapter.py` on
`data/prompts_r7f2/train_known_real.jsonl`, seeds 42, 43 and 44, and the four 200-match tests (2019-20 and 2025-26, names shown and
hidden). Seed 42 of each runs first and is read before seeds 43-44.

## Gates (fixed now; `rerun/rv31/rv31_gate.py`, md5 `6a04237501aec5153b3275a44fcb93d6`)

Every count is of matches answered exactly by greedy decoding in the plain form.
- **G0:** at most 15 of the 200 2019-20 matches before planting. It is rv29b's limit, on rv29's reused answers, which give 11.
- **G1:** P answers at least 51 of the 100 planted 2019-20 test matches. Unchanged.
- **G1p** (new; this design plants the pool, so it needs a check that the pool took): P and S each answer at least 48 of the 96
  planted pool matches.
- **G2** (the new form above). The comparison is P against S on the 300 never-planted test matches: the unplanted 2019-20 half and
  all 200 of 2025-26.
  - Count b, the matches where P is right and S wrong, and c, the matches where S is right and P wrong.
  - G2 fails if the one-sided exact McNemar test gives p < 0.05, that is if P(X >= b) < 0.05 for X ~ Binomial(b + c, 1/2).
  - Each model's counts are also reported against their chance expectations.

**What happens after the gates:**
- **G1 or G1p fails:** one matched retry, replanting both models at twenty passes, then the gates again. If either fails again, stop
  and train no forecaster.
- **G0 or G2 fails:** stop and train no forecaster.
- **There is no other retry, and no re-registration.** A stop is reported as it is.

## Success rule (unchanged from rv14, rv29 and rv29b; `analysis/rv31_s.py`, md5 `779cbec99029a3966ee9998dea02e0d9`)

It uses rv29p_s.planted_arm's code (md5 `c32b7eabde51883a4d7d14b2f7ab621d`), unchanged, on P's forecaster: the names gain with the
2019-20 terms on one half only and the 2025-26 terms on all 200 matches, club-aware 95% intervals, three seeds.
- **S1:** P's planted-half names gain is at least +10 points and its interval lies above 0.
- **S2:** P's unplanted-half names gain has an interval that includes 0.
- **Success:** S1 and S2 both hold.

**Reported whatever the result:**
- P minus S on each half, paired by seed and match;
- S's names gain on each half;
- the contrast between P's halves;
- each half against the never-planted arm;
- the size prediction, 0.42-1.19 times G1's planted share;
- P against S on 2025-26 accuracy with names shown;
- the gate record;
- all three earlier attempts.

**Known answer.** Before any GPU job, the dry run requires rv31_s.py's code on rv14's planted arm to reproduce rv14p_s.json's
planted record exactly: +4.2 [-4.1, +12.4].

## What each outcome means

- **Success.** When a model knows half its training pool and half the test matches, as the knowing models do, the names gain finds the
  planted memory, and only where it was put. That is a positive control for the paper's positive names gains. Absence claims stay
  "not detected", because the non-knowing models train on pools they do not know, which is rv14's condition.
- **S1 fails after the gates pass.** Even with the pool known, the names gain finds little planted memory. The paper must say the
  names gain is insensitive to planted memory, that its shares are lower bounds, and that the suggested check is weakened.
- **S2 fails.** The names gain rises where nothing was planted, which weakens reading it as recall of specific matches. The paper
  must say so.
- **A gate stops it.** It is reported, and W3 stays open, with the paper's current wording.

## Commitments

- **One pass.** A file is decoded again only for a technical failure the queue reports, decided without reading any answer.
- **No change after the first GPU job of this round starts:** no corpus, setting, test match, gate or line of the analysis.
- **The guard.** The paper's GPU total stays at or below 410 (396.54 before this round). The price is re-checked from the first
  jobs' accounting.
- **Reporting.** Whatever the result, the paper reports this round and all three earlier attempts: one sentence in Section 4.1 and the
  details in Appendix E.
