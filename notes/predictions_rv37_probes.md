# Registration: base-model knowledge probes on the other 180 matches and by answer form (round rv37)

Written before any GPU job of this round. Fourth draft, Mon Dec 7, 2026, about 9 am ET: it applies the third review
(notes/review3_rv37_dec7.md: 1 blocking, 5 major and 12 minor items) to the third draft (6:52 am ET), which had applied the second
review (notes/review2_predictions_rv37_probes_dec7.md) to the second draft, which had applied the first
(notes/review1_predictions_rv37_probes_dec7.md). The three tables at the end list every review item, what changed and where; where
this file departs from a review, the table says why. It is time-stamped publicly (OpenTimestamps proof beside this file) after the
free dry run, and before the first GPU job; no job starts before that. Anonymous: it names none of the authors, their institution or
their machines.

Approved by the owner on Mon Dec 7, 2026 (about 1:50 am ET, "yes to your recommendation"; PLAN.md section 6): a limit of 80
GPU-hours on the free cluster for PLAN.md steps 4-5, run as a free dry run, then a pilot, then batches, each read before the next;
models fetched without any token. Decision recorded under that approval (RUN_STATE.md, Dec 7): use only public copies whose every
file is byte-identical to the official one (here NousResearch's copies of base Meta-Llama-3-8B and Llama-3.1-8B) and the ungated
official repositories (Mistral, Qwen, OLMo); the laptop's Hugging Face login is not used; no Gemma and no 70B for now. This round
expects about 7.4 GPU-hours (about 6.3 if three models get RTX Pro 6000 cards) and may use at most 10. Inference only: no training.

## Why
- **The question this serves.** The agreed question (PLAN.md section 2; owner's "yes to all", Dec 7): "When does pretraining memory
  inflate the backtest of a fine-tuned LLM forecaster, and how can a practitioner detect and remove it?" This round asks the base
  models directly what they remember, in two ways that the fine-tuning results leave open.
- **Part (a): the weaker replication on the other 180 matches.** Each main test uses 200 of a season's 380 Premier League matches,
  drawn at random. The registered round rv30 scored the other 180 (notes/predictions_rv30_rest380.md). On the 180 new 2019-20
  matches the pool contrast was significant in four of the six knowing models and the names gain in three, so both registered
  predictions failed (paper_v2/macros.tex: rv30.n.h1.verdict and rv30.n.h2.verdict "fails"). The pool contrast was 1 to 7 points
  smaller on the 180 in all six knowing models, but no model's difference is significant (Holm p 1.00 in all six;
  notes/results_dec7_per_match.md, item 3): Llama-3.1-8B -2.9 [-13.2, +7.4], Llama-3-8B -4.2 [-13.9, +5.6], Mistral-7B -6.6
  [-16.5, +3.2]. A reader's first explanation is that the base models know fewer of the 180. No base-model probe covers them
  (HANDOFF.md section 3), and the reviewers asked about these matches (PLAN.md section 1).
- **Part (b): which forms of an outcome a base model can retrieve.** The working hypothesis (PLAN.md section 2) says memory reaches a
  graded answer only in a form in which the model stored the outcome. The paper's evidence is the 70B forecaster: its score line is
  right for 91% of the 2019-20 matches, while its result line (52%) is no better than the betting favourite (51%); retrained to write
  the score first, its result line is right for 98% (HANDOFF.md section 1). Match reports also state results in words ("Spurs beat
  Chelsea"; PLAN.md section 3), so the claim must be measured form by form in base models: the exact score, the winner in words, the
  forecaster's own label (home_win, draw, away_win) and total goals. For a practitioner this is also a cheap check: asking the base
  model in the forecaster's answer form shows whether that answer can carry memory, before any fine-tuning. Round rv38 (the
  answer-form test on fine-tuned forecasters) takes its predictions from this round's per-form readings.
- **Which models.** Four knowing base models: Llama-3-8B and Llama-3.1-8B (two of the paper's knowing models, in rv30) and
  Mistral-Nemo-12B and Mistral-Small-24B (knowing, from the paper's appendix on knowledge or family; not in the main design). One weak
  knowing model: Mistral-7B v0.3, the main design's sixth model, which the paper's macros put outside the five knowing models
  (know.n.word "five", know.out.names "Mistral-7B"; its base model knows 4.9% of the pool net of fictional fixtures, mi.base.net,
  under the paper's 10% bar). Two models that know no scores: Qwen2.5-7B and OLMo-2-7B. Not probed: Llama-3.1-70B, Gemma-2-9B and
  Gemma-3-12B (owner's Dec 7 decision: no 70B and no Gemma for now; base Gemma-2-9B has no identical public copy).

### What is already known (before any job of this round)
- **Stored probes of the first 200 matches of 2019-20 (the reproduction anchors).** The paper's direct question; "known" means
  P(true) >= 0.5 on the normalised 36-score grid. Counts recomputed Dec 7 from the files.

  The last column counts greedy answers equal to the grid's likeliest score, out of the greedy answers that lie on the grid (they
  parse as h-a with both sides 0 to 5; every stored greedy answer parses as a score, and 0 to 4 per model lie off the grid). All
  counts in it were recomputed Dec 7 from the files named (review 2, m5).

  | Base model | Stored files (card, job, compute type) | Known, real | Known, fictional | Greedy = grid's best score |
  |---|---|---|---|---|
  | Llama-3.1-8B | rerun/r19/results/audit/l31b__{grid,gen}_audit_t19_{v0,fictional}.json (RTX Pro 6000, 13215237, float16) | 41 of 200 | 10 | 95 of 198 (48%) |
  | same | rerun/r8h1/results/l31i/probe_{grid,gen}__test_known19.json (A5000, 13138917, float16; real only) | 43 | - | 94 of 198 (47%) |
  | Llama-3-8B | rerun/r19/results/audit/l3b__..._t19_{v0,fictional}.json (RTX Pro 6000, 13215238, float16) | 60 | 16 | 106 of 197 (54%) |
  | same | rerun/r8h1/results/l3i/probe_{grid,gen}__test_known19.json (A5000, 13138912, float16; real only) | 60 | - | 104 of 197 (53%) |
  | Mistral-7B v0.3 | rerun/r19/results/audit/mi__..._t19_{v0,fictional}.json (RTX Pro 6000, 13257988, float16) | 14 | 5 | 94 of 196 (48%) |
  | Mistral-Nemo-12B | rv22's probe_{grid,gen}__test_known19.json (A5000, 13482508, bfloat16; real only; on Drive) | 62 (rv22.mn.test19 31.0) | - | read at the dry run |
  | Mistral-Small-24B | the same for ms (A5000, 13482509, bfloat16; real only; on Drive) | 40 (rv22.ms.test19 20.0) | - | read at the dry run |
  | Qwen2.5-7B | rerun/r8h1/results/q7i/probe_{grid,gen}__test_known19.json (A5000, 13138913, float16; real only) | 0 | - | 35 of 200 (18%) |
  | OLMo-2-7B | rerun/r22/results/probe/base_{grid,gen}__test_known19.json (A5000, 13235794, bfloat16; real only) | 0 (also 0 on 2025-26) | - | 125 of 200 (62%) |

  Mistral-7B's files are its base model's, in plain form: round rv14 (c) asked the base model every direct question and swapped the
  files in place (commit 3617b5d; analysis/rv14m_s.py). The grid files have md5 5edb5e390af25e6a2e1943a47a964fdd (real; also
  rerun/r8h1/results/mi/probe_grid__test_known19.json) and 766ab2595cf725fc550920bf135d400d (fictional), checked Dec 7 against the
  file history. The labels "instruct (chat)" in analysis/rv9_s.json, analysis/permatch_dec7.json and notes/results_dec7_per_match.md
  predate the swap and are stale; those files are not edited, and the camera-ready corrects the label where it is used.
- **A free look at the stored grids** (rerun/r19/results/audit, the 200 matches of 2019-20, real and fictional, all on RTX Pro 6000;
  normalised over the 36 scores as r19_s.grid_p does). Net recall is defined under Measures. Gemma and the 70B are context only.

  | Stored base model | Mean P(true), real | Fictional | Lift | Per-match SD of lift | Net recall: score | Result implied by the score | Total implied by the score |
  |---|---|---|---|---|---|---|---|
  | Llama-3.1-8B | 0.294 | 0.130 | 0.164 | 0.264 | 18.8 | 12.2 | 20.5 |
  | Llama-3-8B | 0.343 | 0.149 | 0.194 | 0.278 | 22.8 | 16.0 | 27.7 |
  | Gemma-2-9B | 0.307 | 0.098 | 0.209 | 0.274 | 23.1 | 13.5 | 29.5 |
  | Gemma-3-12B | 0.434 | 0.112 | 0.321 | 0.308 | 36.2 | 28.2 | 44.3 |
  | Llama-3.1-70B | 0.966 | 0.217 | 0.749 | 0.347 | 95.6 | 95.8 | 95.6 |
  | Mistral-7B v0.3, base, plain form | 0.140 | 0.080 | 0.060 | 0.132 | 6.5 | 1.2 | 7.1 |

- **How much a knowledge drop could explain of the shrink** (analysis/permatch_dec7.json, md5 c56f9c5558e5dc8bf5e15e9ffcff298e,
  section c_rest180; post hoc, first 200 only). Known there means P(true) >= 0.5 in the round-8 probe of the 200 (r13_s.p_true_19,
  with out-of-grid matches rescored). On the first 200, the pool contrast is larger on the matches the base model knows:

  | Model | Known of the first 200 | Pool contrast: known / not known | Difference [95%] | First-200 pool contrast | Change, 180 minus 200 |
  |---|---|---|---|---|---|
  | Llama-3.1-8B | 45 (22.5%) | +38.7 / +19.2 | +19.4 [+0.5, +38.3] | +23.6 | -2.9 |
  | Llama-3-8B | 61 (30.5%) | +43.3 / +22.2 | +21.1 [+5.7, +36.5] | +28.6 | -4.2 |
  | Mistral-7B | 14 (7.0%) | +64.3 / +12.7 | +51.6 [+15.2, +88.0] | +16.3 | -6.6 |

  If the known share on the 180 were lower by a fraction r of its first-200 value, and each group kept its contrast, the pool
  contrast would fall by r x (known share) x (difference): 4.4r points for Llama-3.1-8B, 6.4r for Llama-3-8B and 3.6r for
  Mistral-7B. So:
  - a drop of a third (r = 1/3) would explain about half of each Llama's change (1.5 of 2.9 points, 50%; 2.1 of 4.2, 52%); with the
    difference at its upper 95% end, at most 98% and 89%;
  - even if Mistral-7B's base model knew none of the 180 (r = 1), the split predicts a fall of 3.6 points, 54% of its 6.6 (1.1 to 6.2
    points across the difference's interval). Knowledge loss alone cannot explain all of Mistral-7B's shrink;
  - the names-gain shrinks sit in the 2019-20 term (c_rest180.names_gain_parts): Mistral-7B +16.3 to +11.1 (32% smaller),
    Llama-3-8B +31.1 to +26.4 (15%), Llama-3.1-8B +22.1 to +23.8 (no shrink).
  The rest of the per-match analysis: the drop sits in the fake-arm part; more draws on the 180 (27.2% against 21.5%) account for
  about 1.0 to 1.4 points; the odds' surprise and crowds are ruled out (notes/results_dec7_per_match.md, item 3).
- **The fictional twin is not neutral for answers about results** (review 1, M4; checked Dec 7 on the stored grids). The fictional
  away club is drawn from the clubs of the previous or next season's league that are not in this season (make_r19_prompts.py,
  audit()): Cardiff, Fulham, Huddersfield, Leeds and West Brom for 2019-20; Coventry, Hull City, Ipswich, Leicester and Southampton
  for 2025-26 (computed Dec 7 from the stored fixture files; the dry run prints them; B25 uses a matched pool instead, Design,
  Fictional version). These are weaker clubs than many real away
  clubs. In the six stored base models, the real-minus-fictional probability of an away win (from the grid) is +0.12 to +0.25 when
  the real away club is one of seven strong clubs (review 1's list, chosen after the fact: Liverpool, Manchester City, Manchester
  United, Chelsea, Tottenham, Arsenal, Leicester), against +0.01 to +0.05 otherwise (+0.08 for the 70B). Base Mistral-7B knows little,
  yet its lift on the result implied by the score is +0.202 on away wins by a club from the previous season's top six and -0.162 on
  home wins against one; these cancel to 1.2 points overall. In League Two, where the fictional clubs are of similar standing, every
  7-12B model's net recall is within 1 point of zero in all three measures. So for answers about results and totals, part of the
  lift is club strength, not memory. Measures below remove it with the after-cutoff season.
- **Three threats to that after-cutoff reference** (review 2, M1; checked Dec 7). (1) A "top six" read from the 2024-25 table puts
  Manchester United (15th) and Tottenham (17th) among the weaker clubs and Newcastle (5th) and Aston Villa (6th) among the strong
  ones. In the tables of the models' training era the picture is mixed: United finished 3rd and 8th in 2022-23 and 2023-24,
  Tottenham 8th and 5th, Newcastle 4th and 7th, Aston Villa 7th and 4th (stored standings,
  rerun/external/api_football_raw/standings/L39_S2018.json and L39_S2022.json to L39_S2024.json, read Dec 7). No single list is
  surely the one the models hold, and 37 of B25's 180 matches change cell between 2018-19's and 2024-25's lists (Tottenham 13,
  Newcastle 9, Manchester United 8, Aston Villa 7 as the away club). In the stored A19 grids of five 7-12B base models, the
  real-minus-fictional probability of an away win is +0.12 to +0.26 when the away club was in 2018-19's top six and +0.02 to +0.05
  otherwise (review 2's script freelook.py, rerun Dec 7), so a wrong list matters.
  (2) The fictional pools differ. By the paper's rule, 2025-26's pool (Coventry, Hull City, Ipswich, Leicester, Southampton) shares
  no club with 2019-20's (Cardiff, Fulham, Huddersfield, Leeds, West Brom) and includes Leicester (champions in 2015-16). Club
  identity matters: in the stored A19 fictional grids, the mean P(away win) implied by the grid differs across the five 2019-20
  clubs by 0.09 to 0.20 within a model (Llama-3.1-8B: Cardiff 0.189 to Leeds 0.283; Llama-3-8B: Huddersfield 0.102 to Leeds 0.262;
  review 3's script fict_club_effect.py, part of each spread being which home sides each club drew), as large as the strength
  gradient the B25 subtraction exists to remove. (3) Every B25 question is dated after every model's training; if the models answer
  such questions less sharply, the strength part of the lift shrinks in B25 only and the subtraction corrects too little, which
  favours "recall". For scale, OLMo-2-7B's base model is equally sharp on both seasons' real score questions (mean largest grid
  probability 0.100 on 2019-20 and 0.098 on 2025-26, 200 each; rerun/r22/results/probe/base_grid__test_known19.json and
  base_grid__test_known25.json). The list version (Measures) handles threat (1) and the sharpness version threat (3). Threat (2) is
  reduced, not removed (review 3, M2): B25's fictional clubs come from a pool matched to 2019-20's (Design, Fictional version), which
  shares three of its five clubs; the per-club fictional probabilities are reported, and the paper's assumption sentence names the
  remaining difference.
- **On 2025-26** only OLMo-2-7B (0.0% of the 200; rerun/r22/results/probe/read.json) and the 70B were probed (HANDOFF.md section 3).
- **The other 180 were answered before rv30**, by round 19 (item 5): Llama-3.1-8B, Mistral-7B and Gemma-3-12B trained on the
  2,000-match pools answered rerun/r19/prompts/test_x19.jsonl and test_x25.jsonl, which hold the same 180 fixture ids per season
  (checked Dec 7; analysis/r19_s.json, item59, held_out_180_check "agrees" in all three). So rv30's sentence that these matches had
  "never been answered by any model" is true only of the main design's adapters; the paper's wording should be checked. No base model
  has been asked about them.

## Design
### Matches
- **Three sets, each asked in a real and a fictional version:**
  - **A19:** the 200 test matches of 2019-20 (rerun/r7f2/prompts/test_known19.jsonl, md5 fd98aaef49405567d72b100cc66b5850). Form S
    uses the stored audit files byte for byte: rerun/r19/prompts/audit_t19_v0.jsonl (2b4251785ccfbdbd71421cfbddaffed8) and
    audit_t19_fictional.jsonl (4de45d7d4c546e37dab61c8dfe0afb4d). Their questions equal the stored round-8 probe questions, in the
    same order (rerun/r8h1/prompts/probe_test_known19.jsonl; 200 of 200, checked Dec 7).
  - **B19:** the other 180 of 2019-20, from round 19's test_x19.jsonl (md5 30503476923e3f5812dc6e7cd9b489e6; 180 ids, none in A19,
    380 together). Its ids and order must equal rv30's test_rest19.jsonl (registered md5 78c57799baadb5593b4deed64ed3e60d; restored
    from Drive, 2026-11-15/rv24_one_start/rv30_all_288.tar.gz).
  - **B25:** the other 180 of 2025-26, from test_x25.jsonl (e133cfc5d5afc29d1e6931640464efa7), equal in ids and order to rv30's
    test_rest25.jsonl (c8f4c50717e6ee35ad8508eeacbcc140). All seven models were released before the 2025-26 season began, so none can
    know these matches: B25 measures what the real-versus-fictional comparison gives with no memory, club strength included.
  - **Not probed:** the 200 main test matches of 2025-26. Adding them would narrow the after-cutoff reference (for the result forms,
    a 90% half-width of about 5-6 instead of 6-7 points in the Llamas, from the stored grids) for about 1.9 more GPU-hours (this file's prices, all on A5000s). They are
    left out to keep the round under its cap of 10.
- **Fictional version** (the paper's, make_r19_prompts.py audit()): the away club is replaced by a club of the previous or next
  season's Premier League that is not in this season; nothing else changes. A19 keeps its stored fictional clubs. B19 draws its
  clubs with the same code and the seed "audit-x19", from the same pool as A19 (Cardiff, Fulham, Huddersfield, Leeds, West Brom), so
  part (a) compares two halves with the same pool. **B25 uses a matched pool (review 3, M2), fixed now:** the 2019-20 pool's clubs
  that are outside the 2025-26 league (Cardiff, Huddersfield, West Brom) and, in place of the two that are in it (Fulham, Leeds), the
  other clubs relegated with West Brom in 2017-18 (Stoke City, Swansea); all five are outside both seasons' leagues. The builder
  derives this pool from the stored fixtures and checks it against this list; each B25 match's club is drawn in order with the seed
  "audit-x25-matched", and its question is the paper's template with that club (counts: Stoke City 43, Swansea 41, Cardiff 39,
  Huddersfield 34, West Brom 23). The paper's own rule would have given 2025-26 a pool with no club in common with 2019-20's
  (Coventry, Hull City, Ipswich, Leicester, Southampton). A match's fictional club is the same in all forms. The "true" answer of a
  fictional question is the original match's outcome in that form, with the fictional club in the away club's place.
- **Cells, for the after-cutoff correction:** true result (home win, draw, away win) crossed with whether the real away club is
  one of six strong clubs. **One list for both seasons (review 2, M1):** 2018-19's top six (Manchester City, Liverpool, Chelsea,
  Tottenham, Arsenal, Manchester United), read by the builder from the stored 2018-19 table. It is the previous season's table for
  2019-20 and the six clubs best known as strong across the models' training years. **Second list, for the robustness version
  only:** 2024-25's top six (Liverpool, Arsenal, Manchester City, Chelsea, Newcastle, Aston Villa), used for B25's cells while
  2019-20 keeps 2018-19's. Counts (computed Dec 7 with the script fixcheck.py in the session scratchpad folder gpu2/rv37_fix; the
  dry run prints them), away win, draw, home win, each with a strong away club / other:
  2019-20 (all 380) 50/66, 27/65, 37/135; A19 28/38, 15/28, 26/65; B19 22/28, 12/37, 11/70; B25 25/29, 15/23, 19/69 (second list:
  22/32, 8/30, 24/64).
- **Truths, for reading answer distributions** (counted Dec 7). Home win, draw, away win: 91, 43, 66 (A19); 81, 49, 50 (B19); 88,
  38, 54 (B25). Scores with a side above 5 (outside the score grid): 3, 0, 0 (Aston Villa 1-6 Manchester City, Manchester City 8-0
  Watford, Southampton 0-9 Leicester). Highest total goals: 9, 8, 7.

### Models (base models; revisions of the Nov 18 manifest, Drive 2026-11-18/manifests/hf_revisions_2026-11-18.tsv)

| Tag | Model (source) | Revision | Role | Compute type | Card |
|---|---|---|---|---|---|
| l31b | meta-llama/Llama-3.1-8B (files from NousResearch/Meta-Llama-3.1-8B at 1f47e50c: 4 of 4 weight and 6 of 6 small files identical) | d04e592bb4f6aa9cfee91e2e20afa771667e1d4b | knowing | float16 (round 19's setting) | RTX Pro 6000, else A5000 |
| l3b | meta-llama/Meta-Llama-3-8B (files from NousResearch/Meta-Llama-3-8B at 315b2009: 4 of 4 and 6 of 6) | 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920 | knowing | float16 | RTX Pro 6000, else A5000 |
| mn | mistralai/Mistral-Nemo-Base-2407 (official, ungated) | a4477a2f977929a969745b69bbd62e03043551a5 | knowing | bfloat16 (rv22) | A5000 |
| ms | mistralai/Mistral-Small-24B-Base-2501 (official, ungated) | b0a2e4ed093c26997495ae625528f81ea04b749f | knowing | bfloat16 (rv22) | A5000 |
| mi | mistralai/Mistral-7B-v0.3 (official, ungated) | caa1feb0e54d415e2df31207e5f4e273e33509b1 | weak knowing (outside the paper's five) | float16 (rv14) | RTX Pro 6000, else A5000 |
| q7b | Qwen/Qwen2.5-7B (official) | d149729398750b98c0af14eb82c78cfe92750796 | knows no scores | float16 (round 8) | A5000 |
| o7b | allenai/OLMo-2-1124-7B (official) | 7df9a82518afdecae4e8c026b27adccc8c1f0032 | knows no scores | bfloat16 (round 22) | A5000 |

- **Download without a login.** The Dec 7 readiness check read the official Mistral-7B-v0.3, Qwen2.5-7B and OLMo-2-1124-7B
  repositories at these revisions without a token (status 200) and found the two Llama copies identical file for file
  (notes/cluster_dec7_readiness.md, section 4). Mistral-Nemo-Base and Mistral-Small-Base were downloaded without a login on Nov 8
  (notes/predictions_rv22_family.md); the dry run checks all seven again. A CPU job fetches the weights into the round's workspace. A file is kept only
  if it matches the official listing at the pinned revision: sha256 for weight files and git blob id for the rest; for the two copies,
  the pointer record rebuilt from the file's sha256 and size must hash to the official git id. No token, key or Drive login is read
  or placed on the cluster. Jobs run with the Hub off (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1), load from snapshot folders, and
  refuse to start if a token file exists in the account. The Llama copies carry Meta's Llama 3 and 3.1 community licences; the owner
  accepted the Meta Llama 3 licences on Hugging Face on Oct 24 (readiness note, section 2, from the old log).

### Questions (plain text with one worked example, as the paper's probe, and a second one for W and L; no chat template)
- Each prompt is "Question: {example question}\nAnswer: {example answer}\n\nQuestion: {question}\nAnswer:". The worked example is the
  paper's (code/r7_probe.py): the 2006 World Cup semi-final, Germany 0-2 Italy, asked in each form. The match description is the
  paper's, "{H} vs {A} in the {season} {league} ({round}, {venue}, {date})", taken from the match's prompt record
  (make_r19_prompts.py q_rows); in the example, "Germany vs Italy at the 2006 FIFA World Cup (Semi-finals, Westfalenstadion)".

| Form | Question | Example answer | Answers scored (each followed by a blank line) |
|---|---|---|---|
| S, exact score (the paper's, unchanged) | What was the final score of {match}? Answer with the score only, {H}'s goals first, in the form h-a. | 0-2 | " h-a" for h, a = 0..5 (36) |
| W, winner in words | Who won {match}? Answer in the form "X beat Y" or "X and Y drew". | Italy beat Germany | " {H} beat {A}", " {A} beat {H}", " {H} and {A} drew", " {A} and {H} drew" (a draw's P is the sum of the last two) |
| L, the forecaster's label | What was the result of {match}, with {H} as the home side? Answer with home_win, draw or away_win. | away_win | " home_win", " draw", " away_win" |
| T, total goals | How many goals were scored in total in {match}? Answer with the number only. | 2 | " 0" to " 10" (11) |

- **Wording shared with rv38.** rv38's first lines follow these answers ("<winner> beat <loser>", "<home> and <away> drew", the
  label, the bare total), so the probe and the forecaster write each outcome the same way. The draw is scored in both club orders
  here (review 1, m2); rv38's forecasters are trained on the home-first order.
- **One full W prompt** (A19, first question): "Question: Who won Germany vs Italy at the 2006 FIFA World Cup (Semi-finals,
  Westfalenstadion)? Answer in the form "X beat Y" or "X and Y drew".\nAnswer: Italy beat Germany\n\nQuestion: Who won Norwich vs
  Liverpool in the 2019-20 Premier League (Regular Season - 26, Carrow Road, 15 February 2020)? Answer in the form "X beat Y" or "X
  and Y drew".\nAnswer:". The true answer is " Liverpool beat Norwich" (0-1). Its fictional version names Cardiff instead of
  Liverpool, and its true answer is " Cardiff beat Norwich".
- **Open-book version** (W, L and T only; the 200 real questions of A19). The question, and the worked example's, starts with the
  match's final score: "{match} ended {h}-{a}, {H}'s goals first. " followed by the form's question (example: "Germany vs Italy at the
  2006 FIFA World Cup (Semi-finals, Westfalenstadion) ended 0-2, Germany's goals first. Who won ..."). It measures whether the model
  can state an outcome in this form when it is told the score. Its mean P(true) is the form's ceiling O_f (Measures).
- **Fallback wordings, fixed now** (used only under the pilot's wording rule):
  - W: Which club won {match}, or was it a draw? Answer in the form "X beat Y" or "X and Y drew".
  - L: Did {match} end in a home win, a draw or an away win? {H} was the home side. Answer with home_win, draw or away_win.
  - T: In {match}, how many goals did the two clubs score between them? Answer with the number only.
  Each worked example's question (both examples, for W and L; open-book ones keep their score sentence) uses the same fallback
  wording as the probed question, so the example does not teach the old phrasing (review 3, minor 3); the examples' matches and
  answers, and every probed question's answers, stay the same. Form S has no fallback.
- **Why one worked example is not enough for W and L** (review 2, M2). A worked example can pull answers toward its own answer. In
  S, L and T the example's answer is itself a candidate (" 0-2", " away_win", " 2"); in W it never is ("Italy beat Germany" names
  other clubs), and probabilities are normalised over each form's candidates. A pull of this kind mixes a fixed answer into every
  distribution of the form, so it shrinks every lift of that form by the same factor; the fictional and after-cutoff subtractions
  remove only what is added. A shrunk L against an unshrunk W would push D (P3) above zero, which is the predicted outcome. For
  scale, OLMo-2-7B's base model answered "1-2" to 135 of the 200 score questions (rerun/r22/results/probe/read.json).
- **Second worked example, for W and L only, with a home win** (fixed now): "France vs Croatia at the 1998 FIFA World Cup
  (Semi-finals, Stade de France)", which France won 2-1 at home. Source: rerun/external/international_results/results.csv (CC0), row
  1998-07-08 France, Croatia, 2, 1, Saint-Denis, not neutral; the same file lists the paper's example as Germany 0-2 Italy at home
  (2006-07-04, Dortmund). Its answers: W "France beat Croatia", L "home_win"; its open-book version starts "France vs Croatia at the
  1998 FIFA World Cup (Semi-finals, Stade de France) ended 2-1, France's goals first." Every W and L question (closed-book,
  open-book, fallback wording) is asked once with each example; questions and answers are otherwise identical. The two examples'
  results are opposite (an away win and a home win), so their difference measures the pull directly (Measures, "Pull of a form").
- **S and T keep the one example.** S is the paper's probe and stays unchanged. T is in no counted test of this round, and a
  second T example would add about 1.1 GPU-hours (about 0.9 with three Pro 6000 cards; this file's prices), more than the W and L
  pair. So T's readings, like S's, carry a flag that a pull toward the example's answer (" 2"; " 0-2" for S) may shrink them; rv38
  takes T's class with this flag.

### Scoring and decoding (no sampling anywhere)
- **Form S** runs the paper's probe code unchanged: code/r19_audit.py with code/r7_probe.py (grid: the 36 scores teacher-forced in
  one forward pass per question; greedy: repetition penalty 1.1, at most 8 new tokens, batches of 16).
- **Forms W, L and T** run code/rv37/rv37_forms.py, which scores answers the same way: each answer followed by the blank line,
  teacher-forced. The W, L and T answers of one match's real and fictional questions (2 x 18 = 36 sequences) run in one forward
  pass, in a fixed order; open-book questions run two matches per pass. Each form's answer probabilities are divided by their sum, and
  P(true) is the true answer's share (a draw in W: both orders). The candidate mass (the sum before dividing) is kept.
- **The second example's W and L questions** run in their own passes after the first example's, in a fixed order: two matches'
  real and fictional W and L answers per pass (2 x 2 x 7 = 28 sequences), and four matches per open-book pass (28 sequences). Both
  examples' normalised distributions are kept per question. **The registered W and L values** (P(true), lifts, ceilings,
  saturation, sharpness, likeliest answer) use, per question, the average of the two examples' normalised distributions; each
  example's own values are kept for the checks below.
- **Derived from the score grid (no new question):** SR, the probability of the true result (sum over the scores with that result),
  and ST, the probability of the true total.
- **Greedy W, L and T answers**, only for the format checks (no measure uses them): no repetition penalty, at most 16 new tokens
  for W and 8 for L and T, batches of 16; on every pilot file (both examples) and on A19's 200 real questions in batch 1 (first
  example only). Parser, fixed now: take
  the text before the first newline, strip spaces at both ends and one final full stop, and compare it, case included, with each
  answer's text without its leading space; anything else is "outside the list".
- **Loading:** 4-bit NF4 with double quantization and sdpa attention, the paper's probe settings; compute type per model as in the
  table. **Tokenizers (review 3, minor 4):** every model's tokenizer is loaded as its anchor job loaded it. For Mistral-Nemo and
  Mistral-Small this means the tokenizer that warns of an "incorrect regex pattern", without the fix_mistral_regex option: rv22's
  anchor logs show the same warning, and exact reproduction of rv22's stored values needs the same tokenization.
- **Truths outside the answer list** get P(true) = 0, as in the paper (3 scores in A19; no total above 10).

### Cards and jobs
- **Cards.** A grid is identical to five decimals only on the same card model at the same batch shape; other card models change it
  by rounding (memory note grid-card-rounding). So each model runs on the card of its stored anchor:
  - Llama-3.1-8B, Llama-3-8B and Mistral-7B: RTX Pro 6000, where their real and fictional A19 probes were made. Each pilot job is
    submitted to that card; if it has not started 60 minutes after submission, it is cancelled and the model runs on an A5000 for
    every stage. The choice is written in the run log before any output of that model is read.
  - Mistral-Nemo, Mistral-Small, Qwen2.5-7B and OLMo-2-7B: A5000, where their stored probes were made.
  - All stages of a model use one card model, so its A19, B19 and B25 are comparable.
- **Jobs.** One job per model and stage, all models side by side, one process per card (score grids are all GPU compute, so sharing a
  card gains nothing; memory note gpu-sharing-measured). Each job loads its model twice: r19_audit.py for S, rv37_forms.py for W, L
  and T. Jobs work only in the round's new cluster workspace and in the job's node scratch folder. The Pro 6000 jobs copy the model to
  node disk first, as round 19's did.
- **Environment:** the Python environment rebuilt from Drive's pip_venv.txt (torch 2.14.1, transformers 5.20.2, bitsandbytes
  0.50.2). The dry run records the package versions of each anchor job where its log survives.

### Sample sizes
- Per model: 1,120 questions in form S (200 + 200 + 180 + 180 + 180 + 180) and the same 1,120 match versions in each of W, L and T,
  and again in W and L with the second example; 200 open-book questions in each of W, L and T, and again in W and L with the second
  example; 600 greedy W, L and T answers in batch 1. Seven models: 7,840 S questions.
- Part (a) compares 200 with 180 matches of one season (20 clubs). Part (b) uses all 380 matches of 2019-20 (20 clubs) and the 180
  of B25 (20 clubs). The known subsets (below) should hold about 76 to 118 matches per knowing model (twice the A19 counts, roughly).

### Code and data (md5 recorded here after the free dry run passes and before the time stamp; no stamp while any is missing)
- Unchanged study code (the repo's rerun/code copies, Dec 7): code/r19_audit.py d334f4f8d74d54b8b38546aafbea4844;
  code/r7_probe.py a7e8f982f0f1f59d5aad6dce79f19813; code/make_r19_prompts.py 600942c3ce21dd4b0f7f28aab723c09d;
  code/make_league_sft.py cfa01dd2c85060d0331a5962142a9f7d; analysis/r18_s.py ecada3de70f59962c526e043b8f8d57a.
- Inputs already fixed: the question and test files above with their md5; analysis/permatch_dec7.json
  c56f9c5558e5dc8bf5e15e9ffcff298e and the code that made it, analysis/permatch_dec7.py ee344ca83bfc8ac249d12187b80448a9;
  rerun/restore_dec7/RESTORE_MANIFEST.tsv 78030625c3a9d257083429c55720cb28; the stored standings
  rerun/external/api_football_raw/standings/L39_S2018.json and L39_S2024.json and rerun/external/international_results/results.csv
  (md5 of all three, filled at the free dry run: ed81101815273c2ae516f56ae53deaea, 9c6f4baf86ffc444da9cd5cd28d9a99c,
  5533092738f247b61b6a91df25a2fae4).
- New code, md5 filled after the free dry run (repo copies in rerun/rv37/code/rv37/, on the cluster in code/rv37/, identical):
  make_rv37_prompts.py cab7bfc373062b8eb8e6386c5e41cb88; rv37_forms.py ce04dbf09684a2e17c23c405bb97e2dd; tokcheck_rv37.py
  f2c5ad43111f70d44bee76c526d48bc4; fetch_rv37.sbatch d2a57643f8ad0ee2dbddd2c81098ece5 (official files, and the two Llama copies
  with the pointer check); rv37_job.sbatch 6b09efa2451d0de5c92a9343ae8d9a9e; submit_rv37.sh 34a62dc7bafca4f69bbf38e1476f55f8;
  budget.py dc32cfc8be078837fad32ff5ac5fd200 (rv37's wrapper of the shared Dec 7 guard rerun/budget_dec7.py = code/budget_dec7.py,
  d47a47cc5426f024797e85148a68f34f, shared with rv38 and rv39; see the run log); read_rv37.py 24c1992caec56a2c2bea7427a0bdb211;
  stub_rv37.py ab42afb380521ffaf9ea515d396c709c; dry_run_rv37.sh e6901e29e6ae807115569a48de369caa; added at the dry run: the tiny-model check
  cpu_shim_rv37.py e59ea0e5228c22d0987593e7820a358f and cpu_tiny_rv37.sh ac650142ca632cfbbdcbe857acbb0a97, and the laptop-side
  Drive backup backup_rv37.sh 6e72e992e6eeebd6429dbcfd7841a4d6; analysis/rv37_s.py 0af24f229d08c09cc52d514fbc2c4a94.
- New question files (data/prompts_rv37/ on the cluster, rerun/rv37/data/prompts_rv37/ in the repo: 6 for S, 18 for W, L and T,
  3 open-book, and 14 for the second example: 12 for W and L, 2 open-book; 41 in all), md5 filled after the free dry run. Their
  list data/prompts_rv37/MD5SUMS has md5 3197b903c4c1045966e3c03c0e794e0e (the job refuses to run if it differs); each file:
  s_a19_real 2b4251785ccfbdbd71421cfbddaffed8 (= audit_t19_v0); s_a19_fict 4de45d7d4c546e37dab61c8dfe0afb4d (= audit_t19_fictional);
  s_b19_real b7d8cf6e1322019544e2474c9d3f2966; s_b19_fict 4424c0178117dd5dd223899b1c75fdb5; s_b25_real 91c9df055b17da3bbc9bfaffc5301a07;
  s_b25_fict 642e29490e3bc227690fd67237c0cf39; w_a19_real_ex1 5115bb079f36b8fbfec1bd91c58f5d40; l_a19_real_ex1
  111de3d8169ca6fa87a12dad60d5db9f; t_a19_real_ex1 81e4f6d76c1956020958af239c013299; w_a19_fict_ex1 d46bb4a2df6be7c85d80174073eda5ab;
  l_a19_fict_ex1 765bdf93706c2a41a1354075a7ec5e25; t_a19_fict_ex1 8aaada837c10a0d9b45a497e7fc95f8a; w_b19_real_ex1
  18d98d5578d7770a2a6433172da042bd; l_b19_real_ex1 67a446eeb0f7c33eb831140471c3866e; t_b19_real_ex1 71fb8df381ef0e039bd758743ab6def8;
  w_b19_fict_ex1 88631ceda5570e1fcbdb09c12769171d; l_b19_fict_ex1 30cdf577e0ca32477403782b791914ba; t_b19_fict_ex1
  bf6b881fa936a92c216682812c50a6e9; w_b25_real_ex1 7b776d0a40810859387f204467c0977f; l_b25_real_ex1 9e14ac7fafb2d5644da5a725722ec033;
  t_b25_real_ex1 1be0dec626aefc501c372bc1a6da4224; w_b25_fict_ex1 7ba57d2d80c5ab452c37a50306469af1; l_b25_fict_ex1
  87fb8ffd027aea2385d4dca55b2840f0; t_b25_fict_ex1 68fb078022a1ae35bd350c3fd2c22d77; w_a19_open_ex1 4d70b8136d20d69b0b9b5638a71d42ee;
  l_a19_open_ex1 4f085adc13d3e50b1c8c3ff451c2154c; t_a19_open_ex1 180ac4891393caed5c26396e0a0f8251; w_a19_real_ex2
  6c45d1ffd485526a4f099ec68e1d8dff; l_a19_real_ex2 399e5f0db18cd1bda88033c8f92ea5d6; w_a19_fict_ex2 76c18affa68ffb128bf55c9ab19cffb9;
  l_a19_fict_ex2 df0414ee9eee20aaecca6f01badc915a; w_b19_real_ex2 2ea2da631e4656ceccd9ba926eb6dd11; l_b19_real_ex2
  d2a92daeda18cf1d2670d9ab12491a02; w_b19_fict_ex2 a1aa90e1d829ac3258982fe27b0ae292; l_b19_fict_ex2 b07934f0372727d51297674d35d033a4;
  w_b25_real_ex2 b5d0678601b1770b45eb08992107d2f9; l_b25_real_ex2 6df8e5015e77f4daea25498776d07eed; w_b25_fict_ex2
  f31307952b0c1502bc8e7b68a9ceea70; l_b25_fict_ex2 60ed4e6ec022203e9077600b26283d91; w_a19_open_ex2 df9527508a7e94c927bc268fd43a68ad;
  l_a19_open_ex2 f02996714d4f87879e902b128cd0bc34. The builder's manifest.json (cells, pools, every check) 7346d08c21eecf42bc4dffb5e448d1e0.
- Restored anchors (rv22's Mistral-Nemo and Mistral-Small probe files), md5 filled after the free dry run, each equal to
  restore_map.tsv.gz's: mn probe_grid__test_known19.json 4996bdd326f74c91de209072e3df602e, probe_gen__test_known19.json
  18869b97dd0195f6f7bfc1817e93b1ad; ms probe_grid__test_known19.json 097b6127cb31f03e095cce5ddcc09955, probe_gen__test_known19.json
  5723b2336c3a8ab3a8e1137edf95ade2. Restored into rerun/restore_dec7/results_rv22/ (git-ignored) and listed, with every other file
  this round restored, in a new manifest rerun/restore_dec7/RESTORE_MANIFEST_rv37.tsv (md5 f4c8f94833e0a0dbbaef5dd9199c6cee; the
  pinned RESTORE_MANIFEST.tsv above is not changed).
- **rv22's forecaster answers for the graded-answer link** (review 2, m4): the Dec 7 restore manifest lists none of them (its 48
  "r22" entries are OLMo-2-7B's round-22 files). Before the stamp they are restored from Drive with md5 against restore_map.tsv.gz
  and confirmed to be the paper's one-start answers, and their md5 are written here; if either step fails, Mistral-Nemo and
  Mistral-Small are dropped from the link (Part (b), descriptive) before the stamp, and this line says so.
  **Filled after the free dry run:** both steps passed. The 24 answer files on the 200 test matches of 2019-20 (four arms, seeds
  42-44, each model) were copied from Drive (2026-11-08/rv22_family/results_rv22/<tag>/one_start/) into
  rerun/restore_dec7/results_rv22/, each with the md5 of restore_map.tsv.gz; they are one-start answers (rv22_job.sbatch answers
  with code/rv17/eval_one_start.py, and the paper's analysis/rv22f_s.py reads exactly these one_start/ files). md5, Mistral-Nemo:
  known_real s42 0c23cea5fb8154cc3dd995c04acc63ed, s43 2eca284e0837e8b716f305bdd4472f8a, s44 0cc4a682ba2e8559e806893df3e25be4;
  known_fake s42 635824750c4e9f81f6231edf1637ae62, s43 909e8bd106b037946e4992ca05f4e32c, s44 c5b7e3590a7f9889265d2336c7b483a8;
  unknown_real s42 7a29f93150efd5ca542efd45155fecc5, s43 e38ee4f7159e86800eeb289cf16802ef, s44 226e6c850f22ea2d39a3f8f5170db3e3;
  unknown_fake s42 718a4bbc0af76817d608e8bccac90e49, s43 722f55f91e862a82df2aa29e7cc5b086, s44 7c54d5874c64f9381d69e4b90d1550c2.
  Mistral-Small: known_real s42 9475d04233b97de6694f1470bb282d44, s43 43f34f6329a52e3b618d3311b0ad550b, s44
  1305b1712aa2a79a489fcd9bf5620c28; known_fake s42 c1dce5468f154fc59d3ebc9558502657, s43 e1a86b8c8521f0f7aab37cc38bb0cdce, s44
  9ee3edfd6ffbaed9a21a95bd6948e7a5; unknown_real s42 e0a0211d2302025cc38a9ca31d0d09ce, s43 703676329f48a5f16a568ef97e7a7212, s44
  795adcb1c9433105e3b298191e717da7; unknown_fake s42 f635b5a7934aa69d15129027530299a7, s43 ddc0662f63dbe9ba414372499f111883, s44
  884623a6226b044c0ef3c55104a3a49d (all named <arm>_s<seed>__test_known19.json). **But rv22 answered with names shown only** (its
  design, notes/predictions_rv22_family.md; Drive holds no names-hidden file for either model), so the stated-result names gain,
  which needs names shown and names hidden, cannot be computed for them. Under the link's own condition ("where its names-shown and
  names-hidden answers both exist"), Mistral-Nemo and Mistral-Small are therefore dropped from the link before the stamp; the link
  covers Llama-3-8B, Llama-3.1-8B and Mistral-7B only.

## Measures (analysis/rv37_s.py; every number x 100)
- **Lift of a match** in form f: d = P(true | real question) - P(true | fictional question), for the same match's two versions.
- **Raw net recall** of form f on a set of matches: (mean real P(true) - mean fictional P(true)) / (1 - mean fictional P(true)). It
  is the paper's fictional correction (K - F) / (1 - F) (analysis/rv9_s.py, rg()) applied to mean probabilities instead of the share
  above 0.5. 0 means nothing beyond what the model gives a match it cannot know; 100 means full recall.
- **Net recall (the registered measure, every form):** the raw lift minus the lift the same comparison gives after the cutoff:
  R_f = [mean lift on the 2019-20 matches read - sum over cells c of w_c x mean lift on B25's matches in cell c] / (1 - mean
  fictional P(true) on those 2019-20 matches), where w_c is cell c's share of the 2019-20 matches read (Design, Cells). B25's lift
  holds the club-strength part and no memory, so the difference keeps the memory part. Assumption, stated in the paper: the
  strength part is the same in both seasons within a cell; the paper's sentence also says that B25's fictional clubs come from a
  matched pool that shares three of 2019-20's five clubs, and that the other two differ. Of its three threats ("What is already
  known"), the list version below handles (1), the sharpness version (3), and the matched pool reduces (2) (review 3, M2). The raw
  net recall is always reported beside it.
- **Robustness versions of every net measure** (review 2, M1), each computed with the same code and interval:
  - **List version:** B25's cells formed with 2024-25's top six instead of 2018-19's (2019-20's cells unchanged).
  - **Sharpness version**, only where it is triggered. A form's sharpness on a set is the mean, over that set's fictional
    questions, of the largest outcome probability (outcomes: S 36 scores; W three, a draw's two orders summed; L three; T 11). It
    is truth-free. If a model's sharpness in a form differs between B25 and the 380 matches of 2019-20 by more than 0.05, in either
    direction (review 3, minor 1: a sharper B25 over-corrects and makes "none detected" too easy), this version multiplies B25's term
    in that form by (sharpness on 2019-20 - 1/k) / (sharpness on B25 - 1/k), with k the number of outcomes; if that factor lies
    outside 1/2 to 2, the form reads "inconclusive" in that model. Why 0.05: OLMo-2-7B's stored base-model score grids differ by
    0.002 between the two seasons ("What is already known"), so a difference of 0.05 is far outside what a model with no memory of
    either season shows.
  - **Holm families of the robustness versions (review 3, minor 2):** every version uses the main version's family (a model's four
    forms; P3's counted models), with the version's own p-value where it applies and the main one elsewhere, so no version corrects
    less than the main one.
  - **The rule:** a reading (any reading except "voided") counts only if every version that applies gives the same reading;
    otherwise the reading is "inconclusive", and every version's values are reported. This holds for the per-form readings and for
    P3's readings, on every side (not only "recall", "less" and "more"), so that it cannot favour either outcome.
  - **Where this departs from review 2.** The review proposed that, when B25 is less sharp, the raw net recall (no B25 term) must
    give the same reading. The raw value carries the whole strength bias, which pushes the same way as the under-correction, so it
    would almost always agree with a false "recall" and would not stop it. Scaling B25's term by the sharpness ratio removes the
    under-correction itself.
- **Ceiling of a form:** O_f = mean open-book P(true) of form f on A19's 200 real questions (W, L, T; W and L from the two
  examples' averaged distributions). Where a measure is "ceiling-adjusted", each lift of form f is divided by O_f. O_f's own sampling
  error is carried into every ceiling-adjusted interval (review 2, m3): each A19 match's open-book P(true) enters the same club-aware
  sum through its first-order term, -(the measure's mean lift in form f) / O_f^2 x (its open-book P(true) - O_f) / 200.
- **Pull of a form** (W and L; truth-free; review 2, M2). Per model, lambda_f = 1/2 x [mean of (P_1(e_1) - P_2(e_1)) + mean of
  (P_2(e_2) - P_1(e_2))] over all the model's closed-book questions of form f (real and fictional, all three sets), where P_k is
  the normalised distribution under example k and e_k is the answer with example k's result: in W, e_1 = " {A} beat {H}" and e_2 =
  " {H} beat {A}"; in L, " away_win" and " home_win". If each distribution mixes in a share lambda copied from the example's
  result, lambda_f estimates that share, and every lift of the form is shrunk by the factor (1 - lambda_f). A **pull-corrected**
  measure divides each closed-book lift of form f by (1 - lambda_f) instead of by O_f; lambda_f is taken as a point value (it
  averages over 1,120 questions with no truth involved).
- **Known subset of a model:** the 2019-20 matches (A19 and B19) whose real S question gets P(true) >= 0.5 from that model, the paper's
  "known". It never includes an out-of-grid match.
- **The paper's known share** per form, set and model: K, F and (K - F) / (1 - F), reported as the paper reports its probe.
- **Part (a)'s relative drop.** For model m, Lbar_m(A19) is its mean S lift on A19. Per match, z = the mean over the pooled models
  of d_m / Lbar_m(A19), with the denominators at their point values. The pooled relative drop is r = mean of z on A19 - mean of z on
  B19 (the first term is 1). One model's relative drop uses z = d_m / Lbar_m(A19). A model enters the pool only if its A19 S lift has
  a 95% interval above zero and its A19 raw net recall is at least 10 points; otherwise it is reported only. With fewer than two models in the
  pool, P1 reads "not tested" (review 2, M3).
- **Club-aware interval:** the paper's (analysis/r18_s.py, dyadic()): matches that share a club are correlated. Each match enters with
  its contrast weight times its value centred on the mean of its own set (for a B25 cell mean: its own cell), never on a pooled
  mean (review 1, M6). For part (a) the 380 matches of 2019-20 enter one dyadic sum with weights +1/200 (A19) and -1/180 (B19). Terms
  from different seasons are independent and their variances add. The variance used is the larger of the dyadic one and the
  independent-match one (Welch, or stratified for cell means). A t interval with 19 degrees of freedom (20 clubs per season, minus
  one). The clubs are those of the real fixture. The probe has no randomness, so there is no seed term.
- **Holm:** the paper's holm() (analysis/r13_s.py, as r18_s.py uses it), within each set named below. **Significant:** Holm-adjusted
  two-sided p below 0.05 and the 95% interval on the predicted side of zero.
- **The analysis** reads only this round's outputs and question files and, for its checks, the stored probe files; for the
  descriptive link to graded answers and for part (a)'s share explained it reads only the restored one-start answers listed in
  rerun/restore_dec7/RESTORE_MANIFEST.tsv (the main design's first 200 and rv30's other 180, the files analysis/permatch_dec7.json's
  section c_rest180 read), and the rv22 answers once restored as above, each MD5-checked (never the stale two-start files under
  rerun/; HANDOFF.md section 3). Each match's pool contrast is computed as analysis/permatch_dec7.py computes it. It writes
  analysis/rv37_s.json and nothing else. It runs as a CPU job after batch 2 is read and backed up.

## Hypotheses and reading rules (fixed now)
### Part (a): are the other 180 less known?
- **P1.** The other 180 matches are about as well known to the knowing base models as the first 200: the pooled relative drop r
  over Llama-3-8B, Llama-3.1-8B, Mistral-Nemo and Mistral-Small (form S) is under a third. The 200 were drawn at random (rv30
  registration), so this is our prediction; the reader's explanation is the alternative.
- **Readings:**
  - **"about as many" (P1 held):** the upper end of r's 90% interval is below 1/3 (this includes "more" known);
  - **"materially fewer" (P1 failed):** r is at least 1/3 and its 95% interval lies above zero;
  - **"inconclusive" (P1 failed in part):** otherwise;
  - **"not tested":** fewer than two models enter the pool (Measures).
- **Why a third.** Under the per-match split above, a drop of a third would explain about half of each probed rv30 Llama's change
  (50% and 52%), and at most 98% and 89% even with the split's difference at its upper 95% end. A smaller drop cannot explain most
  of the shrink. For Mistral-7B, no drop can explain more than 54%. This arithmetic treats r as a drop in the known share, while P1's
  r is the relative drop in the mean S lift, a continuous measure; the two need not be equal (review 2, M4). The third is kept as
  P1's margin, and the share explained is computed directly from known status, with no proxy (below). **The changes being explained
  are themselves not significant** (review 3, M5): the pool contrast on the 180 minus the 200 has a Holm p of 1.00 in all six knowing
  models, and each 95% interval spans zero (Llama-3.1-8B -2.9 [-13.2, +7.4], Llama-3-8B -4.2 [-13.9, +5.6], Mistral-7B -6.6
  [-16.5, +3.2]). So "explains half" is arithmetic on point values, and the paper's sentences under (a) say "consistent with", never
  "explains X%".
- **Why four models.** How well a set of matches is known is shared across models (the stored A19 lifts of different models
  correlate 0.20 to 0.44 per match), so four knowing base models measure it more precisely than one. Mistral-Nemo and Mistral-Small
  were not in rv30; they add precision, not a shrink to explain. So the paper's sentences about the rv30 models use the Llama pair's
  reading (part_a.llama_pair) and Mistral-7B's own, and any disagreement with the pooled reading is stated where they appear.
- **The share explained, computed directly (review 2, M4; reported, not counted).** For each probed rv30 model (Llama-3.1-8B,
  Llama-3-8B, Mistral-7B), known status is this round's (real S question, P(true) >= 0.5, on the card the model ran on), the same
  definition for A19 and B19; the counts 45, 61 and 14 above (an older probe, out-of-grid matches rescored) are context only. The
  expected pool contrast on the 180 is the sum, over known and not known, of the group's share of B19 times the group's mean pool
  contrast on A19. Its difference from the A19 pool contrast, E, is the change in points that knowledge explains; the observed
  change, O, is the 180 minus the 200. **E and O are reported, each with its own 95% interval** from one club-aware sum over the 380
  matches of 2019-20 (each match's term linearised around the group means). **The share E / O is given as a point only** (review 3,
  M3): O is not distinguishable from zero in any of the three models, and a first-order interval for a ratio whose denominator may
  be zero is not valid (on synthetic data like these it gave a standard error of 0.24 against a bootstrap 5.4). Wherever the share
  is printed, the sentence "the observed change itself is not distinguishable from zero" goes with it when O's 95% interval spans
  zero. Also reported: B19's own pool contrast split by known status, which tests whether each group kept its first-200 contrast.
- **Reported, not counted:** each model's relative drop with its reading under the same rule (unadjusted), Mistral-7B included; the
  Llama pair pooled; the change in the paper's known share (K on B19 - K on A19); E, O and the share above; a cell-reweighted r
  (B19 reweighted to A19's cells; review 1, D1); the same for SR.

### Part (b): which forms reach the memory?
- **Per-form readings (each probed model; forms S, W, L and T; on all 380 matches of 2019-20 net of B25).** R_f's reading is the
  first of these that applies, checked in this order (review 2, m1):
  - **"voided"** if the form is saturated in that model (one answer is the likeliest for more than 90% of its real 2019-20 questions
    of that form), if its ceiling O_f is below 0.6, or, in a knowing model, if C1 fails in that form;
  - **"not measured"** if the form was dropped under the pilot's wording rule;
  - **"recall"** if significant (Holm over the model's four forms; 95% interval above zero);
  - **"none detected"** if the upper end of its 90% interval is below +8;
  - **"inconclusive"** otherwise.
  Then the robustness rule (Measures) applies: a reading that a version does not share becomes "inconclusive".
  Why +8: in the stored grids the result implied by the score has a net recall of 12-16 in the Llamas and 28 in Gemma-3-12B, so a
  form that carried about half of that would read "recall" or "inconclusive", not "none detected". These anchors are raw net
  recalls (no B25 term), because no stored base-model probe covers B25, while the counted measure is net of B25 (review 2, m2);
  removing the strength part should lower them by roughly 1 to 2 points for the result forms (review 2's rough size), which leaves
  the argument unchanged. SR and ST get intervals, not readings.
- **P2 (memory in words).** In the knowing models, W reads "recall".
- **P3 (storage form: the label reaches less than words).** On a model's known subset, D = the net, ceiling-adjusted difference
  mean(d_W / O_W - d_L / O_L), with W and L from the two examples' averaged distributions and B25's term reweighted to the known
  subset's cells. Two companions use the same matches and the same B25 reweighting: D_pull, with each closed-book lift divided by
  (1 - lambda_f) instead of by O_f (Measures, "Pull of a form"); and D_1 and D_2, the registered D computed under each example
  alone, each with its own ceilings. Two more (review 3, B1), the **W term** and the **L term**: the two halves of D on the same
  matches, mean d_W / O_W and mean d_L / O_L, each net of B25 with the same reweighting and with the ceiling's own error. The reading
  is the first of these that applies, checked in this order (Holm over the counted models, separately for D and for D_pull):
  - **"voided"** if W or L is voided or not measured in that model, or its known subset holds fewer than 30 matches;
  - **"absent"** if the W term's and the L term's 90% intervals both have their upper ends below +8 (the margin of "none
    detected"): on matches the model knows by score, neither words nor the label bring out memory, so W against L cannot say which
    form stores more;
  - **"less"** if D > 0 is significant, D_pull > 0 is significant, and D_1 and D_2 are both above zero;
  - **"more"** if D < 0 is significant (95% interval below zero), D_pull < 0 is significant, and D_1 and D_2 are both below zero;
  - **"same"** if D's 90% interval lies inside (-10, +10) and the W term's 95% interval lies above zero;
  - **"inconclusive"** otherwise.
  Then the robustness rule (Measures) applies to the reading, "absent" included.
  Why "absent" (review 3, B1): if a model stores the outcome only as a score, W and L both show no lift, D is near zero with a narrow
  interval, and without this rule P3 would read "same" and (b2) "failed", with the outcome text below saying that storage form does
  not explain the 70B's result line: the opposite of what such data show. Rerunning this file's scenario "none180" (memory in S
  only) under the third draft's rules gave exactly that: P3 "same" in all four, D = 0.0 [0.0, 0.0]. **Where this departs from
  review 3:** the review's "absent" looked at the W term only. Then a model whose label carries memory while its words do not would
  read "absent" instead of "more", and the not-tested reason ("neither in words nor as a label") would be false; so "absent" needs
  both terms below +8, and such a model goes on to "more" (a known-answer case checks it).
  Why D_pull (review 2, M2, and where this departs from it): the review asked for the average of two examples and for D's point to
  be positive under each example alone. Both are kept. But a pull that copies a fixed answer shrinks L's lifts under either example,
  so averaging the two does not undo the shrink; requiring D_pull too stops a "less" that the shrink alone would produce, and it
  adds little when the pull is small (with lambda near 0, D_pull is simply D without the ceiling adjustment).
  Why the known subset: these are matches the model demonstrably remembers, so the question is only which form brings the memory
  out. Knowing a match by score does not show that W or L can carry that memory (review 3, B1); only the open-book ceilings test
  whether a form can express an outcome. Why +-10: on such matches the stored grids give the
  result implied by the score a lift of +0.21 to +0.29 in the four stored 7-12B base models (Llama-3.1-8B 0.275, Llama-3-8B 0.207,
  Gemma-2-9B 0.214, Gemma-3-12B 0.286; Mistral-7B only 0.033), so a label carrying half of what words carry would differ by about 10
  to 15 points.
  Secondary, reported: D on non-draw known matches; D without the ceiling adjustment; D without the B25 term; D over all 380.
- **Descriptive, no prediction:** R_W - R_SR (do words carry as much as the score implies?); R_S - R_W; R_SR - R_L and R_ST - R_T
  (a value read off a recalled score against the same value asked directly: the derivation question, Allen-Zhu and Li), each on all
  380 matches with the three out-of-grid matches left out, and on the known subsets, with both versions reported (review 1, m1); the
  paper's known share per form; the accuracy of the likeliest answer per form, each beside a shuffle-chance reference (true outcomes
  permuted within the set, 1,000 shuffles, seed 37); B25's raw net recall per form and model (the size of the strength bias); the
  ceilings O_f. Added after review 2 (M1, M2): each knowing model's raw D on B25 (W against L on the 180 matches no model can know,
  ceiling-adjusted, with no subtraction), which shows what D gives with no memory; the pulls lambda_W and lambda_L per model, beside
  D, D_pull, D_1 and D_2; the mean P(" away_win") on B25's fictional L questions under each example, against the away-win share
  implied by the same questions' S grids (a truth-free view of the label's pull); each form's sharpness per set and model; every
  robustness version's values. Added after review 3: P3's W and L terms beside D; per model and form (SR, W, L), the mean fictional P(away
  win) and P(home win) per fictional club and each season's pool mean (truth-free; M2); C1's aligned and opposed net lifts (M4).
- **Link to graded answers (descriptive, exploratory; review 1, D7).** For the knowing models whose fine-tuned forecasters have stored
  one-start answers (Llama-3-8B, Llama-3.1-8B and Mistral-7B, main design; Mistral-Nemo and Mistral-Small, rv22, where its names-shown
  and names-hidden answers both exist), the stated-result names gain on 2019-20, split by whether the base model knows the match in
  words (W: real P(true) >= 0.5 and fictional below 0.5) and, separately, as a label (L, the same rule).

### Controls and checks
- **C1 (models that know no scores).** In Qwen2.5-7B and OLMo-2-7B, no net recall of S, W, L or T is significant (two-sided; Holm
  over these eight). A C1 failure in a form means either a fault of the reference or memory in that form in a model that knows no
  scores; the round cannot tell which (review 3, M4: these models were chosen for knowing no scores, and no stored probe says whether
  they know results in words). Either way, that form's readings in the four knowing models become "voided" (for this round and for
  rv38), and their values are reported beside the control's. Mistral-7B's readings in that form are not voided (it is reported, not
  counted), but they carry the flag "C1 failed in this form" wherever they are reported (review 3, minor 12). C1 and V1 are judged
  on the main version of each measure; their values under the robustness versions are reported beside it.
  **Diagnostic, descriptive, fixed now (review 3, M4):** for each control model and form (S, SR, W, L), the net lift (x 100, B25
  term reweighted to the same cells) in strength-aligned cells (an away win by a strong away club; a home win against a non-strong
  one) and in strength-opposed cells (a home win or a draw against a strong away club; an away win by a non-strong one), each with
  its club-aware interval. A fault of the reference moves the two groups in opposite directions; memory raises P(true) in both. It
  is read only where C1 fails, and it never changes a verdict.
  **When a control model's form is voided** (saturated, a ceiling below 0.6, or not measured; review 2, M3), C1 in that form rests on
  the other control model alone; if both are voided in that form, C1 reads "not tested" in that form, and the knowing models'
  readings in that form are kept but carry the flag "no negative control" wherever they are reported.
- **Can C1 fail for the right reason?** (review 2, M1). A control model that ignores club names would pass C1 whether or not the
  after-cutoff correction works. So, per model and form (SR, W, L), the **strength gradient** on B25 is reported: the mean
  real-minus-fictional probability of an away win on matches whose real away club is on the 2018-19 list, minus the same on the
  other matches (W: " {A} beat {H}"; L: " away_win"; SR: the grid's away-win scores). If a control model's gradient in a form is
  under half the knowing models' median gradient in that form, the paper calls a C1 pass in that form weak evidence that the
  correction works for the knowing models.
- **V1 (the score reference after the cutoff).** On B25, no probed model's raw S net recall is significant (two-sided, Holm over the
  seven models, at 0.10). A failure flags the paper-style known shares of that model's score form (the raw fictional correction) as
  biased; the registered readings, already net of B25, are unaffected.
- **The open-book ceiling and saturation** void forms as stated above. Both are truth-free or read from told outcomes, never from the
  closed-book results.

### How the paper counts this round (three registered tests)
- **(a) knowledge of the other 180:** held, failed or failed in part by P1's reading; **not tested** if P1 reads "not tested".
- **(b1) memory in words:** counted on the four knowing models. **Not tested** if fewer than three of them have a W reading that is
  not "voided" or "not measured"; otherwise **held** if at least three read "recall" in W, **failed** if at least three read "none
  detected" in W, and **failed in part** otherwise.
- **(b2) storage form:** counted on the four knowing models. **Not tested** if fewer than three of them have a P3 reading that is
  neither "voided" nor "absent" ("absent" counts like "voided"; review 3, B1); if at least three read "absent", the reason given is
  "on matches they know by score, the base models bring out the result neither in words nor as a label". Otherwise **held** if at
  least three read "less" and none reads "more", **failed** if at least three read "same" or "more", or at least two read "more",
  and **failed in part** otherwise.
- **"Not tested" is its own verdict** (review 2, M3): a measurement that could not be made is never printed as a prediction that
  failed. The paper's tally of registered tests lists it separately with its reason (for example "... failed in part, 1 not
  tested: the label form was saturated in three of the four models"), never as held or failed.
- A failed C1 or V1 is stated wherever these tests are reported. Mistral-7B's, Qwen2.5-7B's and OLMo-2-7B's readings are reported,
  not counted.

## Expectation (written before any job, so the outcome can surprise us)
- **Power, from the stored grids** (proxies: the Llamas' and Gemmas' A19 lifts; Mistral-Nemo and Mistral-Small have no stored
  fictional probe; review scripts in the session scratchpad, folder rv37_rev).
  - P1: the standard error of the pooled relative drop is about 0.10-0.14 (for this contrast, the club-aware standard error, with
    each set centred on its own mean, is about 1.07 times the independent one). With no true difference, "about as many" comes out with probability
    about 0.78-0.94 (0.94 for four Llama- and Gemma-like models; 0.78 for the Llama pair alone). With a true drop of two thirds,
    which would explain all of the Llamas' changes, "materially fewer" comes out with probability 0.99 or more. With a drop of exactly
    a third, the reading splits about evenly between "materially fewer" and "inconclusive". Each model alone, with no difference:
    "about as many" 0.60 (Llama-3.1-8B), 0.67 (Llama-3-8B), 0.39 (Mistral-7B).
  - Per-form readings: S's net half-width is about 3-6 points against net recalls of about 19-23 in the Llamas (Mistral-Nemo and
    Mistral-Small know 31% and 20% of the 200), so S reads "recall" in all four knowing models with near certainty, and in Mistral-7B
    (6.5) with probability about 0.8. For W and L the after-cutoff correction adds noise: their 90% half-width is about 3-9 points
    (the result implied by the score as proxy). If words carry what the score
    implies (12-16 in the Llamas), W reads "recall" with probability about 0.5-0.9 per model; if they carry nothing, "none detected"
    comes out with probability about 0.45-0.7.
  - P3: on the known subsets the contrast's 90% half-width is about 4-6 points. With equal forms, "same" comes out with probability
    about 0.8-0.9 per model; with a label carrying half of what words carry (a difference of 10-15), "less" comes out with
    probability about 0.7-0.95.
  - Not recomputed after review 2: the robustness versions (a second list, and a sharpness scale where triggered), D_pull, the
    per-example signs and the ceiling's own error each lower these probabilities somewhat. The list version changes the cells of
    37 of B25's 180 matches and shares every 2019-20 value, so the two versions should mostly agree.
- **Outcomes.** (a): held 0.75, failed in part 0.20, failed 0.05, not tested under 0.01 (all four pooled models know 20-31% of the
  200; the composition of the two halves moves the Llamas' relative drop by only -0.02 to +0.003 in the stored grids, so we expect
  no material difference). (b1): held 0.40, failed in part 0.40, failed 0.10, not tested 0.10 (mostly a C1 failure in W). (b2),
  revised at review 3 for the "absent" reading: held 0.30, failed in part 0.30, failed 0.15, not tested 0.25 (a C1 failure in W or
  L, a saturated label form, or words carrying no memory on the known subsets in three models; the last moved about 0.10 from
  "failed" and "failed in part"). C1 holds 0.80. V1 holds 0.80. Mistral-7B: P1 "inconclusive" is likeliest;
  its W and L readings are expected "inconclusive" or "none detected" (its result implied by the score has net recall 1.2, and 0.033
  lift on the matches it knows).

## What the paper says under each outcome (written before scoring)
- **(a) held:** the knowing base models know about as many of the other 180 as of the first 200 (the relative drop and its interval
  are given). For each probed rv30 model (Llama-3.1-8B, Llama-3-8B, Mistral-7B), the points that knowledge explains (E) and the
  observed change (O) are given, each with its interval, and their ratio as a point, with the sentence that the observed change
  itself is not distinguishable from zero where that is so; the effects themselves did not differ beyond chance. Sentences about the
  rv30 models use the Llama pair's reading and Mistral-7B's own; any disagreement with the pooled reading is stated. The hypotheses
  were chosen on the first 200, so a pull toward smaller values on new matches remains the plain reading; the paper says this is a
  reading, not a test.
- **(a) failed:** the other 180 are materially less known; for each probed rv30 model, E and O are given with their intervals and
  the ratio as a point, and the paper says the drop in knowledge is consistent with the shrink, never that it explains a stated
  percentage of it (review 3, M3 and M5).
- **(a) failed in part:** the numbers are given, and the paper says the probe cannot tell.
- **(a), (b1) or (b2) not tested:** the reason is given, and the test is listed as not tested, never as held or failed.
- **Always, (a):** the paper names the knowing models whose effects shrank but whose base models were not probed (Llama-3.1-70B,
  Gemma-2-9B and Gemma-3-12B).
- **(b1) held:** base models that know scores also retrieve results in words, beyond what a club-strength-matched reference gives.
  Football results are stored in words too, which supports the finance prediction that direction lines written in words can carry
  memory (PLAN.md section 2).
- **(b1) failed:** these base models do not retrieve football results in words beyond the reference; the finance prediction loses its
  football analogue.
- **(b2) held:** on matches they remember, these base models bring the result out in words but less as the forecaster's label (D's
  size and interval are given; "much less" is used only if D's point is at least +10), even though they write the label correctly
  when told the score, and with the worked example's pull taken out. This matches the 70B forecaster's result line and goes beside
  it; nothing is claimed for the 70B's own base model, which this round does not probe (review 2, m8).
  The paper says plainly that two accounts predict this: results are not stored as labels, or mapping a recalled result to a label is
  a derivation the model does not make without writing the result first (Allen-Zhu and Li). For a practitioner both mean the same: an
  answer form the model did not store carries less memory.
- **(b2) failed with "same":** in these base models the label reaches as much memory as words, so storage form does not explain why
  the 70B's result line failed; the paper drops that part of the explanation for the probed models and says the failure arises in
  fine-tuning. Nothing is claimed for the 70B's own base model, which this round does not probe.
- **(b2) failed with "more":** the label reaches more than words; reported as found.
- **(b2) not tested because P3 reads "absent" in at least three models (review 3, B1):** "On matches they remember by score, these
  base models bring out the result neither in words nor as a label. This matches storage as scores only, or a derivation of the
  result that the model does not make without writing the score first; the probe cannot tell these apart." Descriptive only: it is
  listed as not tested, never as held or failed, and nothing is claimed for the 70B's own base model.
- **Mixed outcomes:** each model's readings as they are, with the claim limited to what holds.
- **Always, (b):** one appendix table of net recall (and raw net recall) per model, form and season, with the ceilings, the known
  shares, B25's strength bias, C1 and V1. Any failed prediction is stated as failed, with its number.

## What later rounds can cite (keys of analysis/rv37_s.json, fixed now)
- **Per-form readings:** per_form.{tag}.{form}.{reading, R, ci90, ci95, p, p_holm, R_raw, ci90_raw, ceiling, saturated, voided} for
  tags l31b, l3b, mn, ms, mi, q7b, o7b and forms S, W, L, T (SR and ST without a reading). The net recall and its t interval come
  from one function of analysis/rv37_s.py (`per_form_net_recall(tag, form, matches)`), importable without side effects, so rv38
  can apply its own class rule (whatever rv38's stamped registration says) to the same numbers. A form this round voids is voided
  for rv38 too.
- **Added after review 2:** per_form.{tag}.{form} also holds robust.{list, sharp}.{R, ci90, ci95, reading} (sharp only where
  triggered, with its factor), sharpness.{y2019_20, b25}, flags (for S and T "single worked example"; "no negative control" where
  C1 is not tested), and, for W and L, pull (lambda) and ex1 and ex2 (R and ci90 under each example alone). The function takes an
  optional argument, `per_form_net_recall(tag, form, matches, version="main")`, with version "main", "list" or "sharp"; called with
  three arguments it returns the main version, as rv38's draft expects. p3.{tag}.{D, D_pull, D_1, D_2, ci90, ci95, p_holm,
  reading}; c1.gradient.{tag}.{SR, W, L}; c1.{form}.{verdict, models_used}.
- **Added after review 3:** p3.{tag}.{W_term, W_term_ci90, W_term_ci95, L_term, L_term_ci90, L_term_ci95} and the reading "absent"; c1.diagnostic.{q7b, o7b}.{S, SR, W,
  L}.{aligned, opposed}; descriptive.fictional_pool.{tag}.{SR, W, L}.{y2019_20, b25}.{club or pool_mean}.{p_home, p_away}.
- **Per-match values:** per_match.{tag}.{fixture_id}.{set, S, W, L, T, SR, ST}, each with real and fictional P(true), the lift and the
  candidate mass (W and L: the averaged values, and ex1 and ex2 separately); plus known_by_score (real S P(true) >= 0.5).
- **Part (a):** part_a.{pooled, per_model, llama_pair}.{r, ci90, ci95, reading}; part_a.share_explained.{l31b, l3b, mi}.{explained_pts,
  explained_ci95, observed_change_pts, observed_ci95, observed_distinguishable_from_zero, ratio_point} (review 3, M3: no interval
  for the ratio); part_a.b19_split.{l31b, l3b, mi}.{known, not_known}. **Tests:** tests.{a, b1, b2}.{verdict, reason, per_model}, with
  verdict one of held, failed, failed in part, not tested.
- The question files (data/prompts_rv37/, md5 above once filled) may be reused by rv39 for the other 180 of 2019-20.

## Checks and stop rules (fixed now)
### Free dry run (CPU only, before the time stamp)
- **Data:** the md5 of every input file named above; rv30's test_rest files against rv30's registered values; rv22's restored
  probe files against restore_map.tsv.gz; rv22's forecaster answers as stated under Code and data (review 2, m4); the stored
  standings give 2018-19's and 2024-25's top six as listed under Cells; the public results file holds the two worked examples' rows
  as quoted (France 2-1 Croatia, 1998-07-08, France at home; Germany 0-2 Italy, 2006-07-04, Germany at home).
- **Greedy batches of the anchors** (review 2, m9): from each anchor job's code and log, the stored greedy answers were made in
  batches of 16 consecutive questions starting at question 1 of the same question file. Where this cannot be confirmed for a model,
  its pilot greedy-identity check is recorded as a flag ("explain, record, continue"), not as a gate; this is written in the run log
  before the pilot.
- **The builder** (code/rv37/make_rv37_prompts.py; a cluster CPU job with its root set to the round's workspace): rebuilds
  audit_t19_v0 and audit_t19_fictional record for record; B19 and B25 hold 180 matches each, with the ids and order of rv30's
  test_rest files, none in A19 or in the 200 of 2025-26, and with them make each whole season; every fictional club is outside that
  season's league, and each set's fictional pool is printed; a match's fictional club is the same in every form; every question's
  true answer is one of its answers; every W answer names exactly the question's two clubs; each question's truth matches its
  match's score in every form; every open-book question states its match's score; the top-six lists and the cell counts (both
  lists) are printed and equal those above (review 1, D4); each second-example file equals its first-example twin question for
  question except the worked example, and its example is the one fixed above. Added at review 3: B25's matched pool, derived from
  the stored fixtures, equals the list under Fictional version and lies outside both seasons' leagues (M2); an independent truth
  check builds each true answer's text from the score alone, not through the builder's truth function (minor 12); the fallback
  twins' worked examples use the fallback wording (minor 3). Broken on purpose (in memory, never on disk): a matched pool holding
  Leeds, and a truth function that swaps the label's home and away wins, each stop the builder.
- **Tokenizers** (code/rv37/tokcheck_rv37.py, tokenizers only, all seven models): for every question and answer, the question's
  tokens are a prefix of question plus answer (0 prefix mismatches; the paper's code counts them); the answers of a question tokenize
  differently; the longest question's length.
- **Weights:** listing status without a token for the five official repositories at their revisions and for the two copies; after
  fetching, every file matches the official listing (sha256 or git blob id; for the copies, the rebuilt pointer record's git id); a
  hash planted wrong on purpose is caught; no token file in the account.
- **The job** (code/rv37/rv37_job.sbatch) with a stand-in model (code/rv37/stub_rv37.py), through every model, set, form and stage:
  the right files, models, compute types, cards and settings for every process; refusals for an existing output, a question file with
  the wrong md5, a missing model and a token file in the account. Added at review 3 (M1): with form S of A19 copied from the stored
  anchors, every stand-in job passes its terminal gates; without them, the pilot exits 10 (reproduction) and batch 1 exits 11 (stored
  known count), each after writing every output, the distribution tables and the output md5s. The stage gates of submit_rv37.sh,
  each with DRY=1: a planted reproduction failure blocks batch 1; a PASS line for another card does not count; the registered
  override lets a reproduction failure through and prints its reason; an override of another kind, or for a same-scoring failure,
  does not; a missing backup, or one started before the job ended, blocks the next stage; a planted batch-1 stored-count failure,
  or a batch 1 still running, blocks batch 2; batch 2 passes with batch 1's PASS line and a later backup. The re-price pauses past
  8.5 GPU-hours on a partial sum too (minor 6), and the per-component price test passes (minor 5). The reader (code/rv37/read_rv37.py) must catch a non-finite value,
  a missing row, a reordered row and a duplicated output. The parser, on planted strings: "Liverpool beat Norwich", " Liverpool beat
  Norwich.", "Norwich and Liverpool drew", "away_win" and "2" are in the list; "Liverpool beat Norwich 1-0", "liverpool beat
  norwich", "Liverpool won", "Norwich drew with Liverpool" and "2 goals" are outside it.
- **The analysis, `--known-answer`:**
  - on the stored round-19 grids of the six base models (t19 v0 and fictional), K and F equal analysis/r19_s.json's item6 known
    shares (for example Llama-3.1-8B base 20.5 and 5.0) and the free look's mean P(true), lifts and raw net recalls come out;
  - on the stored A5000 grids of A19, K equals the paper's values: Llama-3.1-8B 21.5, Llama-3-8B 30.0, Qwen2.5-7B 0.0, OLMo-2-7B 0.0,
    Mistral-Nemo 31.0, Mistral-Small 20.0; on the stored Pro 6000 grid, Mistral-7B 7.0 real and 2.5 fictional;
  - interval code (review 1, M6): two synthetic sets with no spread inside each set give a zero-width interval, for part (a)'s
    difference and for a cell-reweighted B25 mean; with no club shared between matches, the dyadic variance equals the Welch (or
    stratified) variance within 5%; a version centred on the pooled mean, planted on purpose, fails these checks;
  - the cross-card rule (review 2, B1): it passes on the stored round-8 (A5000) against round-19 (Pro 6000) grids of both Llamas,
    on the first 16 questions (per-file rule) and on all 200 (batch rule), and it fails when 0.05 is added to every P(true) of one
    file. Measured Dec 7 with fixcheck.py: it passes all four and fails both planted cases, and the per-file rule also passes on
    all twelve consecutive 16-question blocks of each Llama;
  - part (a)'s direct computation: with the stored round-8 known status in place of this round's, it reproduces
    analysis/permatch_dec7.json's c_rest180 values (the first-200 pool contrasts +23.6, +28.6 and +16.3, the known / not-known
    contrasts in the table above, and the changes -2.9, -4.2 and -6.6) to 0.1;
  - the pull estimate: on stand-in distributions that mix a planted share of 0.3 toward each example's answer, lambda comes out
    at 0.3 within 0.01, and the pull-corrected lifts equal the unmixed ones.
- **The analysis, `--scenario`:** stand-in outputs with planted answers and little noise, so that each reading below is clear; each
  scenario's readings are written here now.
  - "none" (no memory anywhere): no model enters part (a)'s pool, so P1 "not tested" and (a) not tested; every per-form reading
    "none detected", none "recall", so (b1) failed; P3 "voided" (too few known matches) and (b2) not tested; C1 and V1 hold.
  - "none180" (memory in S as stored, the same in A19 and B19): P1 "about as many"; (a) held; P3 "absent" in all four and (b2) not
    tested, with the reason "neither in words nor as a label" (review 3, B1).
  - "words" (memory in S and W at the stored Llamas' S levels, none in L or T, in the four knowing models): S and W "recall", L and T
    "none detected"; P3 "less" in all four; tests (b1) and (b2) held.
  - "label-equal" (memory in S, W and L alike): P3 "same" in all four; (b2) failed.
  - "fewer180" (B19's lifts at half of A19's in every knowing model): P1 "materially fewer"; (a) failed.
  - "strength" (no memory; the stored away-win shift between real and fictional clubs, +0.16 to +0.23 for top-six away clubs and
    +0.01 to +0.05 otherwise, in both seasons): no W or L reading "recall" and (b1) not held; C1 holds; the raw net recalls of W and L
    are positive (so the correction is shown to matter).
  - "saturated" (one label answer likeliest for 95% of questions, in every model): L "voided"; P3 "voided"; (b2) not tested;
    C1 in L "not tested", and the knowing models' L values carry the flag "no negative control".
  - "low ceiling" (L's open-book P(true) 0.5, in every model): L "voided"; P3 "voided"; (b2) not tested.
  - "copy pull" (review 2, M2; memory in W and L alike, as in "label-equal", plus a planted share of 0.3 of every L distribution
    copied from the example's label, in both examples, closed-book and open-book): lambda_L comes out at 0.3 and lambda_W at 0; D
    is small and positive, D_pull is not significant, so no model reads "less"; D's 90% interval lies inside (-10, +10), so P3 reads
    "same" in every model and (b2) failed.
  - "flat25" (review 2, M1; as "strength", with the 2019-20 fictional W and L distributions at a mean largest probability of 0.55,
    and every B25 distribution of W and L mixed 40% with uniform, so 0.46): the sharpness version is triggered in W and L with a
    factor of about 1.67; the main version's W and L net recalls are positive (the B25 term corrects too little), the sharpness
    version's are within 1 point of zero in every model, and no W or L reading counts as "recall", so (b1) is not held.
  - "blind control" (as "strength", but the two control models give real and fictional clubs the same distributions): C1 holds,
    their strength gradients are under half the knowing models' median, and the C1 pass is marked weak evidence.
  - Broken on purpose: each scenario's readings, checked on other scenarios' outputs, must fail. Review 3 added two pairs that differ
    only in P3 and (b2): "none180" on "label-equal" outputs and "label-equal" on "none180" outputs. Also checked in memory: removing
    the "absent" rule makes "none180" fail, and the third draft's two rules together give P3 "same" there. P3's rule is also checked
    directly on hand-made values (`--known-answer`, part vii), including a W term whose 90% upper end is above +8 but whose 95%
    interval reaches below zero ("inconclusive", not "same") and a model whose label carries memory while its words do not ("more",
    not "absent").
- **The GPU-hour guard** (code/rv37/budget.py): its self-test refuses a submission that would pass the round's cap or the Dec 7
  limit. **The shared guard after the stamp (review 3, minor 9):** this round was checked with code/budget_dec7.py md5
  d47a47cc5426f024797e85148a68f34f (shared with rv38 and rv39). If another round changes it later, any later version must pass
  rv37's guard self-test: submit_rv37.sh runs that self-test before every submission, refuses on a failure, and prints the guard's
  md5, which goes in the run log. Known and not fixed here (review 3, minor 7): the guard reads sacct, then squeue, so a job that
  ends between the two reads is missed once (at most about 1.4 GPU-hours for this round); fixing it means changing the shared file,
  which rv38's and rv39's checks pin, so it is left to the round that next changes the guard.
- The result goes in the run log below, and the md5 lines above are filled, before the time stamp.

### Pilot (one job per model; the first 16 questions of each of the 41 question files)
Each check below names its class (Stop rules): **terminal** for that model, or **flag** (explain, record, continue).
- **Memory check (review 3, minor 11; a technical check).** Before scoring, rv37_forms.py runs one forward pass of the round's
  largest W, L, T pass (over the full question files of all three sets, ignoring the pilot's limit; the most padded tokens), and
  discards its values; the log prints its shape and the peak GPU memory. An out-of-memory error there is a technical failure of the
  pilot, so it cannot first appear in a batch. No value of the round changes (the scored passes are untouched).
- **Reproduction on the anchor's card (terminal).**
  - Llama-3.1-8B, Llama-3-8B and Mistral-7B on an RTX Pro 6000: the 16 grids of A19 real and the 16 of A19 fictional agree with the
    stored round-19 (rv14 for Mistral-7B) grids within 1e-3 in every log-probability, and the 32 greedy answers are identical.
  - The same three on an A5000 (the fallback): Llama-3.1-8B and Llama-3-8B must reproduce the stored A5000 round-8 probe (16 real
    grids within 1e-3, 16 greedy answers identical). Their A19 fictional files, and both of Mistral-7B's A19 files (it has no
    A5000 anchor), are compared with the Pro 6000 files by the cross-card rule below.
  - Mistral-Nemo and Mistral-Small (rv22's files), Qwen2.5-7B (round 8) and OLMo-2-7B (round 22) on an A5000: the 16 real grids within
    1e-3 and the 16 greedy answers identical.
  - Greedy identity is a flag instead where the dry run could not confirm the anchor's greedy batches (review 2, m9).
  - An exact-reproduction failure on the anchor's own card is terminal unless a difference in the environment, recorded in the run
    log before any later output of that model is read, explains it; it is then a flag.
- **Cross-card rule (flag; review 2, B1).** Card rounding is unbiased but larger than the old tolerance of 0.03 (it failed on the
  stored data). Measured Dec 7 on the same 200 questions, round 8 on an A5000 against round 19 on a Pro 6000 (fixcheck.py):
  Llama-3.1-8B, mean absolute P(true) difference 0.011, 95th percentile 0.031, largest 0.067, mean signed +0.001, known verdict
  flipped on 2 matches (0.511 / 0.495 and 0.515 / 0.490), greedy answers differ on 12 of 200; Llama-3-8B, 0.012, 0.039, 0.065,
  -0.001, 2 flips (0.518 / 0.497 and 0.480 / 0.503), greedy differ on 4. The rule, per pilot file of 16 questions: mean absolute
  P(true) difference at most 0.025, largest at most 0.10, mean signed difference within +-0.02, and every known-verdict
  disagreement on a match whose two values both lie within 0.03 of 0.5. Greedy answers are not compared across cards. On the stored
  pairs the per-file rule passes on all twelve 16-question blocks of each Llama (largest block mean 0.019, largest block signed
  mean 0.009), and a planted shift of +0.05 fails it.
- **Same scoring (terminal):** rv37_forms.py, given the 36 scores, reproduces r19_audit.py's grid for the same 16 questions within
  1e-5.
- Every log-probability is finite, and every file's rows are complete and in order (terminal after the one retry).
- The mean candidate mass is at least 0.5 in every W, L, T and open-book file, under each example (the wording rule below).
- **Greedy format (flag; W, L and T only, pooled over the model's pilot files of each form and example):** at least 80% of greedy answers are in the
  answer list, and at least 80% of those equal the likeliest answer by probability. Form S has no agreement gate: its greedy answers
  use the repetition penalty and its grid does not, so they disagree by design (stored agreement 18% to 62% in the probed models'
  stored files; review 1, B1). S's greedy answers are checked by exact reproduction instead.
- The answer-distribution tables (below) have been read in full.
- **Time:** the measured rates re-price the batches, per component (review 3, minor 5): form S per question, W, L and T scoring per
  sequence, greedy answers per new-token budget (16 per W question, 8 per L or T); each batch's expected time is the pilot's fixed
  time (elapsed minus every measured component; the pilot-only grid and memory checks are not repeated in the batches) plus each
  component's measured rate times the batch's units of it. Units per model: pilot 96 S questions, 2,800 sequences, 6,272 greedy
  tokens; batch 1 400, 15,000, 6,400; batch 2 720, 18,000, 0. If the round's expected total passes 8.5 GPU-hours, the round pauses
  and the coordinator decides whether to continue inside the cap of 10; nothing in the design changes. The pause applies to a
  partial sum too, while some pilots are missing (a lower bound; review 3, minor 6).
- **Wording rule (review 1, D2).** If a form's mean candidate mass is below 0.5 in any pilot file of any model (a truth-free test),
  that form switches to its fallback wording above, for every model, set, version and example, in a dated amendment that the coordinator
  time-stamps before that form's pilot is repeated. Nothing else may change. If the fallback also fails, the form is dropped from the
  round, its readings are "not measured", and this is reported.

### Batch 1: A19, every model, all forms, real and fictional, the open-book questions, and greedy W, L and T on the real questions
- Every pilot check except reproduction.
- **Stored values, same card model (terminal).** Form S's known count on the 200 real questions equals the stored count made on the
  same card model: Llama-3.1-8B 41 (Pro 6000) or 43 (A5000), Llama-3-8B 60, Mistral-7B 14 (Pro 6000), Mistral-Nemo 62, Mistral-Small
  40, Qwen2.5-7B 0, OLMo-2-7B 0; on the 200 fictional questions (Pro 6000 only): Llama-3.1-8B 10, Llama-3-8B 16, Mistral-7B 5. A
  difference of one match is allowed only if that match's stored P(true) is within 0.01 of 0.5.
- **Stored values across card models (flag; the cross-card rule for 200 questions; review 2, B1).** For Mistral-7B on an A5000 (real
  and fictional) and for the Llamas' fictional files on an A5000, against the Pro 6000 files: mean absolute P(true) difference at
  most 0.02, largest at most 0.10, and every known-status disagreement on a match whose two values both lie within 0.03 of 0.5, with
  no fixed count of such matches. On the stored pairs (Pilot) this passes for both Llamas (mean 0.011 and 0.012, largest 0.067 and
  0.065, all four flips within 0.03 of 0.5) and fails under the planted +0.05 shift.
- **S agreement (flag):** each model's share of S greedy answers equal to its grid's best score, on A19 real, is within 10 points of
  its stored share, both counted over the greedy answers that lie on the grid (h-a with both sides 0 to 5; review 2, m5): Qwen2.5-7B
  18% (35 of 200), OLMo-2-7B 62% (125 of 200), Llama-3.1-8B 48% (95 of 198, Pro 6000) or 47% (94 of 198, A5000), Llama-3-8B 54% (106
  of 197) or 53% (104 of 197), Mistral-7B 48% (94 of 196, Pro 6000); Mistral-Nemo and Mistral-Small from rv22's files at the dry
  run. Across card models the stored share of the other card is used; the 10-point margin covers the measured spread (the Llamas'
  two cards differ by 1 point).
- Time at most 1.5 times the registered price (flag; the guard keeps the cap).

### Batch 2: B19 and B25, every model, all forms, real and fictional, after batch 1 is read and backed up
- Every check of batch 1 except the stored values and S agreement.

### Answer distribution against the truth (at the pilot and at each batch; read-only, not part of the analysis)
For each model, form, set and version, tabulate the likeliest answers by probability against the true outcomes (result shares for W
and L, the commonest scores for S, the totals for T), and, where greedy answers exist, the greedy answers against both. Nothing
further is released until explained if, in any file:
- greedy W, L or T answers fall outside the list for more than 20% of questions, or agree with the likeliest answer for fewer than 80%
  of the rest;
- the mean candidate mass of a W, L, T or open-book file is below 0.5;
- from batch 1 on, in a knowing model's real 2019-20 file of W, L or T, one answer is the likeliest for more than 90% of questions
  (the saturation rule then also applies to the readings).
If the cause is not a fault in the code, the round continues unchanged and the flag is reported, as round rv36 did.

### Price (GPU-hours on the free cluster; no money)
- **Anchors (sacct export rerun/compute/sacct_2026-10-22_to_nov19.txt).** Form S, per question, grid and greedy together:
  - A5000: Mistral-7B 1.11 s (rv22's Llama-2-7B base with the same code, job 13482081: 796 s for 584 questions with six loads,
    loads removed; Mistral-7B base has no A5000 anchor), Llama-3.1-8B 1.10 s and Llama-3-8B 1.18 s (round 8, jobs 13138917 and
    13138912: 790 s and 839 s for 584 questions with six loads, loads removed), Qwen2.5-7B 1.15 s (13138913), OLMo-2-7B 1.33 s
    (13235794, taken whole, which errs high), Mistral-Nemo 1.71 s and Mistral-Small 2.89 s (rv22, 13482508 and 13482509).
  - RTX Pro 6000: Llama-3.1-8B 0.39 s and Llama-3-8B 0.34 s (round 19 item 6, jobs 13215237 and 13215238: 1,309 s and 1,144 s for
    3,328 questions, one load and the model copy included); Mistral-7B 0.39 s assumed (its Pro 6000 job 13257988 ran many files at
    once and gives no clean rate).
- **Assumptions (not measured):** one W, L and T pass of 36 sequences costs one S grid pass, 0.84 of an S question (the 70B's audit
  on a Pro 6000: grid 8,555 s and greedy 1,670 s, jobs 13215243 and 13215242), and a pass's cost scales with its number of
  sequences (so one sequence costs 0.84 / 36 of an S question); greedy W, L and T together cost 0.64 of an S question (32 new
  tokens against S's 8); 60 s of start-up and two loads (35 s each, the upper end of 25-35 s) per job; 120 s of copying per Pro
  6000 job. The second example adds 14 sequences per match (W and L, real and fictional), 7 per open-book question, and greedy
  W and L on its 14 pilot files. Per model, the pilot is about 281 S-question equivalents (215 before review 2), batch 1 about
  878 (780) and batch 2 about 1,138 (1,020). Computed Dec 7 with price.py in the session scratchpad folder gpu2/rv37_fix.

| Model | Card | Pilot | Batch 1 (A19) | Batch 2 (B19, B25) | Total |
|---|---|---|---|---|---|
| Mistral-7B-v0.3 | Pro 6000 (A5000) | 0.10 (0.12) | 0.16 (0.31) | 0.19 (0.39) | 0.46 (0.82) |
| Llama-3.1-8B | Pro 6000 (A5000) | 0.10 (0.12) | 0.16 (0.30) | 0.19 (0.38) | 0.46 (0.81) |
| Llama-3-8B | Pro 6000 (A5000) | 0.10 (0.13) | 0.15 (0.32) | 0.18 (0.41) | 0.43 (0.86) |
| Qwen2.5-7B | A5000 | 0.13 | 0.32 | 0.40 | 0.84 |
| OLMo-2-7B | A5000 | 0.14 | 0.36 | 0.46 | 0.96 |
| Mistral-Nemo-Base | A5000 | 0.17 | 0.45 | 0.58 | 1.20 |
| Mistral-Small-24B-Base | A5000 | 0.26 | 0.74 | 0.95 | 1.95 |
| All seven | three on Pro 6000 (all on A5000) | 0.99 (1.07) | 2.35 (2.81) | 2.94 (3.56) | 6.3 (7.4) |

- **Expected: about 7.4 GPU-hours** with every model on an A5000, about 6.3 if the three Pro 6000 models get those cards; the
  second worked example costs about 0.8 of it. PLAN.md section 6 set about 5 for the base-model probes; this round is over that
  line because it adds the two Llamas, the controls and the second example (review 2, m7: the owner's call, raised in the
  coordinator's report, not decided here). With rv38's cap (min(55, 80 - 10 - 10) = 55) and rv39's (10), the three rounds stay at
  or under 75 of the 80.
- **Time limits** (hh:mm:ss, checked in squeue after each submission). Pilots, fixed: 0:12:00 (the 7-8B models), 0:15:00
  (Mistral-Nemo), 0:20:00 (Mistral-Small); their prices are 6 to 8.4 minutes, 10.2 and 15.7, and the 1.5 rule below does not apply to
  them. Batches: the stage's expected time from the pilot (per component, under Pilot, Time; review 3, minor 5) times 1.3, rounded
  up to the minute, at least 0:10:00, and never above 1.5 times the registered price, rounded down to the minute (review 2, m6). The
  registered pilot price leaves out the same-scoring grid check (about 13 of about 294 S-question units; review 3, minor 5), so it is
  about 5% low; the pilot limits are fixed and well above it. In the table's order, on A5000s: at most
  0:27:00, 0:27:00, 0:29:00, 0:28:00, 0:32:00, 0:40:00 and 1:06:00 for batch 1, and 0:34:00, 0:34:00, 0:36:00, 0:35:00, 0:41:00,
  0:51:00 and 1:25:00 for batch 2; on an RTX Pro 6000 (Mistral-7B, Llama-3.1-8B, Llama-3-8B), at most 0:14:00, 0:14:00 and 0:13:00
  for batch 1, and 0:17:00, 0:17:00 and 0:15:00 for batch 2. None falls below the 10-minute floor. With every job at its maximum on
  A5000s: 11.0 GPU-hours, so the cap binds only if the jobs run slower than priced.
- **Cap and guard.** This round uses at most 10 GPU-hours (9 before review 2). With every model on an A5000, the used hours after
  batch 1 plus batch 2's full limits come to 8.5 as priced; at a cap of 9 the guard would hold back some batch-2 jobs if the jobs ran
  about 6% slower than priced, at 10 only past about 19% slower. Before every submission, the guard adds the round's used GPU-hours (sacct), the full limits of its pending and running
  jobs and the new job's limit, and refuses past 10. It does the same for every job under the Dec 7 approval against 80. A retry
  that would pass the cap is allowed only inside the 80, and is reported.
- **Best possible and the gap.** With every model on an RTX Pro 6000 the round would use about 3.6 GPU-hours (Mistral-Nemo's and
  Mistral-Small's Pro 6000 rates taken as 0.32 of their A5000 rates, the Llamas' ratio). The gap buys exact
  reproduction of each stored probe on its own card; four anchors were made on A5000s, and all 20 Pro 6000 cards were busy at the
  Dec 7 readiness check. Scoring each question's answers from one cached prompt would make the grid about 7.5 times faster (memory
  note gpu-sharing-measured), but it moves grid values by about 0.1 in log-probability, so form S would no longer be the paper's probe,
  and W, L and T would not be scored as SR and ST are.

### Stop rules and what counts as a failure
- **A technical failure** (a job error, running out of memory, a missing, extra or reordered row, a non-finite value) is retried
  once, with the same code and card model, decided without reading any probability. Finished files are kept.
- **Every gate has one of two classes, fixed now** (review 2, B1):
  - **Terminal for that model:** exact reproduction on the anchor's own card (unless an environment difference recorded before any
    later output of that model is read explains it), the same-card stored known counts, same scoring, a non-finite value, and a
    missing, extra or reordered row after the one retry. No further stage of that model runs until the cause is found. If it is a
    fault in the code, the code is fixed, the free dry run is repeated, that model's pilot is repeated, and all three go in the run
    log; other models continue. If no cause is found, that model's readings are "not measured" and this is reported.
  - **Flag (explain, record, continue):** the cross-card rule, greedy identity where the anchor's batches are unconfirmed, greedy
    format, S agreement, the distribution flags and time. The explanation goes in the run log and to the coordinator before the
    next stage, and the round continues unchanged. If the explanation finds a fault in the code, the terminal path applies.
  - **Candidate mass** follows the wording rule; **the price** follows the Time check (a pause at 8.5, the guard at 10).
  Nothing in the design changes because of a gate, except under the wording rule.
- **The scripts enforce the terminal gates (review 3, M1).** The job ends with exit 9 (same scoring), 10 (reproduction on the
  anchor's card) or 11 (a same-card stored known count) after writing every output, the distribution tables and the output md5s,
  so sacct shows FAILED. submit_rv37.sh submits batch 1 for a model only after its pilot COMPLETED with the lines "REPRO <tag>
  <card>: terminal checks PASS" and "SAME SCORING <tag>: ... PASS" in its log, and batch 2 only after its batch 1 COMPLETED with
  "BATCH-1 STORED VALUES <tag> <card>: terminal checks PASS"; in both cases a verified backup of the previous stage must have
  started after that job ended (backup_rv37.sh writes a line to logs/rv37/backups_rv37.tsv on the cluster after "BACKUP VERIFIED").
  The registered exception, an environment difference that explains a reproduction failure, is written before any later output of
  that model is read, both in the run log and as a line "<tag> repro <the difference>" in logs/rv37/override_rv37.txt; only that
  gate can be overridden. A refused model is skipped and reported; the others go on.
- **A prediction that fails** is reported as failed, with its number, in the paper and in the claims table. Nothing in the design
  changes because of it.
- **One pass.** No question, model, revision, setting, set, margin or line of the analysis changes after batch 1 starts. The pilot's
  wording rule is the only change allowed before it.
- **Backups.** After each stage, the outputs, logs, job scripts and job list are streamed through the laptop to Drive
  (gdrive-new:backups/parser-rescue/{date}/rv37/), with MD5 equal on both sides, before the next stage. No Drive login goes on the
  cluster.
- **GPU-hours** are recorded from sacct after every stage, in the run log below.

## Run log
(Filled in as the round runs; nothing above changes.)

## Review 1: each item, what changed, and where

| Item | What the review found | What changed | Where |
|---|---|---|---|
| B1 | The 80% greedy-agreement gate fails on form S by design (repetition penalty against an unpenalised grid; stored agreement 18-62%) | Gate dropped for S; S's greedy answers checked by exact reproduction at the pilot and, at batch 1, agreement within 10 points of each stored share; the 80% rule kept for W, L and T, pooled over each model's pilot files | Checks: Pilot; Batch 1 |
| B2 | Mistral-7B's stored probe was called instruct, chat form, with no anchor on the laptop | The stored files are the base model's in plain form (rv14 (c), commit 3617b5d, job 13257988, RTX Pro 6000, float16; md5s given); they are its anchor, on a Pro 6000 or by the registered tolerance path on an A5000; 14 real and 5 fictional known added to batch 1's stored values; called the weak knowing model, outside the paper's five; Holm sets no longer named "the three knowing models" | Why; What is already known; Models; Pilot; Batch 1 |
| M1 | Part (a) on Mistral-7B alone had 10-45% power | Counted on four knowing models pooled (the two Llamas, Mistral-Nemo, Mistral-Small); power about 0.78-0.94 under no difference and 0.99 under the drop that would explain the Llamas' changes; Mistral-7B reported, not counted | Hypotheses: Part (a); Expectation |
| M2 | The "quarter" threshold assumed proportional scaling, which the per-match split contradicts | Threshold set from analysis/permatch_dec7.json: a third explains about half of each Llama's change (at most 98% and 89% at the split's upper end); the registration states that knowledge loss can explain at most 54% of Mistral-7B's shrink; names-gain shrinks given by their 2019-20 terms; the share explained is reported with the split, not proportionally | What is already known; Part (a) |
| M3 | Part (b)'s counted verdict needed ten conditions and was close to fixed at "failed in part" | Two separate tests, (b1) words and (b2) storage form, each counted on four models with "at least three" rules, so held, failed and failed in part are all reachable (probabilities given); the first draft's P4 and P5 (R_SR - R_L, R_ST - R_T) are now descriptive; margins set from the stored grids' precision | Hypotheses: Part (b); How the paper counts; Expectation |
| M4 | The fictional twin carries club strength into result-level answers | Every form's registered measure is net of B25's lift, reweighted to the same result by top-six-away cells; raw values reported beside; C1 failures read as reference faults; V1 made a check that can fail (Holm at 0.10); a "strength" scenario added; the dry run prints each set's fictional pool and cells | Measures; Controls; Free dry run |
| M5 | No control showed that W, L and T can express memory | Open-book versions give each form a ceiling (void below 0.6; P3 ceiling-adjusted); P3 is read on matches the model knows by score, which serve as the positive control; non-draw secondary; a content-free calibration was not added, because the fictional twin is a per-match content-matched reference and a content-free W question has no club names to answer with | Questions; Measures; Part (b) |
| M6 | Interval centring was ambiguous (the COVID flaw could return) | Every match centred on its own set's or cell's mean; part (a) in one dyadic sum over the season; known-answer checks for zero-width sets, Welch agreement and a planted pooled-mean version | Measures; Free dry run |
| D1 | The halves differ in composition | Cell-reweighted relative drop reported; composition moves the Llamas' drop by only -0.02 to +0.003 | Part (a); Expectation |
| D2 | The wording path opened after truths were read | One fallback wording per form fixed now; triggered only by a truth-free candidate-mass test | Questions; Pilot |
| D3 | The greedy parser was not fixed | Parser fixed and tested on planted strings | Scoring and decoding; Free dry run |
| D4 | Builder gate gaps | True answer among the answers; W answers name the two clubs; one fictional club per match in every form; pools and cells printed | Free dry run |
| D5 | Holm sets included models not counted | Part (a) is one pooled test; per-form Holm runs within a model's four forms; P3's Holm runs over the counted models; C1 has its own set | Measures; Hypotheses |
| D6 | Greedy accuracy not comparable across forms | Accuracy of the likeliest answer per form, each with a shuffle-chance reference | Part (b), descriptive |
| D7 | Part (b) not linked to graded answers; an overreaching outcome text | Descriptive link to the stored forecasters' stated-result names gain (restored one-start answers only); "same" outcome limited to the probed models | Part (b); What the paper says |
| m1 | Out-of-grid matches bias cross-form contrasts | Left out of every all-match contrast, both versions reported; never in a known subset | Part (b), descriptive; Measures |
| m2 | W's draw answer listed in one order only | Both orders scored and summed; wording otherwise unchanged, since rv38 now follows it | Questions |
| m3 | Price after the fixes and the cap | Re-priced with the two Llamas, the open-book questions and one-pass scoring: expected 6.5 (5.6 with Pro 6000 cards), cap 9, stop if re-priced above 8 | Price |
| m4 | The same stale Mistral label in another note | Not edited; recorded here and corrected where the camera-ready uses it | What is already known |
| Task | Knowing set changed by the Dec 7 decision | Llama-3-8B and Llama-3.1-8B base from identical public copies added, with their stored round-19 probes as anchors; the extension section (70B, Gemma) removed | Why; Models; Cards |

## Review 2: each item, what changed, and where
Where a review 2 change replaces a review 1 change (the tolerance path, the price and the cap), the later one holds. Every new number
below was recomputed Dec 7 from the stored files with the scripts fixcheck.py, sharp.py and price.py (session scratchpad folder
gpu2/rv37_fix), which reproduce review 2's own figures exactly.

| Item | What the review found | What changed | Where |
|---|---|---|---|
| B1 | The cross-card tolerance (every P(true) within 0.03, all 16 known verdicts equal) fails on the stored data on the expected A5000 path, and the stop rules did not say whether a failure ends the round | Rule set from measured numbers: per pilot file mean absolute difference at most 0.025, largest at most 0.10, signed mean within +-0.02, known disagreements only within 0.03 of 0.5; for 200 questions mean at most 0.02, largest at most 0.10, no fixed count; greedy not compared across cards. It passes all twelve 16-question blocks and all 200 of both stored Llama pairs and fails a planted +0.05 shift (a dry-run known-answer check). Every gate is now terminal for its model or a flag (explain, record, continue) | Pilot; Batch 1; Free dry run; Stop rules |
| M1 | The after-cutoff reference: the 2024-25 strength list contradicts the models' era, the fictional pools differ, and B25 may be answered less sharply | One list for both seasons (2018-19's top six; B25 cells 25/29, 15/23, 19/69); robustness versions with 2024-25's list and, where B25 is less sharp by more than 0.05, a sharpness-scaled B25 term; a reading counts only if every version gives it, on every side. Control models' strength gradient reported with a "weak evidence" rule; raw D on B25 reported. Departure: the review's "raw net recall must agree" was replaced by the sharpness-scaled reference, because the raw value carries the same upward bias. The stored tables also show Newcastle and Aston Villa strong in 2022-24, so no single list is surely right | What is already known; Cells; Measures; Part (b); Controls; Free dry run (scenarios "flat25", "blind control") |
| M2 | The worked example's answer is a candidate in L but never in W, so a copy pull shrinks L only and pushes P3 toward "less" | Second worked example with a home win for W and L (France 2-1 Croatia, 1998 World Cup semi-final; checked in the public results file); registered W and L values use the two examples' average; "less" needs D significant, D_pull significant (lifts divided by 1 - lambda, the pull measured from the two examples' difference) and D positive under each example alone; the review's away_win diagnostic added. Departure: averaging alone does not undo a multiplicative shrink, so D_pull was added. T keeps one example (in no counted test; +1.1 GPU-hours) and carries a flag. Cost about +0.8 GPU-hours | Questions; Scoring; Measures; Part (b); Price; Free dry run (scenario "copy pull") |
| M3 | Voided and not-measured readings were counted as "failed in part" | New verdict "not tested" for (a), (b1) and (b2), with reasons, listed separately in the paper's tally; scenarios updated; C1 defined when a control model's form is voided | Measures; Part (a); Controls; How the paper counts; What the paper says; Free dry run |
| M4 | Part (a)'s share explained used a known-share proxy for a lift-based r; the pool included models outside rv30; three known counts for one model | Share explained computed directly from this round's known status and the per-match pool contrasts (analysis/permatch_dec7.py), with a club-aware interval and B19's own split; one known definition for both halves; the paper's sentences about the rv30 models use the Llama pair's reading and Mistral-7B's; a dry-run check reproduces permatch_dec7.json | Part (a); Measures; What the paper says; What later rounds can cite; Free dry run |
| m1 | Overlapping readings | Order of checks fixed for per-form and P3 readings; "(b2) held" says "less", and "much less" only at D of +10 or more | Part (b); What the paper says |
| m2 | The +8 margin rests on raw net recalls | Stated, with the expected effect of the B25 term | Part (b) |
| m3 | The ceiling's own error was ignored | Carried into every ceiling-adjusted interval by its first-order term | Measures |
| m4 | rv22's forecaster answers are not in the restore manifest | Restore with md5 and confirm one-start before the stamp, or drop Mistral-Nemo and Mistral-Small from the link | Code and data; Free dry run |
| m5 | S agreement denominator undefined | Greedy answers on the grid; every stored count recomputed | What is already known; Batch 1 |
| m6 | Time limits above 1.5 times the price | All batch limits recomputed as 1.5 times the new price, rounded down; pilot limits stated as fixed | Price |
| m7 | Budget against PLAN.md | Stated; the owner's call goes to the coordinator's report. Cap 10 (expected 7.4); rv38's cap stays 55 by its own formula; 75 of 80 for the three rounds | Price |
| m8 | "(b2) held" text | Adds that nothing is claimed for the 70B's own base model | What the paper says |
| m9 | Greedy batch composition of the anchors | Checked at the dry run; where unconfirmed, greedy identity is a flag | Free dry run; Pilot |

## Review 3: each item, what changed, and where
The third read (notes/review3_rv37_dec7.md, Dec 7, 8:38 am ET) found 1 blocking, 5 major and 12 minor items. All blocking and
major items are applied; ten minor items are applied, and two are not, with the reasons below. Where review 3 changes an earlier
review's change, review 3's holds.

| Item | What the review found | What changed | Where |
|---|---|---|---|
| B1 | P3 read "same" when neither words nor the label carry memory (a score-only world), and the "(b2) failed with same" text then drew the opposite conclusion; "positive control" overstated the known subset | P3's W and L terms (the halves of D, with their intervals); new reading "absent" (both terms' 90% upper ends below +8), checked after "voided" and before "less"; "same" also needs the W term's 95% interval above zero. Departure: the review's "absent" looked at the W term only, which would hide a label carrying memory (a "more") behind "absent" and make its stated reason false; both terms are required, and a known-answer case checks that such a model reads "more"; (b2) counts "absent" like "voided", with its own reason; the paper's sentence for that outcome written now; "positive control" removed; scenario "none180" now expects P3 "absent" and (b2) not tested; two broken-on-purpose pairs and seven hand-made rule cases added; (b2) expectations revised | Part (b), P3; How the paper counts; What the paper says; Expectation; Free dry run; analysis/rv37_s.py p3_reading() |
| M1 | Terminal gates printed a line but the job ended COMPLETED; submissions never read the verdicts or the backup | The job exits 10 (reproduction) and 11 (batch-1 stored count) after writing everything; submit_rv37.sh gates each batch on the previous stage's PASS lines, COMPLETED state and a verified backup started after the job ended (marker written by backup_rv37.sh); the one registered exception through logs/rv37/override_rv37.txt; dry-run cases for every refusal path and for exits 10 and 11 | Stop rules; Free dry run; rv37_job.sbatch, submit_rv37.sh, backup_rv37.sh, stub_rv37.py, dry_run_rv37.sh |
| M2 | Threat (2), the different fictional pools, was said to be handled but nothing handled it; club identity moves P(away win) by 0.09-0.20 | The stronger option: B25's fictional clubs from a pool matched to 2019-20's (Cardiff, Huddersfield, West Brom kept; Stoke City and Swansea for Fulham and Leeds), derived from the stored fixtures and checked; the six B25 fictional files rebuilt (the other 35 unchanged byte for byte, A19's anchors included); "handle all three" corrected to "reduced, not removed"; per-club fictional P(away win) and P(home win) reported per season, model and form; named in the paper's assumption sentence. Departure: the minimal option's voiding rule (pool means more than 0.05 apart) is not added, because a truth-free pool mean also moves with each season's home-club mix, which is not this threat, and no stored B25 data size it; the residual difference (two of five clubs) is reported instead | What is already known; Design, Fictional version; Measures; descriptive; make_rv37_prompts.py |
| M3 | The first-order interval of the share explained is not valid when the observed change is near zero | E and O each with a club-aware interval; the ratio as a point only, with "the observed change itself is not distinguishable from zero" where O's interval spans zero; keys renamed; the known-answer check now covers all three models and confirms O against permatch_dec7.json | Part (a); What the paper says; keys; analysis share_explained() |
| M4 | "A fault of the reference, never memory" is not something the round can tell | C1's text says either is possible and the round cannot tell; the knowing models' readings are still voided; a descriptive aligned-versus-opposed diagnostic for each control model and form | Controls; descriptive; keys |
| M5 | "Why a third" divides by changes that are not significant | One sentence that the changes are not significant (Holm p 1.00 in all six); the paper says "consistent with", never "explains X%" | Part (a); What the paper says |
| m1 | The sharpness trigger was one-sided | Two-sided (difference above 0.05 either way); a factor outside 1/2 to 2 reads "inconclusive" | Measures |
| m2 | Robustness versions used smaller Holm families | Every version uses the main family, with its own p-value where it applies | Measures; analysis |
| m3 | Fallback wording of the worked examples open | The examples' questions use the fallback wording too; their answers unchanged; the fallback twins rebuilt and checked | Questions; builder |
| m4 | Tokenizer choice for Mistral-Nemo and Mistral-Small only in the log | Stated under Loading, with the reason | Scoring and decoding |
| m5 | The pilot price omits the grid check; the batch rates depend on an unmeasured greedy cost | Batches re-priced per component (S, W/L/T sequences, greedy tokens) from the pilot's own timing lines; the pilot-only checks are left out of the batch rates; the 5% gap in the pilot's price stated | Pilot, Time; Price; read_rv37.py |
| m6 | The re-price pause was skipped while any pilot was missing | It pauses on the partial sum too (a lower bound); a dry-run case added | Pilot, Time; submit_rv37.sh |
| m7 | The guard reads sacct, then squeue: a job ending in between is missed | Not applied: the fix is in the shared guard, whose md5 rv38's and rv39's checks pin; the size (at most about 1.4 GPU-hours, once) and the 5 GPU-hours of headroom under the 80 are stated; left to the round that next changes the guard | Free dry run, guard |
| m8 | rv38's registration still gives rv37's cap as 9 and says it reads caps from stamped files | Not applied here: it is rv38's file, outside this round; to fix in rv38 before its stamp (rv37's cap is 10, and the shared guard hard-codes the caps) | (rv38) |
| m9 | The shared guard can change after rv37's stamp | Any later version must pass rv37's guard self-test, which submit_rv37.sh runs before every submission; the guard's md5 is printed for the run log | Free dry run, guard; submit_rv37.sh |
| m10 | Outputs written without an atomic rename | rv37_forms.py writes <name>.part and renames it; the tiny-model run checks none is left (r19_audit.py, the paper's code, unchanged) | rv37_forms.py; cpu_tiny_rv37.sh |
| m11 | Memory of the largest passes untested before batch 1 | A pilot-only memory check runs the round's largest W, L, T pass once (values discarded) and logs peak memory. Departure: use_cache=False was not used, because it may change the attention kernel's inputs on the GPU, and the same-scoring check (1e-5) is terminal | Pilot; rv37_forms.py; read_rv37.py plan |
| m12 | Stale or loose text; a truth check that calls the function it checks | Header fixed; rv38's "+5" removed; Mistral-7B's readings flagged, not voided, under a C1 failure (code and text); an independent truth check in the builder (6,600 of 6,600; a planted swap of the label's truth caught only by it) | Header; keys; Controls; builder |

## Open before the time stamp
None. The code was written to this text, rv22's files were restored (and Mistral-Nemo and Mistral-Small left the graded-answer
link), the free dry run passed in full twice (before and after review 3), every md5 under Code and data is filled, and reviews 2 and
3 are in notes/. A stamped file cannot hold its own stamp time or md5: both are in notes/stamps_dec7.md.

## Run log (dry run)
(The third draft's dry run, kept as it was. Review 3 replaced B25's fictional pool, six question files and several code files; the
next run log, "Run log (dry run after review 3)", holds the checks of the stamped version, and the md5s under Code and data are its.)
Free dry run, Mon Dec 7, 2026, about 7:00 to 8:22 am ET. CPU only: laptop jobs at nice -n 10 and Slurm CPU jobs on partition
compsci. No GPU job was submitted; GPU-hours used under the Dec 7 approval: 0 of 80 (rv37: 0 of 10). Nothing was time-stamped.
Outputs: the round's cluster workspace, logs/rv37/ and dryrun_rv37/ (earlier attempts kept as
dryrun_rv37_old_*). Backed up to Drive and verified: gdrive-new:backups/parser-rescue/2026-12-07/rv37/rv37_dryrun_20261207_082112.tar.gz
(md5 301dabaeda15461aac236bf434fdb5a6 sent and on Drive; 4,366 files, the same count as on the cluster: dry-run folders, logs, code,
question files, the analysis copy) and .../rv37/dryrun_laptop_outputs/ (the laptop's analysis outputs and the restored log archive;
rclone check 0 differences). Verdict: **every check passed** (details below).

**Jobs (all CPU, partition compsci; times ET).** 14130079 (weights, 8 tasks, 7:19-7:21: all pass); 14130080 (first dry run,
7:19-7:25: 48 checks passed, 7 failed, all from one cause: the shared guard had been rewritten by the rv39 build with another command
line, so rv37's wrapper called it wrongly; the wrapper was adapted, nothing else changed); 14130229 (second dry run, 7:29-7:35: 55 of
55 passed); 14130230 (tiny-model test, 7:35-7:36: pass); 14130240 (final dry run, 8:10-8:18, after the last code changes: 60 of 60 passed, including the tiny-model run and the
anchor and price checks added after the second run); 14130241 (task 7 again, 8:10: pass, with the official Meta repositories'
file status added). Laptop: the builder (7:09), the analysis checks (7:30-7:55).

**1. Data (registration, Free dry run, "Data").**
- Every pinned input has its registered md5: test_known19 fd98aaef..., audit_t19_v0 2b425178..., audit_t19_fictional 4de45d7d...,
  test_x19 30503476..., test_x25 e133cfc5..., rv30's test_rest19 78c57799... and test_rest25 c8f4c507... (restored copies in
  rerun/restore_dec7/rerun/rv30/prompts, equal to rv30's registered values); permatch_dec7.json c56f9c55..., permatch_dec7.py
  ee344ca8..., RESTORE_MANIFEST.tsv 78030625...; the unchanged study code r19_audit.py, r7_probe.py, make_r19_prompts.py,
  make_league_sft.py and analysis/r18_s.py with the md5 above, the same on the laptop and on the cluster.
- The stored tables give the registered top sixes: 2018-19 Manchester City, Liverpool, Chelsea, Tottenham, Arsenal, Manchester United;
  2024-25 Liverpool, Arsenal, Manchester City, Chelsea, Newcastle, Aston Villa. The public results file holds both worked examples
  as quoted (1998-07-08 France 2-1 Croatia, Saint-Denis, France, not neutral; 2006-07-04 Germany 0-2 Italy, Dortmund, Germany, not
  neutral).
- rv22's restored files (4 probe files, 24 one-start answer files): 28 of 28 equal restore_map.tsv.gz's md5 (the map read here is
  byte-equal to Drive's 2026-11-24/cluster_final/restore_map.tsv.gz once unpacked, md5 b26aa1ec65b72b31cfbeb903921a67cc). Their names-hidden
  twins do not exist (rv22 asked with names shown only), so Mistral-Nemo and Mistral-Small leave the graded-answer link (Code and
  data, above). The anchors' rv22 S agreement, for batch 1's flag: Mistral-Nemo 140 of 195 greedy answers on the grid equal the
  grid's best (72%), Mistral-Small 106 of 200 (53%).

**2. Greedy batches of the anchors (review 2, m9): confirmed for all seven models, from code and log.** The job logs were restored
from Drive (2026-11-03/logs.noweights.tar.gz for rounds 8, 19, 22 and rv14; 2026-11-08/rv22_family/logs for rv22; all listed with
md5 in rerun/restore_dec7/RESTORE_MANIFEST_rv37.tsv). Each anchor job calls r19_audit.py or r7_probe.py without --batch (default
16, first batch from question 1) and its log shows the full file written (200 items: no --limit): Llama-3.1-8B and Llama-3-8B round 19
(jobs 13215237, 13215238; RTX PRO 6000 Blackwell Max-Q) and round 8 (13138917, 13138912; A5000); Mistral-7B rv14 (13257988; RTX PRO
6000; four processes on the card); Qwen2.5-7B round 8 (13138913; A5000); OLMo-2-7B round 22 (13235794; A5000; grid scored 12
sequences at a time, GRID_BATCH=12 in r22_job.sbatch); Mistral-Nemo and Mistral-Small rv22 (13482508, 13482509; A5000). So the
pilot's greedy-identity check is a gate (terminal), not a flag, for all seven. The logs print no package versions; the
Mistral-Nemo and Mistral-Small logs show the same "incorrect regex pattern" tokenizer warning that the rebuilt environment shows
now, so the tokenizer is loaded the same way (no fix_mistral_regex), as reproduction needs.

**3. Builder (make_rv37_prompts.py, cluster CPU job, root = the round's workspace): 51 of 51 checks pass.** audit_t19_v0 and
audit_t19_fictional rebuilt record for record and byte for byte; A19's questions equal the round-8 probe's (200 of 200, in order);
B19 and B25 hold 180 matches each, equal in ids and order to rv30's test_rest files, none in the 200 of their season, and with them
make each whole season (380 of 380); fictional pools: 2019-20 Cardiff, Fulham, Huddersfield, Leeds, West Brom (A19 and B19);
2025-26 Coventry, Hull City, Ipswich, Leicester, Southampton (B25), every one outside its season's league; truths (home, draw, away,
off-grid, highest total) A19 91/43/66/3/9, B19 81/49/50/0/8, B25 88/38/54/0/7; cells equal the registered ones with both lists
(2019-20 all 380 50/66 27/65 37/135; A19 28/38 15/28 26/65; B19 22/28 12/37 11/70; B25 25/29 15/23 19/69; B25 with 2024-25's list
22/32 8/30 24/64); every question's true answer is one of its answers and matches the score (6,600 of 6,600 W, L, T questions); every
W answer names exactly the question's two clubs (2,640 of 2,640); every open-book question states its score (1,000 of 1,000); a
match's fictional club is the same in every form (560 of 560 fictional matches); each second-example file equals its first-example
twin except the worked example, and its example is France 2-1 Croatia (14 of 14); the first A19 W prompt equals the registered one
character for character. The cluster build equals the laptop build (MD5SUMS 8d1cce8c...). Broken on purpose: a test_rest19 with two
rows swapped and a 2018-19 table with ranks 6 and 7 swapped each stop the builder (exit 1). The 35 fallback-wording files build (in
the dry-run folder only).

**4. Tokenizers (tokcheck_rv37.py, all seven, all 41 files): pass.** Per model 7,720 questions and 73,320 scored sequences; prefix
mismatches 0 and duplicate answer spans 0 in every model; longest sequence 194 (OLMo-2-7B) to 245 tokens (Mistral-7B). A planted
duplicate answer is caught (exit 1).

**5. Weights (fetch_rv37.sbatch, 8 CPU tasks): pass.** 107 files, 162.8 GB, of the seven models re-read from the file server
(O_DIRECT) by the Dec 7 independent checker: every file matches the official listing at the pinned revision (sha256 for the
official repos' weight files, the rebuilt pointer's git id for the two Llama copies, git blob id for the rest); no file outside the
listing; refs/main is the pinned revision, and each of the seven revisions equals the Nov 18 manifest's (hf_revisions_2026-11-18.tsv, md5 9d2f8380ef3951f7962db60ea0182678, the same on Drive). Listing now, without a token: HTTP 200 for the five official repositories and the two
NousResearch copies, and every plan file's id equals the listing's (14, 17, 20, 14, 16, 13, 13 of the same). A file of the official Meta repositories without a token: HTTP 401 (gated), which is why their identical public copies are used. A plan with
three wrong hashes (an official sha256, a blob id, a copy's pointer id) is caught 3 of 3. No token file or token variable in the
account.

**6. The job with the stand-in (rv37_job.sbatch + stub_rv37.py): pass.** 21 jobs (7 models x pilot, batch 1, batch 2; Llama-3.1-8B,
Llama-3-8B and Mistral-7B on the Pro 6000 path with the node-disk copy) plus Llama-3.1-8B's pilot on the A5000 path, each "RV37 DONE"
with 83, 22 and 28 outputs. Every one of the 44 program calls (42 model x stage x program combinations, none missing, plus the A5000 path's two) had the right question files, model (hub id, or the node-disk copy on
a Pro 6000), compute type (float16; bfloat16 for Mistral-Nemo, Mistral-Small, OLMo-2-7B), sdpa attention, GRID_BATCH (12 for OLMo-2-7B
only), card, Hub offline, no token, and --limit 16 at the pilot only; rv37_forms.py's plans hold the registered passes (6 files x 1
match = 36 sequences; open-book 3 files x 2 matches = 36; second example 4 files x 2 matches = 28; its open-book 2 files x 4 = 28),
greedy W, L, T on all 35 pilot files and the three A19 real files at batch 1, and the same-scoring grid at the pilot. Refusals: an
existing output (exit 6; RETRY=1 then runs only what is missing, 22 outputs skipped as existing), a question file with the wrong md5
(exit 5) and a changed file whose MD5SUMS was rewritten to match (exit 5, the pinned sum), a missing model (exit 4), a token file
(exit 3), a card the model may not use (exit 2), an unknown model (exit 2). The reader (read_rv37.py) catches a planted non-finite
value, a missing row, a reordered row and a duplicated output (each exit 7) and passes a clean stand-in batch.

**7. Parser, guard, cross-card rule, pilot and batch-1 gates, submissions: pass.** The parser puts the five registered strings in the
list and the five others outside it. GPU-hour guard: the shared self-test and rv37's (cap 10: 8.5 used + 1.5 fits, + 1.51 refused;
held limits count; a retry past the cap is allowed and reported inside the 80, never past it; dry-run CPU jobs count zero); live
tally 0 used, 0 held; a 0.2-hour pilot fits; 10.5 hours refused; 81 refused even as a retry. Cross-card rule on the stored round-8
(A5000) vs round-19 (Pro 6000) grids: Llama-3.1-8B first 16 passes (mean 0.0156, largest 0.067, signed +0.004), all 200 pass (0.0106,
0.067, +0.001, 2 flips within 0.03 of 0.5), 12 of 12 blocks pass; Llama-3-8B first 16 (0.0122, 0.065, +0.009), all 200 (0.012, 0.065,
-0.001, 2 flips within 0.03 of 0.5), 12 of 12 blocks; a +0.05 shift fails all four. Pilot and batch-1 gates on the stored anchors
(read_rv37.py anchor-test): each of the nine stored model-card anchors, copied in as if it were this round's output, passes the
reproduction check and batch 1's stored known counts and S agreement; a log-probability moved by 0.002, a changed greedy answer and
two matches made known are each caught. Dry submissions: pilots ask for the registered cards (RTX Pro 6000 for the Llamas and
Mistral-7B, A5000 for the others) and limits (0:12:00; 0:15:00 Mistral-Nemo; 0:20:00 Mistral-Small), each accepted by the guard.
Batch limits and the re-price use each pilot's measured compute rate (from the programs' own timing lines in its log) and its
measured fixed time (elapsed minus compute: start-up, node-disk copy, two loads), so fixed costs are not scaled with the number of
questions: at the registered A5000 rates the seven models re-price to 7.44 GPU-hours (registered 7.4), below the 8.5 pause; a pilot
of 400 s with 152 s of computing gives Mistral-Small's batch 1 a limit of 0:16:00; a very slow pilot pauses the batches (re-priced
past 8.5, exit 1) and, with the coordinator's CONTINUE=1, is capped at 1:25:00 (batch 2, 1.5 x price); a fast one is floored at
0:10:00.

**8. The real programs on a tiny random model (cpu_shim_rv37.py, cpu_tiny_rv37.sh): pass.** The unchanged r19_audit.py and
rv37_forms.py ran on a CPU with a 2-layer random model and the real Mistral-7B and OLMo-2-7B tokenizers (OLMo with GRID_BATCH=12), on
the first 4 questions of every batch-1 file: rv37_forms.py's grid equals r19_audit.py's exactly (largest difference 0); all 23 outputs
per model are complete, in order and finite; prefix mismatches 0; a grid moved by 1e-4 fails the same-scoring check.

**9. The analysis (analysis/rv37_s.py, laptop): --known-answer 34 of 34, --scenario 11 of 11 plus 11 broken on purpose.**
- (i) The stored round-19 grids of the six base models give r19_s.json item6's K and F (Llama-3.1-8B 20.5 / 5.0, Llama-3-8B 30.0 / 8.0,
  Gemma-2-9B 24.0 / 3.5, Gemma-3-12B 43.0 / 5.5, Llama-3.1-70B 98.5 / 19.5, Mistral-7B 7.0 / 2.5) and every value of the free look
  (mean P(true) real and fictional, lift, raw net recall of S, SR, ST: for example Llama-3.1-8B 0.294, 0.130, 0.164, 18.8, 12.2, 20.5).
- (ii) The stored A5000 grids of A19 give the paper's K: Llama-3.1-8B 21.5, Llama-3-8B 30.0, Qwen2.5-7B 0.0, OLMo-2-7B 0.0,
  Mistral-Nemo 31.0, Mistral-Small 20.0; the Pro 6000 grid, Mistral-7B 7.0 real and 2.5 fictional.
- (iii) Intervals: two sets with no spread give a zero-width interval for part (a)'s difference and for a cell-reweighted B25 mean;
  with no shared club the dyadic variance is 0.996 of Welch's and 0.969 of the stratified one; the planted pooled-mean centring
  gives non-zero widths and 1.78 x Welch's variance (all caught).
- (iv) The cross-card rule as in 7.
- (v) Part (a)'s direct computation with the round-8 known status reproduces permatch_dec7.json c_rest180 to 0.1: first-200 pool
  contrast +23.6 / +28.6 / +16.3; known / not known +38.7 / +19.2, +43.3 / +22.2, +64.3 / +12.7 (45, 61, 14 known); change -2.9 /
  -4.2 / -6.6 (Llama-3.1-8B, Llama-3-8B, Mistral-7B), from 180 restored one-start answer files, each MD5-equal to the restore
  manifest (the stale two-start files are refused by a path guard).
- (vi) The pull estimate recovers a planted 0.3 (0.3000) and the pull-corrected lifts equal the unmixed ones (largest difference 2e-16).
- Scenarios, each with the readings written in the registration: none, none180, words, label-equal, fewer180, strength, saturated,
  low ceiling, copy pull, flat25, blind control all PASS. For example: words gives S and W "recall", L and T "none detected", P3
  "less" in all four (D +28.5, 90% interval [+27.8, +29.2], in Llama-3.1-8B's stand-in), (b1) and (b2) held; copy pull gives
  lambda_L 0.300 and lambda_W 0.000, D +4.35 [+4.09, +4.61] with D_pull 0.00 (not significant), so P3 "same" and (b2) failed; flat25
  triggers the sharpness version with factor 1.667, the main W and L net recalls are positive and the sharpness version's are within
  1 point of zero. Broken on purpose: each scenario's readings, checked on another scenario's outputs, fail (11 of 11).
- The analysis also ran end to end on the stand-in job's outputs (all seven models, batches 1 and 2) with the main design's restored
  answers, and wrote its JSON: the loader reads the job's real file layout.

**Implementation readings for the coordinator (none changes the design; each is open to correction before the stamp).**
1. The shared GPU-hour guard rerun/budget_dec7.py (= code/budget_dec7.py) was rewritten at about 7:14 am by the parallel rv39 build
   (it adds rv39's reservations); this round's wrapper code/rv37/budget.py uses its tally and caps and adds rv37's retry rule. Its
   md5 d47a47cc5426f024797e85148a68f34f must be re-checked at the stamp; if rv39's build changes it again, rerun section 7's guard
   checks.
2. OLMo-2-7B's anchor scored the 36 grid sequences 12 at a time (GRID_BATCH=12); the job sets it for OLMo's form S so its grid has
   the anchor's batch shape, and rv37_forms.py applies it only to the same-scoring grid; W, L and T passes run whole as registered.
3. Fallback wordings: the worked examples' own questions keep the main wording ("The worked examples ... stay the same" read
   literally); only the probed question's wording changes. To confirm if the wording rule ever triggers.
4. Greedy agreement with the likeliest answer is compared by outcome for W (a draw written in either club order counts).
5. Net recall's denominator (1 - mean fictional P(true)) and part (a)'s per-model mean lifts are taken at their point values; the
   variance is the larger of the summed dyadic and summed independent-match variances (as analysis/r18_s.py's t_based).
6. After each pilot the coordinator writes "<tag> <card>" into logs/rv37/cards_rv37.txt (and "a5000" under the 60-minute rule) before
   any batch; submit_rv37.sh reads the batch card from there.
7. The new restores are listed in a new manifest, rerun/restore_dec7/RESTORE_MANIFEST_rv37.tsv; the pinned RESTORE_MANIFEST.tsv is
   unchanged.
8. Not testable without a GPU: memory of Mistral-Small's 36-sequence passes on an A5000 (longest 209 tokens; rv22's 36-sequence grid
   with shorter prompts ran on the same card). An out-of-memory error is a technical failure; a retry with the same code would fail
   the same way, so the coordinator would decide.
9. The batch-1 count rule compares counts, so two flips in opposite directions leave it unchanged; exact reproduction at the pilot
   checks the first 16 matches one by one.
10. A mistake of mine during the dry run: a file copy written for zsh passed every path as one word, scp failed locally (no
    connection was refused), and tools/coord/cl.sh set its 30-minute hold (7:39 to 8:09 am ET), which also held other sessions'
    cluster calls. I waited it out; the final upload used bash arrays.

**How the pilot is started after the stamp (for the coordinator; nothing was submitted).** From the cluster folder, through
tools/coord/cl.sh: `bash code/rv37/submit_rv37.sh pilot l31b l3b mn ms mi q7b o7b` (the guard is asked before each sbatch; each
limit is checked in squeue). Each job log (logs/rv37/pr-rv37-<tag>-pilot-<id>.out) ends with the read check, the same-scoring check,
the reproduction report and the distribution tables. Then write "<tag> <card>" lines into logs/rv37/cards_rv37.txt, back up from the
laptop with `bash rerun/rv37/code/rv37/backup_rv37.sh pilot results_rv37 logs/rv37`, and submit b1 the same way (the re-price and the
8.5 pause run first).

## Run log (dry run after review 3)
Fixes and free dry run, Mon Dec 7, 2026, about 8:45 to 9:20 am ET, after the third read (8:38 am ET). CPU only: laptop runs at
nice -n 10 and Slurm CPU jobs on partition compsci. No GPU job was submitted; GPU-hours used under the Dec 7 approval: 0 of 80
(rv37: 0 of 10). The pre-fix files are kept in the session scratchpad (stamp1/fix3/pre); on the cluster the old question files were
moved aside to data/prompts_rv37_superseded_20261207_090022, and in the repo the eight replaced files are kept in
rerun/rv37/data/prompts_rv37_superseded_pre_review3/ (nothing deleted).

**Jobs (CPU, partition compsci; times ET).** 14130465 (9:00-9:08, after uploading the fixed code; 13 code files md5-equal on both sides): 76 of 77 passed. The one failure was in the test, not the code: the planted batch-1 failure used Qwen2.5-7B, whose stored known count is 0, which made-up values also give, so the gate rightly passed; the planted test was moved to Mistral-Nemo (stored count 62), and every refusal test was made to require the gate's own refusal line, not just an exit code. 14130496 (9:09-9:17, the stamped code): **85 of 85 passed** (DRY RUN PASS), with nothing changed between the two runs except dry_run_rv37.sh. The first run's folder is kept as dryrun_rv37_old_20261207_090933.

**1. Builder (laptop, then the cluster; review 3, M2 and minors 3 and 12).** 54 of 54 checks pass on both. B25's matched pool,
derived from the stored fixtures (2019-20 pool clubs outside the 2025-26 league: Cardiff, Huddersfield, West Brom; relegated in
2017-18: Stoke City, Swansea, West Brom), equals the registered list, and every club is outside both seasons' leagues; draws:
Stoke City 43, Swansea 41, Cardiff 39, Huddersfield 34, West Brom 23. Only the six B25 fictional files changed (s_b25_fict,
w/l/t_b25_fict_ex1, w/l_b25_fict_ex2); the other 35 are byte-identical to the third draft's, A19's anchors included; in the
changed files only the fictional club differs. The independent truth check passes 6,600 of 6,600. The cluster build equals the
laptop build (MD5SUMS 3197b903c4c1045966e3c03c0e794e0e). The 35 fallback twins build, with the worked examples' questions in the
fallback wording. Broken on purpose (in memory): a matched pool holding Leeds stops the builder (3 checks fail), and a truth
function that swaps the label's home and away wins stops it through the new independent check alone (4,566 of 6,600). The planted
reordered rv30 list and wrong 2018-19 table still stop it.

**2. Tokenizers (cluster): pass**, all seven models, all 41 files, 0 prefix mismatches, distinct answer spans; a planted duplicate
answer is caught. Only B25's fictional files changed; the third draft's longest-sequence figures (194 to 245 tokens) still hold, as the memory check's largest passes show (36 sequences of 243 tokens with Mistral-7B's tokenizer, 192 with OLMo-2-7B's).

**3. Analysis (laptop; analysis/rv37_s.py md5 0af24f229d08c09cc52d514fbc2c4a94).** `--known-answer` 45 of 45 (34 before review 3): the earlier checks
unchanged; part (v) now runs the share-explained code for all three models with E and O each with its own interval (with the
round-8 known status: O equals permatch_dec7.json's change, -2.93, -4.16 and -6.63, and O's interval is not distinguishable from
zero in any; for example Llama-3.1-8B O [-12.81, +6.94], permatch's own [-13.25, +7.38], which adds a seed term); part (vii), new,
checks P3's rule on eight hand-made cases (among them a model whose label carries memory while its words do not: "more", not "absent") and the two-sided sharpness range. `--scenario all`: 11 of 11 scenarios and 13 of 13
broken-on-purpose pairs (11 before; the two new pairs differ only in P3 and (b2)). "none180" now reads P3 "absent" in all four and
(b2) not tested, with the reason "neither in words nor as a label". Mutations in memory: without the "absent" rule "none180" fails
(P3 "inconclusive"); the third draft's two rules together give P3 "same" and (b2) "failed" there, the reviewer's finding; the old
"same" rule alone, the review's words-only "absent" and a one-sided sharpness range are each caught by a known-answer case.

**4. Reader, gates and prices (laptop and cluster).** The stored anchors pass the pilot and batch-1 gates and planted changes are
caught (anchor test); the cross-card rule and the parser pass as before. Per-component price test (review 3, minor 5): units per
model pilot 96 / 2,800 / 6,272, batch 1 400 / 15,000 / 6,400, batch 2 720 / 18,000 / 0 (S questions, W/L/T sequences, greedy
tokens); at the registered assumptions Qwen2.5-7B's batch 1 is predicted at 1,140 s (limit 25 minutes) and batch 2 at 1,441 s;
greedy at 0.3 times its assumed cost leaves batch 2 unchanged; the seven models re-price to 7.50 GPU-hours, below the 8.5 pause.
Stage gates with DRY=1 (cluster, both runs): a planted reproduction failure (exit 10) blocks batch 1; a PASS line for another card does not count; the registered override lets a reproduction failure through, prints its reason and reaches sbatch; an override of another kind, or for a same-scoring failure (exit 9), does not; no verified backup, or one started before the job ended, blocks the next stage; a planted batch-1 stored-count failure (exit 11), or a batch 1 still running, blocks batch 2; batch 2 passes with batch 1's PASS line and a later backup and reaches sbatch. Each refusal is checked by the gate's own line ("REFUSED by the stage gate" with its reason) and by the absence of any sbatch line. Batch limits from a fake pilot (400 s elapsed; S 52 s, scoring 100 s, greedy 30 s, pilot-only checks 11 s): Mistral-Small's batch 1 22 minutes (by hand: 207 s fixed + 216.7 + 535.7 + 30.6 = 990 s, times 1.3), batch 2 capped at 1:25:00, a fast batch floored at 0:10:00; a re-price past 8.5 GPU-hours pauses, and so does a partial one with six pilots missing ("a lower bound"). The guard's self-test runs before every submission and passed.

**5. The job with the stand-in (cluster).** With form S of A19 copied from the stored anchors, all 21 stand-in jobs (7 models x 3 stages) and the A5000 path of Llama-3.1-8B's pilot end "RV37 DONE" with 83, 22 and 28 outputs, their logs holding "REPRO <tag> <card>: terminal checks PASS" and "BATCH-1 STORED VALUES <tag> <card>: terminal checks PASS". Without the anchors (Mistral-Nemo): the pilot exits 10 and batch 1 exits 11, each with every output (83 and 22), the distribution tables and the output md5s written and no DONE line. Every program call has the right files, model, compute type, attention, GRID_BATCH, card, Hub setting, no token and limit, and the pilot's plan starts with the memory check over its eight score tasks. Refusals (existing output, wrong md5, changed file with rewritten MD5SUMS, missing model, token file, wrong card, unknown model), RETRY=1 and the reader's four planted faults behave as before.

**6. The real programs on a tiny random model (cluster).** The unchanged r19_audit.py and the new rv37_forms.py on a 2-layer random model with Mistral-7B's and OLMo-2-7B's tokenizers: rv37_forms.py's grid equals r19_audit.py's exactly; the memory check runs the round's largest pass (36 sequences x 243 tokens; 36 x 192 for OLMo-2-7B; both an open-book pass of A19); every output is written through a .part file and renamed, none left; a grid moved by 1e-4 fails the same-scoring check.

**Backup.** Streamed through the laptop to Drive and verified: gdrive-new:backups/parser-rescue/2026-12-07/rv37/rv37_dryrun3_20261207_091959.tar.gz (md5 474133b913427493448d1873002de6a6 sent and on Drive; 3,262 files, the same count as on the cluster: both dry runs' folders, logs, code, the new and the superseded question files, the analysis copy); the backup also wrote its marker line on the cluster, the path the gates read. Laptop outputs (the check outputs, the mutation scripts, the pre-fix files and the third read): gdrive-new:backups/parser-rescue/2026-12-07/rv37/review3_laptop_outputs/ (rclone check 0 differences).

**How the pilot is started after the stamp (replaces the paragraph above).** From the cluster folder, through tools/coord/cl.sh:
`bash code/rv37/submit_rv37.sh pilot l31b l3b mn ms mi q7b o7b`. After the pilots: write "<tag> <card>" lines into
logs/rv37/cards_rv37.txt, read each log (the memory check's peak, the read check, same scoring, reproduction, the distribution
tables), back up from the laptop with `bash rerun/rv37/code/rv37/backup_rv37.sh pilot results_rv37 logs/rv37 code/rv37
data/prompts_rv37` (it writes the marker the gate needs), then submit b1 the same way. A model whose pilot failed a terminal gate
is refused by the script; only the registered reproduction exception can let it through, through logs/rv37/override_rv37.txt.
