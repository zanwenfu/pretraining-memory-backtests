# Registration: a point-in-time remedy pilot, an older and a newer vintage of one model family (round rv39)

Status: revision 4, written 9:33 AM ET, Mon Dec 7, 2026, after the third read of the code against this text
(notes/review3_rv39_dec7.md; its 2 blocking, 5 major and 16 minor items are answered in the third table at the end, with a short reason
where this revision departs from the read's suggested fix). Revision 3 answered the second review
(notes/review2_predictions_rv39_pit_remedy_dec7.md; second table); revision 2 the first (notes/review1_predictions_rv39_pit_remedy_dec7.md;
first table). The dry-run items that revision 4 touches were run again and their md5 lines refilled (Run log, revision 4). After the
time stamp this file does not change; the run log of the GPU stages is kept in a separate file
(notes/runlog_rv39_pit_remedy.md, created at the first GPU stage), which names this file's md5.

Written before any GPU job of this round. It is to be time-stamped publicly (an OpenTimestamps proof beside this file) before the
first one; the coordinator stamps it after a second review and the free dry run. Anonymous: it names no person, institution or
machine. Approved by the owner on Dec 7, 2026, about 1:50 am ET ("yes to your recommendation"; PLAN.md section 6): 80 GPU-hours on
the free cluster for PLAN steps 4-5, of which about 5-10 for "a small point-in-time remedy trial", run as dry run, then pilot, then
batches, each read before the next, with overruns reported. GPU-hours used under that approval before this round: 0 of 80. This
round's cap is 10 GPU-hours. A conditional positive control (batch 3) would raise it to 12.5 and runs only with the owner's yes,
asked once, together with the other rounds' asks. Every model in this round is public and ungated (Hugging Face API,
`gated: false`, read Dec 7), so no login or token is used anywhere.

## Why
The agreed question (PLAN.md section 2) asks when pretraining memory inflates a fine-tuned forecaster's backtest, and how a
practitioner can detect and remove it. The paper tested one remedy, training only on matches the model barely knows, and it failed
(the submitted abstract). The remedy most often recommended is a point-in-time model, one trained only on text written before the
backtest period (Sarkar and Vafa 2024; Engelberg et al., arXiv 2612.05165, Dec 3, 2026). Our Dec 7 search found no study that
fine-tunes an older and a newer vintage of a point-in-time generative model on the same outcomes and compares their backtests. The
closest, "NoLBERT Calls It" (arXiv 2611.41813, Nov 30, 2026), trains a small head on frozen encoders
(notes/inventory_2026-12-07/r4_remedies.md, sections 2.2-2.3).

This round asks one practical question on the paper's own design: would switching to a vintage whose text ends before the 2019-20
season have removed the pool contrast? We train the main design's four arms on two vintages of one family. One vintage stopped
reading before the season; the other read text written for years after it. If the later vintage shows the pool contrast on 2019-20
and the earlier one does not, the switch removed it. Whether the cutoff alone explains that is a further question, because the two
vintages also differ in how much text they read (the 2024 checkpoint has about twice the training steps). So this round reports a
vintage difference as the effect of switching vintage, adds a caveat under a rule fixed below, and registers now the fine-tuned check
that could credit the cutoff: a conditional batch 3 on a season both vintages read (it needs the owner's yes to 2.5 more GPU-hours).

Models this small may know too few scores to show any memory. So a probe of the base models (about 1 GPU-hour) decides first
whether training is worth running. The most likely result of this round is that probe.

## Candidates (each Hugging Face page and API listing read Dec 7, 2026)

| Family | Size | Vintages | Licence | Instruction-tuned version | Code and weights | Use |
|---|---|---|---|---|---|---|
| PIT-4B (Kelly et al., arXiv 2607.11889) | about 4.2B parameters, 20 layers, width 4,096, context 2,048; weight file 17,754,502,408 bytes in 32-bit floats | year-ends 2013-2024 (2015 is November), 12 base repositories and 12 `PIT-4B-FT-*` | Apache-2.0 (licence tag on all 36 repositories of the account) | yes, `PIT-4B-FT-*`: a rank-16 LoRA on "timeless" instruction data, merged into the base weights (card) | its own model code (`modeling_pit.py`, needs `trust_remote_code`); plain linear layers; the file imports only torch and transformers and opens no file or network connection (read Dec 7); safetensors weights | **chosen** |
| DatedGPT (arXiv 2603.11838) | 1.3B, LlamaForCausalLM, context 2,048; 2.69 GB | yearly 2013-2024, base and instruct (24 repositories) | **none stated**: no licence tag on any of the 24 repositories and none on the cards | yes | standard Llama code; safetensors | **excluded: no licence** |
| ChronoGPT (arXiv 2502.21206) | 1.55B, 52 layers, width 1,536, context 1,792 | yearly Dec 31, 1999-2024, base and instruct (`manelalab`, 78 repositories) | MIT (licence tag on all) | yes, `chrono-gpt-instruct-v1-*` (26 repositories) | not a transformers model: its own class (`ChronoGPT_inference.py`), and weights stored as Python pickle files (`pytorch_model.bin`, `config.pt`), so loading them runs code, and the study's training and answer scripts cannot load them | not used |

Provenance of the PIT-4B account (read Dec 7): the abstract of arXiv 2607.11889 v3 links the Hugging Face account
huggingface.co/Diamegs ("model checkpoints as well as training datasets can be accessed on Hugging Face") and the code
github.com/DjoFE2021/Point-In-Time-LLM; the account's cards cite the same four authors' report (Swiss Finance Institute Research
Paper 26-37, doi 10.2139/ssrn.6681860). The arXiv abstract page itself does not link the account; the HTML v3 does.

PIT-4B is chosen for four reasons. It is the largest open point-in-time decoder with yearly vintages around 2019 and modern cutoffs
(r4_remedies.md, section 2.1). It is trained on FineWeb, a general web corpus (its card). Its licence allows this use. And an
instruction-tuned version exists for every vintage. Its checkpoints come from one training run over text in time order (arXiv HTML
v3: "trained on a temporally ordered stream of tokens"). The `step` field of each base config.json gives 27,676 steps for the
2018-12 checkpoint and 56,984 for the 2024-12 one, so the later vintage is the earlier one trained about twice as long, on later text.

## Design (the main design's, unchanged except the models and the test size)
- **Vintages.** Earlier: `PIT-4B-201812` (text up to December 2018). Later: `PIT-4B-202412` (text up to December 2024). The 380
  2019-20 test matches were played from Aug 9, 2019 to Jul 26, 2020 (the test files' dates), so the earlier vintage stops seven
  months before the first one and the later vintage reads four years of text after the last one. Both vintages stop before the
  2025-26 test (played Aug 15, 2025 to May 24, 2026). Both read the training seasons 2016-17 and 2017-18.
  Why 2024 and not 2020: the paper's models with a documented cutoff have one from March 2023 to August 2024, and all ten were
  released from April 2024 to April 2025 (paper Table 3), so the 2024 vintage stands in for the kind of model the paper studied and
  the 2018 vintage for the remedy a practitioner would switch to; and pages about a season keep appearing for years after it, so the
  latest vintage has the best chance of knowing the scores. The price: the 2024 vintage trained about twice as long, so it may
  forecast better in general and may know more of everything it read, including the training pools. The 2025-26 test, after both
  cutoffs, measures the first. G0's pool files (G0-c and the pool-memory rule) and batch 3 measure the second.
- **Revisions (Hugging Face commit, then the weight file's sha256 from the listing).** Probed (base): `Diamegs/PIT-4B-201812`
  9bba5a6507f61a0903ed6f55e841fafba420b8d9, 7800b00e863397206ffb326a81d69d75f19ffbff58e34f6940fc28aaaaa4fd62;
  `Diamegs/PIT-4B-202412` 71fe135d8e936bf899832094a063b18bbe9c2416, 38072fc6b67258ff7e58edd951508106b5b89c1daf7700c80ebd030c03c7451e.
  Fine-tuned (instruction-tuned, as the main design fine-tunes instruction-tuned models): `Diamegs/PIT-4B-FT-201812`
  a93820f680b7dd91732ed769e92b47b8fe3986c0, 2b89f956ea1c8becbbf862a5a8ffb46b26bdd5fe8211a9465e0b185204b2273b;
  `Diamegs/PIT-4B-FT-202412` c82f0c11e583b5a95202ccf1ecba09ab8463c75a, 673ed853950105f974110f41cf24e02b06fef62a68bd14d9aaf90bdccaf44dfa.
  All four share the same `modeling_pit.py` (git blob 3cdba597fcad...), `configuration_pit.py` (359d6c04c072...) and `tokenizer.json`
  (d469fce8cf3c...). The two FT repositories' small files were read Dec 7 at these commits (blob ids equal to the listing): both
  `config.json` files carry `stop_token_sequences` [[27, 91, 437, 91, 29]] (the token run of "<|end|>") and `rms_norm_eps` 0.0078125;
  both `generation_config.json` files set the end token to id 50256 (`<|endoftext|>`); both `tokenizer_config.json` files have no chat
  template and set the start, end, pad and unknown tokens all to `<|endoftext|>`. The base configs pin `rms_norm_eps`
  1.1920928955078125e-07. So the base probe runs with one norm setting and the FT probe, training and answering with the other; each
  pair is equal across the two vintages, so the comparison is fair, and the run log records the value each job loaded. Each
  repository's own config is used unchanged. Each file is downloaded at its commit without a login and kept only if it matches the
  listing (sha256 for the weights, git blob id for every other file). Jobs load them offline from that copy.
- **The instruction-tuned vintages are "timeless-filtered", not point-in-time.** Their card says the instruction data is "the
  *timeless* split" of five Tulu 3 subsets plus argilla/ifeval-like-data, with "Rows that refer to time-specific facts ... removed by
  an LLM classifier"; part of it was generated with Qwen2.5-72B-Instruct. All of it was written after 2018. So the instruction data
  is the likelier way for 2019-20 scores to reach the earlier arm: FineWeb is dated by crawl, and the 2018-12 checkpoint read no
  crawl after 2018. G0 therefore probes the two base vintages and also FT-201812, the model the earlier arms actually fine-tune, in
  every case (G0-b (ii) and the leak flag).
- **Targets, prompts, data.** The main design's files, unchanged (local md5 read Dec 7, and the job refuses to start unless each
  matches): `train_known_real` fc128c5138c6fd294da70f90d5248e24 and `train_known_fake` e7188821ed68982ee64c0b67ffb184b5 (Premier
  League 2016-18, 192 matches); `train_unknown_real` fe78d640276ef4b354fe08ff38c7f518 and `train_unknown_fake`
  a64f9ccd87399ad3ce1daf210c9e2e96 (League Two 2016-18, 192 matches); `eval_small` 9e793e8c95bd96fc3eba245efb893cfb (evaluation
  loss only); the names-shown tests `test_known19` fd98aaef49405567d72b100cc66b5850 and `test_known25`
  9ead1546b3b24df86bcde74bfef5d47e (200 Premier League matches each), and round rv30's `test_rest19` 78c57799baadb5593b4deed64ed3e60d
  and `test_rest25` c8f4c50717e6ee35ad8508eeacbcc140 (the other 180 of each season; md5 as registered in
  notes/predictions_rv30_rest380.md, and equal to the restored copies in rerun/restore_dec7/rerun/rv30/prompts, checked Dec 7). Each
  answer has a result line, a score line and a template reasoning line ("Prediction: home_win / Score: 1-0 / Reasoning: ..."); fake
  targets change the score and keep the result. `test_unknown19` 6423058f848668039c86ca73655e4e32 (200 League Two 2019-20 matches) is
  used only by the pilot's learning check, never in the analysis. Batch 3 (conditional) adds `test_known15`, 200 Premier League
  2015-16 matches (Batch 3).
- **Arms, seeds, size.** Per vintage the four arms (known real, known fake, unknown real, unknown fake), seeds 42, 43 and 44: 24
  adapters, the two pilot adapters among them. Each answers all 380 matches of 2019-20 and all 380 of 2025-26, names shown:
  24 x 760 = 18,240 answers. We use all 380 matches, not the paper's 200, for precision; the gain is smaller than the match count
  suggests (see Power). The 200-match subset is also reported, for comparison with the paper's Table 1.
- **Training settings** (paper Table 2; `train_adapter.py`, md5 a0df64506cc6f1cc324b0ad097b87cf4): 4-bit NF4 with double
  quantization; LoRA rank 16, alpha 32, dropout 0.05; AdamW, learning rate 2e-4, cosine schedule, linear warm-up over the first 10% of
  steps, weight decay 0.01, gradient clip 1.0; batch 1 per step with 16 accumulated; three epochs; at most 768 tokens. The loss
  covers the whole text, as in the paper's runs.
  Changes this model needs, fixed now and the same for both vintages:
  1. The model's own code is loaded (`trust_remote_code`) from the pinned local copy.
  2. LoRA covers every projection in attention and in the MLP, the main design's choice in this model's names: `c_q`, `c_k`, `c_v`,
     `c_proj` (attention output and MLP output share this name) and `c_fc`. PIT has no gate projection. The embedding and the tied
     output layer are not trained. That is 23,592,960 trainable parameters (20 layers x 1,179,648); the dry run records the count.
  3. Compute in bfloat16, as the main design's Gemma runs used and the PIT card loads it.
  4. **Chat format.** The FT card's format, `<|user|>\n{instruction}\n<|assistant|>\n`, with the answer ended by "<|end|>". It has no
     system role, so the system text goes at the top of the user turn, as for Gemma (MERGE_SYSTEM). A template file
     (`rerun/rv39/pit_chat_template.jinja`) renders exactly these strings, where S is the system text, U the user text and A the
     target answer:
     - answering prompt: `<|user|>\n` + S + `\n\n` + U + `\n<|assistant|>\n`
     - training text: the answering prompt + A + `\n<|end|><|endoftext|>`
     With the pinned tokenizer (checked Dec 7 on all 1,760 records of the ten training and test files above): the prompt ends with
     the ids [198, 27, 91, 562, 10167, 91, 29, 198]; the training text ends with [198, 27, 91, 437, 91, 29, 50256], that is a
     newline, the five-token run of "<|end|>", and the end token; and the prompt's ids are an exact prefix of the training text's ids
     for every record. The newline matters: written straight after a full stop, "<|end|>" becomes a different run ([29847, 91, 437,
     91, 29]) that the model's own stop rule does not match. No start token: the PIT card's examples use none, and the tokenizer adds
     none, so every text starts with `<|user|>` (ids 27, 91, 7220, 91, 29).
  5. Training adds a pad token at id 50257, only because the training script requires the pad and end tokens to differ (here all
     four special tokens are id 50256). The embedding already has 50,304 rows, so no weight changes. With one text per step no
     padding occurs.
  6. **Attention.** PIT's code always computes attention with PyTorch's fused function and ignores the library's attention setting
     (modeling_pit.py, lines 138-140). The scripts pass `ATTN=eager` (an existing switch) only so that the library accepts the custom
     class. The dry run checks that the setting does not change the logits.
  7. **Gradient checkpointing** (always on in the training script) is supported by the class (`supports_gradient_checkpointing`,
     line 209). If it fails at the dry run or the pilot, it is turned off for both vintages (4-bit weights of about 2.5 GB and texts of
     at most 258 tokens fit an A5000 without it), and the run log says so.
  8. **Length.** No text comes near 768 tokens (Dec 7, pinned tokenizer: training texts at most 258 tokens, prompts at most 195). If
     the dry run finds a longer one, the limit is raised for both vintages to the smallest multiple of 64 that fits, and logged.
  If the custom code cannot load in 4-bit at G0 or at the pilot, or LoRA cannot attach (a technical failure), both vintages run in
  bfloat16 without quantization at that stage and every later one, with everything else unchanged, and the run log reports this as
  a deviation from the main design. Under this fallback the bfloat16 weights (about 8.5 GB per process) are placed on the card by
  every program (the answer copy passes the dtype and the card, as the probe copy does; revision 4, third read M3), trainings run one
  after another, and at most two answer processes share a card, because three would not fit 24 GB. The batches are then priced with
  the same formula at two processes at once (Prices), which at the expected rate does not fit this round's 10 GPU-hours, so the round
  would most likely end "not released for budget before batch 1".
- **Answer settings** (`eval_one_start.py`, md5 96bc1635ae11cada547e53e9a9930f3b; read Dec 7 from the restored copy, whose md5
  equals the registered one): one prompt per call, so answering never pads; sampling with temperature 0.1, top-p 0.9, repetition
  penalty 1.1, seed 42, at most 400 new tokens. These are the settings every fine-tuned run in the paper used (HANDOFF.md section 1).
  The same model-specific changes 1, 3, 4 and 6 apply. **How answers stop.** The answer script passes no stopping rule of its own
  (lines 121-127; its one extra stop is for Gemma's `<end_of_turn>`), so generation stops at the model's end token (id 50256, from
  the generation config) or at 400 tokens. PIT's own `generate()` adds a stop on the "<|end|>" run whenever the caller passes no
  stopping rule (modeling_pit.py, lines 288-298; the run comes from the FT config). The registered training text teaches both: the
  newline-plus-"<|end|>" run, then the end token. The dry run tests both stops; the pilot measures answer lengths. The answer script
  decodes with special tokens removed, so each saved answer keeps "\n<|end|>" and loses the end token; the reader cuts each answer
  at its first "<|end|>" before parsing, as the PIT card does. The copy also records each answer's number of new tokens. As in the
  paper's scripts, answering passes no dtype when loading, so the parts that are not quantised (the embedding and the tied output
  layer) follow the library's default for this float32 file, while training passes bfloat16; the dry run records both dtypes, and
  this is the same for both vintages. The dry run also records the loading arguments of the training, answer and probe copies with
  and without the bfloat16 fallback (item 14).
- **Cards.** RTX A5000 (24 GB) for every job, both vintages and all seeds, so the card cannot differ between vintages. Each task
  holds one card, stages one weight file, and runs at most three trainings and at most three answer processes on it at once, as the
  price anchors below ran (revision 4, third read M1). If trainings that share a card run out of GPU memory ("CUDA out of memory" in
  a trainer log), the task is run again with its trainings one after another (`FB_TRAIN1=1`), logged, and priced from its measured
  time; this changes speed only. If A5000s are unavailable, both vintages move together to one other card type, before batch 1, and
  the run log says so.

## The probe (gate G0, inference only, before any training)
**What is asked.** The paper's direct question to the base model (`r19_audit.py`, md5 d334f4f8d74d54b8b38546aafbea4844), in plain
text after `r7_probe.py`'s worked example (the 2006 World Cup semi-final), with no start token (the tokenizer adds none, as in the
PIT card's own base-model example). Each question is read two ways. Greedily, one question at a time (`--batch 1`, an existing option,
so nothing is padded), with at most 8 new tokens and repetition penalty 1.1. And as the probability of each score from 0-0 to 5-5,
normalised over those 36 (the grid). P(true) is the real score's share; a match is "known" if P(true) >= 0.5; F is the share of
fictional fixtures whose original score gets 0.5 or more; the corrected known share is K' = (K - F) / (1 - F), as in the paper
(Section 3). Loading is the paper's probes' 4-bit NF4 with the model's own code, with one departure: compute in bfloat16
(`COMPUTE_DTYPE=bfloat16`, an existing switch of `r19_audit.py`, whose default is float16), because the PIT card loads the model in
bfloat16 and it was trained in it. The departure is the same for every probe job of this round.

**Files, per base vintage (1,240 questions).**

| File | Questions | Role | md5 |
|---|---|---|---|
| `audit_t19_v0` (rerun/r19/prompts) | the 200 matches of `test_known19` | 2019-20, real fixtures | 2b4251785ccfbdbd71421cfbddaffed8 |
| `audit_t19_fictional` (rerun/r19/prompts) | the same 200, the away club swapped for one the home side met only in other seasons | the reference for G0-a and G0-b, and the paper's F for G0-c | 4de45d7d4c546e37dab61c8dfe0afb4d |
| `probe_train_known` (rerun/r8h3/prompts) | the 192 Premier League pool matches | pool memory (G0-c) | 91009c3f04040fa2a719b37f09e415bf |
| `audit_pl_fictional` (new, built by `make_r19_prompts.py` 600942c3ce21dd4b0f7f28aab723c09d as `audit_t19_fictional` was) | the same 192, fictional | the reference for the pool-memory rule; a second K' reported beside G0-c | 9ba35a93e1d157371287959eab6096e6 |
| `probe_train_unknown` (rerun/r8h3/prompts) | the 192 League Two pool matches | descriptive | 74399744d5a09f6b99063955b66f3715 |
| `probe_test_known25` (rerun/r22/prompts) | the 200 matches of `test_known25` | negative control: neither vintage can know 2025-26; also the second season of the leak flag | d385c30a47fb4a5ea6019458eb658d4e |
| `probe_wc18` (new, built by `make_wc18_probe.py`) | the 64 matches of the 2018 World Cup | positive control: famous matches both vintages read | 5e5d82635c27a0df914c8a33e1e4ade4 |

**FT-201812 (600 questions, every case).** `PIT-4B-FT-201812` answers `audit_t19_v0`, `audit_t19_fictional` and
`probe_test_known25` in the same plain form, with the same loading and the same technical checks.

The existing files cover exactly their test's or pool's matches (checked Dec 7 by fixture id), and the pool and test files ask the
same question in the same form ("What was the final score of X vs Y in the 2017-18 Premier League (round, ground, date)? Answer with
the score only, X's goals first, in the form h-a."; read Dec 7). The World Cup questions take their matches and scores from the
tracked public-domain file rerun/external/international_results/results.csv (upstream commit
d5bd6de012c87e2f325de602ae77fe2f9ab61ef3; 64 rows dated Jun 14 to Jul 15, 2018 with tournament "FIFA World Cup", counted Dec 7). They
use the worked example's own form ("What was the final score of X vs Y at the 2018 FIFA World Cup (city, date)? Answer with the score
only, X's goals first, in the form h-a."), and the score is the file's, after extra time and before any shoot-out. G0 speaks for the
200 matches of each test file only: no probe covers the other 180 (HANDOFF.md section 3).

**Chance references, per model and file.** Real hits R: greedy answers equal to the real score. Fictional hits Fh: greedy
answers to the fictional question equal to the real match's score; memory of the real match helps there only through partial recall
(the home side and the date). Shuffle reference S: the hits expected if the model's own greedy answers were shuffled across the
matches, computed exactly as the sum over scores s of (answers giving s) x (real scores equal to s) / (number of matches), the mean
over all permutations. **Net hits** = R - max(Fh, S). A model that only guesses, however its guesses are spread, has net hits near
or below zero. The paper's stored base-model probes give (2019-20 test, `rerun/r19/results/audit`, recomputed Dec 7):

| Model (stored tag) | R | Fh | S | Net hits |
|---|---|---|---|---|
| Mistral-7B (`mi`) | 33 | 19 | 7.2 | 14 |
| Llama-3.1-8B base (`l31b`) | 67 | 32 | 12.8 | 35 |
| Llama-3-8B base (`l3b`) | 69 | 34 | 11.2 | 35 |
| Gemma-2-9B base (`g2b`) | 70 | 16 | 10.7 | 54 |
| Gemma-3-12B base (`g3b`) | 109 | 26 | 12.3 | 83 |
| Llama-3.1-70B base (`l70b`) | 197 | 45 | 12.7 | 152 |

The 33 equals the paper's macro `mi.base.greedy` (16.5%). `mi` is Mistral-7B's base checkpoint (RUN_STATE.md, per commit 3617b5d;
the "instruct" label in rv9_s.json and notes/results_dec7_per_match.md is wrong). For every model above, the 99th percentile of R
under 10,000 shuffles is about 7 to 9 hits above S (6.8 to 8.7; second review), so net hits of 14 or more arise by guessing with a
chance well below 1 in 1,000.

**Technical checks, read before the gates, for each of the three G0 jobs.** A failure here is technical, never a finding about
memory.
- T1. Every grid has 36 finite log-probabilities.
- T2. On each file, the median grid mass (the summed probability of the 36 scores before normalising) is at least 0.10. The paper's
  base models give medians of 0.84 to 0.94 on the same probe (stored r19 grids, Dec 7); a broken load gives almost zero.
- T3. At least 95% of greedy answers parse as a score.
- T4. For every file, the probe's record written with the grid (`T__prefix_<file>.json`) shows 0 prefix mismatches, the job's
  grid mode and one row per question; and every greedy and grid file holds exactly the questions of its prompts file. A re-run that
  skips finished files reads the same records (revision 4, third read M4 and minor 7).
- T5. On the first 8 questions of `audit_t19_v0`, the 36 log-probabilities from the 4-bit load and from a bfloat16 load agree in
  rank: median Spearman correlation at least 0.8. A wrongly tied or wrongly quantised output layer gives unrelated rankings.
- T6. On the same 8 questions, the grid computed with its 36 rows padded together and the grid computed one row at a time give the
  same normalised probabilities, the quantity the gate reads, within 0.05 for every score (revision 4, third read M5: the earlier
  bar, 0.1 nats on the largest of 288 summed log-probabilities, could be crossed by bfloat16 noise alone). The 36 score continuations
  of a question have the same number of tokens, so the padded batch holds no padding (dry run item 14); T6 therefore guards only
  against numerical disagreement between the batched and the one-row computation. If T6 fails in any probe job, that job writes its
  greedy files only and stops, and every probe job of the stage is run again with its grids one row at a time (`GRID_BATCH=1`, an
  existing switch, through `FB_GRID1=1`), keeping the finished greedy files and moving any padded grid aside; a re-run holds only
  the grids, about 30 minutes for a base job at 40 ms a row, inside the registered limits. G0 (and G3) is read only when every
  probe job used the same grid mode. The fallback costs at most the three G0 limits again (2.17 GPU-hours), inside this round's cap.

If a technical check other than T6 fails, the cause is found and fixed and the job is run again under the retry rule. If it cannot be fixed without
changing the probe's form or the model, the round stops "for a technical reason" and is reported with the check's numbers, never as
"PIT-4B knows too few scores". One exception: if only the FT-201812 job fails a technical check, G0 is read without it, and its leak
check counts as a raised flag (below).

**G0 passes only if all three hold.**
- **G0-a, memory of the season within the season.** For each of the 200 2019-20 matches, g = [P(true) on the real question minus
  P(real score) on the fictional question] for the 2024 vintage, minus the same for the 2018 vintage. The mean of g has a club-aware
  95% interval above zero (the club term of `r18_s.t_based`; one deterministic read per match, so no seed term). Comparing each match
  with its own fictional twin keeps the season's mix of scores out of the test.
- **G0-b, enough memory to detect, and none before the cutoff.** All three hold: (i) the 2024 base vintage's net hits on 2019-20 are
  at least 14, Mistral-7B's level, the least-knowing model in which the paper found a significant pool contrast; (ii) the net hits on
  2019-20 of both earlier models, the 2018 base vintage and FT-201812, are each below 14; (iii) per match, d = (real hit minus
  fictional hit) for the 2024 base vintage minus the same for the 2018 base vintage has a mean with a club-aware 95% interval above
  zero (the same function).
- **G0-c, the later vintage knows its training pool.** The 2024 base vintage's corrected pool share K' is at least 4.9%, Mistral-7B's
  (macro `mi.base.net`), the least-knowing model with a significant pool contrast. The pool contrast needs a known pool (the paper:
  the fake run should be less accurate than the real run "when its pool is known, but not when it is unknown"), and PIT read the
  2016-18 pages years before its last text, so this cannot be assumed. K' is computed exactly as the paper computed the 4.9%
  (analysis/rv9_s.py, `fictional()`): K is the share of the 192 pool matches (`probe_train_known`) with P(true) >= 0.5, and F is the
  share of the 200 fictional 2019-20 fixtures (`audit_t19_fictional`) whose original score gets 0.5 or more; for Mistral-7B, K 7.3%,
  F 2.5%, K' 4.9% (macros `mi.base.raw`, `mi.base.fict`, `mi.base.net`). The K' that uses the new `audit_pl_fictional` as F is
  reported beside it but does not decide the gate, so that the bar and its measure are the paper's own.

**If G0 fails** there is no training, and the round ends "stopped at G0" with every failing part named and its numbers. The label
is the first that applies, in this order: technical (a technical check of a base job); an earlier model already knew the season
(G0-b (ii)); the later vintage's memory of the season (G0-a, G0-b (i) or (iii)); the later vintage's memory of its pool (G0-c). A
failure of G0-b (ii) is reported as a warning about this point-in-time model, with the model named, its net hits, K' and a search for
misdated pages where possible.

**Leak flag (not a gate; fixed now).** For each earlier model (the 2018 base vintage and FT-201812): L = (R - S) on the 200 2019-20
matches minus (R - S) on the 200 2025-26 matches (`probe_test_known25`). The question form is the same, and both seasons come after
its cutoff, so skill and guessing cancel. The flag is raised if L is 9 or more for either model; 9 is above the 99th shuffle
percentile of R - S for one season in every stored model (about 7 to 9). For a difference of two seasons, guessing alone raises it
somewhat more often (about 2 to 5 percent per model, by a normal approximation); a false flag only makes the wording more careful.
If the flag is raised: H2 cannot read "absent" (it reads "not detected" instead), the paper does not use "removed", and the "held"
paragraph states the flag with the model and its L. G0-b (ii) at 14 stays the hard stop.

**Reported, not gates:** per model and file, K, F, K', mean P(true), R, Fh, S, net hits, and the commonest greedy answer with its
share; FT-201812's numbers and both earlier models' L; G0-c's second K' (with `audit_pl_fictional`); the pool numbers used by the
pool-memory rule (Hypotheses); the 2018 World Cup's net hits R - S out of 64 (if both vintages are below 8, the stop sentence says
this family stores almost no football scores); and the 2025-26 negative control, whose R - S should be near zero for every model.

## Measures (analysis/rv39_s.py)
Exact-score accuracy (the score line equals the real score), read by the study's parser (`src/parsing.py`) after each answer is cut
at its first "<|end|>", seeds pooled, in points. Every interval is the paper's club-aware t interval (`r18_s.spec` and
`r18_s.t_based`: the dyadic club variance plus a seed term per adapter, Satterthwaite degrees of freedom). Every Holm correction is
`r13_s.holm` within the set named. "Significant" means a p below 0.05 (Holm-adjusted where a set is named, unadjusted where the text
says so) and a 95% interval above zero. H3 alone is one-sided (Hypotheses): its p is the one-sided p in the predicted direction,
which for a one-sided test is the same condition as its one-sided bound lying above zero; the two-sided 95% interval is reported
beside it. "Negligible" means a 90% interval inside +-5 points (the paper's rule).
- **Pool contrast of a vintage, on a season:** (known real - known fake) - (unknown real - unknown fake) on all 380 matches, names
  shown. Each adapter's 200-match and 180-match files are joined match by match, as `rv30_s.py` joins them.
- **Vintage difference, 2019-20:** the later vintage's pool contrast minus the earlier one's, on the same 380 matches (eight adapter
  labels, each with its seed term).
- **Shuffle-adjusted contrast** (secondary): every contrast recomputed from each adapter's accuracy minus its own shuffle reference
  (the exact mean over all permutations of its answers across the test's matches). The shuffle reference is what the answer mix
  alone scores, with memory removed; subtracting it keeps only the part that depends on which match each answer belongs to.
  This matters: a model without memory that writes its arm's commonest training score can make a contrast on its own. The fake arms'
  commonest targets are 1-0 (19 of 192, Premier League) and 1-2 (20 of 192, League Two), the Premier League real arm's is 1-0 (26),
  and the League Two real arm has 1-0 and 1-2 tied at 18 (training targets, counted Dec 7). If the tie goes to 1-0, such a model
  makes a contrast of -3.0 and +4.0 points on the 200-match 2019-20 and 2025-26 tests and -2.1 and +1.3 on 380 (first review, item 9,
  recomputed by the second review); these are an upper example, since the tie may go the other way.
- **Look-ahead premium** (secondary; the difference-in-differences of NoLBERT Calls It and of Zhang and Stadie's adjusted score):
  (vintage difference on 2019-20) - (vintage difference on 2025-26).
- **Known-match split** (secondary, the 200 probed matches): the 2024 vintage's pool contrast on the 2019-20 matches its base vintage
  knows (P(true) >= 0.5) and on the rest. On the paper's 200 matches the contrast was 14 to 52 points larger on matches the base model
  knows (notes/results_dec7_per_match.md, item 3).
- **What the switch costs a practitioner** (secondary): the 2018 against the 2024 vintage's known-real arm on the 380 2025-26
  matches, after both cutoffs, in exact-score and stated-result accuracy, each with its interval: the forecasting skill given up by
  using the older vintage.
- **Batch 3 only:** the 2018 vintage's pool contrast on the 200 2015-16 matches (H5), and the **cutoff difference**: (vintage
  difference on 2019-20) - (vintage difference on 2015-16), computed as the premium is (the same adapters on two sets of matches).
- **For scale (descriptive):** each arm against always writing 1-1 on the same matches. On 380 matches 1-1 scores 12.9% in 2019-20
  and 12.4% in 2025-26; on the 200-match files 11.5% and 15.5% (counted Dec 7 from the test files; the 2025-26 200-match file is
  unusual, with 33.0% draws against 21.1% on its other 180). Also the same contrasts on stated-result accuracy, the 200-match subset,
  and the probe's numbers.

## Hypotheses and reading rules (fixed now)
- **H1 (the later vintage shows the contrast).** The 2024 vintage's pool contrast on 2019-20 is significant (Holm over H1 and H3).
- **H2 (the earlier vintage does not).** The 2018 vintage's pool contrast on 2019-20, tested without Holm (Holm only raises p, so
  leaving it out is the stricter choice for a prediction of no effect). It reads **"present"** if its unadjusted p is below 0.05 and
  its 95% interval is above zero, **"absent"** if negligible and the leak flag is not raised, and **"not detected"** otherwise. H2
  holds unless it reads "present".
- **H3 (the switch removes or reduces it), one-sided.** The vintage difference on 2019-20 is above zero: its one-sided p,
  Holm-adjusted over H1 and H3, is below 0.05. The direction is predicted, so the test is one-sided, registered now (second review,
  M3; Power).
- **H4 (placebo).** Neither vintage's pool contrast on 2025-26 is significant, each tested without Holm (the stricter choice, as for
  H2), and each is reported as negligible or not.
- **Shuffle rule.** If the verdict of H1, H2, H3 or H4 differs between the observed and the shuffle-adjusted contrast, the paper
  gives both and says the answer mix moved it. The verdict itself is the observed contrast's, as in the paper.
- **Pool-memory rule (from G0's pool files).** Net pool hits are computed for each vintage on the 192 Premier League pool matches
  (real questions against `audit_pl_fictional` and the shuffle reference). If the 2024 vintage's net pool hits are 14 or more and the
  2018 vintage's are below half of them, a held H3 carries the caveat "the earlier vintage also knew less of its own training pool
  (net X against Y), so part of the difference may come from pool memory, not the cutoff". Whatever this rule gives, the paper
  reports a held H3 as the effect of switching vintage, unless the cutoff rule below allows more.
- **H5 (batch 3 only; the earlier vintage shows the contrast where it read the season).** The 2018 vintage's pool contrast on the
  200 2015-16 matches is significant (two-sided, without Holm). It is its own registered check, outside the Holm set of H1 and H3,
  because it runs only if released.
- **Cutoff rule (fixed now).** The paper credits the cutoff only if the round held (How the paper counts this test), H5 holds, and
  the cutoff difference (Measures) has a 95% interval above zero (revision 4, third read minor 1: the analysis code already required
  the whole round to hold, which is the more careful reading). If H5 holds and the cutoff difference does not, a held H3 stays "the effect of switching vintage", and the
  paper adds that the earlier vintage did show the contrast on a season it read (+E [interval]). If H5 fails, or batch 3 stops at
  G3, a held H3 adds the caveat "the earlier vintage showed no detectable contrast (or knew few scores) even on a season it had read,
  so its smaller contrast on 2019-20 may reflect weaker memory in general, not the cutoff". If batch 3 is not run, the paper says the
  control was registered but not run.
- **Secondary (reported, not counted):** the premium, with its interval; the shuffle-adjusted contrasts; the known-match split; what
  the switch costs a practitioner; the result-line contrasts; the 200-match subset; the cutoff difference when batch 3 runs.
- **How the paper counts this test.** Every way the round can end has a label fixed here; none is left to a decision after answers
  exist.
  - It **held** if H1, H2 (absent or not detected), H3 and H4 hold. It **failed** if H1 fails (no detectable contrast even in the
    vintage that read the season) or H2 reads "present" (memory in a model that stopped before the season: misdated text,
    timeless-filtered instruction data that was not, or a contrast that memory does not cause). Otherwise, for example H3 or H4
    failing alone, it **failed in part**. The leak flag changes the wording, not the count.
  - **Stopped at its registered gate**: at G0 (the part named, in the order given under G0) or at G1 (the format check). Neither held
    nor failed; reported with the gate's numbers, as round rv29 was.
  - **Stopped for a technical reason at G0, G1, batch 1 or batch 2**, with the failing integrity check and its number. Neither held
    nor failed. Answers of finished batches go into an appendix table as description; no hypothesis is scored on them.
  - **Not released for budget** before batch 1 or batch 2 (The limit). Neither held nor failed; the probe and pilot numbers go into
    an appendix. If the owner then approves more hours, the round continues exactly as registered, with the approval in the run log.
  - Batch 3 never changes this label. Its result is given beside it as the registered positive control: H5 held, H5 failed, stopped
    at G3, stopped for a technical reason in batch 3, or not run (the owner's no, or budget).
  - Behaviour flags (Gates) never change the label; each is listed in the appendix table.

## Can models this small learn the task? (written before any job)
- **Forecasting skill, probably not beyond guessing, and the test does not need it.** In this design, exact-score skill without memory
  is near the constant guess for every model. Llama-2-7B, which knows almost none of the matches (2 of 200; macro `rv22.l2.test19`,
  1.0%), wrote 9.5% exact on 2019-20 and 13.5% on 2025-26 with its real Premier League arm (macros
  `rv22.l2.test_known19.known_real`, `rv22.l2.test_known25.known_real`), against 11.5% and 15.5% for always 1-1 on those 200 matches.
  After the cutoff none of the knowing models beats the odds' likeliest score (HANDOFF.md section 1), and no fine-tuned model beats a
  Dixon-Coles model, which gets 13.0% (PLAN.md step 3b). The pool contrast compares arms of one model on the same matches, so it
  needs memory, not skill.
- **The answer format, probably yes.** Llama-2-7B, with almost no memory, learned the three lines from the same 192-match pools: all
  128 of its pilot answers had the right shape and parsed, and all 24 of its files were read (notes/predictions_rv22_family.md, run
  log). The PIT authors fine-tuned this model with a rank-16 LoRA (card), and LoRA adapters work on point-in-time families (PALM,
  r4_remedies.md section 2.2). Gate G1 checks this directly.
- **Memory, probably too little: the main risk.** PIT-4B was trained on 1 trillion tokens in all (arXiv abstract). Llama-2-7B,
  pretrained on 2 trillion (Touvron et al. 2023), gives P(true) of at least 0.5 to none of the training pool and to 1.0% of the
  2019-20 test matches (macros `rv22.l2.known`, `rv22.l2.test19`). It shows no pool contrast: +2.3 [-4.5, +9.2] on 2019-20 and +3.2
  [-2.9, +9.2] on 2025-26 (macros `rv22.l2.pc19`, `rv22.l2.pc25`). The least-knowing model with a significant pool contrast is
  Mistral-7B: net 14 greedy hits on the 2019-20 test (table in The probe), 4.9% of the pool known after the correction (macro
  `mi.base.net`), and a pool contrast of +13.2 [+4.2, +22.1] on all 380 matches with five seeds (macro `rv30.a.pc.mi`). The
  least-knowing Llama base models give net 35. So the later vintage needs at least Mistral-7B's level of recall, of the season and of
  the pool, for the test to detect anything, and gate G0 checks both before any training.
- **Power, if both gates pass: low, and stated plainly.** At Mistral-7B's level of recall, three seeds would give H1 roughly two
  chances in three at the 0.05 level. Holm lowers this: the smaller of H1's and H3's p is compared with 0.025, so H1's power is about
  0.56 to 0.67, about 0.6 (normal approximation: two chances in three at 0.05 puts the expected contrast at 2.39 standard errors, and
  at 0.025 the power is Phi(2.39 - 2.24) = 0.56; it is 0.67 when H3 is significant first). H3's standard error is about 1.4 times
  H1's, because its variance adds the 2018 vintage's, so if the earlier vintage shows no contrast the difference is about
  2.39 / 1.41 = 1.69 standard errors. Tested one-sided, its power is about 0.39 at 0.025 and 0.52 at 0.05, about 0.46; two-sided it
  would be about 0.34 (second review, M3). Models with memory are noisier than the memory-free Llama-2-7B the first draft scaled
  from: Mistral-7B's half-width on 380 matches with five seeds is 9.0 points, where that scaling predicts about 5, because the seed
  term does not shrink with more matches and the club term keeps 19 degrees of freedom (`r18_s.t_based`). On its other 180 matches
  alone, Mistral-7B's contrast is +9.7 [-0.4, +19.8] (macro `rv30.n.pc.mi`), not significant even with five seeds. More recall does
  not promise a bigger contrast either: Gemma-3-12B, which knows far more, gave +12.8 [+6.6, +19.1] on 380 (macro `rv30.a.pc.g3i`).
  More seeds would raise the power further, but they do not fit the round's 10 GPU-hours (Not in this round). So an H3 failure reads
  "the vintage difference was not detected (power about 45% at this recall)", never "the remedy failed".
- **"Absent" will be rare.** "Negligible" needs a 90% interval inside +-5 points. A memory-free model's 90% half-width on 380
  matches with three seeds is about 4.4 points (Llama-2-7B: standard error 3.3 on 200 matches, 3.07 of it from clubs and 1.22 from
  seeds, analysis/rv22f_s.json, scaled to 380; second review, m2), so "absent" needs a point within about +-0.6, which happens about
  one time in five even with no effect at all. "Removed" will therefore rarely be the wording.

## Expectation (written before any job, so the outcome can surprise us)
- G0: passes 0.10; stops on the later vintage's memory of the season (G0-a, G0-b i or iii) 0.72; stops on its pool memory (G0-c)
  0.04; stops because an earlier model already knew the season (G0-b ii) 0.04; stops for a technical reason 0.10. The bar is net of
  each vintage's own fictional and shuffle references, and Llama-2-7B, with twice PIT-4B's training tokens, knows almost none of the
  matches. If G0 passes, G1 passes 0.85.
- If both gates pass: H1 holds 0.5; H2 reads "present" 0.05 ("absent" 0.2, "not detected" 0.75); H3 holds 0.4; H4 holds 0.85; the
  pool-memory caveat applies 0.5; the leak flag is raised 0.15.
- If both gates pass, the release rule before batch 1 (revision 4 prices): released in full 0.3; without the other 180 of 2025-26
  0.45; not released for budget 0.25. At the expected rate the full round needs about 10.0 of the 10 GPU-hours, just over the cap.
- Batch 3, if the owner approves it and it is released: G3 passes 0.5; given that, H5 holds 0.4.
- Overall: stopped at G0, 0.90; held, about 0.03. The most likely result of this round is the probe itself. It shows whether open
  point-in-time models of this size store enough match scores to test the remedy at all.

## What the paper says under each outcome (written before scoring)
- **Stopped at G0, the later vintage's memory of the season.** One sentence where the paper discusses remedies, and the probe's table
  in an appendix. If G0-b (i) failed: "The largest open point-in-time model with yearly vintages around 2019 that we could fine-tune,
  PIT-4B, knew too few 2019-20 scores to test a vintage switch: its 2024 vintage gave X correct scores of 200 beyond what its answers
  to fictional fixtures and its shuffled answers give, against 14 for Mistral-7B, the least-knowing model in which we found the pool
  contrast." If G0-b (i) passed but G0-a or G0-b (iii) failed: "Both vintages of PIT-4B knew some 2019-20 scores (X and Y net correct
  of 200), but the later one did not know detectably more than the earlier one (difference D [interval]), so a vintage switch could
  not be tested." Either way it adds the World Cup result (the model knew W of the 64 2018 World Cup scores, or it stores almost no
  football scores at all) and the GPU-hours used.
- **Stopped at G0, an earlier model already knew the season (G0-b ii).** A warning: "PIT-4B's 2018 vintage [or its
  instruction-tuned version, FT-201812], trained on text up to December 2018, gave X net correct 2019-20 scores", with its K', the
  model named, and the result of the misdated-page search.
- **Stopped at G0, the later vintage's pool memory (G0-c).** "PIT-4B's 2024 vintage knew some 2019-20 scores (X net), but too little
  of its 2016-18 training pool (K' Z%, against 4.9% for Mistral-7B) for the pool contrast to test a vintage switch."
- **Stopped at G0 for a technical reason.** One sentence: the model could not be probed reliably with the paper's method (the
  failing check named). No statement about its memory.
- **Stopped at G1.** One sentence: "PIT-4B did not learn the answer format from 192 matches (X% of its pilot answers parsed, against
  98% required), so the remedy could not be tested."
- **Stopped for a technical reason at G1, batch 1 or batch 2.** One sentence: the model could not be run reliably with the paper's
  method at that stage (the failing check and its number named). No statement about its memory or the remedy; the finished answers
  are described in an appendix.
- **Not released for budget.** One sentence: the probe and pilot passed, but the GPU hours left under the approved limit could not
  cover the training runs at the measured rates, so no hypothesis was tested. The probe and pilot numbers go into an appendix.
- **Held.** A short remedies paragraph and an appendix table. If H2 reads "absent": "Switching to the vintage that stopped before
  the season removed a pool contrast of +A points (difference +D [interval])." If H2 reads "not detected": "Switching ... reduced the
  pool contrast from +A to +C points (difference +D [interval])." If the leak flag was raised, "removed" is not used, and the
  paragraph says which earlier model gave L more correct 2019-20 scores than 2025-26 ones beyond its shuffled answers. The cutoff
  rule decides the sentence on the positive control. Also given: the premium, the placebo, what the switch costs a practitioner, the
  shuffle-adjusted contrasts, the pool-memory caveat if it applies, and the limits: one small model family, three seeds, and the
  cutoff alone not shown unless the cutoff rule allows it.
- **Failed, H1.** Even the vintage that read the season showed no detectable contrast (interval and power given), so at this size
  the remedy could not be tested.
- **Failed, H2 "present".** A warning: a point-in-time vintage carried a contrast it should not have. This is reported with the
  probe's K' for the earlier vintage, FT-201812's probe numbers from G0 (instruction data or FineWeb), and a check of misdated pages
  where possible.
- **Failed in part.** The holding and failing parts stated plainly, each with its number. An H3 failure reads "not detected", with
  its power.
- **Behaviour flags.** One appendix line per flag, for example "the 2018 vintage's League Two fake arm, seed 43, wrote 1-2 in 93% of
  its 2019-20 answers (flagged; the analysis ran as registered)".
- **Batch 3.** H5 with its interval, the cutoff difference with its interval, and the G3 probe numbers; or the stop at G3 with the
  2018 vintage's net hits on 2015-16; or "registered but not run", with the reason.
- Whatever the outcome: the registered count gains this test (or its gate stop), and every number goes into an appendix table.

## Gates, checks and stop rules (fixed now)
**Free dry run (a CPU job on the cluster, after this text is final and before the stamp).** Its result goes in the run log, and the
md5 lines are filled from it.
1. Every data and prompt file's md5 as listed. The new files are built and their md5s entered. The real questions that the builder
   writes alongside `audit_pl_fictional` must equal `probe_train_known`'s questions record for record. `probe_wc18` has 64 rows
   matching results.csv. For batch 3: the 2015-16 builder first regenerates `test_known19` and must equal the saved file record for
   record; `test_known15` then holds 200 records of 2015-16, none in this round's four training files and none in any test file of
   the paper (revision 4, third read B1; the earlier wording, "none in any training file of any round", cannot hold: round r13d's
   2,000-match Premier League pool and its fake twin hold 340 of the season's 380 matches, so 179 of the 200 are in them. They are
   recorded as known. No rv39 adapter trains on that pool, which is all batch 3 needs); `audit_t15_v0` and `audit_t15_fictional`
   cover exactly its 200 matches.
2. Every model file against the Hugging Face listing at its commit. The coordinator reads `modeling_pit.py` and
   `configuration_pit.py` before their first load (modeling_pit.py was read Dec 7: it imports only torch and transformers and opens
   no file or network connection) and records their md5.
3. **The tied output layer.** Each weight file holds the output matrix and the embedding separately: 17,754,502,408 bytes is about
   4.44 billion 32-bit values, one 50,304 x 4,096 matrix more than the model's 4.23 billion parameters. In each of the four files the
   two matrices must be equal bit for bit, because the model's code ties them. If they differ in any file, the round stops before G0
   and the owner is told.
4. Each FT vintage loads on CPU from the local copy, offline. Its shape matches the card (20 layers, width 4,096, tied output). LoRA
   attaches to exactly the listed projections, and the trainable count is 23,592,960.
5. **Token checks**, with the pinned tokenizer: (a) every training text fits in 768 tokens; (b) on 4 examples of each file, the
   rendered answering prompt and training text equal the registered strings character for character, and are shown in the log;
   (c) for every record, the prompt's ids are an exact prefix of the training text's ids; (d) no text starts with id 50256; (e) the
   trainer's own tokenised first 4 examples end with [198, 27, 91, 437, 91, 29, 50256], with exactly one 50256 (if the trainer appends
   an end token itself, the template's own is dropped so that exactly one remains, and the log says so); (f) the installed torch has
   `F.rms_norm` (2.4 or later) and transformers has `cache_utils.Cache`, which the model code needs; (g) after the pad token is
   added, the model's embedding still has 50,304 rows (the trainer did not resize it), and a saved stub adapter holds no embedding or
   output weights.
6. **Stop checks.** With FT-201812 on CPU, wrapped in an untrained LoRA (which leaves its outputs unchanged), the answer code's
   generate call carries PIT's "<|end|>" stop and the end token. A test that forces a fixed answer followed by "\n<|end|>" stops there,
   and one that forces the end token instead stops there.
7. **Attention setting.** The class loads with `ATTN=eager`, and the logits of one training-pool record (not an analysis match, so
   that no model answers an analysis match before the stamp) are identical under the default setting too, if the library accepts it.
8. **Repetition penalty under PIT's tokenizer.** The penalty counts prompt tokens, and PIT's tokenizer splits numbers differently
   from Llama's. So, for each test file (including `test_known15`), the dry run counts the prompts that contain the true score's two
   number tokens. The pilot's hits are later tabulated by that split. The penalty stays at 1.1, the paper's setting, for both
   vintages.
9. The whole job with stub models through every stage (G0's three jobs, pilot, the reproduction job, batch 1, batch 2, G3 and batch
   3). Each process must receive exactly the registered settings: temperature 0.1, top-p 0.9, penalty 1.1, at most 400 new tokens,
   decoding seed 42, training seeds 42-44, `--batch 1` for the probe's greedy step, `COMPUTE_DTYPE=bfloat16` for the probes. Every
   refusal (wrong md5, guard over its limit, a second run of a finished task) and every broken output (missing score line, short
   file, wrong order, an answer that reaches 400 tokens) must be caught. Every way the round can end must come out of a stub run with
   its registered label: each G0 part, the G1 format stop, a technical stop at each stage, not released for budget, and batch 3 not
   run, stopped at G3 and run; and a stub that trips every behaviour check must be flagged without stopping.
10. **The checks' reader on the paper's own answers.** On the 806 restored answer files named under Batch checks, every file passes
    every integrity check, and no behaviour check trips (as computed Dec 7).
11. **The analysis.** On stand-in outputs in four scenarios, each giving its expected verdict: no memory anywhere (failed, H1);
    memory in the later vintage only (held); memory in both (failed, H2 present); memory in the later vintage on 2019-20 and in both
    on 2015-16 (held, H5 held). Edge cases: an arm with zero exact hits; zero seed variance (`r18_s.t_based` then returns
    `no_variance` with a point-only interval; the reading follows from the point: negligible if within +-5, never significant); a
    missing file (refused); H3's one-sided p equals half the two-sided p when the point is positive. Known-answer tests use only the
    restored one-start answers in rerun/restore_dec7/ (2,179 files, MD5-checked; never the stale two-start files elsewhere under
    rerun/): Mistral-7B's pool contrast on all 380 matches with five seeds reproduces +13.2 [+4.2, +22.1] (macro `rv30.a.pc.mi`),
    which tests the 200+180 join; with Mistral-7B and Llama-3.1-8B standing in for the two vintages, the vintage difference's point
    equals the difference of their two contrasts, and its interval equals an independent direct computation to four decimals. The G0
    reader on the stored r19 outputs reproduces Mistral-7B's K 7.0%, F 2.5% and 33 greedy hits (macros `mi.base.t19`, `mi.base.fict`,
    `mi.base.greedy`), the net-hits table above, and the stored grid-mass medians (0.84-0.94, all passing T1 and T2). G0's own
    intervals: with two stored base probes standing in for the vintages (Gemma-3-12B base against Llama-3-8B base, from
    rerun/r19/results/audit), the G0-a and G0-b (iii) intervals equal an independent plain-code dyadic computation to four decimals;
    and a model compared with itself gives a point of 0, `no_variance` and "not significant". G0-c: the reader reproduces
    Mistral-7B's pool K 7.3% and K' 4.9% (macros `mi.base.raw`, `mi.base.net`) from its stored base pool grid (the committed
    rerun/r8h1/results/mi/probe_grid__known_pool.json, the base model's since commit 3617b5d; revision 4, third read minor 2: the
    copy in the rv14m tree on Drive is the instruction-tuned model's, K 18.2%, macro `mi.inst.raw`) and its stored
    `audit_t19_fictional` grid. The leak flag: L on a
    stored base model probed on both seasons (the 70B or OLMo-2-7B, HANDOFF.md section 3) equals an independent computation.
12. The guard's self-test, including both budget sums, the reservation, and the "not released for budget" label; revision 4: rv39's
    guard wrapper's self-test (the cap of 10 for every stage before batch 3 whatever the ledger says, with the third read's four
    rows; 12.5 for G3 and batch 3 only with the owner's yes; batch 3's release; the drop on either sum; the owner's-yes command;
    batch 3's other conditions; the price formula), the same on the real queue and a test ledger, and the wrapper broken on purpose.
13. Free space on the cluster's scratch disk for 71 GB of weights (four files of 17.75 GB) plus outputs.
14. (Revision 4.) The loading arguments of the training, answer and probe copies, with and without the bfloat16 fallback, recorded
    before any weight is read: 4-bit NF4 with bfloat16 compute without it; bfloat16 weights placed on the card with it (training:
    bfloat16, the trainer moves the model). The answer copy's earlier fallback, broken on purpose, must fail. And the grid rows of
    every probe question of G0 and G3: the prompt's ids are an exact prefix of all 36 score continuations, and whether the 36 have
    equal length (no padding in the batch). Also, through the stub job: a T6 failure stops the probe job after its greedy files
    (exit 6), a re-run reads T6 from the check file, and a re-run with the one-row grid passes; a finished and a half-finished probe
    job run again pass T4 from the records; a record with mismatches and a short greedy file fail; G1's three identical processes are
    compared; DROP25 and FB_TRAIN1 run; and the analysis reads H4 failing, H2 "absent", H2 under a raised leak flag, and DROP25.
Any failure is fixed and the dry run repeated until it passes; each attempt is logged.

**G0, the probe.** Three jobs: one per base vintage (the seven files, 1,240 questions, limit 0:50:00 each) and one for FT-201812 (its
three files, 600 questions, limit 0:30:00). Each job stages its weight file, runs T5 and T6, then its files, then T1-T4 on its own
outputs. The gate is read only after all three finish, and only if all three used one grid mode (T6). If G0 stops the round, it costs
at most 2.17 GPU-hours (the three limits); a T6 failure can add at most 2.17 more.

**Two kinds of check (fixed now; every check of G1 and of batches 1-3 is one of them).**
- *Integrity checks* say the run is broken: a file missing, short or out of the test file's sample order; fewer than 98% of answers
  with a result line and a score that parses; more than 1% of answers reaching 400 new tokens; a training loss that is not finite or
  not falling (last logged value not below the first), or an evaluation loss that is not finite; fewer than 90% of reasoning lines
  naming one of the match's two clubs; exact accuracy more than 8 points below the adapter's own shuffle reference; a task that does
  not finish within its time limit; at G1, the reproduction check. An integrity failure goes to the retry rule. If the same check
  fails again, or no fault is found, the round ends "stopped for a technical reason at <stage> (<check>)", with the check's number.
- *Behaviour checks* say the model behaves unusually while the run is sound: one score in more than 90% of answers; fewer than 4
  different scores; a stated result that agrees with its own score in fewer than 50% of answers; exact accuracy 5 to 8 points below
  the adapter's own shuffle reference. A behaviour check never stops the round and never causes a retry. Each one that trips is
  flagged in the answer-distribution table, the run log and the paper's appendix table, and the analysis runs as registered.
- One exception, at G1 only: a pilot that fails the parse check did not learn the answer format. That is a gate result, not a fault,
  and the round ends "stopped at G1" with no retry (the same seed, code and card give the same answers).
- Why 8 points, not 5, for the integrity line on accuracy against the shuffle reference: on the paper's 300 restored answer files
  for 2025-26, where no model has memory, accuracy minus the adapter's own shuffle reference has a standard deviation of 2.05 points
  and a minimum of -3.45 (dry run item 10; an earlier count on 230 of these files, scratchpad gpu2/fix_rv39/shuf.py, gave 2.3 and
  -3.5). This round reads about 100
  answer files, so at 5 points a sound round could stop by chance. At 8 points (about 4 standard deviations; the lowest of all 810
  restored files of the four arms is -3.7) chance cannot trip it, while answers whose home and away sides were swapped by a fault, in
  an adapter with memory, still can.

**G1, the pilot (after G0 passes).** One task per vintage: the known-real, known-fake and unknown-real arms with seed 42, three full
epochs, trained together on the card (three at once, as the batches run them); then the known-real adapter answers `test_unknown19`
in full (200) in three identical answer processes at once (the same adapter, prompts, seed and card). The first process's file is
G1's answer file; the three are compared (identical answers are expected on one card; reported, never a stop). The two times, three
trainings at once and three answer processes at once, are the rates the batches use (Prices; revision 4, third read M1 and M2). No
answers to the four analysis test files are made at G1: `test_unknown19` already checks the format, and so no analysis match is
answered before batch 1. Limit 0:40:00 each. These six adapters are batch 1's; they are not trained again. Checks:
- format (the gate): at least 98% of the 200 answers give a result line and a score that parses;
- integrity: the loss rule (all three adapters); all answers present, in order; at most 1% reach 400 new tokens (the median number
  of new tokens is recorded); club names in at least 90%; accuracy not more than 8 points below the adapter's own shuffle reference;
  the time limit;
- integrity, the environment (the reproduction check): the restored environment and answer code repeat 8 saved answers of a
  main-design Mistral-7B adapter (seed 45, an ungated model; saved answers in
  rerun/restore_dec7/rerun/r10s/results/mi/known_real_s45__test_known19.json) character for character. It runs as its own job (limit
  0:15:00, priced below) on the card model that produced the saved file, because sampled answers match exactly only on the same
  card model. That card model is read from the saved run's job log on Drive before the stamp and named here: [card model: NVIDIA RTX A5000 (the saved file's record
  and job log: job 13486624, host compsci-cluster-fitz-30, Nov 9, 2026; Drive 2026-11-09/rv24_one_start/step7_tierC_rest_tierA_mistral_wc_tests.tar.gz)]. If that card model cannot be had on the cluster, the check runs on an A5000 and is reported as
  descriptive only, and the run log says so. The check is skipped if the same environment already passed it in another Dec 7 round
  on that card model, which the run log then names;
- behaviour (flagged, never a stop): one score in more than 90%; fewer than 4 scores; the stated result agreeing with its score in
  fewer than 50%.
If either vintage fails the format check, the round ends "stopped at G1". An integrity failure goes to the retry rule.

**Batch checks** (every task of batches 1, 2 and 3, every test file; the kinds are defined above). Each threshold was set so that
every one of the paper's own 806 answer files passes it: the restored one-start answers in rerun/restore_dec7/ of the main design's
four arms, names shown, on `test_known19`, `test_known25`, `test_rest19`, `test_rest25` and `test_unknown19`, for all ten models
(computed Dec 7, leaving out 8 two-start files of one re-decode folder; the paper's range is in brackets).
- Integrity: all answers present, in the test file's sample order [806 of 806]; at least 98% give a result line and a score that
  parses [lowest 99.4%, dry run item 10]; the reasoning line contains the name of at least one of the match's two clubs, as written in its prompt, in
  at least 90% [lowest 92%] (answers attached to the wrong matches would fail this); exact accuracy at most 8 points below the
  adapter's own shuffle reference [lowest -3.7 points]; at most 1% of answers reach 400 new tokens; the loss rule; the task finished
  within its time limit.
- Behaviour (flagged, never a stop): the stated result agrees with its own score in at least 50% [lowest 55%, the 70B; the 7-12B
  models 82% or more]; at most 90% of answers give the same score, and at least 4 different scores appear [highest 84.5%; fewest 5;
  9 of the 810 restored files of the four arms are at 80% or more and 33 at 70% or more, mostly League Two arms of Mistral-7B and
  Gemma-3-12B (second review), so a 4B model with weak memory may cross 90% without any fault]; exact accuracy 5 to 8 points below
  the adapter's own shuffle reference.

**Batch 1: seed 42, both vintages, all four arms** (8 adapters: G1's six reused, two newly trained), one task per vintage: the
unknown-fake adapter is trained, then the four adapters answer the four test files (16 files), three processes at once; read in full
before anything else. **Batch 2: seeds 43-44** (16 adapters), three tasks per vintage: groups of 3, 3 and 2 adapters, each group
trained together on its card and then answering its files three at once; after batch 1 is read and backed up. The same checks, for
each adapter.

**Answer distribution, at G0, the pilots and each batch** (a read-only table, not part of the analysis). Per run and test: the stated
results against the true results, the share of draws against the truth's, the commonest score and its share against the truth's
commonest, the agreement of the stated result with its score, the share of reasoning lines that name the side the training template
rates higher, and accuracy minus the shuffle reference; at G0, each model's commonest greedy answer and its share. The paper's own
runs span wide ranges in this table, so it adds no stop rule beyond the batch checks: draws stated in 0-74% of answers (7 of the 806
files above 50%, all seed-42 runs of one Qwen model), the commonest score in up to 84.5%, a stated result's share up to 63 points from
the truth, and the higher-rated side named in 51-97%. A row outside these ranges is described in the run log and flagged in the
appendix table; it never stops the round, and nothing about the design changes. (A format check once passed while a repetition
penalty pushed most stated results to draws; this table is where such a shift shows.)

**Batch 3: the positive control (conditional; first review 3b, second review M2).**
- *Why.* A held H3 shows that switching vintage removed or reduced the contrast. It does not show that the earlier vintage could show
  the contrast at all where it has memory; without that, a held H3 may only mean that the earlier vintage stores less. The 2015-16
  Premier League season answers this: both vintages read it (it ended in May 2016, two and a half years before the earlier vintage's
  last text), and no training file of this round holds it (the pools are 2016-17 and 2017-18; 179 of the 200 matches are in round
  r13d's 2,000-match pool, which no rv39 adapter trains on).
- *Data.* `test_known15`: 200 Premier League 2015-16 matches, names shown, drawn and rendered as `test_known19` was: the sample of
  random.Random("test-known15") over the season's finished matches, features strictly before kick-off, the record format of every
  test (make_league_sft.record), built from the raw API-Football files by a copy of `make_rv30_prompts.py` (md5
  47d80dff7b61a6a738950f796502e1c6, whose docstring records this rule for both saved tests) that first regenerates `test_known19`.
  Probe files `audit_t15_v0` and `audit_t15_fictional` (200 questions each) are built by `make_r19_prompts.py` as the 2019-20 files
  were. md5s after the free dry run: `test_known15` 07ed465069486b7933fd568a002e9848, `audit_t15_v0` cab777eefaba811580723c07d2cca549, `audit_t15_fictional` 1ad8096878efc1d6cced8858b2005b84.
- *Release* (all must hold, each decided before any batch-3 answer exists): the owner's yes to raising this round's cap from 10 to
  12.5 GPU-hours, recorded before batch 1 starts in the guard's ledger with its time and words (`budget_rv39.py --owner-yes`, which
  refuses once a batch-1 job exists) and in the run log (without it, batch 3 does not run in this round; its rules stay as written,
  and any later run is reported as run after the main results); G0 passed; batches 1 and 2 ended without a technical stop; and both
  budget sums fit (The limit; this round at 12.5; `budget_rv39.py --release-b3`). The submission script checks these conditions in
  code before G3 and batch 3 (`budget_rv39.py --b3-ready`: the owner's yes before the first batch-1 job, G0's reading, every batch-1
  and batch-2 adapter's checks without an integrity failure, and for the answers G3's reading; revision 4, third read minor 11). The
  owner's yes raises the cap for G3 and batch 3 only: G0, G1 and batches 1-2 are checked against 10 whatever the ledger says
  (revision 4, third read B2).
- *G3, its probe gate.* Two jobs, one per base vintage, each answering the two 2015-16 probe files (400 questions), limit 0:30:00
  each, with T1-T6. G3 passes if the 2018 base vintage's net hits on the 200 2015-16 matches are at least 14, the G0-b bar. If G3
  fails, no batch-3 answers run, and batch 3 ends "stopped at G3".
- *Answers.* All 24 adapters answer `test_known15` (24 x 200 = 4,800 answers), one task per vintage (twelve adapters, three answer
  processes at once), with the registered answer settings and the batch checks.
- *Reading.* H5 and the cutoff rule (Hypotheses). Batch 3 changes no verdict of H1-H4.

**Prices (GPU-hours) and their anchors.**
- Answers: Llama-3.1-8B in 4-bit on an A5000, about 920 s for a file of 200 full answers, three files at once, which is 307
  GPU-seconds per 200 answers (archive/2026-12-07/notes/draft_rv35_decoding_followup.md, from round rv24's logs).
- Training: Llama-3.1-8B's rv36 pilot, a full three-epoch training plus 32 short answers with staging, took 10.5 min as the only task
  on this card (notes/predictions_rv36_result_only_small.md, run log), so 0.175 GPU-hours per training alone. Three trainings sharing
  a card take about half the GPU time each (measured earlier in this project). G1 trains three at once, so it measures this for
  PIT-4B; the 8B anchor below takes three trainings at once as 765 s (1.5 times the 8B's 510 s alone, its 10.5 minutes less staging
  and the short answers).
- Probe: Llama-2-7B's full direct question, 584 questions read greedily in batches of 16 and as grids, took 13:16 on an A5000
  (notes/predictions_rv22_family.md). We add about 0.2 s per question for reading greedily one at a time, so about 1.56 s per
  question, plus about 0.08 hours per job for staging, loading and T5-T6.
- Staging a 17.75 GB weight file takes about 2 minutes (round rv22 staged 64 GB in 441 s) and is included, once per task.
- **The price formula (revision 4, third read M1; `budget_rv39.py --price-from-logs` applies it to G1's job logs).** S is the larger of
  the two G1 tasks' staging times, T3 the larger G1 time for its three trainings at once, A3 the larger G1 time for its three
  identical 200-answer processes at once. A task costs S, plus T3 if it trains anything (a task trains at most three, so one or two
  are priced as three), plus A3 for every 600 answers it makes, plus half of A3 when its number of answer files is not a multiple of
  three (the last files run with fewer than three at once, each faster). Batches 1-2 are priced so from G1 before batch 1; batch 2's
  limits from batch 1's measured staging and answer time (A3 then is batch 1's answer time divided by its rounds under this formula),
  with G1's T3; batch 3's the same way from batch 2's. Under the bfloat16
  fallback two answer processes share a card: rounds of 400 answers, half a round when the number of files is odd. The 8B anchor
  column uses S = 120 s, T3 = 765 s and A3 = 920 s; the expected column S = 120 s and 0.6 of the other two.
- Expected for PIT-4B: about 0.6 of the 8B (or 7B) rate. PIT-4B has about half the parameters of an 8B model, and 20 layers of 6
  projections against 32 of 7. Its tokenizer may make answers somewhat longer (training answers are about 60 of its tokens). This
  factor is an assumption; G0 and the pilots measure it. The reproduction check runs Mistral-7B, so it is priced at the 7B rate in
  both columns.

| Stage | Work | At the 8B or 7B anchor | Expected for PIT-4B |
|---|---|---|---|
| Dry run | CPU only | 0 | 0 |
| G0 probe | 2 base jobs, each 1,240 questions (greedy one at a time plus the grid), T5-T6, staging (1.3); 1 FT-201812 job, 600 questions (0.3); limits 2 x 0:50:00 + 0:30:00 = 2.17 | 1.6 | 1.1 |
| G1 pilots | 2 tasks: staging, three trainings at once, three identical 200-answer processes at once (1.0); the reproduction job (0.1, limit 0:15:00) | 1.1 | 0.7 |
| Batch 1 | 2 tasks: staging, the unknown-fake adapter (priced as three trainings), 16 answer files three at once (6,080 answers) | 3.3 | 2.0 |
| Batch 2 | 6 tasks: staging, 3, 3 or 2 trainings at once, 12, 12 or 8 answer files three at once (12,160 answers) | 6.9 | 4.2 |
| Reserve | one retry | 0.4 | 0.3 |
| All, without batch 3 | | 13.4 | 8.4 |
| Batch 3 (conditional) | G3: 2 probe jobs of 400 questions (0.5; limits 2 x 0:30:00); 2 tasks: staging, 24 answer files three at once (4,800 answers) | 2.6 | 1.6 |
| All, with batch 3 | | 16.0 | 10.0 |

Revision 3's table priced batches 1-2 at 9.7 and 5.9 assuming shared trainings and one staging per card, which the code did not then
do (third read M1); the code now runs the batches that way, and the formula above adds the staging and the partly filled last round.
If G0 stops the round, it costs at most 2.17 GPU-hours (the three limits), expected about 1.1.

**The limit.** This round may use at most 10 GPU-hours, or 12.5 if the owner approves batch 3, inside the owner's 80 for Dec 7 steps
4-5. The same 80 also covers rounds rv37 and rv38 and the finance probes of PLAN step 5, and the three rounds' own caps can add up to
more than 80 (second review, M4: 58 to 86 GPU-hours, depending on which options of rv37 and rv38 run). So two sums are checked, and
this round's remaining hours are reserved before its batches start:
- Before every submission, the guard (the shared `budget_dec7.py`, unchanged, through rv39's wrapper `budget_rv39.py`; counting every
  GPU job under the Dec 7 approval) adds the GPU-hours used, the full time limits of every pending or running job, every reservation,
  and the new job's limit. It refuses if that passes this round's cap for the stage (10 for G0, G1, the reproduction and batches 1-2,
  whatever the ledger says; 12.5 for G3 and batch 3, only with the owner's yes; revision 4, third read B2) or 80 in all. It reads the
  queue before the accounting, so a job that ends between the two reads is counted twice, never missed (third read minor 4).
- Once the pilots pass, and before batch 1, the coordinator writes a reservation into the guard's ledger: 1.25 times the measured
  price of batches 1-2, plus the 0.4 reserve. Batch 3's hours are reserved only when batch 3 is released after batch 2 (revision 4: a
  reservation that held them would count against the cap of 10 at batches 1-2). Every round's guard counts it as pending
  time, so another round cannot take the hours this round's later batches need. The reservation shrinks as this round's jobs are
  submitted and is released when the round ends.
- Batch time limits are 1.25 times the measured price (batch 1 from the pilots' rates, batch 2 from batch 1's, batch 3 from batch 2's
  answer rate and G0's probe rate), never above 1.5 times it.

**What goes first if the measured rates do not fit (decided on cost only, before batch 1).** After the pilots, the coordinator
prices batches 1-2 with the formula above (`budget_rv39.py --price-from-logs`, then `--release`). Batch 1 is released only if both sums
fit: this round's (the GPU-hours used, plus 1.25 times that price, plus the 0.4 reserve, at or under 10, whatever the ledger says) and
the overall one (everything used, pending and reserved under the Dec 7 approval, plus this round's reservation, at or under 80). If
either sum does not fit (revision 4, third read minor 6: the code tries the drop for either sum, and the text now says so), the other
180 matches of 2025-26 are dropped (24 adapters x 180 = 4,320 answers, about 1.4 GPU-hours expected and 2.4 at the 8B rate); H4, the premium, the practitioner's
cost and the 2025-26 rows then use the main design's 200 matches, where an answer-mix artefact can reach +4.0 points (Measures), so
the shuffle-adjusted H4 is reported beside it. If either sum still does not fit, nothing is released, and the round ends "not
released for budget before batch 1" (How the paper counts); the coordinator reports the measured prices to the owner. At the 8B rate
the round does not fit even after the drop (about 13.0 of 10: 2.7 used by G0 and G1, plus 1.25 x 7.9, plus 0.4). At the expected rate
the full round needs about 10.05 of 10 (1.83 used by G0 and G1, plus 1.25 x 6.26, plus 0.4), just over the cap, so the other 180 of
2025-26 are most likely dropped (about 8.3 of 10 after the drop). Revision 3 said the full round fitted at about 9.4 of 10; that
price did not match how the code ran the batches (third read M1). Batch 3 is priced and checked the same way after batch 2, against
12.5 (`budget_rv39.py --release-b3`), and its hours are reserved then.

**Stop.** At an integrity failure, nothing further is released until the retry rule has run. Behaviour flags never stop the round.
Every way the round can end has a label and a sentence fixed in this file (How the paper counts this test; What the paper says); the
owner is told of every stop, and nothing about the design changes.
**Retry.** Only integrity failures are retried, decided from the failing check's own number and the job's logs, without reading any
other result. A failure of the process (a crash, a time limit, a missing or short file, a non-finite loss) is run again once, with the
same seed, code and card. A failure in finished answers (parse, 400 tokens, club names, accuracy against the shuffle reference) would
repeat on a rerun with the same seed and card, so the coordinator first looks for a fault outside the model (code, files, card,
environment). If one is found, it is fixed, the fix is logged as a deviation, and the task is run again once; if none is found, the
round stops for a technical reason at that stage.
**One pass.** No model, setting, test match, margin or line of the analysis changes after the first batch job starts.
**Backups.** Each stage's probe outputs, answers, adapters, trainer logs and job logs go to Drive, with MD5 checked on both sides,
before the next stage. The adapters are kept, so later rounds can add answers at inference cost only. The downloaded weights are
public and can be fetched again at the pinned commits, so only their hashes are recorded. They stay on the cluster until the owner
allows their deletion.

## Licences and terms
PIT-4B and PIT-4B-FT are Apache-2.0. The FT card adds a notice: part of its fine-tuning data was generated with Qwen2.5-72B-Instruct,
whose licence asks models trained on it to display "Built with Qwen". We plan to release code, prompts and this registration, not
weights or adapters. If adapters are ever released, they carry that notice. DatedGPT is not used in this round, not even as a
fallback, because none of its 24 repositories states a licence; any later use would need a licence from its authors and a new
registration. The 2018 World Cup results come from a public-domain (CC0) file already tracked in this repository. The 2015-16 test is
built from the private API-Football files and stays private, as the paper's other test files do.

## Not in this round
- More seeds for H3's power (seeds 45-46 on 2019-20 would add about 2.4 GPU-hours expected). The one-sided H3 was chosen instead,
  at no cost (second review, M3, option a); more seeds would need a further rise of the cap.
- A probe of the other 180 matches of each season (no probe covers them yet; round rv37 plans base-model probes of them).
- Answers without the repetition penalty (not needed for any verdict; the penalty is the same for both vintages).
- The names gain (the adapters are kept, so names-hidden answers can be added later at inference cost); the "unlock" design with a
  vintage that predates the training pools (for example 2015); a 2020 vintage; DatedGPT and ChronoGPT; finance.

## Code and data (md5 lines to be filled after the free dry run; no stamp while any is missing)
New files, each a copy of the paper's code with only the switches listed above, defaulting to the original behaviour. The dry run
checks that with the switches off each copy behaves as the original does.
- `rerun/rv39/train_adapter_rv39.py` (from `train_adapter.py` a0df64506cc6f1cc324b0ad097b87cf4; switches: remote code, LoRA targets,
  chat template, pad token): md5 191d1d635b799f04dc15236e040a5c36.
- `rerun/rv39/eval_one_start_rv39.py` (from `eval_one_start.py` 96bc1635ae11cada547e53e9a9930f3b; switches: remote code, chat
  template; one added field per answer, the number of new tokens; revision 4: the bfloat16 fallback places its weights on the card):
  md5 ae4e278072b7f58325a83c41f8ff5d0d.
- `rerun/rv39/probe_rv39.py` (from `r19_audit.py` d334f4f8d74d54b8b38546aafbea4844; switch: remote code; checks T5 and T6 as a
  separate mode; `COMPUTE_DTYPE` is the existing switch; revision 4: T6 on normalised probabilities, a record per grid file, outputs
  written whole or not at all): md5 c7a7b56ec6ea1abab514ffbda466685d.
- `rerun/rv39/pit_chat_template.jinja` (renders the registered strings): md5 72a342d4afdd57fa5d461d41976a9be1.
- `rerun/rv39/make_rv39_test15.py` (from `make_rv30_prompts.py` 47d80dff7b61a6a738950f796502e1c6; switches: season 2015-16, the
  sample seed "test-known15", 200 matches, no complement; revision 4: the overlap rule of dry run item 1): md5
  660f15c5528cb97b9aea106842105b6c.
- New: `rv39_job.sbatch`, `submit_rv39.sh`, `budget_rv39.py` (rv39's use of the shared guard: both sums by stage, the reservation, the
  release rules, the price formula, the owner's yes; revision 4), `read_rv39.py` (gates, technical
  checks, the two kinds of batch check, the leak flag, the answer-distribution table and the calibration on the paper's 806 files),
  `stub_rv39.py`, `dry_run_rv39.sh`, `onestart_check_rv39.py` (token and stop checks), `make_plans_rv39.py`, `make_wc18_probe.py`, the
  wrapper that builds `audit_pl_fictional`, `audit_t15_v0` and `audit_t15_fictional` with `make_r19_prompts.py`
  (600942c3ce21dd4b0f7f28aab723c09d), and `analysis/rv39_s.py`. That script imports `r18_s.py` (ecada3de70f59962c526e043b8f8d57a),
  `r13_s.py` (48c8bd1122b1c23db2aba4b1ff915ca9) and `rv30_s.py` (d5527af18b6eeaf003e9195863bfe3c2) unchanged, and through them and
  `r10_s.py` and `r11_s.py` the other modules pinned in its PINNED table (revision 4). md5 of each new file (all
  in rerun/rv39/ unless named; revision 4): `rv39_job.sbatch` 932b1e375df632380a66472da777b10e, `submit_rv39.sh` 5b7dcbd89e1eb3326e40817124c22cab,
  the guard = the shared rerun/budget_dec7.py (cluster: code/budget_dec7.py) d47a47cc5426f024797e85148a68f34f, unchanged, used through
  rv39's wrapper `budget_rv39.py` de634b1a2c9429bdf00561b55c2349f1, `read_rv39.py` e60e8dfe0e003efbf7700e5b12d5799d, `stub_rv39.py`
  3c9c49c5f456af2dff778766a9480641, `dry_run_rv39.sh` 8f53c590f09044dcfe54ccd7f64e152f, `onestart_check_rv39.py` 47f6b0cdbc956756572872ac3b7b24e2,
  `make_plans_rv39.py` (the weight plan) 96f3949b920c976648b9493b194a82c7, `make_wc18_probe.py` 65cc799d00a25b0a16b0d7612f1b6758, the wrapper
  `make_audit_rv39.py` 01dc3427cbb7f5e317f57672e2ca7761, `analysis/rv39_s.py` f1d2b9ba35de8435fe10c3ecbd3e9556 (it pins the md5 of every
  analysis module it loads, the 17 named in its PINNED table, and of the study's parser, 8e533a2571cc731a1cfcf87ad8232be8); dry-run
  helpers `cpu_run_rv39.py` b637ffc5d33a889d09666062744fd34e and `pin_md5_rv39.py` 55780f984f62cfd163a99bf567ee7d10; the weight fetch `fetch_rv39.sbatch` 78f96268f0ef34e0ba96bca2a2e28ddc (it runs jobs_dec7/fetch_dec7.py v4, 80398c27ed6d10f8335f381dd7776587).
- New data: `audit_pl_fictional.jsonl`, `probe_wc18.jsonl`, `test_known15.jsonl`, `audit_t15_v0.jsonl` and
  `audit_t15_fictional.jsonl` (in rerun/rv39/prompts/): 9ba35a93e1d157371287959eab6096e6, 5e5d82635c27a0df914c8a33e1e4ade4, 07ed465069486b7933fd568a002e9848, cab777eefaba811580723c07d2cca549 and
  1ad8096878efc1d6cced8858b2005b84.
- Before any rv39 answer file enters an analysis tree, rv39 is added to the exclusion lists in `analysis/hidden_names.py` and
  `analysis/rv9_s.py`, which glob every result file under rerun/ (new files of round rv22 were once counted wrongly this way).

## Run log
The free dry run's entries follow the change tables (revision 3's dry run, then revision 4's). After the time stamp this file does not
change: every later entry (G0, G1, the batches, any fallback or deviation, the GPU-hours used) goes to notes/runlog_rv39_pit_remedy.md
(created at the first GPU stage), which names this file's md5 and its time stamp.

## Changes made for the first review (Dec 7)
Review: notes/review1_predictions_rv39_pit_remedy_dec7.md. Items 1-7 were blocking; 8-19 were to be fixed in the same pass.

| # | Review item | What changed | Where |
|---|---|---|---|
| 1 | G0-b could pass by guessing; its yardstick was another model asked another way | G0-b now counts net hits: real hits minus the larger of the vintage's own fictional hits and its exact shuffle reference. Bar: 14, Mistral-7B's net on the same stored probe (33 - 19). The 2018 vintage must stay below 14, and the per-match vintage difference needs a club-aware interval above zero. The stored models' net hits are tabulated; guessing reaches 14 with a chance well below 1 in 1,000. | The probe (chance references, G0-b) |
| 2 | G0 had no technical checks, so a broken load would read as a finding | Technical checks T1-T6 (finite grids; grid mass at least 0.10 against stored medians of 0.84-0.94; 95% parse; no prefix mismatch; 4-bit against bfloat16 rank agreement; padded against row-by-row grids). A bit-for-bit check of the tied output layer in the dry run. A technical stop is reported as technical. The 64 matches of the 2018 World Cup added as a positive control. | The probe; dry run 3 |
| 3 | Nothing showed the 2018 vintage could show the contrast | Fix (a): the Premier League pool's fictional file added to G0, and a pool-memory rule fixed now. Step counts stated (27,676 against 56,984). The paper never says the cutoff alone explains a difference in this round. Fix (b), the fine-tuned 2015-16 control, did not fit 10 GPU-hours with margin, so it was left to a later round (revision 3 registers it now as conditional batch 3; second table, M2). | Why; Candidates; Design (Vintages); Hypotheses (pool-memory rule); Batch 3 |
| 4 | The power section understated the noise | Power rewritten from Mistral-7B's own intervals: H1 about two chances in three, H3 about 30-50% (revision 3: Holm arithmetic shown, H3 one-sided). Option (c) chosen to stay within 10 GPU-hours. An H3 failure reads "not detected", never "the remedy failed". The known-match split added as a secondary. | Can models this small learn the task? (Power); Measures; Expectation; What the paper says |
| 5 | Two G1 checks would stop a working pipeline | The 5%-per-result rule and the sampled padded-batch comparison removed. Every answer check recalibrated so that all 806 of the paper's restored one-start answer files pass it, with the paper's range written beside each threshold. | G1; Batch checks; Answer distribution |
| 6 | The padding check came after the step that pads | The probe's greedy step now runs one question at a time (`--batch 1`). Answering is one prompt per call (eval_one_start.py lines 129-141), as stated. The grid's right padding is checked by T6 before G0 is read. | Answer settings; The probe; T6 |
| 7 | The end marker is not a token, there is no chat template, and the answer code stops only on tokens | Checked against the registered eval_one_start.py (md5 96bc1635...) and the FT configs at the pinned commits. Answers stop at the end token (id 50256) and at PIT's own "<|end|>" run [27, 91, 437, 91, 29], added by the model's generate(). After a full stop that run changes ([29847, ...]), so the registered template puts a newline before "<|end|>" and the end token after it. Exact strings and token tails registered; template md5 after the dry run; stop tests in the dry run; at most 1% of pilot answers may reach 400 tokens. | Design (training change 4, Answer settings); dry run 5-6; G1 |
| 8 | The batch checks could not catch a broken run | The band of 10 points around always 1-1 replaced by: sample order; accuracy at most 5 points below the adapter's own shuffle reference (revision 3: 8 points as an integrity check, 5-8 a behaviour flag); the club-name check; one score in at most 90% of answers, at least 4 scores; all at every batch. | Batch checks |
| 9 | A model stuck on one score can make a contrast without memory | Shuffle-adjusted contrasts added as a secondary, with a rule for verdicts they would change. The commonest-score limit is 90%, not 30-35%, because the paper's own files reach 84.5% (median 30%). | Measures; Hypotheses (shuffle rule); Batch checks |
| 10 | G0-a compared two seasons with different score mixes | G0-a now stays within 2019-20: the per-match change from 2018 to 2024 in [P(true) on the real question minus P(real score) on the fictional one], with the club term of `r18_s.t_based`. The 2025-26 probe is kept as a descriptive negative control. | The probe (G0-a) |
| 11 | The probe covers 200 of the 380 matches | Stated that G0 speaks for the 200 only; the known-match split uses those 200; a probe of the other 180 listed as not in this round. | The probe; Measures; Not in this round |
| 12 | The 2018 instruction-tuned model is timeless-filtered, not point-in-time | Described as such. A diagnostic probe of FT-201812 ran only if H2 read "present" (revision 3: it runs at G0 in every case). | Design; G0; What the paper says |
| 13 | Rules that left decisions until after the numbers | The K' flag replaced by G0-b (ii) with a fixed consequence. Prices named (measured rates; limits 1.25 times). A 4-bit failure at G0 moves both vintages to bfloat16 at every later stage. ATTN=eager fixed now, with a checkpointing fallback. The over-768 rule fixed (measured maximum 258). The pilot adapters are batch 1's. | Design (training changes 6-8 and fallback); Gates |
| 14 | "Held" could overclaim, and H2 could hardly fail | H2 and H4 tested without Holm; Holm covers H1 and H3 only. "Removed" only when H2 reads "absent", otherwise "reduced from +A to +C". | Hypotheses; What the paper says |
| 15 | Known-answer tests must use the restored answers and name exact targets | rerun/restore_dec7/ named, never the stale files. Targets: +13.2 [+4.2, +22.1]; a two-model difference against an independent computation; K 7.0%, F 2.5% and 33 hits; the net-hits table; edge cases (zero hits, zero seed variance, a missing file). | Dry run 11 |
| 16 | The G0 cost contradicted its time limit | G0 priced from rv22's probe anchor: two jobs of 0:50:00, true maximum 1.67, expected 0.9; staging included (revision 3 adds the FT-201812 job: 2.17 and 1.1). What goes first if the rates do not fit is fixed now (the other 180 of 2025-26). | Prices; What goes first |
| 17 | The repetition penalty under PIT's tokenizer | The penalty stays at 1.1 for both vintages; a free count of prompts holding the true score's number tokens, and the pilot's hits split by it. No answers without the penalty in this round. | Dry run 8; Not in this round |
| 18 | Citation and number fixes | rv36 replaced by rv22 as the evidence that a model without memory learns the three lines; "almost none (2 of 200)"; 1-1 on 380 matches is 12.9% and 12.4%; the 2025-26 season starts Aug 15, 2025. | Can models this small learn the task?; Measures; Design |
| 19 | New answer files must join the exclusion lists | rv39 is added to `analysis/hidden_names.py` and `analysis/rv9_s.py` before any answer enters a tree. | Code and data |
| - | Owner decision (Dec 7): DatedGPT has no licence | DatedGPT excluded, also as a fallback. | Candidates; Licences and terms |

## Changes made for the second review (Dec 7, revision 3)
Review: scratchpad gpu2/review2_rv39_pit_remedy.md (to be copied into notes/). B1-B2 were blocking, M1-M5 major, m1-m12 minor.
Two departures from the review's literal fix are explained in their rows (B1, the shuffle line at 8 points; B2, the paper's own F).

| # | Review item | What changed | Where |
|---|---|---|---|
| B1 | A failed batch check had no registered outcome, and the concentration check could fail on normal small-model behaviour | Every check of G1 and batches 1-3 is now an integrity check (retry rule, then "stopped for a technical reason at <stage>", with a label and a sentence for G1, batch 1 and batch 2) or a behaviour check (flagged in the tables and the appendix; never a stop or a retry). The concentration, scores-count and result-agreement checks are behaviour checks. At G1 only the parse check reads "did not learn the answer format". The retry rule now says that answer-level failures repeat on a rerun with the same seed and card, so a fault outside the model must be found first. Departure: the shuffle-reference line stays an integrity check at 8 points below, not 5 (5 to 8 is a behaviour flag), because on the paper's 230 answer files for 2025-26 (no memory) accuracy minus own shuffle reference has a standard deviation of 2.3 points and a minimum of -3.5, so at 5 points a sound round of about 100 files could stop by chance (scratchpad gpu2/fix_rv39/shuf.py). The review's counts (810 files; 9 at 80% or more, 33 at 70% or more) were re-run and agree. | Two kinds of check; G1; Batch checks; Stop; Retry; How the paper counts; What the paper says |
| B2 | G0 never checked that the later vintage knows the training pool | G0-c added: the 2024 base vintage's corrected pool share K' at least 4.9% (macro `mi.base.net`). Departure: the review assumed the paper's F for Mistral-7B came from a fictional pool file; it came from the fictional 2019-20 fixtures (analysis/rv9_s.py, `fictional()`: the pool's F is `audit_t19_fictional`'s known share; K 7.3%, F 2.5%, macros `mi.base.raw`, `mi.base.fict`), so G0-c uses that exact formula, and the K' with `audit_pl_fictional` is reported beside it. Its own stop label and sentence; the G0 pass expectation lowered from 0.15 to 0.10. A dry-run test reproduces Mistral-7B's 7.3% and 4.9%. | The probe (G0-c, If G0 fails); Expectation; What the paper says; dry run 11 |
| M1 | The leak check on the earlier vintage was too weak and probed the wrong model | FT-201812, the model the earlier arms fine-tune, is probed at G0 in every case (600 questions: 2019-20 real and fictional, and 2025-26 for the leak flag; limit 0:30:00). Leak flag L = (R - S) on 2019-20 minus (R - S) on 2025-26, raised at 9 or more for either earlier model; if raised, H2 cannot read "absent", "removed" is not used, and the held paragraph states L. G0-b (ii) at 14 stays the hard stop; it now also covers FT-201812 (our addition: if the model that is fine-tuned already knows the season at Mistral-7B's level, the switch cannot be tested, and stopping saves about 6.5 GPU-hours). What-goes-first arithmetic re-run: about 9.4 of 10 (with m6's job). | The probe (FT-201812 files, G0-b, leak flag); G0; Prices; What goes first |
| M2 | The positive control was left to a later registration | Registered now as conditional batch 3: `test_known15` (200 Premier League 2015-16 matches, built as `test_known19` was), its probe gate G3 (the 2018 vintage's net hits on 2015-16 at least 14), H5 (the 2018 vintage's pool contrast on 2015-16 significant) and the cutoff rule (the paper credits the cutoff only if H3 and H5 hold and the 2019-20 minus 2015-16 vintage difference is significant). Priced at 2.6 GPU-hours at the 8B rate and 1.6 expected; it needs the owner's yes to a cap of 12.5, asked once with the other rounds' asks and recorded before batch 1. The 2015-16 builder and data are listed under Code and data. | Why; Batch 3; Measures; Hypotheses; What the paper says; Prices; The limit; Code and data; Not in this round |
| M3 | H3 had 30-50% power | Option (a) taken: H3 is one-sided in the predicted direction, registered now (power about 0.34 two-sided to about 0.46 one-sided, at Mistral-7B's recall). Option (b), seeds 45-46, not taken: it would need a further rise of the cap. H1's power sentence corrected for Holm (about 0.6, the arithmetic shown in one line). | Measures; Hypotheses (H3); Power; Expectation |
| M4 | The three rounds' caps can pass 80, so rv39 could be refused halfway | Two sums checked before batch 1 (this round at 10 or 12.5; everything used, pending and reserved at 80), and a reservation of this round's remaining price in the shared guard's ledger once the pilots pass, so a later batch cannot be refused for another round's use. "Not released for budget" added with its label and sentence. | The limit; What goes first; How the paper counts; What the paper says; dry run 12 |
| M5 | Known-answer tests did not cover G0's own intervals | Added to dry run 11: G0-a and G0-b (iii) intervals with Gemma-3-12B base against Llama-3-8B base equal an independent dyadic computation to four decimals; a model against itself gives 0, `no_variance` and "not significant". Also known-answer tests for G0-c and the leak flag. | Dry run 11 |
| m1 | The answer-mix example's premise was off by a tie | Each arm's commonest training score stated (fake arms 1-0 at 19 and 1-2 at 20; League Two real arm tied at 18), and the numbers called an upper example (re-counted Dec 7). | Measures (shuffle-adjusted contrast) |
| m2 | The expectation for H2 "absent" was too high | "Absent" 0.2 (not 0.35), "not detected" 0.75, with the half-width arithmetic; "removed" will rarely be the wording. | Can models this small learn the task?; Expectation |
| m3 | Mistral-7B's probe tag is settled | Stated as the base checkpoint (commit 3617b5d). | The probe (chance references) |
| m4 | Compute dtype | Named as a departure: bfloat16 through the existing `COMPUTE_DTYPE` switch (default float16), with its reason. | The probe (What is asked) |
| m5 | G1 read analysis matches early | G1 answers only `test_unknown19`; no analysis match is answered before batch 1. | G1; Prices |
| m6 | The reproduction check was unpriced | Priced as its own job (0.1 GPU-hours, limit 0:15:00) at G1. It runs on the card model that produced the saved file, read from its job log before the stamp; on an A5000 it is descriptive only. | G1; Prices |
| m7 | Dry-run item 7 used a test prompt | It uses a training-pool record. | Dry run 7 |
| m8 | The norm settings differ between base and FT | Both values stated; each pair equal across vintages; the run log records the value each job loaded. | Design (Revisions) |
| m9 | The trainer might resize the embedding | Dry run 5 (g): 50,304 rows after the pad token, no embedding or output weights in the saved adapter; 5 (e) already requires exactly one end token. | Dry run 5 |
| m10 | Missing outcome labels | Labels and sentences for "not released for budget", each G0 part (with an order of precedence), G0-c, and technical stops at G1 and the batches. | If G0 fails; How the paper counts; What the paper says |
| m11 | Wording and provenance | "with yearly vintages around 2019" added. Provenance on file: the arXiv 2607.11889 v3 abstract links huggingface.co/Diamegs and the code repository (read Dec 7); the abstract page itself does not. | Candidates; What the paper says |
| m12 | Small number fixes; the practitioner's cost | "About 7 to 9" hits (6.8 to 8.7). What the switch costs a practitioner (2018 against 2024 known-real arm on 2025-26, exact and result accuracy) added as a named secondary. | The probe; Measures; Hypotheses (secondary) |

## Changes made for the third read (Dec 7, revision 4)
Read: notes/review3_rv39_dec7.md (a fresh reader compared the code with revision 3, Dec 7, 8:30-8:45 am ET). B1-B2 were blocking, M1-M5
major, minors 1-16. Where this revision departs from the read's suggested fix, the row says why.

| # | Read item | What changed | Where |
|---|---|---|---|
| B1 | Dry-run item 1 required `test_known15` in no training file of any round; 179 of its 200 matches are in round r13d's 2,000-match pool | Reworded as the read proposed: none in this round's four training files and none in any test file of the paper; the 179 recorded as known (no rv39 adapter trains on that pool). The builder checks both (0 and 0 of 39 test files), reports the 179, and was run again: the same file, md5 07ed4650...; a planted test file with one 2015-16 match makes it fail (exit 3). Batch 3's "Why" reads "no training file of this round" | Dry run 1; Batch 3 (Why); make_rv39_test15.py |
| B2 | The guard checked batches 1-2 against 12.5 once the owner's yes was in the ledger | rv39's wrapper `budget_rv39.py` sets the cap by stage (10 for G0, G1, the reproduction and batches 1-2 whatever the ledger says; 12.5 for G3 and batch 3 only with the owner's yes), runs the release rule at a fixed 10, and the submission script passes the stage. Its self-test holds the read's four rows (with and without the owner's yes) and the stage caps; broken on purpose two ways, it fails. Departure: the shared `budget_dec7.py` is not changed, because round rv37's registration pins its md5 (d47a47cc...) and rv37's third read asks to freeze it; the wrapper imports it and refuses any other version | The limit; What goes first; Batch 3 (Release); budget_rv39.py; submit_rv39.sh |
| M1 | The batch price did not match how the code ran batches, and the pilot measured neither shared rate | Option (a): the batches now run as the anchors assume. Each task holds one card and one staging, trains up to three adapters at once and answers with three processes at once (batch 1: one task per vintage; batch 2: six tasks of 3, 3 and 2 adapters; batch 3: one task per vintage). G1 trains its three seed-42 adapters at once and answers with three identical processes, so it measures both rates the batches use. The formula from G1's logs to every batch price is registered and executable (`budget_rv39.py --price-from-logs`). Re-priced: batches 1-2 cost 6.3 GPU-hours at the expected rate and 10.2 at the 8B rate. The full round then needs about 10.05 of 10 at the expected rate, so the other 180 of 2025-26 are most likely dropped. The "fits" sentence and the expectation are corrected | Design (Cards); G1; Batches 1-2; Batch 3; Prices; What goes first; Expectation; rv39_job.sbatch |
| M2 | G1 said three answer processes; the code ran one | G1 runs three identical processes at once, as the text said; their answers are compared and reported (never a stop) | G1; rv39_job.sbatch; read_rv39.py |
| M3 | The answer copy's bfloat16 fallback loaded on the CPU in float32; three bfloat16 copies do not fit a card | The answer copy passes the dtype and the card under the fallback, as the probe copy does. Under the fallback, at most two answer processes share a card and trainings run one after another; priced at two at once and stated to most likely end "not released for budget". Dry run item 14 records the loading arguments of all three programs with and without the fallback; the old fallback, broken on purpose, fails | Design (fallback, Answer settings); Prices; dry run 14 |
| M4 | A re-run of a probe job failed T4 for no real reason and ignored a recorded T6 failure | The probe writes a record per grid file (mismatches, grid mode, rows) just before the grid, and every output whole or not at all; T4 reads the records and also requires complete files; the job reads T6 from the check file. Dry-run cases: a finished and a half-finished re-run pass; a record with mismatches and a short greedy file fail; a re-run after a T6 failure stops again | T4; probe_rv39.py; rv39_job.sbatch; read_rv39.py |
| M5 | The T6 fallback was not fixed across jobs, unpriced, and could fail on numerical noise | The read's options (c) and (a) together: T6 now compares the normalised probabilities the gate reads, within 0.05. The 36 continuations have equal length, so the padded batch holds no padding. If T6 fails in any job, that job writes its greedy files only and stops, and every probe job runs again with one-row grids (`FB_GRID1=1`). G0 and G3 are read only when all their jobs used one mode. The re-run fits the registered limits and costs at most 2.17 GPU-hours | T6; G0; rv39_job.sbatch; read_rv39.py |
| m1 | The cutoff rule's text and code differed | The text follows the code: the cutoff is credited only if the round held, H5 holds and the cutoff difference's interval is above zero | Hypotheses |
| m2 | G0-c's known answer came from the committed base grid, not the rv14m tree | Corrected | Dry run 11 |
| m3 | Calibration numbers | 99.4%; 300 files, standard deviation 2.05, minimum -3.45 (with the earlier 230-file count named) | Batch checks; Why 8 points |
| m4 | The guard could miss a job ending between its two reads | The wrapper reads the queue first, then the accounting; rv39 never calls the shared guard's reader | budget_rv39.py |
| m5 | No procedure for the owner's yes | `budget_rv39.py --owner-yes "words"` writes the time and words, refuses a second time and once a batch-1 job exists | budget_rv39.py; Batch 3 |
| m6 | The drop rule's text and code differed | The text follows the code: the drop is tried when either sum fails | What goes first |
| m7 | The reader did not check that probe outputs are complete | T4 requires one row per question in every greedy and grid file | T4; read_rv39.py |
| m8 | Failed partial outputs were deleted | Moved to failed/ with the job id | rv39_job.sbatch |
| m9 | The analysis pinned part of its code | All 17 analysis modules it loads and the parser are pinned; a module with another md5, or not listed, is refused (tested broken on purpose) | analysis/rv39_s.py |
| m10 | The submission script did not verify its files | It checks the md5 of the job script, the shared guard and the wrapper | submit_rv39.sh |
| m11 | Batch 3's release conditions only by hand | `budget_rv39.py --b3-ready`, called by the submission script before G3 and batch 3 | budget_rv39.py; submit_rv39.sh |
| m12 | The dry run missed paths | Added: DROP25 through the job and the analysis; H4 failing; H2 "absent"; H2 under a raised leak flag; the guard's owner's-yes cases and the guard broken on purpose; trainings one after another. Not added: a builder that turns stub outputs into the labels' input states. The labels' inputs stay hand-written, but each comes from a reader whose own output is tested. K3 stays a check by construction; the direction is tested by the scenarios | Dry run 9, 11, 12, 14 |
| m13 | H5's wording | "two-sided, without Holm" | Hypotheses |
| m14 | The run-log placeholder | Rewritten. Later entries go to notes/runlog_rv39_pit_remedy.md, so this file never changes after its stamp | Run log |
| m15 | Batch 3's release by hand | Covered by B2 and m11 | - |
| m16 | Optional: the repetition-penalty count for probe questions | Not done. It is description only, the probe questions are the paper's own, and every model reads them under the same penalty | - |

## Run log (dry run)
Free dry run, Mon Dec 7, 2026, about 7:05 to 8:28 am ET. CPU only: no GPU job was submitted, and GPU-hours used under the Dec 7 approval
stay 0 of 80. No token, key or Drive login was used on the cluster. The cluster part ran as Slurm CPU jobs in the dec7 folder; the
laptop part (items 10 and 11, the G0 and G3 readings and the labels) ran with `nice -n 10`, because the restored answer files and the
analysis modules live on the laptop. Code, data and the restored files the jobs need were copied to the cluster folder with MD5 checked on
both sides. Script: `rerun/rv39/dry_run_rv39.sh` (cluster part as a CPU job; `laptop` mode after it). Result in one line: every check passed
except one registered check that cannot pass as written (item 1, batch 3's test file; below), so the round is NOT ready to stamp.

**Attempts.** Attempt 1 (cluster job 14130231, 7:37 to 8:10 am ET): every step passed but the copies' equivalence check on tiny models,
which failed for two faults in the dry-run helper, not in the round's code: the probe's output folders were not created, and the two
trainings compared did not start from the same random state (LoRA's random start is drawn before the trainer sets its seed; the original
trained twice also gives different bytes without it). Fix: the helper creates the folders and sets one random state before each program
(CPU_SEED=0). The step alone then passed (job 14130242, 8:12 am ET), and the whole cluster part was run again: attempt 2 (job 14130243,
8:15 to 8:26 am ET): every step passed, 91 OK and none BAD). Attempt 1's outputs were moved aside (rv39/attempt1_dec7/), nothing deleted. The laptop part was rehearsed once on local stub
outputs (one fault: the broken-on-purpose known-answer test changed an answer that was already wrong, so it could not fail; fixed to change
a correct one), then run on attempt 2's stub outputs: 8:28 am ET, every step passed, 38 OK and none BAD.

**Weights (fetched for this round, CPU jobs).** Plan (`make_plans_rv39.py`, login node, from the official listings at the four registered
commits; md5 2aacf9e0e72ca09161e15c0751b285bb): 42 files, 71.03 GB; every repository `gated: false`; the four weight files' sha256 and the
three shared small files' blob ids equal the registration's. Fetch (job 14130072, 7:07 to 7:28 am ET, jobs_dec7/fetch_dec7.py v4,
80398c27ed6d10f8335f381dd7776587): 42 of 42 VERIFIED (weights by size + official sha256, other files by size + git blob id; hashed while
downloading and re-read from disk). Planted-error sample first (job 14130071): a wrong blob id on FT-201812's first file was caught and the
repository set aside, exit 1 as designed. Independent check (job 14130224, dd O_DIRECT + sha256sum + git hash-object): 42 of 42 OK, sha256
equal to the fetch's for all 42; its planted plan (job 14130225) reported both planted errors (a weight sha256, a config blob id) and
passed the clean row. Cache: hf-cache/models--Diamegs--PIT-4B-{201812,202412,FT-201812,FT-202412}, refs/main = the registered commits.
`modeling_pit.py` (md5 ea727254d7169833a938d5d1ead1917a, blob 3cdba597...) and `configuration_pit.py` (md5 e7fd0b0db3491a2ff6d0e9e22eaa1bda,
blob 359d6c04...) are one file each across the four repositories; both were read before the first load: they import only torch and
transformers (and the configuration file), and open no file or network connection.

**Reproduction check's card model (G1).** The saved Mistral-7B answers (rerun/restore_dec7/rerun/r10s/results/mi/known_real_s45__test_known19.json,
md5 223b443833ab397d826c16eda1c82931) were made on an NVIDIA RTX A5000: the file's .meta and its job log in the Drive archive
2026-11-09/rv24_one_start/step7_tierC_rest_tierA_mistral_wc_tests.tar.gz (job 13486624, host compsci-cluster-fitz-30, kind one_start,
eval_one_start.py 96bc1635..., adapter md5 89e7489748bbface5b80242ed78999c3, four answer processes at once). The adapter was restored from
Drive with its MD5 to the cluster folder (runs_r10s/mi/known_real_s45), and the saved answers to rv39/ref/.

**Item by item** (cluster part from attempt 2's log, logs/rv39/dry_run_rv39_14130243.out; laptop part from its own output).
1. Data: the 20 files the jobs read have their registered md5 (the 15 existing ones as listed above; the 5 new ones as pinned below);
   records 192, 192, 192, 192, 32, 200, 200, 180, 180, 200 and the probe files' counts. Builders (laptop, where the private raw files are):
   `make_audit_rv39.py` first regenerates `audit_t19_v0` and `audit_t19_fictional` (200 of 200 records identical each); the pool's real
   questions equal `probe_train_known`'s record for record (192 of 192, same fixture and question, same order; no fictional away club played
   in that season); `probe_wc18` has 64 rows equal to results.csv's 64 World Cup rows (commit d5bd6de...); `make_rv39_test15.py` first
   regenerates `test_known19` and `test_known19_mask` (200 of 200 identical each); the 2015-16 season has 380 finished matches; the sample
   holds 200 distinct 2015-16 matches, none in rv39's four training pools; `audit_t15_v0` and `audit_t15_fictional` cover exactly its 200
   matches in its order. **FAILED as registered:** "none in any training file of any round": 179 of the 200 are in round r13d's 2,000-match
   Premier League pool (rerun/r13d/prompts/train_big_known_real.jsonl and its fake twin rerun/r21/prompts/train_big_known_fake.jsonl; that
   pool holds 340 of the 380 2015-16 matches, so any sample of 200 overlaps). No rv39 adapter trains on that pool. This touches batch 3
   only, but the registered check cannot pass, so the coordinator must decide before the stamp (for example: require none in rv39's own
   training files and report the 179 in the 2,000-match pools, or drop batch 3).
2. Model files: as above (42 of 42 VERIFIED, 42 of 42 OK independently, both planted errors caught).
3. Tied output layer: in all four files `transformer.wte.weight` (50,304 x 4,096, float32) equals `lm_head.weight` bit for bit; 122 tensors,
   4,438,622,208 values each.
4. Both FT vintages load offline on the CPU: 20 layers, width 4,096, 32 heads, vocabulary 50,304, output tied to the embedding (one tensor),
   rms_norm_eps 0.0078125, stop run [[27, 91, 437, 91, 29]], 4,232,577,024 parameters; LoRA on c_q, c_k, c_v, c_proj, c_fc: 120 modules,
   23,592,960 trainable (the registered count), in both vintages. Dtypes: with no dtype the CPU load is float32; with bfloat16 (training)
   it is bfloat16; the GPU jobs print the dtype and rms_norm_eps of every load.
5. Tokens, with the pinned tokenizer (GPT2TokenizerFast, 50,257 tokens; adds no start token): on every record of the ten training and test
   files and test_known15 the rendered prompt and training text equal the registered strings character for character; the prompt's ids are
   an exact prefix of the training text's; every prompt ends [198, 27, 91, 562, 10167, 91, 29, 198] and every training text ends
   [198, 27, 91, 437, 91, 29, 50256] with exactly one 50256; every text starts [27, 91, 7220, 91, 29]; (a) longest training text 258 tokens,
   longest prompt 195 (limit 768); "<|end|>" after a full stop tokenizes as [29847, 91, 437, 91, 29], after a newline as [198, 27, 91, 437,
   91, 29]. (e) The trainer's own first 4 tokenized examples (TRL 1.2.0, through train_adapter_rv39.py itself on a tiny PIT model with
   the real tokenizer) end with [198, 27, 91, 437, 91, 29, 50256], one 50256 each: TRL adds no end token to conversational data, so the
   template's own is kept. (f) torch 2.14.1 has F.rms_norm; transformers 5.20.2 has cache_utils.Cache. (g) After the pad token
   (<|pad|>, id 50257; tokenizer 50,258 tokens) the embedding still has 50,304 rows, the collator pads with 50257, and the saved adapter
   holds 24 LoRA tensors and no embedding or output weights.
6. Stops, through eval_one_start_rv39.py itself (helper cpu_run_rv39.py: weights unquantized on the CPU, everything else unchanged) with
   FT-201812 wrapped in an untrained LoRA (logits unchanged: identical), on two training-pool records: an answer forced to end in
   "\n<|end|>" stopped there (24 new tokens of 400; saved text ends "\n<|end|>"); one forced to end in the end token stopped there (19 new
   tokens; the end token removed). The program passed no stopping rule; the model's generate() added its "<|end|>" stop
   [[27, 91, 437, 91, 29]]; end token 50256; settings reaching generate: sampling, temperature 0.1, top-p 0.9, penalty 1.1, 400 new tokens.
7. Attention: the class loads with ATTN=eager. The library refuses ATTN=sdpa for this class ("PITForCausalLM does not support an attention
   implementation through torch.nn.functional.scaled_dot_product_attention yet"), so no second setting can be compared; the class computes
   attention with PyTorch's fused function whatever the setting (modeling_pit.py lines 137-140).
8. Prompts that contain both number tokens of the true score (the score line's tokens, PIT's tokenizer): test_known19 55 of 200,
   test_rest19 75 of 180, test_known25 67 of 200, test_rest25 60 of 180, test_unknown19 69 of 200, test_known15 69 of 200. The penalty stays
   1.1; the pilot's hits are to be split by this.
9. The job with stub models through every stage: every registered stage ran through the real job script
   (rv39_job.sbatch) with stub model programs (stub_rv39.py): G0's three jobs in 8 scenarios and the broken ones, G1 and the reproduction,
   batches 1 and 2 in four analysis scenarios, G3 and batch 3. Caught, each with its exit code and message: T1 a non-finite grid value,
   T2 low grid mass, T3 unparsed greedy answers (a base job and the FT job), T4 prefix mismatches, T5 rankings that disagree; a failed T6
   switches that job's grid to one row at a time (GRID_BATCH=1) and the job goes on; the reproduction at 7 of 8; G1's format gate (10%
   without a score line; exit 4, "stopped at G1"); training that fails, a training loss that is not finite or does not fall, an evaluation
   loss that is not finite; in batch 1 a missing score line (parse 93%), answers out of order, a file one row short, an answer process
   that fails, 3% of answers at 400 new tokens, 20% of reasoning lines without the clubs, exact accuracy 11 to 14 points below the
   adapter's own shuffle reference; batch 3 without its adapters. Refused before any work: eight inherited settings (BASE_MODEL,
   COMPUTE_DTYPE, MAX_NEW, REP_PENALTY, REMOTE_CODE, GRID_BATCH, PAD_TOKEN, HF_TOKEN), a card other than an A5000 (found or asked for), an
   unknown stage, an array task past its stage, a limit of a day, a G0 limit over its registered 0:50:00, too little host memory, code or
   data with a wrong md5, an existing answer whose .meta names other code, a truncated existing answer. A second run of a finished task
   changed no output (its four answer files checked and kept, its adapter reused). The behaviour stub tripped all four behaviour checks
   (13 flags) and no task stopped. The submission script (SUBMIT_DRY=1, nothing submitted) refused a G0 limit other than 0:50:00, a batch
   limit over 1.5 times its price, batch 1 past this round's cap (16 GPU-hours; refused by the guard) and batch 3 without the owner's yes in
   the ledger, and printed a valid G0 submission. Settings: each of the 674 stub process calls had exactly the registered program,
   settings and arguments (probes: REMOTE_CODE=1, COMPUTE_DTYPE=bfloat16, ATTN=eager, plain style, --batch 1, 8 new tokens, gen and grid;
   training: those plus MERGE_SYSTEM=1, the five LoRA targets, the template, the pad token, seeds 42-44 only, no --epochs; answers: the PIT
   settings with MERGE_SYSTEM=1 and the template, and no token limit, penalty, seed or --limit given, so the code's 400 tokens, penalty
   1.1 and seed 42 apply, as the stop check confirmed on the real model; the reproduction: the original eval_one_start.py, the seed-45
   adapter, 8 prompts, no setting). In the 'later' scenario: 24 trainings and 98 answer processes, as registered (the two pilot adapters
   reused). How each stage ended came from these runs (exit codes and the readers' outputs, the guard's release labels on the real queue);
   `read_rv39.py --mode label` then gave each of the 16 ways the round can end its registered label (laptop part).
10. The reader on the paper's own answer files: 810 restored one-start files of the four arms, names shown, on the five tests; the 4 names-shown
    two-start files of rv18's two_start_pro folders left out; 806 read. Every file passes every integrity check (in order 806 of 806; parse
    lowest 99.4%, the registration's bracket says 99.5%; club names lowest 92.0%; accuracy minus own shuffle reference lowest -3.7) and
    trips no behaviour check (result agreeing with its score lowest 55.0%; commonest score highest 84.5%; fewest scores 5). Distribution
    ranges: draws stated 0-74%, a stated result up to 63 points from the truth, the higher-rated side named 51.0-96.5% (as registered).
    2025-26 files: accuracy minus own shuffle reference SD 2.05, minimum -3.45 (300 files).
11. Analysis and G0 reader known answers (laptop): the G0 reader on the stored round-19 probes gives
    Mistral-7B K 7.0%, F 2.5% and 33 greedy hits (macros mi.base.t19, mi.base.fict, mi.base.greedy), the registered net-hits table exactly
    (R, Fh, S, net: Mistral-7B 33, 19, 7.2, 14; Llama-3.1-8B 67, 32, 12.8, 35; Llama-3-8B 69, 34, 11.2, 35; Gemma-2-9B 70, 16, 10.7, 54;
    Gemma-3-12B 109, 26, 12.3, 83; the 70B 197, 45, 12.7, 152) and stored grid-mass medians of 0.843 to 0.943 (T1 and T2 pass). G0-a and
    G0-b (iii) with Gemma-3-12B base against Llama-3-8B base: +12.7671 [+5.2481, +20.2862] and +24.0000 [+12.8739, +35.1261], equal to an
    independent plain-code dyadic computation to four decimals; a model against itself: point 0, no_variance, not significant. G0-c:
    Mistral-7B's pool K 7.29% and K' 4.91% (macros 7.3 and 4.9). The leak flag on stored base models probed on both seasons equals an
    independent brute-force computation: the 70B, L 180.64; OLMo-2-7B, L 0.26. Broken on purpose (one correct stored Mistral-7B answer
    made wrong): the test fails (R 32). The analysis (rv39_s.py --known-answer; 80 restored files, each with its manifest MD5): Mistral-7B's
    pool contrast on all 380 with five seeds +13.16 [+4.25, +22.07] (macro rv30.a.pc.mi +13.2 [+4.2, +22.1]; rv30_s.json to 1e-9); with
    Mistral-7B and Llama-3.1-8B as the two vintages, the vintage difference -9.0526 [-15.4752, -2.6301] equals the difference of their two
    contrasts and an independent computation to four decimals; H3's one-sided p (0.003617) is half the two-sided p (0.007233); an arm with
    no exact hit computes; zero seed variance reads as no variance, never significant and negligible (exactly zero on 200 matches; a
    standard error of 1.96e-15 points by rounding on 380); a missing file is refused. G0 on the stub outputs: pass -> "G0 passed"; nobody
    knows -> stopped (G0-b i); vintages close (net 16 against 11) -> stopped (G0-a or G0-b iii; G0-b (iii) +2.00 [-0.55, +4.55]); the
    earlier vintage knows -> stopped (G0-b ii); the later vintage without its pool (K' 1.56%) -> stopped (G0-c); low grid mass -> technical;
    FT-201812 technical -> read without it, passed, leak flag raised; base18 net 10.0 with L 11.8 -> passed, leak flag raised; pass ->
    flag not raised. G3: passed (base18 net 72 on 2015-16) and stopped at G3 (net 0). The registered analysis on the stand-in answers: no
    memory -> failed, H1 (the 2024 vintage's contrast +0.3 [-3.8, +4.3]); memory in the later vintage -> held (+47.5 [+41.0, +54.1];
    vintage difference +48.4 [+40.4, +56.5], one-sided Holm p 1.4e-13); memory in both -> failed, H2 "present" (+37.2 [+30.3, +44.1]);
    later on 2019-20 and both on 2015-16 -> held, H5 held, the cutoff credited; the shuffle rule moved no verdict; a missing answer file
    and answers out of order are refused.
12. Guard (rerun/budget_dec7.py, shared by rv37-rv39; on the cluster code/budget_dec7.py): self-test passes (the round cap, the 80 in all, a
    reservation counted for the other rounds, shrinking with the round's own later jobs and drawn on by its new job, the three release
    labels); on the real queue a new 0.5 GPU-hour rv39 job fits and 10.5 is refused (cap 10); the release rule gives RELEASE ALL at the
    expected price (5.9 GPU-hours) and NOT RELEASED FOR BUDGET BEFORE BATCH 1 at the 8B price (9.7, 1.8 for the other 180 of 2025-26).
13. Free space: about 170,700 GB free on the scratch file system; the 71 GB of weights are already in place.

**Other points for the third read (none changes a number; each needs a decision or a wording fix before the stamp).**
- G0-c's known answer: the registration says Mistral-7B's base pool grid comes "from the rv14m tree on Drive". That tree's copy
  (validation_nov3/final_rv14m/rerun/r8h1/results/mi/probe_grid__known_pool.json, MD5 3e95e186..., restored and checked) is the
  instruction-tuned model's: K 18.2% (macro mi.inst.raw). The base-model grid that reproduces K 7.3% and K' 4.9% is the committed
  rerun/r8h1/results/mi/probe_grid__known_pool.json (git blob 2882e529, made the base model's in commit 3617b5d), which the test used.
- G1 says the pilot answers test_unknown19 "three answer processes at once". There is one file; splitting it would change the sampled
  answers (one random stream per process), so the job answers it with one process; batches run three files at once. The pilot therefore
  measures training alone and answering alone.
- The saved Mistral-7B answers were made with four processes on the card; the reproduction job runs one.
- r18_s.t_based flags zero variance only when it is exactly zero; identical seeds over 380 matches give a standard error near 1e-15 points
  by floating-point rounding. rv39_s.py reads a standard error below 1e-9 points as "no variance" (never significant; negligible if the
  point is within +-5), which is the registered reading.
- Switches added beyond the registered list, each off by default: NO_QUANT (training change 8's registered bfloat16 fallback) in all three
  copies, GRAD_CKPT=0 (change 7's fallback) in the training copy; DROP25 (the registered drop of the other 180 of 2025-26) in the job;
  SUBMIT_DRY in the submission script (dry run only). The copies also print the class, dtype and rms_norm_eps they loaded.
- The guard's ledger (budget_dec7_ledger.json) does not exist yet; the owner's yes to batch 3 goes there as rv39_cap_12_5.
- Not yet done (gated or later steps, as registered): time-stamp, rv39 in the exclusion lists of analysis/hidden_names.py and
  analysis/rv9_s.py, backups of this round's dry-run outputs to Drive.

## Run log (revision 4 dry run)
Free dry run of revision 4, Mon Dec 7, 2026, about 8:50 to 9:33 am ET. CPU only: no GPU job was submitted, and this round's GPU-hours
used under the Dec 7 approval stay 0. No token, key or Drive login was used on the cluster. Code changed for the third read:
budget_rv39.py (new), rv39_job.sbatch, submit_rv39.sh, probe_rv39.py, eval_one_start_rv39.py, read_rv39.py, stub_rv39.py,
onestart_check_rv39.py, cpu_run_rv39.py, make_rv39_test15.py, pin_md5_rv39.py, dry_run_rv39.sh and analysis/rv39_s.py. Unchanged, with
the md5s above: train_adapter_rv39.py, the chat template, the other builders, the weight fetch, every data file and the shared
budget_dec7.py. The code was copied to the cluster folder with MD5 checked on both sides; earlier attempts' outputs were moved aside
(rv39/attempt2_dec7/ and rv39/attempt3_rev4_dec7/), nothing deleted.

**Attempts.** Attempt 3 (cluster job 14130473, 9:08 to 9:19 am ET): 131 OK, 2 BAD, both in new test steps, not in the round's code.
(1) The B2 release test asked for 8.0 GPU-hours with a 0.5 drop; on the empty queue that correctly fits 10 after the drop (9.78). It
now uses a 0.3 drop (10.4 and 10.03 of 10, not released; at 12.5 it would be released in full). (2) The failed-partial-output check
looked in a scenario whose stub stops before writing a partial file; it now looks in the out-of-order scenario, which writes one.
Attempt 4 (cluster job 14130519, 9:21 to 9:32 am ET, 10 min 40 s on 8 cores, sacct COMPLETED): 133 OK, none BAD, "DRY RUN (cluster
part) PASSES" (log md5 1ccc4a2356edd8d1c1ddd7771086c0d9). The laptop part was rehearsed on attempt 3's stub outputs (47 OK, none
BAD) and then run on attempt 4's (stub_outputs.tar.gz md5 3454352e53e7df52c72cee3d6b5a50f6): 47 OK, none BAD, "DRY RUN (laptop part)
PASSES".

**Item by item (what revision 4 touched; items 2-8, 10 and 13 passed again with revision 3's numbers).**
1. The 2015-16 builder, run again on the laptop (where the private raw files are) into a scratch folder: test_known19 and its
   names-hidden twin regenerated, 200 of 200 identical each; 380 finished matches in 2015-16; overlap with this round's four training
   files 0; overlap with the paper's 39 test files 0; 179 of the 200 in other rounds' training files
   (rerun/r13d/prompts/train_big_known_real.jsonl and rerun/r21/prompts/train_big_known_fake.jsonl), reported as known; the file
   written equals the registered one (07ed465069486b7933fd568a002e9848). Broken on purpose: a planted test file holding one 2015-16
   match makes the builder exit 3. On the cluster, the 20 data files the jobs read have their registered md5.
9. The stub job through every stage, with the new layout. G0's scenarios and broken cases as before. A T6 failure stops the probe
   job after its seven greedy files (exit 6, no padded grid); the same job run again reads T6 from its check file and stops again;
   run again with FB_GRID1=1, its grids run one row at a time (every record says 1), the greedy files are kept and its technical
   checks pass. A finished G0 job run again passes, reading T4 from the records; a half-finished one recomputes the three files moved
   aside (identical to the first run's) and passes; a planted record with 3 mismatches fails T4; a greedy file one row short fails
   ("gen file has 63 rows for 64 questions"). G1 trains its three adapters at once and answers with three identical processes
   (identical in the stub; reported); a finished G1 run again keeps its outputs; with FB_TRAIN1=1 the three train one after another
   ("3 one after another"). Batches 1-2 run in six analysis scenarios (pass, later, both, later_both15, placebo, absent) and with
   DROP25 (no test_rest25 file; twelve test_known25 files per vintage); batch 3 runs as two tasks. Every broken output is caught as
   before; a failed partial output is moved to failed/ with the job id. Every stub process call had exactly the registered program,
   settings and arguments; scenario later made 24 trainings and 102 answer processes (G1 6, batch 1 32, batch 2 64), DROP25 24 and
   78. The submission script refused batch 2 past the cap (12 GPU-hours, by the guard), batch 1 task 2, batch 3 without the owner's
   yes, batch 3 with the owner's yes on a test ledger but without G0's reading and the batch checks, a test ledger without SUBMIT_DRY,
   and a job script that is not the registered one; it printed a valid G0 submission. With their switches off, the training, answer
   and probe copies still give the originals' outputs byte for byte (the answer copy apart from its added n_new field).
11. On the laptop, as before: the G0 reader's known answers; Mistral-7B's pool contrast +13.16 [+4.25, +22.07]; the vintage difference
    -9.0526 [-15.4752, -2.6301] against an independent computation; the four scenarios' verdicts. New: the analysis pins its 17
    modules and the parser (a wrong pin or a wrong parser md5 is refused); placebo gives "failed in part" (H4 fails); absent gives
    "held" with H2 "absent", and the same answers with the leak flag raised give H2 "not detected"; DROP25 with --drop25 gives "held",
    and without --drop25 it is refused; G0 on the re-run scenario passes; G0 with grid modes that differ is not read (exit 6).
12. The guard. budget_dec7.py's self-test passes (the file is unchanged). budget_rv39.py's self-test passes. On the real queue a 0.5
    GPU-hour G0 job fits and 10.5 for batch 1 is refused. Prices at the 8B anchors: batch 1 3.337, batch 2 6.910, batches 1-2 10.247,
    drop 2.351, batch 3 answers 2.111 GPU-hours; at the expected rate: 2.029, 4.226, 6.255, drop 1.411, batch 3 answers 1.293. On the
    empty queue the release rule gives RELEASE ALL at the expected price and NOT RELEASED at the 8B price. On a test ledger the
    owner's yes is recorded and a second one refused; with it, batch 1 at 10.5 is refused, batch 3 at 12.4 fits, and the release rule
    stays at 10. Batch 3's conditions on an empty folder are not met. Broken on purpose (laptop): with its release rule or its stage
    cap made to follow the ledger, the wrapper's self-test fails.
14. Loading arguments, recorded before any weight is read. Without the fallback: training 4-bit NF4 with double quantization,
    bfloat16 compute and dtype bfloat16; answers and probe 4-bit with bfloat16 compute and no dtype. With NO_QUANT=1: training dtype
    bfloat16 and no quantization; answers and probe dtype bfloat16 and device_map {"": 0}. All six pass trust_remote_code and eager
    attention. The answer copy's earlier fallback, put back on purpose, fails the check. Grid rows: in all 1,640 probe questions of
    the nine G0 and G3 files, the 36 continuations have the same length and the prompt is an exact prefix of all 36.

**Not yet done** (later steps, as registered): rv39 in the exclusion lists of analysis/hidden_names.py and analysis/rv9_s.py before
any answer enters a tree; a Drive backup of this round's dry-run outputs; the owner's yes or no to batch 3, asked once with the other
rounds' asks. No fresh fourth read of the revision-4 changes was made before the stamp (the third read suggested one); the changes were
checked by this dry run, by the checks broken on purpose, and by the author's own read.
