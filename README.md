# Look-Ahead Bias from Pretraining Memory in Fine-Tuned LLM Forecasters: A Football Case Study

Code, pre-registrations and summary results for the paper by Zanwen Fu (Duke University), presented at the FinFM workshop
at AAAI-27.

The paper asks when a language model's memory of past events inflates the backtest of a forecaster fine-tuned from it,
and how a practitioner can detect and remove that memory. Most experiments use football matches; some use US firms'
earnings per share and US inflation.

Each experiment is called a round, and its label (rv37, rv38, ...) appears in the file names. Before a round ran, we wrote
down its predictions, tests and reading rules in a registration. From round rv26 on, each registration also has an
OpenTimestamps proof, which shows that the text existed at the stamped time.

## What is here

| Folder | Contents |
|---|---|
| `notes/` | The registrations (`predictions_*.md`), three amendments (`amendment_*.md`) and three dated notes that belong to them (`rv34_no_penalty.md`, `rv35_b1_pool_contrast.md`, `rv41_secondpass_dec9.md`); their OpenTimestamps proofs (`.ots`, `.ots.bak`); and the stamp log `stamps_dec7.md`, which records each stamp's time and hashes. |
| `notes/stamped_versions/` | The exact stamped text of six registrations that were edited after their stamp (see below). |
| `analysis/` | The analysis scripts (`*.py`) and their summary outputs (`*.json`). Most scripts are named after their round, for example `rv42_s.py`. |
| `rerun/rv37/` ... `rerun/rv50/` | The code of each round from rv37 on: data builders, Slurm job scripts, dry runs, readers and GPU-hour guards. The `PINNED_MD5` lists give the md5 of every file a registration fixed. Folders named `superseded*` or `unused_drafts*` keep retired versions. |
| `rerun/code/`, `rerun/budget_dec7.py` | Shared scripts that these rounds call: training, evaluation, probes, prompt builders and the shared GPU-hour guard. |
| `rerun/rv45/data/bls_raw/`, `rerun/rv47/data/bls_raw_extra/` | The US CPI-U monthly index as downloaded from the BLS Public Data API, with a README for each download. |
| `rerun/external/international_results/` | Results of men's international football matches, used for an Elo baseline. |

The scripts read model answers and match data that are not in this repository (see "Not included"), and the cluster
scripts use the paths of the machines they ran on. They do not run as they are. We publish them so that every registered
rule and every computation can be read and checked.

## Checking a registration's time stamp

Install the OpenTimestamps client (`pip install opentimestamps-client`) and run, for example:

    ots verify notes/predictions_rv42_names_hidden.md.ots

The client hashes the registration next to the proof and checks the proof's Bitcoin attestation; its documentation says
what Bitcoin access it needs. `ots info <proof>` prints the file hash and the Bitcoin blocks that hold it.

- 29 files have a proof: the registrations of rv26 to rv50, the three amendments and the three dated notes. 18 of them also
  have an `.ots.bak` file, the same proof before its Bitcoin attestation was added. Both commit to the same file hash.
- Six files were edited after their stamp, when run records and results were added: `predictions_rv28_family_unlock.md`,
  `predictions_rv32_result_only.md`, `predictions_rv33_reasoning_first.md`, `predictions_rv36_result_only_small.md`,
  `rv34_no_penalty.md` and `rv35_b1_pool_contrast.md`. Their proofs match the stamped text in `notes/stamped_versions/`.
  Check one with `ots verify -f notes/stamped_versions/rv34_no_penalty.md notes/rv34_no_penalty.md.ots`.
- The registrations before rv26 (October and November 2026) have no proof.

## How the rounds map to the paper

| Topic in the paper | Registrations in `notes/` | Round code in `rerun/` |
|---|---|---|
| The main design: forecasters fine-tuned on well-known or barely known matches, with real or fake scores, tested before and after each model's training cutoff, with club names shown or hidden; its controls and the checks asked for before submission (Results, "When memory inflates the backtest"; appendix "Main results in full" and "The registered tests") | `predictions_mistral`, `predictions_round6` to `predictions_rv25` | not included (earlier code) |
| Replications: a held-out season, a placebo season, models outside the main design, and the other 180 matches of each test season (appendix "Replications of the main results") | `rv26`, `rv27`, `rv28`, `rv30` | not included (earlier code) |
| Answers decoded again without the repetition penalty (Setup, "Decoding"; appendix "The registered tests") | `rv34_no_penalty`, `rv35_b1_pool_contrast` | not included (earlier code) |
| Planted memory: matches whose results we taught the model ourselves (appendix "Checks of the names gain") | `rv14_planted`, `rv29`, `rv29b`, `rv31` | not included (earlier code) |
| Which part of the answer carries memory (Results, "Where memory shows in the answer"; appendix "Which outputs carry recall") | `rv32`, `rv33`, `rv36`, `rv37` and its amendment, `rv38` and its amendment | `rv37`, `rv38` |
| Detecting memory with a base-model probe, and dropping the matches it flags (Results, "Detecting memory") | `rv37`, `rv41` and `rv41_secondpass_dec9` | `rv37`; rv41 ran on a laptop, so its code is `analysis/rv41_s.py` |
| Removing memory by hiding the club names, and whether a base model can name the hidden clubs (Results, "Removing memory") | `rv42`, `rv43`, `rv44` | `rv42`, `rv43`, `rv44` |
| Removing memory with point-in-time models (appendix "Point-in-time models") | `rv39` | `rv39` |
| Memory of firms' earnings per share and of US inflation (appendix "Memory of firms' earnings per share" and "Memory of monthly US inflation") | `rv40`, `rv45` | `rv40`, `rv45` |
| Forecasters with skill: a football forecaster given a statistical forecast, and fine-tuned inflation forecasters (Results, "Forecasters without skill"; appendix "A forecaster given a statistical forecast" and "A fine-tuned inflation forecaster") | `rv46`, `rv48`, `rv47` and its amendment, `rv50` | `rv46`, `rv48`, `rv47`, `rv50` |

Section names follow the camera-ready version of the paper. Round rv49 was designed but not run.

## Data

- **Football matches.** Fixtures, results and standings were retrieved through API-Football
  (https://www.api-football.com) for the leagues and seasons named in each registration. Closing odds and results of the
  Premier League 2019-20 and 2025-26 seasons come from football-data.co.uk (https://www.football-data.co.uk). These files,
  the prompts built from them and the models' answers to those prompts are not in this repository. To rebuild them,
  retrieve the same leagues and seasons from these sources.
- **US inflation.** The CPI-U index (series CUUR0000SA0) from the BLS Public Data API, public domain. The raw downloads are
  included; the inflation prompts can be rebuilt from them with the builders in `rerun/rv45`, `rerun/rv47` and `rerun/rv50`.
- **Earnings per share.** SEC EDGAR filings, fetched by `rerun/rv40/code/rv40/build_rv40_data.py`, and the S&P 500
  membership file of the public repository fja05680/sp500 (commit a2430f2). SEC asks every client to send its own contact
  address, so the HTTP helper the builder imports is not included; write your own.
- **International football results.** The martj42/international_results dataset (CC0 1.0; the commit is in `COMMIT`,
  the licence in `LICENSE`).
- **NFL games** (one early round): nflverse-data, `schedules/games.csv`.
- **Models.** Open instruction-tuned models from the Hugging Face Hub; the registrations name each model and its revision.

## Licence

The code is released under the MIT licence (`LICENSE`). The registrations, the stamp log and this README are released under
CC BY 4.0 (`LICENSE-docs`). The BLS data are in the public domain, and the international results data keep their CC0 licence.

## Not included

Nothing that is git-ignored in the private working repository is included. Counts are numbers of files.

| What | Files |
|---|---|
| Model answer files and round outputs (copies restored for analysis) | 12,035 |
| Folders of the rounds before rv37 under `rerun/` (answers, results, prompts and code) | 6,522 |
| Logs (job output files, log folders, build and test logs) | 2,233 |
| Raw match data from API-Football and football-data.co.uk, and per-match forecasts built from them | 772 |
| Prompts and prompt-building data of rounds rv37 to rv50 | 368 |
| Older material kept in an archive | 158 |
| Internal notes: reviews, run logs, results notes, designs | 156 |
| Paper drafts and paper sources, with the bibliography | 156 |
| Python caches | 146 |
| Shared scripts in `rerun/code/` that rounds rv37 to rv50 do not call | 121 |
| Data builds, dry-run outputs, restore lists and superseded data of rounds rv37 to rv50 | 120 |
| Other build files (LaTeX auxiliary files and similar) | 73 |
| Analysis files that are not top-level `*.py` or `*.json` (R scripts, text outputs, subfolders) | 66 |
| Backup and restore scripts of rounds rv37 to rv50 (they copy outputs between the cluster and private storage) | 13 |
| Analysis outputs with per-match or per-item rows: `elo_baseline.json`, `r12_s.json`, `rv12_s.json`, `r9_x_nfl.json`, `rv14p_s.json`, `rv31_s.json`, `rv37_s.json`, `rv40_s.json` | 8 |
| Non-code files in the round code folders (READMEs, JSON configs, superseded drafts) | 8 |
| Cluster and coordination tools | 6 |
| A copy of finance data | 5 |
| Venue research notes | 5 |
| Status and planning documents | 4 |
| The SEC HTTP helper `rerun/rv40/code/rv40/sec_http_rv40.py` (holds a personal contact address) | 1 |
| Repository settings (`.gitignore`) | 1 |
