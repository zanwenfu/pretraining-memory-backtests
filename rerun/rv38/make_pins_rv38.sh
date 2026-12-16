#!/bin/bash
# Writes rerun/rv38/PINNED_MD5.txt (md5sum format, paths relative to the cluster workspace) from the repo copies: every new rv38 code
# and data file the jobs, the submit script or the dry run use. The job and submit_rv38.sh refuse unless every listed file matches.
set -euo pipefail
cd "$(dirname "$0")"
{
for f in rv38_forms.py form_probs.py read_rv38.py stub_rv38.py rv38_job.sbatch submit_rv38.sh budget_rv38.py anchor_cards_rv38.tsv \
         make_rv38_data.py tokcheck_rv38.py cpu_real_rv38.py cpu_real_rv38.sbatch dry_run_rv38.sh power_rv38.py price_rv38.py backup_rv38.sh; do
    echo "$(md5 -q $f)  code/rv38/$f"
done
for f in eval_SR.jsonl eval_T.jsonl eval_W.jsonl train_SR.jsonl train_T.jsonl train_W.jsonl MD5SUMS manifest.json; do
    echo "$(md5 -q data/prompts_rv38/$f)  data/prompts_rv38/$f"
done
} > PINNED_MD5.txt
wc -l < PINNED_MD5.txt
