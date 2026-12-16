#!/bin/bash
# VERSION a1 (Dec 8, 2026; notes/run_rv38_scoring_fix.md): make_pins_rv38.sh's list, unchanged files and their md5s kept, plus the a1 files.
# Writes rerun/rv38/PINNED_MD5_a1.txt (md5sum format, paths relative to the cluster workspace), which rv38_job_a1.sbatch and
# submit_rv38_a1.sh check. PINNED_MD5.txt itself is not changed (rv38_job.sbatch and the first pilot used it).
set -euo pipefail
cd "$(dirname "$0")"
{
for f in rv38_forms.py form_probs.py read_rv38.py stub_rv38.py rv38_job.sbatch submit_rv38.sh budget_rv38.py anchor_cards_rv38.tsv \
         make_rv38_data.py tokcheck_rv38.py cpu_real_rv38.py cpu_real_rv38.sbatch dry_run_rv38.sh power_rv38.py price_rv38.py backup_rv38.sh \
         form_probs_a1.py rv38_job_a1.sbatch submit_rv38_a1.sh stub_rv38_a1.py dry_run_rv38_a1.sh read_rv38_a1.py; do
    echo "$(md5 -q $f)  code/rv38/$f"
done
for f in eval_SR.jsonl eval_T.jsonl eval_W.jsonl train_SR.jsonl train_T.jsonl train_W.jsonl MD5SUMS manifest.json; do
    echo "$(md5 -q data/prompts_rv38/$f)  data/prompts_rv38/$f"
done
} > PINNED_MD5_a1.txt
wc -l < PINNED_MD5_a1.txt
