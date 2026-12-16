#!/bin/bash
# VERSION a2 (Dec 8, 2026; notes/amendment_rv38_scoring_dec8.md): writes rerun/rv38/PINNED_MD5_a2.txt (md5sum format, paths relative to
# the cluster workspace), which rv38_job_a2.sbatch, submit_rv38_a2.sh and larith_rv38_a2.sbatch check. The files in use after the
# amendment: the registered files still used (unchanged), the amendment's scorer form_probs_a1.py (unchanged since the confirmation),
# and the a2 files. The retired rv38_job.sbatch, submit_rv38.sh, rv38_job_a1.sbatch and submit_rv38_a1.sh are not listed (they were moved
# to code/rv38/retired_20261208 and refuse to run); nor are the superseded read_rv38_a1.py, stub_rv38.py, stub_rv38_a1.py, dry_run_rv38.sh,
# dry_run_rv38_a1.sh and make_pins_rv38_a1.sh (kept in place, unused). PINNED_MD5.txt and PINNED_MD5_a1.txt are not changed.
set -euo pipefail
cd "$(dirname "$0")"
{
for f in rv38_forms.py form_probs.py read_rv38.py budget_rv38.py anchor_cards_rv38.tsv make_rv38_data.py tokcheck_rv38.py cpu_real_rv38.py \
         cpu_real_rv38.sbatch power_rv38.py price_rv38.py backup_rv38.sh form_probs_a1.py \
         rv38_job_a2.sbatch submit_rv38_a2.sh read_rv38_a2.py stub_rv38_a2.py dry_run_rv38_a2.sh budget_rv38_a2.py larith_rv38_a2.py \
         larith_rv38_a2.sbatch larith_read_rv38_a2.py f32check_rv38_a2.py price_a2_rv38.py power_cut_rv38_a2.py make_pins_rv38_a2.sh; do
    echo "$(md5 -q $f)  code/rv38/$f"
done
for f in eval_SR.jsonl eval_T.jsonl eval_W.jsonl train_SR.jsonl train_T.jsonl train_W.jsonl MD5SUMS manifest.json; do
    echo "$(md5 -q data/prompts_rv38/$f)  data/prompts_rv38/$f"
done
} > PINNED_MD5_a2.txt
wc -l < PINNED_MD5_a2.txt
