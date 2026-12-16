#!/bin/bash
# Round rv46: writes rerun/rv46/PINNED_MD5_rv46.txt (md5sum format, paths relative to the CLUSTER workspace), which rv46_job.sbatch and
# submit_rv46.sh check with md5sum -c. Run on the laptop from anywhere: bash rerun/rv46/make_pins_rv46.sh
# Laptop path -> cluster path: rerun/rv46/<f> -> code/rv46/<f>; rerun/rv46/data/prompts_rv46/<f> -> data/prompts_rv46/<f>;
# rerun/rv46/data/pilot_rv46/<f> -> data/pilot_rv46/<f>; rerun/rv38/data/prompts_rv38/{train,eval}_SR.jsonl -> data/prompts_rv38/;
# rv32's four test files (laptop copies in rerun/restore_dec7/rv38_analysis/data/prompts_rv32) -> data/prompts_rv32/; rerun/budget_dec7.py
# -> code/budget_dec7.py. The study code is not on the laptop: its md5s are the ones registered by rv38 (and rv26, rv27, rv32), which
# the cluster's copies must still have.
# Regenerate after every edit of a pinned file, and before the stamp (the registration lists the list's md5).
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"
OUT=rerun/rv46/PINNED_MD5_rv46.txt
{
for f in dc_rv46.py fm_models.py make_league_sft.py make_rv46_pilot_prompts.py make_rv46_data.py identity_rv46.py rv38_forms.py form_probs_a1.py \
         fp_mem_rv46.py rv46_job.sbatch submit_rv46.sh budget_rv46.py read_rv46.py stub_rv46.py backup_rv46.sh tokcheck_rv46.py cpu_real_rv46.py \
         cpu_rv46.sbatch dry_run_rv46.sh anchor_cards_rv46.tsv price_rv46.py power_rv46.py make_pins_rv46.sh laptop_tests_rv46.sh limitcheck_rv46.sbatch answers_cpu_rv46.py; do
    echo "$(md5 -q rerun/rv46/$f)  code/rv46/$f"
done
for f in $(cd rerun/rv46/data/prompts_rv46 && ls); do echo "$(md5 -q rerun/rv46/data/prompts_rv46/$f)  data/prompts_rv46/$f"; done
for f in $(cd rerun/rv46/data/pilot_rv46 && ls); do echo "$(md5 -q rerun/rv46/data/pilot_rv46/$f)  data/pilot_rv46/$f"; done
for f in train_SR.jsonl eval_SR.jsonl; do echo "$(md5 -q rerun/rv38/data/prompts_rv38/$f)  data/prompts_rv38/$f"; done
for f in test_all19 test_all19_mask test_all25 test_all25_mask; do
    echo "$(md5 -q rerun/restore_dec7/rv38_analysis/data/prompts_rv32/$f.jsonl)  data/prompts_rv32/$f.jsonl"
done
echo "$(md5 -q rerun/budget_dec7.py)  code/budget_dec7.py"
cat <<'EOF'
a0df64506cc6f1cc324b0ad097b87cf4  code/train_adapter.py
de9a3ae29ff893004ef8535d87f02ad9  code/eval_adapter.py
96bc1635ae11cada547e53e9a9930f3b  code/rv17/eval_one_start.py
f4b5ba5df4c84e3969b9768145348a2a  code/result_probs.py
fb35af387104aac286e8b29a8ec6d383  code/r9g_grid.py
EOF
} > $OUT
# the registered values of files that must not have changed since rv38 and the paper's builder
grep -q '^c944aa0a83fd9476c94d46bc81dd0ba1  code/rv46/form_probs_a1.py$' $OUT || { echo "form_probs_a1.py is not rv38's scorer"; exit 1; }
grep -q '^dd1d0a815e2a4426ad02d4803380c1e9  code/rv46/rv38_forms.py$' $OUT || { echo "rv38_forms.py is not rv38's"; exit 1; }
grep -q '^cfa01dd2c85060d0331a5962142a9f7d  code/rv46/make_league_sft.py$' $OUT || { echo "make_league_sft.py is not the paper's"; exit 1; }
grep -q '^15659889c0cb06c37c37859f09eccec0  code/rv46/fm_models.py$' $OUT || { echo "fm_models.py is not football-market's models.py"; exit 1; }
grep -q '^d47a47cc5426f024797e85148a68f34f  code/budget_dec7.py$' $OUT || { echo "budget_dec7.py is not the shared guard"; exit 1; }
grep -q '^e28e545be90351aea5335a58f98f540d  data/prompts_rv38/train_SR.jsonl$' $OUT || { echo "train_SR.jsonl is not round 11's"; exit 1; }
echo "$(wc -l < $OUT | tr -d ' ') files pinned in $OUT, md5 $(md5 -q $OUT)"
