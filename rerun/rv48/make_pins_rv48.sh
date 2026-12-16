#!/bin/bash
# Round rv48: writes rerun/rv48/PINNED_MD5_rv48.txt (md5sum format, paths relative to the CLUSTER workspace), which rv48_job.sbatch and
# submit_rv48.sh check with md5sum -c. A copy of rerun/rv46/make_pins_rv46.sh (md5 0c094fbbeeea9928b1e3d33c5523eb6b) with rv48's files.
# Laptop path -> cluster path: rerun/rv48/<f> -> code/rv48/<f>; rerun/rv48/data/prompts_rv48/<f> -> data/prompts_rv48/<f>;
# rerun/rv46/data/prompts_rv46/<f> -> data/prompts_rv46/<f> (rv46's tests, evaluation file and side file, unchanged and already on the
# cluster); rerun/rv38/data/prompts_rv38/train_SR.jsonl -> data/prompts_rv38/; rerun/r7f2/prompts/train_known_real.jsonl ->
# data/prompts_r7f2/; rerun/budget_dec7.py -> code/budget_dec7.py. The study code is not on the laptop: its md5s are rv38's registered
# ones (as in rv46's list), which the cluster's copies must still have.
# Regenerate after every edit of a pinned file, and before the stamp (the registration lists the list's md5).
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"
OUT=rerun/rv48/PINNED_MD5_rv48.txt
{
for f in make_rv48_data.py identity_rv48.py swap_rv48.py rv48_job.sbatch submit_rv48.sh budget_rv48.py read_rv48.py price_rv48.py tokcheck_rv48.py \
         cpu_rv48.sbatch dry_run_rv48.sh backup_rv48.sh make_pins_rv48.sh laptop_tests_rv48.sh \
         dc_rv46.py fm_models.py make_rv46_data.py make_rv38_data.py rv38_forms.py form_probs_a1.py fp_mem_rv46.py read_rv46.py stub_rv46.py \
         tokcheck_rv46.py budget_rv46.py anchor_cards_rv46.tsv; do
    echo "$(md5 -q rerun/rv48/$f)  code/rv48/$f"
done
for f in $(cd rerun/rv48/data/prompts_rv48 && ls); do echo "$(md5 -q rerun/rv48/data/prompts_rv48/$f)  data/prompts_rv48/$f"; done
for f in $(cd rerun/rv46/data/prompts_rv46 && ls); do echo "$(md5 -q rerun/rv46/data/prompts_rv46/$f)  data/prompts_rv46/$f"; done
echo "$(md5 -q rerun/rv38/data/prompts_rv38/train_SR.jsonl)  data/prompts_rv38/train_SR.jsonl"
echo "$(md5 -q rerun/r7f2/prompts/train_known_real.jsonl)  data/prompts_r7f2/train_known_real.jsonl"
echo "$(md5 -q rerun/budget_dec7.py)  code/budget_dec7.py"
cat <<'P'
a0df64506cc6f1cc324b0ad097b87cf4  code/train_adapter.py
de9a3ae29ff893004ef8535d87f02ad9  code/eval_adapter.py
96bc1635ae11cada547e53e9a9930f3b  code/rv17/eval_one_start.py
f4b5ba5df4c84e3969b9768145348a2a  code/result_probs.py
fb35af387104aac286e8b29a8ec6d383  code/r9g_grid.py
P
} > $OUT
# the registered values of files that must not have changed since rv46, rv38 and the shared guard
for want in "c944aa0a83fd9476c94d46bc81dd0ba1  code/rv48/form_probs_a1.py" "dd1d0a815e2a4426ad02d4803380c1e9  code/rv48/rv38_forms.py" \
            "15659889c0cb06c37c37859f09eccec0  code/rv48/fm_models.py" "12df902ad3f56c18ca3ba51bb430e8ed  code/rv48/dc_rv46.py" \
            "80376531f57f2b5479eb5b9cb049929e  code/rv48/read_rv46.py" "36d93d7f829739225ef4c3ff17ff022e  code/rv48/budget_rv46.py" \
            "20ea77be0445bdd2d54e752614613c68  code/rv48/make_rv46_data.py" "2ef76cc4830b49520c12248bef12da0d  code/rv48/make_rv38_data.py" \
            "d47a47cc5426f024797e85148a68f34f  code/budget_dec7.py" "e28e545be90351aea5335a58f98f540d  data/prompts_rv38/train_SR.jsonl" \
            "bb852069cb37348b9146d4e68f5bf36e  data/prompts_rv46/MD5SUMS" "fc128c5138c6fd294da70f90d5248e24  data/prompts_r7f2/train_known_real.jsonl"; do
    grep -qx "$want" $OUT || { echo "not the registered file: $want"; exit 1; }
done
echo "$(wc -l < $OUT | tr -d ' ') files pinned in $OUT, md5 $(md5 -q $OUT)"
