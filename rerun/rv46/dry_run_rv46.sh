#!/bin/bash
# Round rv46's free dry run of the job and submit scripts with stand-in models (notes/predictions_rv46_skill_forecaster.md, Free dry run,
# step 4): rv46_job.sbatch itself, unchanged, through every task of the pilot, the three batches and the no-line stage, with every model
# call sent to stub_rv46.py; then read_rv46.py on the files the job wrote (pilot, b1, b2, b3), its re-price, the guard's release, and
# submit_rv46.sh in DRY mode for every stage; then every refusal and every broken output, each of which must be caught.
#   bash rerun/rv46/dry_run_rv46.sh             on the laptop (bash 3.2; stand-in study code files; python3 -I -B under nice)
#   bash code/rv46/dry_run_rv46.sh --cluster    on the cluster, as a CPU job (pr-rv46stub-dryrun): the real study code copied in
# Everything happens in a fresh temporary tree; no real output, log or limit file is touched. Exit 0 only if every check passes.
# Draft 2 (second review): the memory-fallback file holds o7i from the pilot on (M5); the retry drill (B2): a task killed after its rows
# and a task whose 2025-26 answer process dies, each retried on its kept files, a retry under the retry file's limit, a second retry
# refused, a retry line for a task that never started refused, and submit_rv46.sh retry in DRY mode. Scratch under RV46_SCRATCH.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CLUSTER=; [ "${1:-}" = --cluster ] && CLUSTER=1
if [ -n "$CLUSTER" ]; then
    W0=/usr/project/xtmp/zf93/parser-rescue-dec7; SRC=$W0/code/rv46; D46=$W0/data/prompts_rv46; DP=$W0/data/pilot_rv46
    D38=$W0/data/prompts_rv38; D32=$W0/data/prompts_rv32; RP30=$W0/data/prompts_rv30/test_rest19.jsonl; RP7=$W0/data/prompts_r7f2/test_known19.jsonl
    GUARD0=$W0/code/budget_dec7.py; PYABS="$W0/anvenv/bin/python -B"; TMPB=$W0/dryrun_rv46/tmp
else
    R=$(cd "$HERE/../.." && pwd); SRC=$R/rerun/rv46; D46=$SRC/data/prompts_rv46; DP=$SRC/data/pilot_rv46; D38=$R/rerun/rv38/data/prompts_rv38
    D32=$R/rerun/restore_dec7/rv38_analysis/data/prompts_rv32; RP30=$R/rerun/restore_dec7/rerun/rv30/prompts/test_rest19.jsonl
    RP7=$R/rerun/r7f2/prompts/test_known19.jsonl; GUARD0=$R/rerun/budget_dec7.py; PYABS="nice -n 10 $(command -v python3) -I -B"; TMPB=${RV46_SCRATCH:-/tmp}
fi
mkdir -p $TMPB
T=$(mktemp -d $TMPB/rv46_dry.XXXXXX); trap 'rm -rf "$T"' EXIT
w=$T/w
FAILS=0; NCHK=0
ok() { NCHK=$((NCHK + 1)); echo "PASS $*"; }
no() { NCHK=$((NCHK + 1)); FAILS=$((FAILS + 1)); echo "FAIL $*"; }
mk_tree() {
    rm -rf $w; mkdir -p $w/code/rv46 $w/code/rv17 $w/data $w/logs/rv46 $T/home
    cp -p $SRC/*.py $SRC/*.sh $SRC/*.sbatch $SRC/*.tsv $w/code/rv46/
    cp -p $GUARD0 $w/code/budget_dec7.py
    cp -rp $D46 $w/data/prompts_rv46; cp -rp $DP $w/data/pilot_rv46
    mkdir -p $w/data/prompts_rv38 $w/data/prompts_rv32 $w/data/prompts_rv30 $w/data/prompts_r7f2
    cp -p $D38/train_SR.jsonl $D38/eval_SR.jsonl $w/data/prompts_rv38/
    for t in test_all19 test_all19_mask test_all25 test_all25_mask; do cp -p $D32/$t.jsonl $w/data/prompts_rv32/; done
    cp -p $RP30 $w/data/prompts_rv30/; cp -p $RP7 $w/data/prompts_r7f2/
    if [ -n "$CLUSTER" ]; then
        for f in train_adapter.py eval_adapter.py result_probs.py r9g_grid.py; do cp -p $W0/code/$f $w/code/; done
        cp -p $W0/code/rv17/eval_one_start.py $w/code/rv17/
    else
        for f in train_adapter.py eval_adapter.py result_probs.py r9g_grid.py rv17/eval_one_start.py; do printf '# stand-in for code/%s (laptop dry run)\n' $f > $w/code/$f; done
    fi
    # the reproduction anchors' adapters and references (stand-ins made by the stand-in answer code, so the reproduction is 8 of 8)
    for row in "l3i runs_r10s/l3i/known_real_s45 results_rv30/l3i/known_real_s45__test_rest19.json data/prompts_rv30/test_rest19.jsonl one_start Meta-Llama-3-8B-Instruct meta-llama/Meta-Llama-3-8B-Instruct" \
               "q7i runs_r8h1/q7i/known_real_s42 results_rv30/q7i/known_real_s42__test_rest19.json data/prompts_rv30/test_rest19.jsonl original Qwen Qwen/Qwen2.5-7B-Instruct" \
               "o7i runs_r22/o7i/known_real_s42 results_rv30/o7i/known_real_s42__test_rest19.json data/prompts_rv30/test_rest19.jsonl original OLMo allenai/OLMo-2-1124-7B-Instruct" \
               "mn runs_rv22/mn/known_real_s42 results_rv22/mn/one_start/known_real_s42__test_known19.json data/prompts_r7f2/test_known19.jsonl one_start Nemo mistralai/Mistral-Nemo-Instruct-2407"; do
        set -- $row
        mkdir -p $w/$2 $(dirname $w/$3)
        printf 'stand-in adapter %s\n' $1 > $w/$2/adapter_model.safetensors
        (cd $w && $PYABS code/rv46/stub_rv46.py eval_adapter.py --mode qlora --adapter $2 --prompts $4 --out $3 --limit 8 > /dev/null)
        case $1 in mn) set_="MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16" ;; o7i) set_="COMPUTE_DTYPE=bfloat16" ;; *) set_="" ;; esac
        printf 'card\ta5000\nkind\t%s\nadapter\t%s\nadapter_md5\t%s\nsettings\tBASE_MODEL=%s%s\n' $5 $2 "$(md5sum < $w/$2/adapter_model.safetensors | cut -c1-32)" $7 "${set_:+ $set_}" > $w/$3.meta
    done
    # rv38's SR seed-42 adapters and stored rows of l3i and mn (stand-ins), for the scorer and training anchors and the signal-use gate
    for tag in l3i mn; do
        (cd $w && STUB_TAG=$tag $PYABS code/rv46/stub_rv46.py train_adapter.py --train data/prompts_rv38/train_SR.jsonl --eval data/prompts_rv38/eval_SR.jsonl \
            --out runs_rv38/$tag/SR_s42 --seed 42 > /dev/null)
        mkdir -p $w/results_rv38/$tag/probs
        (cd $w && STUB_SCENARIO=ok $PYABS code/rv46/stub_rv46.py form_probs_a1.py --form SR --adapter runs_rv38/$tag/SR_s42 --out-dir results_rv38/$tag/probs \
            --name SR_s42 --prompts data/prompts_rv32/test_all19.jsonl data/prompts_rv32/test_all19_mask.jsonl data/prompts_rv32/test_all25.jsonl \
            data/prompts_rv32/test_all25_mask.jsonl > /dev/null)
    done
    (cd $w && find code data -type f ! -name '*.pyc' | sort | xargs md5sum > pins.txt)
}
JN=1000
job() {  # scenario stage task tag limit [extra env ...]: runs the job; its log goes to logs/rv46 under the job name submit_rv46.sh uses
    local sc=$1 st=$2 task=$3 tag=$4 tl=$5; shift 5
    local name=pr-rv46-$st-$tag; [ $task = scoreanchor ] || [ $task = trainanchor ] && name=$name-$task
    JN=$((JN + 1)); LAST=$w/logs/rv46/$name-$JN.out
    env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin HOME=$T/home TMPDIR=$T STUB=$sc STUB_W=$w "STUB_PY=$PYABS" "STUB_GPU=NVIDIA RTX A5000" STUB_TL=$tl \
        STUB_LOGS=$w/logs/rv46 STUB_PINS=$w/pins.txt STUB_SMI=$w/smi_$tag.txt TAG=$tag STAGE=$st TASK=$task EXPECT_GPU=a5000 "$@" \
        bash $w/code/rv46/rv46_job.sbatch > $LAST 2>&1
    return $?
}
expect_done() {  # label: the last job ended with RV46 DONE and exit 0
    if [ "$RC" = 0 ] && grep -q '^RV46 DONE' $LAST; then ok "$1"; else no "$1: exit $RC; $(tail -3 $LAST | tr '\n' ' ' | cut -c1-300)"; fi
}
expect_refused() {  # label pattern
    if [ "$RC" = 2 ] && grep -q "RV46 REFUSED: .*$2" $LAST; then ok "refused: $1 ($(grep -m1 'RV46 REFUSED' $LAST | cut -c1-120))"
    else no "not refused as it should: $1: exit $RC; $(tail -2 $LAST | tr '\n' ' ' | cut -c1-300)"; fi
}
expect_failed() {  # label pattern
    if [ "$RC" != 0 ] && grep -q -- "$2" $LAST && ! grep -q '^RV46 DONE' $LAST; then ok "caught: $1 ($(grep -m1 -- "$2" $LAST | cut -c1-110))"
    else no "not caught: $1: exit $RC; $(tail -3 $LAST | tr '\n' ' ' | cut -c1-300)"; fi
}
reader() { (cd $w && $PYABS code/rv46/read_rv46.py "$@") > $T/reader.out 2>&1; }

mk_tree
printf 'x, 12000 MiB\nx, 12400 MiB\n' > $w/smi_l3i.txt; printf 'x, 17700 MiB\n' > $w/smi_mn.txt; printf 'x, 12000 MiB\n' > $w/smi_q7i.txt
printf 'x, 22000 MiB\nx, 23180 MiB\n' > $w/smi_o7i.txt
echo o7i > $w/logs/rv46/memfix_rv46.txt  # registered before the pilot (review 2 M5)
# ---- 1. the pilot: 7 tasks ----
for spec in "train l3i 0:50:00" "train mn 1:00:00" "train q7i 0:45:00" "train o7i 0:45:00" "scoreanchor l3i 0:25:00" "scoreanchor mn 0:30:00" "trainanchor l3i 0:25:00"; do
    set -- $spec; job ok pilot $1 $2 $3; RC=$?; expect_done "pilot $1 $2"
done
grep -q "REPRODUCE same raw output on 8 of 8" $w/logs/rv46/pr-rv46-pilot-mn-*.out && ok "pilot: mn's 8-answer reproduction 8 of 8" || no "pilot: reproduction"
grep -q "SCORER code/rv46/fp_mem_rv46.py" $w/logs/rv46/pr-rv46-pilot-o7i-*.out && grep -q "^code	code/rv46/fp_mem_rv46.py" $w/results_rv46_stub/ok_pilot/o7i/probs/SR_s42__head40_test_all19_dc.json.meta \
    && ok "pilot: o7i is scored through the memory fallback from the pilot on, and its records say so" || no "pilot: memory fallback at the pilot"
grep -q "SCORER ANCHOR exact" $w/logs/rv46/pr-rv46-pilot-l3i-scoreanchor-*.out && ok "pilot: the scorer anchor reads exact on stand-ins" || no "pilot: scorer anchor"
grep -q "TRAINING ANCHOR PASS" $w/logs/rv46/pr-rv46-pilot-l3i-trainanchor-*.out && ok "pilot: the training anchor passes on stand-ins" || no "pilot: training anchor"
grep -q "data/prompts_rv46/test_pilot_dc.jsonl" $w/results_rv46_stub/ok_pilot/mn/probs/SR_s42__test_pilot_dc.json.meta && \
    [ ! -e $w/results_rv46_stub/ok_pilot/q7i/probs/SR_s42__test_pilot_dc.json ] && ok "pilot: the knowing models score the 260 pilot matches, the controls do not" || no "pilot: pilot set"
reader pilot --w $w --root results_rv46_stub/ok_pilot --runs runs_rv46_stub/ok_pilot --out $T/pilot.json
if grep -q "READER pilot: 0 fault(s)" $T/reader.out; then ok "reader: the pilot read on the job's own files has 0 faults ($(grep -m2 '^PILOT l3i\|^PILOT mn' $T/reader.out | tr '\n' ' ' | cut -c1-200))"
else no "reader pilot: $(grep -E 'FAULT|REFUSED' $T/reader.out | head -5 | tr '\n' ' ' | cut -c1-400)"; fi
# ---- 2. re-price and the release before batch 1 ----
reader reprice --w $w --stage pilot --limits-out $w/logs/rv46/limits_rv46.tsv --prices-out $T/prices_b1.tsv
[ $(grep -c '^b1 ' $w/logs/rv46/limits_rv46.tsv) = 4 ] && [ $(wc -l < $T/prices_b1.tsv) = 12 ] && ok "re-price after the pilot: 4 batch-1 limits, 12 prices (b1-b3)" || no "re-price pilot: $(cat $T/reader.out | tail -3)"
mkdir -p $T/bin
printf '#!/bin/bash\necho "1|pr-rv46-pilot-l3i|COMPLETED|1500|cpu=8,gres/gpu=1|2026-12-14T02:00:00"\necho "2|fin-rv47-pilot|COMPLETED|72000|gres/gpu=1|2026-12-14T02:00:00"\n' > $T/bin/sacct
printf '#!/bin/bash\nexit 0\n' > $T/bin/squeue; chmod +x $T/bin/sacct $T/bin/squeue
(cd $w && PATH=$T/bin:$PATH $PYABS code/rv46/budget_rv46.py --release $T/prices_b1.tsv) > $T/rel.out 2>&1 && grep -q "RELEASE ALL" $T/rel.out \
    && ok "release before batch 1 on the stand-in prices: $(tail -1 $T/rel.out | cut -c1-120)" || no "release: $(cat $T/rel.out)"
# ---- 3. submit_rv46.sh, DRY, every stage ----
sub() { (cd $w && env PATH=$T/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME=$T/home DRY=1 DRY_W=$w "DRY_PY=$PYABS" bash code/rv46/submit_rv46.sh "$@") > $T/sub.out 2>&1; }
cp -p $w/pins.txt $w/pins_stub.txt
(cd $w && cp pins.txt code/rv46/PINNED_MD5_rv46.txt)  # the submit script checks code/rv46/PINNED_MD5_rv46.txt (the stand-in tree's list)
sub pilot; [ $? = 0 ] && [ $(grep -c '^DRY: sbatch' $T/sub.out) = 7 ] && grep -q -- '-J pr-rv46-pilot-mn -p compsci-gpu --gres=gpu:a5000:1 -t 1:00:00' $T/sub.out \
    && grep -q -- '-J pr-rv46-pilot-l3i-trainanchor' $T/sub.out && ok "submit pilot (DRY): 7 jobs at the registered limits, guard FITS" || no "submit pilot: $(tail -4 $T/sub.out)"
sub b1; grep -q "REFUSED: b1 is not released" $T/sub.out && ok "submit b1 refused before its release line" || no "submit b1 without release: $(tail -2 $T/sub.out)"
echo b1 > $w/logs/rv46/released_rv46.txt
sub b1; grep -q "REFUSED: no backup of pilot" $T/sub.out && ok "submit b1 refused without the pilot's backup line" || no "submit b1 without backup: $(tail -2 $T/sub.out)"
printf '1\tpilot\tx.tar.gz\tmd5\tpaths\n' > $w/logs/rv46/backups_rv46.tsv
sub b1; grep -q "REFUSED: batch 1 needs copy-pilot first" $T/sub.out && ok "submit b1 refused before the pilot adapters are copied" || no "submit b1 before copy: $(tail -2 $T/sub.out)"
for tag in l3i mn q7i o7i; do mkdir -p $w/runs_rv46/$tag; cp -rp $w/runs_rv46_stub/ok_pilot/$tag/SR_s42 $w/runs_rv46/$tag/SR_s42; done
sub b1; [ $? = 0 ] && [ $(grep -c '^DRY: sbatch' $T/sub.out) = 4 ] && grep -q "$(grep '^b1 mn' $w/logs/rv46/limits_rv46.tsv | cut -d' ' -f3)" $T/sub.out \
    && ok "submit b1 (DRY): 4 jobs at the restated limits" || no "submit b1: $(tail -3 $T/sub.out)"
echo "b1 o7i" > $w/logs/rv46/cut_rv46.txt
sub b1; [ $(grep -c '^DRY: sbatch' $T/sub.out) = 3 ] && grep -q "cut: b1 o7i" $T/sub.out && ok "submit b1 leaves a cut task out" || no "submit cut: $(tail -3 $T/sub.out)"
rm -f $w/logs/rv46/cut_rv46.txt
printf '2026-12-14 03:00:00\t555\tl3i\tb1\ttrain\t1:00:00\n' > $w/logs/rv46/jobs_rv46.tsv
sub b1; grep -q "REFUSED: b1 was already submitted" $T/sub.out && ok "submit b1 refused a second time" || no "submit twice: $(tail -2 $T/sub.out)"
rm -f $w/logs/rv46/jobs_rv46.tsv
printf 'x' >> $w/code/rv46/read_rv46.py
sub b1; grep -q "REFUSED: a pinned file differs" $T/sub.out && ok "submit refused with a changed pinned file" || no "submit changed file: $(tail -2 $T/sub.out)"
cp -p $SRC/read_rv46.py $w/code/rv46/read_rv46.py
printf '#!/bin/bash\necho "1|pr-rv43-x|COMPLETED|70000|gres/gpu=1|2026-12-14T02:00:00"\n' > $T/bin/sacct
sub b1; [ $? = 0 ] && grep -q "FITS" $T/sub.out && ok "submit b1 fits when another football round used 19.4 GPU-hours (rv46's cap counts rv46 only)" || no "submit guard others: $(tail -2 $T/sub.out)"
printf '#!/bin/bash\necho "1|pr-rv46-pilot-x|COMPLETED|70000|gres/gpu=1|2026-12-14T02:00:00"\n' > $T/bin/sacct
sub b1; grep -q "REFUSED: the GPU-hour guard refuses" $T/sub.out && ok "submit b1 refused by the guard when the round has used 19.4 GPU-hours" || no "submit guard over cap: $(tail -2 $T/sub.out)"
printf '#!/bin/bash\necho "1|pr-rv46-pilot-l3i|COMPLETED|1500|cpu=8,gres/gpu=1|2026-12-14T02:00:00"\n' > $T/bin/sacct
# ---- 4. batch 1 (the pilot's adapters, copied), read, re-priced; batches 2 and 3; the no-line stage ----
for tag in l3i mn q7i o7i; do mkdir -p $w/runs_rv46_stub/ok/$tag; cp -rp $w/runs_rv46_stub/ok_pilot/$tag/SR_s42 $w/runs_rv46_stub/ok/$tag/SR_s42; done
for tag in l3i mn q7i o7i; do job ok b1 train $tag $(awk -v t=$tag '$1 == "b1" && $2 == t {print $3}' $w/logs/rv46/limits_rv46.tsv); RC=$?; expect_done "b1 $tag"; done
reader batch --w $w --stage b1 --root results_rv46_stub/ok --runs runs_rv46_stub/ok --pilot-root results_rv46_stub/ok_pilot --out $T/b1.json
grep -q "READER b1: 0 fault(s)" $T/reader.out && ok "reader: batch 1 has 0 faults; its first 40 rows equal the pilot's" || no "reader b1: $(grep -E 'FAULT|REFUSED' $T/reader.out | head -4 | tr '\n' ' ')"
reader reprice --w $w --stage b1 --limits-out $w/logs/rv46/limits_rv46.tsv --prices-out $T/prices_b2.tsv
[ $(grep -c '^b2 ' $w/logs/rv46/limits_rv46.tsv) = 4 ] && ok "re-price after batch 1: 4 batch-2 limits" || no "re-price b1: $(tail -3 $T/reader.out)"
for tag in l3i mn q7i o7i; do job ok b2 train $tag $(awk -v t=$tag '$1 == "b2" && $2 == t {print $3}' $w/logs/rv46/limits_rv46.tsv); RC=$?; expect_done "b2 $tag"; done
grep -q "TRAIN SECONDS" $LAST && ok "b2 trains its own seed-43 adapter" || no "b2 training"
reader batch --w $w --stage b2 --root results_rv46_stub/ok --runs runs_rv46_stub/ok --out $T/b2.json
grep -q "READER b2: 0 fault(s)" $T/reader.out && ok "reader: batch 2 has 0 faults" || no "reader b2: $(grep -E 'FAULT|REFUSED' $T/reader.out | head -4 | tr '\n' ' ')"
reader reprice --w $w --stage b2 --limits-out $w/logs/rv46/limits_rv46.tsv --prices-out $T/prices_b3.tsv
[ $(grep -c '^b3 ' $w/logs/rv46/limits_rv46.tsv) = 4 ] && [ $(grep -c '^noline ' $w/logs/rv46/limits_rv46.tsv) = 2 ] && ok "re-price after batch 2: 4 batch-3 limits and 2 no-line limits" \
    || no "re-price b2: $(tail -3 $T/reader.out)"
echo o7i > $w/logs/rv46/memfix_rv46.txt
for tag in l3i mn q7i o7i; do job ok b3 train $tag $(awk -v t=$tag '$1 == "b3" && $2 == t {print $3}' $w/logs/rv46/limits_rv46.tsv); RC=$?; expect_done "b3 $tag"; done
grep -q "SCORER code/rv46/fp_mem_rv46.py" $LAST && grep -q "MEMORY FALLBACK" $LAST && grep -q "^code	code/rv46/fp_mem_rv46.py" $w/results_rv46_stub/ok/o7i/probs/SR_s44__test_all19_dc.json.meta \
    && ok "the memory fallback file sends o7i's scoring through fp_mem_rv46.py, and its record says so" || no "memfix path"
reader batch --w $w --stage b3 --root results_rv46_stub/ok --runs runs_rv46_stub/ok --out $T/b3.json
grep -q "READER b3: 0 fault(s)" $T/reader.out && ok "reader: batch 3 has 0 faults (the wrapper's rows accepted)" || no "reader b3: $(grep -E 'FAULT|REFUSED' $T/reader.out | head -4 | tr '\n' ' ')"
printf 'o7i\nxx\n' > $w/logs/rv46/memfix_rv46.txt
for tag in l3i mn; do job ok noline noline $tag $(awk -v t=$tag '$1 == "noline" && $2 == t {print $3}' $w/logs/rv46/limits_rv46.tsv); RC=$?; expect_refused "a malformed memory-fallback file" "holds a line other than"; done
echo o7i > $w/logs/rv46/memfix_rv46.txt
for tag in l3i mn; do job ok noline noline $tag $(awk -v t=$tag '$1 == "noline" && $2 == t {print $3}' $w/logs/rv46/limits_rv46.tsv); RC=$?; expect_done "noline $tag"; done
[ -f $w/results_rv46_stub/ok/mn/noline/SR_s42__test_all25_mask.json ] && grep -q "data/prompts_rv32/test_all25.jsonl" $w/results_rv46_stub/ok/l3i/noline/SR_s42__test_all25.json.meta \
    && ok "the no-line stage scores rv38's 2025-26 files with the seed-42 adapter" || no "noline outputs"
# ---- 5. refusals: each must stop the job before any model call ----
job ok pilot train l3i 0:40:00; RC=$?; expect_refused "a second run of a finished task" "already finished"
job ok2 pilot train l3i 0:51:00; RC=$?; expect_refused "a limit above the registered pilot limit" "above the registered"
job ok2 pilot train xx 0:40:00; RC=$?; expect_refused "an unregistered model" "TAG xx"
job ok2 b4 train l3i 0:40:00; RC=$?; expect_refused "an unregistered stage" "STAGE b4"
job ok2 pilot noline l3i 0:40:00; RC=$?; expect_refused "a task at the wrong stage" "not registered at stage"
job ok2 pilot scoreanchor q7i 0:20:00; RC=$?; expect_refused "a scorer anchor of a control" "l3i and mn only"
job ok2 pilot train l3i 0:40:00 MERGE_SYSTEM=1; RC=$?; expect_refused "a setting in the job's environment" "MERGE_SYSTEM is set"
job ok2 pilot train l3i 0:40:00 PYTORCH_CUDA_ALLOC_CONF=x; RC=$?; expect_refused "the allocator setting in the job's environment" "PYTORCH_CUDA_ALLOC_CONF is set"
job ok2 pilot train l3i 0:40:00 HF_TOKEN=x; RC=$?; expect_refused "a token in the environment" "HF_TOKEN is set"
mkdir -p $T/home/.cache/huggingface; touch $T/home/.cache/huggingface/token
job ok2 pilot train l3i 0:40:00; RC=$?; expect_refused "a token file" "a token file exists"
rm -f $T/home/.cache/huggingface/token
env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin HOME=$T/home STUB=ok2 STUB_W=$w "STUB_PY=$PYABS" "STUB_GPU=NVIDIA RTX PRO 6000" STUB_TL=0:40:00 STUB_LOGS=$w/logs/rv46 \
    STUB_PINS=$w/pins.txt TAG=l3i STAGE=pilot TASK=train EXPECT_GPU=a5000 bash $w/code/rv46/rv46_job.sbatch > $T/card.out 2>&1; RC=$?; LAST=$T/card.out
expect_refused "the wrong card" "is not a5000"
job ok2 pilot train l3i 0:40:00 EXPECT_GPU=pro; RC=$?; expect_refused "another card asked for" "registered on the A5000"
job ok2 b2 train l3i 9:00:00; RC=$?; expect_refused "a batch limit above the restated one" "above the registered"
job ok2 b1 train mn $(awk '$1 == "b1" && $2 == "mn" {print $3}' $w/logs/rv46/limits_rv46.tsv); RC=$?; expect_refused "batch 1 without the pilot's adapter copied in" "must find the pilot's adapter"
echo "b2 mn" > $w/logs/rv46/cut_rv46.txt
job ok2 b2 train mn 0:20:00; RC=$?; expect_refused "a cut task" "listed as cut"
rm -f $w/logs/rv46/cut_rv46.txt
mkdir -p $w/runs_rv46_stub/ok2/l3i; cp -rp $w/runs_rv46_stub/ok/l3i/SR_s42 $w/runs_rv46_stub/ok2/l3i/SR_s42
echo "changed" > $w/runs_rv46_stub/ok2/l3i/SR_s42/train_inputs_rv46.txt
job ok2 b1 train l3i $(awk '$1 == "b1" && $2 == "l3i" {print $3}' $w/logs/rv46/limits_rv46.tsv); RC=$?; expect_refused "a pilot adapter reused after a change to its training inputs" "not trained from today"
job ok2 noline noline q7i 0:20:00; RC=$?; expect_refused "the no-line stage for a control" "l3i and mn only"
cp -p $w/code/train_adapter.py $T/ta.bak
job ok2 pilot train q7i 0:40:00 STUB_BREAK=md5; RC=$?; expect_refused "a changed study file" "a pinned file differs"
cp -p $T/ta.bak $w/code/train_adapter.py
# ---- 6. broken outputs: each must fail the task (no finished marker) ----
job b_arith pilot train q7i 0:40:00 STUB_BREAK=arith; RC=$?; expect_failed "scoring in the wrong arithmetic" "FAILED (scoring arithmetic)"
job b_prefix pilot train q7i 0:40:00 STUB_BREAK=prefix; RC=$?; expect_failed "a prefix mismatch" "FAILED (prefix mismatches)"
job b_short pilot train q7i 0:40:00 STUB_BREAK=short; RC=$?; expect_failed "a short probability file" "FAILED (rows check)"
job b_nan pilot train q7i 0:40:00 STUB_BREAK=nan; RC=$?; expect_failed "a non-finite log-probability" "FAILED (rows check)"
job b_noans pilot train q7i 0:40:00 STUB_BREAK=noanswer; RC=$?; expect_failed "an answer missing" "FAILED (answers check)"
job b_order pilot train q7i 0:40:00 STUB_BREAK=misorder; RC=$?; expect_failed "answers out of order" "FAILED (answers check)"
job b_nanloss pilot train q7i 0:40:00 STUB_BREAK=nanloss; RC=$?; expect_failed "a non-finite training loss" "training loss rule failed"
job b_rise pilot train q7i 0:40:00 STUB_BREAK=risingloss; RC=$?; expect_failed "a rising training loss" "training loss rule failed"
job b_fp pilot train l3i 0:40:00 STUB_BREAK=fullpass; RC=$?
reader pilot --w $w --root results_rv46_stub/b_fp_pilot --runs runs_rv46_stub/b_fp_pilot --out $T/pfp.json
grep -q "full pass against batched" $T/reader.out && ok "caught by the pilot reader: a full pass 0.5 off the batched rows" || no "full pass not caught: $(grep FAULT $T/reader.out | head -2)"
# ---- 6b. the retry drill (review 2, B2) ----
job rt pilot train q7i 0:45:00 STUB_BREAK=die_after_rows; RC=$?
[ "$RC" = 143 ] && [ -f $w/results_rv46_stub/rt_pilot/q7i/probs/SR_s42__head40_test_all19_dc.json ] && [ ! -e $w/results_rv46_stub/rt_pilot/q7i/SR_s42__head40_test_all19_dc.json ] \
    && [ ! -e $w/results_rv46_stub/rt_pilot/q7i/.done_train_s42 ] && ok "retry drill: a task killed after its rows (exit 143) keeps its rows, has no answers, no finished marker" \
    || no "retry drill: planted time-out: exit $RC; $(tail -2 $LAST | tr '\n' ' ')"
RL=$(cd $w && $PYABS code/rv46/read_rv46.py retry-limit --limit 0:45:00)
[ "$RL" = 1:09:00 ] && ok "retry drill: the retry limit of a 0:45:00 task is 1:09:00 (1.3 x 0:45:00 + 0:10:00)" || no "retry limit: $RL"
printf 'pilot q7i train %s\n' $RL > $w/logs/rv46/retry_rv46.tsv
job rt pilot train q7i $RL; RC=$?; expect_done "retry drill: the retry under the retry file's limit finishes"
grep -q "START 2 of at most 2" $LAST && grep -q "exists, checked .*SR_s42__head40_test_all19_dc.json" $LAST && grep -q "ANSWER SECONDS" $LAST \
    && ok "retry drill: the retry kept the checked rows and did only the answers" || no "retry drill: keep: $(grep -E 'START|exists|ANSWER' $LAST | head -4 | tr '\n' ' ')"
job rt pilot train o7i 0:45:00 STUB_BREAK=fail_25; RC=$?
[ "$RC" = 1 ] && grep -q "FAILED (exit) .*head40_test_all25_dc" $LAST && [ -f $w/results_rv46_stub/rt_pilot/o7i/SR_s42__head40_test_all19_dc.json ] \
    && ok "retry drill: a task whose 2025-26 answer process died keeps its rows and its 2019-20 answers" || no "retry drill: answer death: exit $RC; $(tail -2 $LAST | tr '\n' ' ')"
job rt pilot train o7i 0:45:00 STUB_BREAK=fail_25; RC=$?
[ "$RC" = 1 ] && grep -q "exists, checked .*SR_s42__head40_test_all19_dc.json" $LAST && grep -q "START 2 of at most 2" $LAST \
    && ok "retry drill: the retry (at the original limit) kept the rows and the 2019-20 answers" || no "retry drill: second start: $(grep -E 'START|exists' $LAST | head -3 | tr '\n' ' ')"
job rt pilot train o7i 0:45:00; RC=$?; expect_refused "a second retry" "a second retry is refused"
printf 'pilot q7i train 1:09:00\npilot mn train 1:20:00\n' > $w/logs/rv46/retry_rv46.tsv
job rt pilot train mn 1:20:00; RC=$?; expect_refused "a retry limit for a task that never started" "not its one retry"
printf 'pilot mn train 1:20\n' > $w/logs/rv46/retry_rv46.tsv
job rt pilot train mn 1:00:00; RC=$?; expect_refused "a malformed retry file" "holds a line other than"
printf 'pilot mn train 1:20:00\npilot mn train 1:30:00\n' > $w/logs/rv46/retry_rv46.tsv
job rt pilot train mn 1:00:00; RC=$?; expect_refused "two retry lines for one task" "one at most"
rm -f $w/logs/rv46/retry_rv46.tsv
# submit_rv46.sh retry, DRY: the task must have started once and not finished; the retry file's limit; a second retry refused
mkdir -p $w/results_rv46_pilot/q7i && echo "1 555" > $w/results_rv46_pilot/q7i/.attempts_train_s42
printf '2026-12-14 03:00:00\t555\tq7i\tpilot\ttrain\t0:45:00\n' > $w/logs/rv46/jobs_rv46.tsv
printf 'pilot q7i train 1:09:00\n' > $w/logs/rv46/retry_rv46.tsv
sub retry pilot q7i train; grep -q -- "-J pr-rv46-pilot-q7i -p compsci-gpu --gres=gpu:a5000:1 -t 1:09:00 --export=NONE,TAG=q7i,STAGE=pilot,TASK=train" $T/sub.out \
    && ok "submit retry (DRY): one job at the retry file's limit, guard FITS" || no "submit retry: $(tail -3 $T/sub.out | tr '\n' ' ')"
printf '2026-12-14 04:00:00\t556\tq7i\tpilot\ttrain\t1:09:00\tretry\n' >> $w/logs/rv46/jobs_rv46.tsv
sub retry pilot q7i train; grep -q "a second retry is refused" $T/sub.out && ok "submit retry refuses a second retry" || no "submit second retry: $(tail -2 $T/sub.out)"
head -1 $w/logs/rv46/jobs_rv46.tsv > $T/j && mv $T/j $w/logs/rv46/jobs_rv46.tsv; touch $w/results_rv46_pilot/q7i/.done_train_s42
sub retry pilot q7i train; grep -q "there is nothing to retry" $T/sub.out && ok "submit retry refuses a finished task" || no "submit finished: $(tail -2 $T/sub.out)"
rm -rf $w/results_rv46_pilot $w/logs/rv46/jobs_rv46.tsv $w/logs/rv46/retry_rv46.tsv
# ---- 7. the stand-in forecaster that ignores the line fails the signal-use gate ----
for spec in "train l3i 0:50:00" "train mn 1:00:00" "train q7i 0:45:00" "train o7i 0:45:00" "scoreanchor l3i 0:25:00" "scoreanchor mn 0:30:00"; do set -- $spec; job ignore pilot $1 $2 $3; done
# the reader takes the newest log of each task (job_logs sorts by time): here the 'ignore' run's
reader pilot --w $w --root results_rv46_stub/ignore_pilot --runs runs_rv46_stub/ignore_pilot --out $T/pig.json
grep -q "SIGNAL USE" $T/reader.out && grep -q "VERDICT pilot: STOP" $T/reader.out \
    && ok "caught by the pilot reader: forecasters that ignore the line (signal-use gate; both knowing models: the round stops)" || no "ignore not caught: $(grep -E 'PILOT (l3i|mn)|VERDICT' $T/reader.out)"
echo "DRY RUN rv46: $NCHK checks, $FAILS failure(s)"
[ $FAILS = 0 ]
