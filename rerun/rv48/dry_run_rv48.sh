#!/bin/bash
# Round rv48's free dry run of the job and submit scripts with stand-in models (notes/predictions_rv48_skill_2000.md, Free dry run).
# A shortened copy of rerun/rv46/dry_run_rv46.sh (md5 8a46f2ec7224c9896dad477f4e191414): rv48_job.sbatch itself, unchanged, through
# the gate, batches 1-3 and every changed path, each model call sent to stub_rv46.py (byte copy); then read_rv48.py on the job's own
# files, its re-price, the guard's release, submit_rv48.sh in DRY mode; then the refusals and broken outputs that touch rv48's changes
# (models, stages, the gate's files, Qwen training in batch 1, the cap). rv46's unchanged paths (the retry rule's every case, the
# memory fallback, the answer process dying) passed rv46's dry run on the laptop and the cluster and are not repeated, except one
# retry of Qwen's batch-1 task (its new training path).
#   bash rerun/rv48/dry_run_rv48.sh             on the laptop (bash 3.2; stand-in study code files; python3 -I -B under nice)
#   bash code/rv48/dry_run_rv48.sh --cluster    on the cluster, as a CPU job (pr-rv48stub-dryrun): the real study code copied in
# Everything happens in a fresh temporary tree; no real output, log or limit file is touched. Exit 0 only if every check passes.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CLUSTER=; [ "${1:-}" = --cluster ] && CLUSTER=1
if [ -n "$CLUSTER" ]; then
    W0=/usr/project/xtmp/zf93/parser-rescue-dec7; SRC=$W0/code/rv48; D46=$W0/data/prompts_rv46; D48=$W0/data/prompts_rv48
    D32=$W0/data/prompts_rv32; RP7=$W0/data/prompts_r7f2/test_known19.jsonl; GUARD0=$W0/code/budget_dec7.py; PYABS="$W0/anvenv/bin/python -B"
    TMPB=$W0/dryrun_rv48/tmp
else
    R=$(cd "$HERE/../.." && pwd); SRC=$R/rerun/rv48; D46=$R/rerun/rv46/data/prompts_rv46; D48=$SRC/data/prompts_rv48
    D32=$R/rerun/restore_dec7/rv38_analysis/data/prompts_rv32; RP7=$R/rerun/r7f2/prompts/test_known19.jsonl; GUARD0=$R/rerun/budget_dec7.py
    PYABS="nice -n 10 $(command -v python3) -I -B"; TMPB=${RV48_SCRATCH:-/tmp}
fi
mkdir -p $TMPB
T=$(mktemp -d $TMPB/rv48_dry.XXXXXX); trap 'rm -rf "$T"' EXIT
w=$T/w
FAILS=0; NCHK=0
ok() { NCHK=$((NCHK + 1)); echo "PASS $*"; }
no() { NCHK=$((NCHK + 1)); FAILS=$((FAILS + 1)); echo "FAIL $*"; }
mk_tree() {
    rm -rf $w; mkdir -p $w/code/rv48 $w/code/rv17 $w/data $w/logs/rv48 $T/home
    cp -p $SRC/*.py $SRC/*.sh $SRC/*.sbatch $SRC/*.tsv $w/code/rv48/
    cp -p $GUARD0 $w/code/budget_dec7.py
    cp -rp $D46 $w/data/prompts_rv46; cp -rp $D48 $w/data/prompts_rv48
    mkdir -p $w/data/prompts_rv32 $w/data/prompts_r7f2
    for t in test_all25 test_all25_mask; do cp -p $D32/$t.jsonl $w/data/prompts_rv32/; done
    cp -p $RP7 $w/data/prompts_r7f2/
    if [ -n "$CLUSTER" ]; then
        for f in train_adapter.py eval_adapter.py result_probs.py r9g_grid.py; do cp -p $W0/code/$f $w/code/; done
        cp -p $W0/code/rv17/eval_one_start.py $w/code/rv17/
    else
        for f in train_adapter.py eval_adapter.py result_probs.py r9g_grid.py rv17/eval_one_start.py; do printf '# stand-in for code/%s (laptop dry run)\n' $f > $w/code/$f; done
    fi
    # Mistral-Nemo's reproduction anchor (stand-in adapter and reference made by the stand-in answer code, so the reproduction is 8 of 8)
    mkdir -p $w/runs_rv22/mn/known_real_s42 $w/results_rv22/mn/one_start
    printf 'stand-in adapter mn\n' > $w/runs_rv22/mn/known_real_s42/adapter_model.safetensors
    (cd $w && $PYABS code/rv48/stub_rv46.py eval_adapter.py --mode qlora --adapter runs_rv22/mn/known_real_s42 --prompts data/prompts_r7f2/test_known19.jsonl \
        --out results_rv22/mn/one_start/known_real_s42__test_known19.json --limit 8 > /dev/null)
    printf 'card\ta5000\nkind\tone_start\nadapter\truns_rv22/mn/known_real_s42\nadapter_md5\t%s\nsettings\tBASE_MODEL=mistralai/Mistral-Nemo-Instruct-2407 MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16\n' \
        "$(md5sum < $w/runs_rv22/mn/known_real_s42/adapter_model.safetensors | cut -c1-32)" > $w/results_rv22/mn/one_start/known_real_s42__test_known19.json.meta
    # rv38's no-line seed-42 rows of mn on 2025-26 (stand-ins; the signal-use gate's twin)
    mkdir -p $w/runs_rv38/mn/SR_s42 $w/results_rv38/mn/probs
    printf 'stand-in rv38 adapter\n' > $w/runs_rv38/mn/SR_s42/adapter_model.safetensors
    (cd $w && STUB_SCENARIO=ok $PYABS code/rv48/stub_rv46.py form_probs_a1.py --form SR --adapter runs_rv38/mn/SR_s42 --out-dir results_rv38/mn/probs \
        --name SR_s42 --prompts data/prompts_rv32/test_all25.jsonl data/prompts_rv32/test_all25_mask.jsonl > /dev/null)
    (cd $w && find code data -type f ! -name '*.pyc' | sort | xargs md5sum > pins.txt)
}
JN=1000
job() {  # scenario stage task tag limit [extra env ...]
    local sc=$1 st=$2 task=$3 tag=$4 tl=$5; shift 5
    local name=pr-rv48-$st-$tag; [ $task = scoreanchor ] && name=$name-$task
    JN=$((JN + 1)); LAST=$w/logs/rv48/$name-$JN.out
    env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin HOME=$T/home TMPDIR=$T STUB=$sc STUB_W=$w "STUB_PY=$PYABS" "STUB_GPU=NVIDIA RTX A5000" STUB_TL=$tl \
        STUB_LOGS=$w/logs/rv48 STUB_PINS=$w/pins.txt STUB_SMI=$w/smi_$tag.txt TAG=$tag STAGE=$st TASK=$task EXPECT_GPU=a5000 "$@" \
        bash $w/code/rv48/rv48_job.sbatch > $LAST 2>&1
    return $?
}
expect_done() { if [ "$RC" = 0 ] && grep -q '^RV48 DONE' $LAST; then ok "$1"; else no "$1: exit $RC; $(tail -3 $LAST | tr '\n' ' ' | cut -c1-300)"; fi; }
expect_refused() {
    if [ "$RC" = 2 ] && grep -q "RV48 REFUSED: .*$2" $LAST; then ok "refused: $1 ($(grep -m1 'RV48 REFUSED' $LAST | cut -c1-120))"
    else no "not refused as it should: $1: exit $RC; $(tail -2 $LAST | tr '\n' ' ' | cut -c1-300)"; fi
}
expect_failed() {
    if [ "$RC" != 0 ] && grep -q -- "$2" $LAST && ! grep -q '^RV48 DONE' $LAST; then ok "caught: $1 ($(grep -m1 -- "$2" $LAST | cut -c1-110))"
    else no "not caught: $1: exit $RC; $(tail -3 $LAST | tr '\n' ' ' | cut -c1-300)"; fi
}
reader() { (cd $w && $PYABS code/rv48/read_rv48.py "$@") > $T/reader.out 2>&1; }
lim_of() { awk -v s=$1 -v t=$2 '$1 == s && $2 == t {print $3}' $w/logs/rv48/limits_rv48.tsv; }

mk_tree
printf 'x, 17700 MiB\n' > $w/smi_mn.txt; printf 'x, 12000 MiB\n' > $w/smi_q7i.txt
# ---- 1. the gate: Mistral-Nemo alone ----
job ok pilot train mn 2:17:00; RC=$?; expect_done "gate: mn train"
grep -q "REPRODUCE same raw output on 8 of 8" $LAST && ok "gate: mn's 8-answer reproduction 8 of 8" || no "gate: reproduction"
grep -q "TRAIN SECONDS" $LAST && grep -q "^train_file	data/prompts_rv48/train_SR2000_dc.jsonl$" $w/results_rv48_stub/ok_pilot/mn/probs/SR_s42__head40_test_all25_dc.json.meta \
    && ok "gate: trained on the 2,000-match file, and every record names it" || no "gate: training file"
[ -f $w/results_rv48_stub/ok_pilot/mn/probs/SR_s42__swap_head40_test_all25_dc.json ] && [ -f $w/results_rv48_stub/ok_pilot/mn/probs/SR_s42__swap_head40_test_all25_mask_dc.json ] \
    && [ -f $w/results_rv48_stub/ok_pilot/mn/probs/SR_s42__test_pilot_dc.json ] && ok "gate: the swap files and the 260 after-cutoff matches are scored" || no "gate: files"
reader pilot --w $w --root results_rv48_stub/ok_pilot --runs runs_rv48_stub/ok_pilot --out $T/gate.json
if grep -q "READER pilot: 0 fault(s)" $T/reader.out && grep -q "VERDICT pilot: CONTINUE" $T/reader.out && grep -q "swap check (reported) slope" $T/reader.out; then
    ok "reader: the gate on the job's own files: 0 faults, CONTINUE ($(grep -m1 '^GATE' $T/reader.out | cut -c1-200))"
else no "reader gate: $(grep -E 'FAULT|REFUSED|VERDICT|Traceback' $T/reader.out | head -5 | tr '\n' ' ' | cut -c1-400)"; fi
# ---- 2. re-price and the release before batch 1 ----
reader reprice --w $w --stage pilot --limits-out $w/logs/rv48/limits_rv48.tsv --prices-out $T/prices_b1.tsv
[ $(grep -c '^b1 ' $w/logs/rv48/limits_rv48.tsv) = 2 ] && [ $(wc -l < $T/prices_b1.tsv) = 6 ] && ok "re-price after the gate: 2 batch-1 limits, 6 prices (b1-b3)" || no "re-price: $(tail -3 $T/reader.out)"
mkdir -p $T/bin
printf '#!/bin/bash\necho "1|pr-rv48-pilot-mn|COMPLETED|5800|cpu=8,gres/gpu=1|2026-12-15T02:00:00"\necho "2|fin-rv47-pilot|COMPLETED|72000|gres/gpu=1|2026-12-14T02:00:00"\n' > $T/bin/sacct
printf '#!/bin/bash\nexit 0\n' > $T/bin/squeue; chmod +x $T/bin/sacct $T/bin/squeue
(cd $w && PATH=$T/bin:$PATH $PYABS code/rv48/budget_rv48.py --release $T/prices_b1.tsv) > $T/rel.out 2>&1 && grep -q "RELEASE ALL" $T/rel.out \
    && ok "release before batch 1 on the stand-in prices: $(tail -1 $T/rel.out | cut -c1-140)" || no "release: $(cat $T/rel.out)"
# ---- 3. submit_rv48.sh, DRY ----
sub() { (cd $w && env PATH=$T/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME=$T/home DRY=1 DRY_W=$w "DRY_PY=$PYABS" "$@" bash code/rv48/submit_rv48.sh $SUBARGS) > $T/sub.out 2>&1; }
(cd $w && cp pins.txt code/rv48/PINNED_MD5_rv48.txt)
SUBARGS=pilot; sub; [ $? = 0 ] && [ $(grep -c '^DRY: sbatch' $T/sub.out) = 1 ] && grep -q -- '-J pr-rv48-pilot-mn -p compsci-gpu --gres=gpu:a5000:1 -t 2:17:00' $T/sub.out \
    && ok "submit the gate (DRY): 1 job at 2:17:00, guard FITS" || no "submit gate: $(tail -4 $T/sub.out)"
SUBARGS=pilot; sub ANCHOR=1; [ $(grep -c '^DRY: sbatch' $T/sub.out) = 2 ] && grep -q -- '-J pr-rv48-pilot-mn-scoreanchor .* -t 0:30:00' $T/sub.out \
    && ok "submit the gate with ANCHOR=1 (DRY): the scorer anchor added at 0:30:00" || no "submit anchor: $(tail -3 $T/sub.out)"
SUBARGS=b1; sub; grep -q "REFUSED: b1 is not released" $T/sub.out && ok "submit b1 refused before its release line" || no "submit b1 without release: $(tail -2 $T/sub.out)"
echo b1 > $w/logs/rv48/released_rv48.txt
sub; grep -q "REFUSED: no backup of pilot" $T/sub.out && ok "submit b1 refused without the gate's backup line" || no "submit b1 without backup: $(tail -2 $T/sub.out)"
printf '1\tpilot\tx.tar.gz\tmd5\tpaths\n' > $w/logs/rv48/backups_rv48.tsv
sub; grep -q "REFUSED: batch 1 needs copy-pilot first" $T/sub.out && ok "submit b1 refused before the gate's adapter is copied" || no "submit b1 before copy: $(tail -2 $T/sub.out)"
mkdir -p $w/runs_rv48/mn; cp -rp $w/runs_rv48_stub/ok_pilot/mn/SR_s42 $w/runs_rv48/mn/SR_s42
sub; [ $? = 0 ] && [ $(grep -c '^DRY: sbatch' $T/sub.out) = 2 ] && grep -q -- "-J pr-rv48-b1-q7i .* -t $(lim_of b1 q7i)" $T/sub.out \
    && ok "submit b1 (DRY): mn and q7i at the restated limits" || no "submit b1: $(tail -3 $T/sub.out)"
echo "b1 q7i" > $w/logs/rv48/cut_rv48.txt
sub; [ $(grep -c '^DRY: sbatch' $T/sub.out) = 1 ] && grep -q "cut: b1 q7i" $T/sub.out && ok "submit b1 leaves a cut task out" || no "submit cut: $(tail -3 $T/sub.out)"
rm -f $w/logs/rv48/cut_rv48.txt
printf '2026-12-15 03:00:00\t555\tmn\tb1\ttrain\t1:51:00\n' > $w/logs/rv48/jobs_rv48.tsv
sub; grep -q "REFUSED: b1 was already submitted" $T/sub.out && ok "submit b1 refused a second time" || no "submit twice: $(tail -2 $T/sub.out)"
rm -f $w/logs/rv48/jobs_rv48.tsv
printf 'x' >> $w/code/rv48/read_rv48.py
sub; grep -q "REFUSED: a pinned file differs" $T/sub.out && ok "submit refused with a changed pinned file" || no "submit changed file: $(tail -2 $T/sub.out)"
cp -p $SRC/read_rv48.py $w/code/rv48/read_rv48.py
printf '#!/bin/bash\necho "1|pr-rv46-pilot-mn|COMPLETED|70000|gres/gpu=1|2026-12-14T02:00:00"\n' > $T/bin/sacct
sub; [ $? = 0 ] && grep -q "FITS" $T/sub.out && ok "submit b1 fits when another football round (here rv46's name) used 19.4 GPU-hours" || no "submit others: $(tail -2 $T/sub.out)"
printf '#!/bin/bash\necho "1|pr-rv48-pilot-mn|COMPLETED|60000|gres/gpu=1|2026-12-15T02:00:00"\n' > $T/bin/sacct
sub; grep -q "REFUSED: the GPU-hour guard refuses" $T/sub.out && ok "submit b1 refused by the guard when rv48 has used 16.7 GPU-hours (cap 18.3)" || no "submit over cap: $(tail -2 $T/sub.out)"
printf '#!/bin/bash\necho "1|pr-rv48-pilot-mn|COMPLETED|5800|cpu=8,gres/gpu=1|2026-12-15T02:00:00"\n' > $T/bin/sacct
# ---- 4. batches: b1 (mn scores the gate's adapter, copied; q7i trains), read, re-priced; b2, b3 ----
mkdir -p $w/runs_rv48_stub/ok/mn; cp -rp $w/runs_rv48_stub/ok_pilot/mn/SR_s42 $w/runs_rv48_stub/ok/mn/SR_s42
job ok b1 train mn $(lim_of b1 mn); RC=$?; expect_done "b1 mn"
! grep -q "TRAIN SECONDS" $LAST && ok "b1 mn scores the gate's adapter (no training)" || no "b1 mn trained"
job ok b1 train q7i $(lim_of b1 q7i); RC=$?; expect_done "b1 q7i"
grep -q "TRAIN SECONDS" $LAST && ok "b1 q7i trains its own seed-42 adapter on the 2,000-match file" || no "b1 q7i did not train"
reader batch --w $w --stage b1 --root results_rv48_stub/ok --runs runs_rv48_stub/ok --pilot-root results_rv48_stub/ok_pilot --out $T/b1.json
grep -q "READER b1: 0 fault(s)" $T/reader.out && ok "reader: batch 1 has 0 faults; mn's first 40 rows equal the gate's" || no "reader b1: $(grep -E 'FAULT|REFUSED|Traceback' $T/reader.out | head -4 | tr '\n' ' ')"
reader reprice --w $w --stage b1 --limits-out $w/logs/rv48/limits_rv48.tsv --prices-out $T/prices_b2.tsv
[ $(grep -c '^b2 ' $w/logs/rv48/limits_rv48.tsv) = 2 ] && ok "re-price after batch 1: 2 batch-2 limits" || no "re-price b1: $(tail -3 $T/reader.out)"
for tag in mn q7i; do job ok b2 train $tag $(lim_of b2 $tag); RC=$?; expect_done "b2 $tag"; done
reader batch --w $w --stage b2 --root results_rv48_stub/ok --runs runs_rv48_stub/ok --out $T/b2.json
grep -q "READER b2: 0 fault(s)" $T/reader.out && ok "reader: batch 2 has 0 faults" || no "reader b2: $(grep -E 'FAULT|REFUSED' $T/reader.out | head -4 | tr '\n' ' ')"
reader reprice --w $w --stage b2 --limits-out $w/logs/rv48/limits_rv48.tsv --prices-out $T/prices_b3.tsv
[ $(grep -c '^b3 ' $w/logs/rv48/limits_rv48.tsv) = 2 ] && ok "re-price after batch 2: 2 batch-3 limits" || no "re-price b2: $(tail -3 $T/reader.out)"
for tag in mn q7i; do job ok b3 train $tag $(lim_of b3 $tag); RC=$?; expect_done "b3 $tag"; done
reader batch --w $w --stage b3 --root results_rv48_stub/ok --runs runs_rv48_stub/ok --out $T/b3.json
grep -q "READER b3: 0 fault(s)" $T/reader.out && ok "reader: batch 3 has 0 faults" || no "reader b3: $(grep -E 'FAULT|REFUSED' $T/reader.out | head -4 | tr '\n' ' ')"
# ---- 5. refusals touching rv48's changes ----
job ok pilot train mn 2:17:00; RC=$?; expect_refused "a second run of a finished task" "already finished"
job ok2 pilot train mn 2:18:00; RC=$?; expect_refused "a limit above the gate's 2:17:00" "above the registered"
job ok2 pilot train q7i 0:45:00; RC=$?; expect_refused "a gate task for the control" "Mistral-Nemo's alone"
job ok2 b1 train l3i 1:00:00; RC=$?; expect_refused "a model not in rv48 (Llama-3-8B)" "TAG l3i"
job ok2 b1 train o7i 1:00:00; RC=$?; expect_refused "a model not in rv48 (OLMo-2-7B)" "TAG o7i"
job ok2 pilot trainanchor mn 0:25:00; RC=$?; expect_refused "a training anchor (not in rv48)" "not registered at stage"
job ok2 noline noline mn 0:30:00; RC=$?; expect_refused "the no-line stage (not in rv48)" "STAGE noline"
job ok2 b1 train mn $(lim_of b1 mn); RC=$?; expect_refused "mn's batch 1 without the gate's adapter copied in" "must find the gate's adapter"
job ok2 pilot train mn 2:00:00 HF_TOKEN=x; RC=$?; expect_refused "a token in the environment" "HF_TOKEN is set"
cp -p $w/code/train_adapter.py $T/ta.bak
job ok2 pilot train mn 2:00:00 STUB_BREAK=md5; RC=$?; expect_refused "a changed study file" "a pinned file differs"
cp -p $T/ta.bak $w/code/train_adapter.py
env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin HOME=$T/home STUB=ok2 STUB_W=$w "STUB_PY=$PYABS" "STUB_GPU=NVIDIA RTX PRO 6000" STUB_TL=2:00:00 STUB_LOGS=$w/logs/rv48 \
    STUB_PINS=$w/pins.txt TAG=mn STAGE=pilot TASK=train EXPECT_GPU=a5000 bash $w/code/rv48/rv48_job.sbatch > $T/card.out 2>&1; RC=$?; LAST=$T/card.out
expect_refused "the wrong card" "is not a5000"
# ---- 6. broken outputs at the gate ----
job b_arith pilot train mn 2:00:00 STUB_BREAK=arith; RC=$?; expect_failed "scoring in the wrong arithmetic" "FAILED (scoring arithmetic)"
job b_short pilot train mn 2:00:00 STUB_BREAK=short; RC=$?; expect_failed "a short probability file" "FAILED (rows check)"
job b_rise pilot train mn 2:00:00 STUB_BREAK=risingloss; RC=$?; expect_failed "a rising training loss" "training loss rule failed"
# ---- 7. one retry of Qwen's batch-1 task (its new training path): killed after its rows, retried on its kept adapter and rows ----
mkdir -p $w/runs_rv48_stub/rt/mn; cp -rp $w/runs_rv48_stub/ok_pilot/mn/SR_s42 $w/runs_rv48_stub/rt/mn/SR_s42
job rt b1 train q7i $(lim_of b1 q7i) STUB_BREAK=die_after_rows; RC=$?
[ "$RC" = 143 ] && [ -f $w/results_rv48_stub/rt/q7i/probs/SR_s42__test_all19_dc.json ] && [ ! -e $w/results_rv48_stub/rt/q7i/.done_train_s42 ] \
    && ok "retry: Qwen's batch-1 task killed after its rows keeps its adapter and rows, no finished marker" || no "retry: planted kill: exit $RC"
RL=$(cd $w && $PYABS code/rv48/read_rv48.py retry-limit --limit $(lim_of b1 q7i))
printf 'b1 q7i train %s\n' $RL > $w/logs/rv48/retry_rv48.tsv
job rt b1 train q7i $RL; RC=$?; expect_done "retry: Qwen's batch-1 retry under the retry file's limit ($RL)"
grep -q "START 2 of at most 2" $LAST && ! grep -q "TRAIN SECONDS" $LAST && grep -q "exists, checked .*SR_s42__test_all19_dc.json" $LAST \
    && ok "retry: the retry kept the adapter (no second training) and the checked rows" || no "retry keep: $(grep -E 'START|exists|TRAIN' $LAST | head -4 | tr '\n' ' ')"
rm -f $w/logs/rv48/retry_rv48.tsv
# ---- 8. a stand-in forecaster that ignores the line fails the gate: the round stops ----
job ignore pilot train mn 2:17:00; RC=$?
reader pilot --w $w --root results_rv48_stub/ignore_pilot --runs runs_rv48_stub/ignore_pilot --out $T/gig.json
grep -q "SIGNAL USE" $T/reader.out && grep -q "VERDICT pilot: STOP" $T/reader.out && grep -q "barely follows the line" $T/reader.out \
    && ok "caught by the gate reader: a forecaster that ignores the line (signal use fails, the round stops; the swap check reads 'barely follows the line')" \
    || no "ignore not caught: $(grep -E 'GATE|VERDICT' $T/reader.out)"
echo "DRY RUN rv48: $NCHK checks, $FAILS failure(s)"
[ $FAILS = 0 ]
