#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --cpus-per-task=8
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv39/%x-%A_%a.out
# Round rv39: the point-in-time remedy pilot (notes/predictions_rv39_pit_remedy.md; owner's Dec 7 approval of 80 GPU-hours, this round's
# cap 10, or 12.5 with the owner's yes to batch 3). One job script for every stage; one array task per row of the stage's table:
#   g0     the probe (gate G0): base18, base24 (7 files, 1,240 questions each), ft18 (3 files, 600); T5-T6 first, then the files,
#          then T1-T4 on its own outputs. If T6 fails (and FB_GRID1 is not given), the job writes the greedy files only and exits 6:
#          every probe job is then run again with FB_GRID1=1 (grids one row at a time; finished greedy files kept)
#   g1     the pilot (gate G1): v18, v24: the FT vintage's known-real, known-fake and unknown-real arms, seed 42, trained together on
#          the card (three at once), three epochs; then the known-real adapter answers test_unknown19 in full (200) in three identical
#          processes at once (the batch rate and a determinism check; the first file is G1's)
#   repro  the environment check: the restored code/rv17/eval_one_start.py and Mistral-7B's seed-45 adapter repeat 8 saved answers
#   b1     batch 1, one task per vintage (v18, v24): the unknown-fake seed-42 adapter is trained (G1 trained the other three); the four
#          seed-42 adapters answer the four test files (16 files), three at once
#   b2     batch 2, three tasks per vintage: seeds 43-44's eight adapters in groups of 3, 3 and 2, each group trained together, then
#          its files answered three at once
#   g3     batch 3's probe gate: base18, base24 on audit_t15_v0 and audit_t15_fictional (400 questions)
#   b3     batch 3, one task per vintage: the twelve adapters answer test_known15, three at once
# Revision 4 (third review, M1): one staging per task, at most three trainings and three answer processes on the card at once.
# Amendment 1 (notes/amendment_rv39_g0_fix_dec8.md): this is rv39_job.sbatch 932b1e375df632380a66472da777b10e with the probe copy
# probe_rv39_a1.py run with END_IN_TEXT=1 (each grid row's blank line scored as it reads after the worked example's answer, 198 198),
# the stub stub_rv39_a1.py, END_IN_TEXT refused from outside, and a check after every probe job that each grid record and the T5-T6
# record carry the switch and end with [198, 198] (exit 3, a technical failure, if not). Nothing else changed.
# Submit only through rv39/code/submit_rv39_a1.sh (every value through --export=NONE). STUB=<scenario>: the dry run (CPU, no model; the
# model programs are rv39/code/stub_rv39.py and the card is STUB_GPU).
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W || exit 2
die() { echo "RV39 REFUSED: $*"; exit 2; }
for v in STAGE EXPECT_GPU; do [ -n "${!v:-}" ] || die "$v must be given (submit with --export=NONE,...)"; done
for v in BASE_MODEL COMPUTE_DTYPE MERGE_SYSTEM ATTN MAX_NEW REP_PENALTY PROBE_TOKENS GRID_LEAD GRID_BATCH END_IN_TEXT MULTIMODAL ENABLE_THINKING REMOTE_CODE \
         LORA_TARGETS CHAT_TEMPLATE PAD_TOKEN NO_QUANT GRAD_CKPT LIMIT EPOCHS SLOTS HF_TOKEN HUGGING_FACE_HUB_TOKEN; do
    [ -z "${!v+x}" ] || die "$v is set in the job's environment; submit with --export=NONE"
done
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] || die "run as an array task"
STUB=${STUB:-}; FB_NOQUANT=${FB_NOQUANT:-}; FB_NOCKPT=${FB_NOCKPT:-}; DROP25=${DROP25:-}; FB_GRID1=${FB_GRID1:-}; FB_TRAIN1=${FB_TRAIN1:-}
# at most three answer processes on the card at once (two under the bfloat16 fallback, whose weights take about 8.5 GB each); trainings
# together on the card, or one after another under FB_TRAIN1 (registered: a shared training that runs out of GPU memory) or the fallback
ASLOTS=3; [ -n "$FB_NOQUANT" ] && ASLOTS=2
TOGETHER=1; { [ -n "$FB_TRAIN1" ] || [ -n "$FB_NOQUANT" ]; } && TOGETHER=""

HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
C=$W/rv39/code; D=$W/rv39/data; CHK=$W/anvenv/bin/python
# ---- the registered code and data (md5 filled at the free dry run; the job refuses anything else) ----
declare -A MD5=(
    [rv39/code/train_adapter_rv39.py]=191d1d635b799f04dc15236e040a5c36
    [rv39/code/eval_one_start_rv39.py]=ae4e278072b7f58325a83c41f8ff5d0d
    [rv39/code/probe_rv39_a1.py]=PROBE_A1_MD5
    [rv39/code/pit_chat_template.jinja]=72a342d4afdd57fa5d461d41976a9be1
    [rv39/code/read_rv39.py]=e60e8dfe0e003efbf7700e5b12d5799d
    [rv39/code/stub_rv39_a1.py]=STUB_A1_MD5
    [code/r7_probe.py]=a7e8f982f0f1f59d5aad6dce79f19813
    [code/rv17/eval_one_start.py]=96bc1635ae11cada547e53e9a9930f3b
    [rv39/parser/src/parsing.py]=8e533a2571cc731a1cfcf87ad8232be8 )
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = md5 ] && MD5[rv39/code/train_adapter_rv39.py]=00000000000000000000000000000000  # must refuse
for f in "${!MD5[@]}"; do [ "$(md5sum < $W/$f | cut -c1-32)" = "${MD5[$f]}" ] || die "$f is not the registered code"; done
declare -A DMD5=(
    [train_known_real]=fc128c5138c6fd294da70f90d5248e24 [train_known_fake]=e7188821ed68982ee64c0b67ffb184b5
    [train_unknown_real]=fe78d640276ef4b354fe08ff38c7f518 [train_unknown_fake]=a64f9ccd87399ad3ce1daf210c9e2e96
    [eval_small]=9e793e8c95bd96fc3eba245efb893cfb [test_known19]=fd98aaef49405567d72b100cc66b5850
    [test_known25]=9ead1546b3b24df86bcde74bfef5d47e [test_rest19]=78c57799baadb5593b4deed64ed3e60d
    [test_rest25]=c8f4c50717e6ee35ad8508eeacbcc140 [test_unknown19]=6423058f848668039c86ca73655e4e32
    [audit_t19_v0]=2b4251785ccfbdbd71421cfbddaffed8 [audit_t19_fictional]=4de45d7d4c546e37dab61c8dfe0afb4d
    [probe_train_known]=91009c3f04040fa2a719b37f09e415bf [probe_train_unknown]=74399744d5a09f6b99063955b66f3715
    [probe_test_known25]=d385c30a47fb4a5ea6019458eb658d4e
    [audit_pl_fictional]=9ba35a93e1d157371287959eab6096e6 [probe_wc18]=5e5d82635c27a0df914c8a33e1e4ade4 [test_known15]=07ed465069486b7933fd568a002e9848
    [audit_t15_v0]=cab777eefaba811580723c07d2cca549 [audit_t15_fictional]=1ad8096878efc1d6cced8858b2005b84 )
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = data ] && DMD5[test_rest25]=00000000000000000000000000000000  # must refuse
for f in "${!DMD5[@]}"; do [ "$(md5sum < $D/$f.jsonl | cut -c1-32)" = "${DMD5[$f]}" ] || die "$D/$f.jsonl is not the registered data"; done
# ---- the stage's tasks ----
CELLS4=(known_real known_fake unknown_real unknown_fake)
case $STAGE in
    g0) TASKS=(base18 base24 ft18); LIMIT_OK=(00:50:00 00:50:00 00:30:00); NEEDMEM=65536 ;;
    g1) TASKS=(v18 v24); LIMIT_OK=(00:40:00 00:40:00); NEEDMEM=65536 ;;
    repro) TASKS=(mi); LIMIT_OK=(00:15:00); NEEDMEM=65536 ;;
    b1) TASKS=(v18 v24); NEEDMEM=65536 ;;
    b2) TASKS=(v18:1 v18:2 v18:3 v24:1 v24:2 v24:3); NEEDMEM=65536 ;;
    g3) TASKS=(base18 base24); LIMIT_OK=(00:30:00 00:30:00); NEEDMEM=65536 ;;
    b3) TASKS=(v18 v24); NEEDMEM=65536 ;;
    *) die "STAGE $STAGE (g0 g1 repro b1 b2 g3 b3)" ;;
esac
i=$SLURM_ARRAY_TASK_ID; [ "$i" -lt ${#TASKS[@]} ] || die "array task $i is past the stage's ${#TASKS[@]} tasks"
T=${TASKS[$i]}
[ "$EXPECT_GPU" = a5000 ] || die "every rv39 job runs on an RTX A5000 (registered), not $EXPECT_GPU"
if [ -n "$STUB" ]; then
    [[ $STUB =~ ^[a-z0-9_]+$ ]] || die "STUB $STUB"
    RUN="$CHK $C/stub_rv39_a1.py"; GPU_NAME=${STUB_GPU:?}
    TL=${STUB_TL:-$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u)}; MEM=${STUB_MEM:-${SLURM_MEM_PER_NODE:-0}}
    R=$W/rv39/results_stub/$STUB; RUNS=$W/rv39/runs_stub/$STUB
else
    RUN=$W/venv/bin/python; GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u); MEM=${SLURM_MEM_PER_NODE:-0}
    R=$W/rv39/results; RUNS=$W/rv39/runs
fi
case $GPU_NAME in *A5000*) CARD=a5000 ;; *A6000*) CARD=a6000 ;; *"PRO 6000"*) CARD=pro ;; *) die "unknown card $GPU_NAME" ;; esac
[ "$CARD" = "$EXPECT_GPU" ] || die "card $GPU_NAME is not $EXPECT_GPU"
[[ $TL =~ ^([0-9]+:)?[0-9]+:[0-9]+$ ]] || die "time limit $TL: give -t hh:mm:ss under a day"
sec() { echo $1 | awk -F: '{s = 0; for (k = 1; k <= NF; k++) s = s * 60 + $k; print s}'; }
if [ -n "${LIMIT_OK+x}" ]; then [ "$(sec $TL)" -le "$(sec ${LIMIT_OK[$i]})" ] || die "time limit $TL is over the registered ${LIMIT_OK[$i]} for $STAGE $T"; fi
[ "$MEM" -ge $NEEDMEM ] || die "host memory $MEM MB is under $NEEDMEM MB"
hfid() { case $1 in base18) echo Diamegs/PIT-4B-201812 ;; base24) echo Diamegs/PIT-4B-202412 ;; ft18|v18) echo Diamegs/PIT-4B-FT-201812 ;;
         ft24|v24) echo Diamegs/PIT-4B-FT-202412 ;; mi) echo mistralai/Mistral-7B-Instruct-v0.3 ;; esac; }
MODEL_TAG=${T%%:*}; HFID=$(hfid $MODEL_TAG)
echo "$(hostname) $GPU_NAME; STAGE $STAGE task $i = $T ($HFID); time limit $TL; memory $MEM${STUB:+; STUB $STUB}${FB_NOQUANT:+; FALLBACK no 4-bit}${FB_NOCKPT:+; FALLBACK no checkpointing}${DROP25:+; the other 180 of 2025-26 dropped}${FB_GRID1:+; FALLBACK grids one row at a time}${FB_TRAIN1:+; FALLBACK trainings one after another}"
echo "STARTED $(date +%s)"
# ---- the weights, copied once to the node's own disk (/var/tmp/<user>/<job>) and loaded from there ----
if [ -z "$STUB" ]; then
    JT=/var/tmp/zf93/$SLURM_JOB_ID; LM=$JT/model; trap 'rm -rf $JT' EXIT; trap 'rm -rf $JT; exit 143' TERM
    mkdir -p $LM; t0=$(date +%s)
    src=$(ls -d $W/hf-cache/models--${HFID/\//--}/snapshots/*/ | head -1)
    [ "$(basename $src)" = "$(cat $W/hf-cache/models--${HFID/\//--}/refs/main)" ] || die "the cache's snapshot is not refs/main"
    (cd $src && ls | xargs -P 8 -I{} cp -L {} $LM/) & wait $! || die "staging failed"
    [ "$(cd $src && ls | xargs stat -L -c '%n %s' | sort)" = "$(cd $LM && stat -c '%n %s' * | sort)" ] || die "staged sizes differ"
    echo "STAGE SECONDS $(( $(date +%s) - t0 ))"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 & SMI=$!; disown $SMI
else
    LM=/var/tmp/stub_rv39_$MODEL_TAG
fi
# ---- every process in a clean environment with exactly the registered settings ----
PIT="REMOTE_CODE=1 COMPUTE_DTYPE=bfloat16 ATTN=eager"
# amendment 1: the probes score each grid row's blank line as it reads in the prompt (END_IN_TEXT=1)
PROBE_SET="$PIT END_IN_TEXT=1"; [ -n "$FB_NOQUANT" ] && PROBE_SET="$PROBE_SET NO_QUANT=1"
TRAIN_SET="$PIT MERGE_SYSTEM=1 LORA_TARGETS=c_q,c_k,c_v,c_proj,c_fc CHAT_TEMPLATE=$C/pit_chat_template.jinja PAD_TOKEN=<|pad|>"
[ -n "$FB_NOQUANT" ] && TRAIN_SET="$TRAIN_SET NO_QUANT=1"; [ -n "$FB_NOCKPT" ] && TRAIN_SET="$TRAIN_SET GRAD_CKPT=0"
EVAL_SET="$PIT MERGE_SYSTEM=1 CHAT_TEMPLATE=$C/pit_chat_template.jinja"; [ -n "$FB_NOQUANT" ] && EVAL_SET="$EVAL_SET NO_QUANT=1"
py() {  # [SETTING=VALUE ...] -- script args...
    local extra=()
    while [ "$1" != -- ]; do extra+=("$1"); shift; done; shift
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 ${LD_LIBRARY_PATH:+LD_LIBRARY_PATH=$LD_LIBRARY_PATH} \
        ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} ${TMPDIR:+TMPDIR=$TMPDIR} PYTHONPATH=$W/code \
        HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
        ${STUB:+STUB_SCENARIO=$STUB STUB_W=$W STUB_MODEL=$MODEL_TAG} BASE_MODEL=$LM "${extra[@]}" $RUN "$@"
}
reader() { $CHK $C/read_rv39.py --w $W "$@"; }
meta() {  # out kind code settings adapter prompts rows t0 t1
    { printf 'kind\t%s\ncode\t%s\ncode_md5\t%s\nsettings\t%s\nmodel\t%s\n' "$2" "$3" "$(md5sum < $3 | cut -c1-32)" "$4" "$HFID"
      printf 'adapter\t%s\nadapter_md5\t%s\n' "$5" "$( [ -f $5/adapter_model.safetensors ] && md5sum < $5/adapter_model.safetensors | cut -c1-32)"
      printf 'prompts\t%s\nprompts_md5\t%s\nrows\t%s\n' "$6" "$(md5sum < $6 | cut -c1-32)" "$7"
      printf 'host\t%s\ngpu\t%s\ncard\t%s\njob\t%s\ntask\t%s\nstarted\t%s\nended\t%s\n' "$(hostname)" "$GPU_NAME" "$CARD" \
          "${SLURM_JOB_ID:-stub}" "$i" "$8" "$9"
    } > $1.meta
}
keep_failed() {  # file: a failed partial output is moved to failed/ with the job id, never deleted (minor 8)
    [ -e "$1" ] || return 0
    mkdir -p $R/failed; mv "$1" "$R/failed/$(basename $1).${SLURM_JOB_ID:-0}_${i}.$(date +%s)"
}
answer() {  # adapter test out [n]: one answer process; the file must hold the test's answers in its order
    local run=$1 t=$2 o=$3 t0 t1
    if [ -e $o ]; then reader --mode present --file $o --prompts $D/$t.jsonl || die "existing $o is not a complete answer file"
        grep -qx "code_md5	$(md5sum < $C/eval_one_start_rv39.py | cut -c1-32)" $o.meta || die "existing $o has no matching .meta"
        echo "exists, checked $o"; return 0; fi
    t0=$(date +%s)
    py $EVAL_SET -- $C/eval_one_start_rv39.py --mode qlora --adapter $run --prompts $D/$t.jsonl --out $o.part || { echo "FAILED (exit) $o"; keep_failed $o.part; return 1; }
    t1=$(date +%s)
    reader --mode present --file $o.part --prompts $D/$t.jsonl || { echo "FAILED (not every answer, in order) $o"; keep_failed $o.part; return 1; }
    mv $o.part $o; meta $o one_start_rv39 $C/eval_one_start_rv39.py "$EVAL_SET" $run $D/$t.jsonl "$(wc -l < $D/$t.jsonl)" $t0 $t1
    echo "wrote $o ($((t1 - t0)) s)"
}
train_group() {  # vintage cell:seed ...: train the adapters that do not exist yet (at most three), together on the card unless a
    # registered fallback says one after another; then every named adapter must exist with its trainer log
    local V=$1 x run t0 pids=() runs=() k rc=0; shift
    for x in "$@"; do
        run=$RUNS/$V/${x%%:*}_s${x##*:}
        if [ -f $run/adapter_model.safetensors ]; then echo "adapter exists, reused: $run"; else runs+=("$x"); fi
    done
    k=${#runs[@]}; [ $k -le 3 ] || die "more than three trainings in one task"
    if [ $k -gt 0 ]; then
        t0=$(date +%s)
        for x in "${runs[@]}"; do
            run=$RUNS/$V/${x%%:*}_s${x##*:}; mkdir -p $(dirname $run)
            if [ -n "$TOGETHER" ]; then
                py $TRAIN_SET -- $C/train_adapter_rv39.py --train $D/train_${x%%:*}.jsonl --eval $D/eval_small.jsonl --out $run --seed ${x##*:} \
                    > $run.trainlog 2>&1 & pids+=($!)
            else
                py $TRAIN_SET -- $C/train_adapter_rv39.py --train $D/train_${x%%:*}.jsonl --eval $D/eval_small.jsonl --out $run --seed ${x##*:} \
                    > $run.trainlog 2>&1 || rc=1
            fi
        done
        for x in "${pids[@]}"; do wait $x || rc=1; done
        for x in "${runs[@]}"; do run=$RUNS/$V/${x%%:*}_s${x##*:}; tail -3 $run.trainlog; done
        [ $rc = 0 ] || { grep -l "out of memory" $RUNS/$V/*.trainlog 2>/dev/null | sed 's/^/CUDA OUT OF MEMORY in /'; die "training failed: ${runs[*]}"; }
        echo "TRAIN SECONDS $(( $(date +%s) - t0 )) ($k $([ -n "$TOGETHER" ] && echo at once || echo one after another)) ${runs[*]}"
    fi
    for x in "$@"; do
        run=$RUNS/$V/${x%%:*}_s${x##*:}
        [ -f $run/adapter_model.safetensors ] && [ -f $run/trainer_log.json ] || die "no adapter or trainer log in $run"
    done
}
check_adapter() {  # stage vintage cell seed test...: one adapter's integrity and behaviour checks over its answer files
    local st=$1 V=$2 cell=$3 sd=$4; shift 4
    reader --mode task --stage $st --runs $RUNS/$V/${cell}_s$sd --prompts-dir $D \
        --answers $(for t in "$@"; do echo $R/answers/$V/${cell}_s${sd}__$t.json; done) --out $R/checks/${st}_${V}_${cell}_s$sd.json
}
answer_all() {  # label "adapter test out" ...: the pool, timed
    local lab=$1 t0 rc; shift; t0=$(date +%s)
    pool $ASLOTS "$@"; rc=$?
    echo "ANSWER SECONDS $(( $(date +%s) - t0 )) ($# files, $ASLOTS at once) $lab"
    return $rc
}
pool() {  # SLOTS jobs ...: run "answer a t o" commands, SLOTS at once; return non-zero if any failed
    local slots=$1 rc=0 n=0; shift
    for cmd in "$@"; do
        if [ $n -ge $slots ]; then wait -n || rc=1; n=$((n - 1)); fi
        eval "$cmd" & n=$((n + 1))
    done
    while [ $n -gt 0 ]; do wait -n || rc=1; n=$((n - 1)); done
    return $rc
}
mkdir -p $R/probe $R/answers $R/checks $RUNS
case $STAGE in
g0|g3)
    if [ $STAGE = g0 ]; then
        case $MODEL_TAG in
            base18|base24) FILES="audit_t19_v0 audit_t19_fictional probe_train_known audit_pl_fictional probe_train_unknown probe_test_known25 probe_wc18" ;;
            ft18) FILES="audit_t19_v0 audit_t19_fictional probe_test_known25" ;;
        esac
    else
        [ $MODEL_TAG != ft18 ] || die "G3 probes the two base vintages only"
        FILES="audit_t15_v0 audit_t15_fictional"
    fi
    tag=$MODEL_TAG; [ $STAGE = g3 ] && tag=${MODEL_TAG}_g3
    LOG=$R/probe/$tag.log
    # amendment 1: outputs written before the amendment (no end_in_text in their records) are never reused; move them aside first
    for f in $R/probe/${tag}__check.json $R/probe/${tag}__prefix_*.json; do
        [ -e "$f" ] || continue
        $CHK -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('end_in_text') is True else 1)" "$f" \
            || die "$f was written before amendment 1: move $R/probe and $R/checks aside before this stage"
    done
    # T5 and T6 on the first 8 questions of audit_t19_v0 (G0) or audit_t15_v0 (G3), before the files
    first=${FILES%% *}
    py $PROBE_SET -- $C/probe_rv39_a1.py --model $LM --style plain --check --prompts $D/$first.jsonl --out-dir $R/probe --tag $tag \
        >> $LOG.check 2>&1 || { tail -5 $LOG.check; die "the T5-T6 check failed to run"; }
    grep -E '^T[56] ' $LOG.check | tail -2
    # T6 is read from the check file itself (a re-run's log says only "exists"; third review, M4)
    T6=$($CHK -c "import json,sys; print(int(bool(json.load(open(sys.argv[1]))['t6_pass'])))" $R/probe/${tag}__check.json) || die "no T5-T6 record"
    GBN=36; [ -n "$FB_GRID1" ] && GBN=1
    # one grid mode for the whole job: a grid computed in the other mode (or without its sidecar) is moved aside and computed again
    for f in $FILES; do
        g=$R/probe/${tag}__grid_$f.json; sc=$R/probe/${tag}__prefix_$f.json
        [ -e $g ] || continue
        m=$($CHK -c "import json,sys; print(json.load(open(sys.argv[1])).get('grid_batch'))" $sc 2>/dev/null || echo none)
        [ "$m" = "$GBN" ] || { echo "grid $g was computed in mode $m, not $GBN: moved aside"; keep_failed $g; keep_failed $sc; }
    done
    GB=(); [ $GBN = 1 ] && GB=(GRID_BATCH=1)
    MODES="gen grid"
    if [ "$T6" = 0 ] && [ $GBN != 1 ]; then
        MODES="gen"; echo "T6 FAILED: no grid is computed padded; this job writes its greedy files only"
    fi
    t0=$(date +%s)
    py $PROBE_SET "${GB[@]}" -- $C/probe_rv39_a1.py --model $LM --style plain --modes $MODES --batch 1 --max-new 8 --out-dir $R/probe --tag $tag \
        --prompts $(for f in $FILES; do echo $D/$f.jsonl; done) >> $LOG 2>&1 || { tail -5 $LOG; die "the probe failed"; }
    echo "PROBE SECONDS $(( $(date +%s) - t0 )) ($FILES; modes $MODES; grid mode $GBN)"
    grep -E '^(loaded|prefix mismatches|wrote|exists)' $LOG | tail -40
    if [ "$MODES" = gen ]; then
        echo "RV39 T6 FAILED $STAGE $T: run every probe job of the stage again with FB_GRID1=1 (registered); greedy files kept"; exit 6
    fi
    # amendment 1: every grid record and the T5-T6 record must show the switch on and the blank line scored as [198, 198]
    $CHK -c "import json,sys; d,t=sys.argv[1],sys.argv[2]; bad=[f for f in sys.argv[3:] if (lambda x: x.get('end_in_text') is not True or x.get('end_ids') != [198, 198])(json.load(open(f'{d}/{t}__prefix_{f}.json')))]; c=json.load(open(f'{d}/{t}__check.json')); bad += [] if c.get('end_in_text') is True else ['check']; print('END CHECK', 'PASS' if not bad else 'FAIL ' + ' '.join(bad)); sys.exit(1 if bad else 0)" \
        $R/probe $tag $FILES || { echo "RV39 TECHNICAL CHECK FAILED $STAGE $T (amendment 1: a grid not scored with the in-text blank line)"; exit 3; }
    reader --mode tech --dir $R/probe --tag $tag --check-json $R/probe/${tag}__check.json --grid-batch $GBN --files $FILES --data $D \
        --out $R/checks/${tag}__tech.json || { echo "RV39 TECHNICAL CHECK FAILED $STAGE $T"; exit 3; }
    ;;
g1)
    V=$MODEL_TAG
    train_group $V known_real:42 known_fake:42 unknown_real:42
    o=$R/answers/$V/known_real_s42__test_unknown19.json; rp=$R/answers/$V/g1_repeats; mkdir -p $R/answers/$V $rp
    cmds=("answer $RUNS/$V/known_real_s42 test_unknown19 $o")
    for k in $(seq 2 $ASLOTS); do cmds+=("answer $RUNS/$V/known_real_s42 test_unknown19 $rp/known_real_s42__test_unknown19_rep$k.json"); done
    t0=$(date +%s)
    pool $ASLOTS "${cmds[@]}" || { echo "RV39 FAILED $STAGE $T"; exit 1; }
    echo "ANSWER3 SECONDS $(( $(date +%s) - t0 )) ($ASLOTS at once; test_unknown19)"
    reader --mode determinism --answers $o $(for k in $(seq 2 $ASLOTS); do echo $rp/known_real_s42__test_unknown19_rep$k.json; done) \
        --out $R/checks/g1_${V}_determinism.json
    reader --mode task --stage g1 --answers $o --prompts $D/test_unknown19.jsonl --runs $RUNS/$V/known_real_s42 --out $R/checks/g1_$V.json
    rc=$?; [ $rc = 0 ] || { echo "RV39 G1 CHECK rc=$rc $T (1 integrity, 4 format gate)"; exit $rc; }
    for c in known_fake unknown_real; do  # the other two adapters trained at G1: the loss rule now, their answers in batch 1
        reader --mode task --stage g1 --runs $RUNS/$V/${c}_s42 --out $R/checks/g1_${V}_${c}_loss.json || { echo "RV39 G1 CHECK (loss) $V $c"; exit 1; }
    done
    ;;
repro)
    ref=$W/rv39/ref/known_real_s45__test_known19.json; rad=$W/runs_r10s/mi/known_real_s45
    [ "$(md5sum < $ref | cut -c1-32)" = 223b443833ab397d826c16eda1c82931 ] || die "the saved answers are not the restored file"
    [ -n "$STUB" ] || [ "$(md5sum < $rad/adapter_model.safetensors | cut -c1-32)" = 89e7489748bbface5b80242ed78999c3 ] || die "the adapter is not the saved run's"
    o=$R/answers/reproduce__test_known19.json; mkdir -p $R/answers
    [ -e $o ] || { py -- $W/code/rv17/eval_one_start.py --mode qlora --adapter $rad --prompts $D/test_known19.jsonl --out $o.part --limit 8 \
        || die "the reproduction failed"; mv $o.part $o; }
    reader --mode repro --file $o --ref $ref --out $R/checks/repro.json || { echo "RV39 REPRODUCTION FAILED"; exit 3; }
    ;;
b1|b2)
    if [ $STAGE = b1 ]; then
        V=$T; ADS=(known_real:42 known_fake:42 unknown_real:42 unknown_fake:42)
        # normally G1 trained three of the four; any missing are trained here, at most three together
        miss=(); for x in "${ADS[@]}"; do [ -f $RUNS/$V/${x%%:*}_s42/adapter_model.safetensors ] || miss+=($x); done
        [ ${#miss[@]} -le 3 ] || { train_group $V "${miss[@]:0:3}"; miss=("${miss[@]:3}"); }
        train_group $V "${ADS[@]}"
    else
        IFS=: read -r V G <<< "$T"
        case $G in 1) ADS=(known_real:43 known_fake:43 unknown_real:43) ;; 2) ADS=(unknown_fake:43 known_real:44 known_fake:44) ;;
                   3) ADS=(unknown_real:44 unknown_fake:44) ;; esac
        train_group $V "${ADS[@]}"
    fi
    TESTS=(test_known19 test_rest19 test_known25 test_rest25); [ -n "$DROP25" ] && TESTS=(test_known19 test_rest19 test_known25)
    mkdir -p $R/answers/$V; cmds=()
    for x in "${ADS[@]}"; do for t in "${TESTS[@]}"; do
        cmds+=("answer $RUNS/$V/${x%%:*}_s${x##*:} $t $R/answers/$V/${x%%:*}_s${x##*:}__$t.json"); done; done
    answer_all "$STAGE $T" "${cmds[@]}" || { echo "RV39 FAILED $STAGE $T"; exit 1; }
    rc=0
    for x in "${ADS[@]}"; do check_adapter $STAGE $V ${x%%:*} ${x##*:} "${TESTS[@]}" || rc=1; done
    [ $rc = 0 ] || { echo "RV39 INTEGRITY FAILED $STAGE $T"; exit 1; }
    ;;
b3)
    V=$T; ADS=()
    for c in "${CELLS4[@]}"; do for s in 42 43 44; do ADS+=($c:$s); done; done
    for x in "${ADS[@]}"; do [ -f $RUNS/$V/${x%%:*}_s${x##*:}/adapter_model.safetensors ] || die "batch 3 needs the adapter $V ${x%%:*}_s${x##*:}"; done
    mkdir -p $R/answers/$V; cmds=()
    for x in "${ADS[@]}"; do cmds+=("answer $RUNS/$V/${x%%:*}_s${x##*:} test_known15 $R/answers/$V/${x%%:*}_s${x##*:}__test_known15.json"); done
    answer_all "b3 $T" "${cmds[@]}" || { echo "RV39 FAILED $STAGE $T"; exit 1; }
    rc=0
    for x in "${ADS[@]}"; do check_adapter b3 $V ${x%%:*} ${x##*:} test_known15 || rc=3; done
    [ $rc = 0 ] || { echo "RV39 INTEGRITY FAILED b3 $T"; exit 3; }
    ;;
esac
[ -n "${SMI:-}" ] && kill $SMI 2>/dev/null
echo "ENDED $(date +%s)"
echo "RV39 DONE $STAGE $T"
