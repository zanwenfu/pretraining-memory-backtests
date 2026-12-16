#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=65536
#SBATCH --exclude=compsci-cluster-fitz-[01,20,31,32,33,34]
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv46/%x-%j.out
# Round rv46, a forecaster with real skill (notes/predictions_rv46_skill_forecaster.md). One task per job (one model, one stage).
# A copy of rerun/rv38/rv38_job_a2.sbatch (md5 3351246dd393a403ff8cf349b43ed3c6), form SR only. Changed, and only this:
#   - the prompts: data/prompts_rv46 (rv38's score-first files with the Dixon-Coles line); training train_SR_dc / eval_SR_dc;
#   - the pins: code/rv46/PINNED_MD5_rv46.txt (every rv46 file, rv38's and rv32's data it reads, the study code; md5sum -c), instead
#     of an inline table (the laptop's bash 3.2 has no associative arrays; the stand-in path runs there);
#   - one job per task (no arrays); excluded nodes fitz-01, -20, -31, -32 and now -33, -34 (slow staging in rv45; review, minor);
#   - the tasks: train (pilot, b1, b2, b3), scoreanchor (pilot: rv38's l3i and mn SR seed-42 adapters on rv38's own first 40 rows of
#     the four tests; review M3), trainanchor (pilot: rv38's l3i SR run retrained at seed 42 without the line; review M3), noline
#     (after batch 3, only if released: the two knowing seed-42 adapters on rv38's 2025-26 files, no line; review M10, reported only);
#   - the pilot's rows: one scorer call on the first 40 rows of each test (head40_*), the 8 longest prompts of each (long_*; review
#     M4) and, for the knowing models, the 260 after-cutoff pilot matches (test_pilot_dc; review M7); answers on the two names-shown
#     head40 files; the full-pass check on 4 prompts of two tests (the one-at-a-time check is not repeated: registration, Pilot);
#   - the memory fallback (review M4): a tag in logs/rv46/memfix_rv46.txt is scored through code/rv46/fp_mem_rv46.py
#     (PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True and torch.cuda.empty_cache() between prompts; same code, same batch shape);
#   - the card's peak memory (nvidia-smi, each minute) printed at the end as "CARD PEAK MiB <n>".
# Draft 2 (second review, B2): a retry keeps every output that passes read_rv46.py's check and whose .meta names this task's kind,
# code, adapter, training file, prompts, seed and stage (rv38's behaviour), and does only the missing work; a retry may run under the
# one line of logs/rv46/retry_rv46.tsv for its task ("<stage> <tag> <task> <hh:mm:ss>", written once by the coordinator by the
# registered formula, checked by the guard); every start is counted in $R/<tag>/.attempts_<task>_s<seed>, and a third start (a second
# retry) is refused. The memory-fallback file is written before the pilot (o7i; review 2 M5).
# Unchanged from rv38: the models and revisions, their settings, the 4-bit load, the scorer form_probs_a1.py (float32 with TF32 for SR,
# a byte copy, md5 c944aa0a83fd9476c94d46bc81dd0ba1), form SR's scorer alone then the two answer processes, the answer codes and
# decoding (MAX_NEW 24), the 8-answer reproduction of each model's main-design anchor on this card, staging to the node's disk, the
# offline Hub, the refusals (tokens, settings in the environment, card, limit, unregistered values, a second run, a changed adapter).
# Submit only through code/rv46/submit_rv46.sh (--export=NONE,TAG=..,STAGE=..,TASK=..,EXPECT_GPU=a5000).
# STUB=<scenario> (dry run, no GPU): model calls go to code/rv46/stub_rv46.py; W, the card, the limit and the pins come from STUB_*.
set -uo pipefail
T_START=$(date +%s)
W=/usr/project/xtmp/zf93/parser-rescue-dec7
STUB=${STUB:-}
[ -n "$STUB" ] && W=${STUB_W:?STUB_W}
cd "$W" || exit 2
die() { echo "RV46 REFUSED: $*"; exit 2; }
for v in TAG STAGE TASK EXPECT_GPU; do eval "x=\${$v:-}"; [ -n "$x" ] || die "$v must be given (submit with --export=NONE,...)"; done
for v in BASE_MODEL COMPUTE_DTYPE ENABLE_THINKING MERGE_SYSTEM ATTN MAX_NEW REP_PENALTY PROBE_TOKENS GRID_LEAD MULTIMODAL LIMIT EPOCHS SLOTS \
         HF_TOKEN HUGGING_FACE_HUB_TOKEN PYTORCH_CUDA_ALLOC_CONF; do
    eval "x=\${$v+set}"; [ -z "$x" ] || die "$v is set in the job's environment; submit with --export=NONE"
done
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
case $STAGE in pilot) PILOT=1; SEED=42 ;; b1) PILOT=; SEED=42 ;; b2) PILOT=; SEED=43 ;; b3) PILOT=; SEED=44 ;; noline) PILOT=; SEED=42 ;;
               *) die "STAGE $STAGE" ;; esac
case $STAGE:$TASK in
    pilot:train|b1:train|b2:train|b3:train) ;;
    pilot:scoreanchor) [ "$TAG" = l3i ] || [ "$TAG" = mn ] || die "the scorer anchors are l3i and mn only" ;;
    pilot:trainanchor) [ "$TAG" = l3i ] || die "the training anchor is l3i only" ;;
    noline:noline) [ "$TAG" = l3i ] || [ "$TAG" = mn ] || die "the no-line scoring is l3i and mn only" ;;
    *) die "task $TASK is not registered at stage $STAGE" ;;
esac
case $TAG in
    l3i) KIND=one_start; HFID=meta-llama/Meta-Llama-3-8B-Instruct; SET=""; REV=8afb486c1db24fe5011ec46dfbe5b5dccdb575c2; KNOWING=1 ;;
    mn)  KIND=one_start; HFID=mistralai/Mistral-Nemo-Instruct-2407; SET="MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16"; REV=04d8a90549d23fc6bd7f642064003592df51e9b3; KNOWING=1 ;;
    q7i) KIND=original;  HFID=Qwen/Qwen2.5-7B-Instruct; SET=""; REV=a09a35458c702b33eeacc393d103063234e8bc28; KNOWING= ;;
    o7i) KIND=original;  HFID=allenai/OLMo-2-1124-7B-Instruct; SET="COMPUTE_DTYPE=bfloat16"; REV=470b1fba1ae01581f270116362ee4aa1b97f4c84; KNOWING= ;;
    *) die "TAG $TAG (only l3i, mn, q7i, o7i)" ;;
esac
[ "$EXPECT_GPU" = a5000 ] || die "every run is registered on the A5000, not $EXPECT_GPU"
MD=$W/hf-cache/models--${HFID/\//--}
if [ -z "$STUB" ]; then
    [ "$(cat $MD/refs/main 2>/dev/null)" = "$REV" ] && [ -f $MD/snapshots/$REV/config.json ] || die "$HFID is not cached at the registered revision $REV"
fi
case $KIND in one_start) C=code/rv17/eval_one_start.py ;; original) C=code/eval_adapter.py ;; esac
TR=code/train_adapter.py; FP=code/rv46/form_probs_a1.py; FPM=code/rv46/fp_mem_rv46.py
D=data/prompts_rv46
LOGS=logs/rv46
PINS=code/rv46/PINNED_MD5_rv46.txt
if [ -n "$STUB" ]; then PINS=${STUB_PINS:-$PINS}; LOGS=${STUB_LOGS:-/nonexistent}; fi
[ -f "$PINS" ] || die "no $PINS"
for f in $TR $C $FP $FPM code/rv46/read_rv46.py code/rv46/rv38_forms.py $D/train_SR_dc.jsonl $D/eval_SR_dc.jsonl; do
    grep -q "  $f\$" "$PINS" || die "$f is not pinned in $PINS"
done
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = md5 ] && printf 'x' >> "$W/$TR"  # dry run only: a changed study file must be refused
PT=${TMPDIR:-/tmp}/rv46_pins_$$.txt
md5sum -c --quiet "$PINS" > $PT 2>&1 || { cat $PT; rm -f $PT; die "a pinned file differs from $PINS"; }
rm -f $PT
if [ -n "$STUB" ]; then
    [[ $STUB =~ ^[a-z0-9_]+$ ]] || die "STUB $STUB"
    RUN="${STUB_PY:?STUB_PY} code/rv46/stub_rv46.py"; GPU_NAME=${STUB_GPU:?STUB_GPU}; TL=${STUB_TL:?STUB_TL}; MEM=${STUB_MEM:-65536}
    R=results_rv46_stub/$STUB${PILOT:+_pilot}; RUNS=runs_rv46_stub/$STUB${PILOT:+_pilot}
else
    RUN=venv/bin/python; GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u); MEM=${SLURM_MEM_PER_NODE:-0}
    R=results_rv46${PILOT:+_pilot}; RUNS=runs_rv46${PILOT:+_pilot}
fi
ATTF=$R/$TAG/.attempts_${TASK}_s${SEED}  # one line per start of this task (review 2, B2)
NATT=0; [ -f $ATTF ] && NATT=$(wc -l < $ATTF | tr -d ' ')
case $GPU_NAME in *A5000*) CARD=a5000 ;; *A6000*) CARD=a6000 ;; *"PRO 6000"*) CARD=pro ;; *) die "unknown card $GPU_NAME" ;; esac
[ "$CARD" = "$EXPECT_GPU" ] || die "card $GPU_NAME is not $EXPECT_GPU"
[[ $TL =~ ^([0-9]+:)?[0-9]+:[0-9]+$ ]] || die "time limit $TL: give -t hh:mm:ss under a day"
secs() { local IFS=:; local p=($1); [ ${#p[@]} = 2 ] && p=(0 ${p[@]}); echo $(( 10#${p[0]} * 3600 + 10#${p[1]} * 60 + 10#${p[2]} )); }
if [ -n "$PILOT" ]; then  # the registered pilot limits (review M5; 1.3 x the estimate from rv38's logs + 0:10:00, price_rv46.py)
    case $TASK:$TAG in train:l3i) TMAX=0:50:00 ;; train:mn) TMAX=1:00:00 ;; train:*) TMAX=0:45:00 ;; scoreanchor:mn) TMAX=0:30:00 ;;
                        scoreanchor:*) TMAX=0:25:00 ;; trainanchor:*) TMAX=0:25:00 ;; esac
else  # the restated limits (read_rv46.py reprice: 1.3 x the restated time + 0:10:00, rounded up to the minute, at least 0:20:00)
    LIMF=$LOGS/limits_rv46.tsv
    TMAX=$(awk -v s=$STAGE -v t=$TAG '$1 == s && $2 == t {print $3}' $LIMF 2>/dev/null)
    [ -n "$TMAX" ] && [ $(echo "$TMAX" | wc -l) = 1 ] || die "no single restated limit for $STAGE $TAG in $LIMF"
fi
RETRYF=$LOGS/retry_rv46.tsv  # a retried task's limit (review 2, B2): one line per task at most, written once by the coordinator
if [ -f $RETRYF ]; then
    grep -qvE '^(pilot|b1|b2|b3|noline) (l3i|mn|q7i|o7i) (train|scoreanchor|trainanchor|noline) [0-9]+:[0-9]{2}:[0-9]{2}$' $RETRYF \
        && die "$RETRYF holds a line other than '<stage> <tag> <task> <hh:mm:ss>'"
    nr=$(awk -v s=$STAGE -v t=$TAG -v k=$TASK '$1 == s && $2 == t && $3 == k' $RETRYF | wc -l | tr -d ' ')
    [ "$nr" -le 1 ] || die "$RETRYF holds $nr lines for $STAGE $TAG $TASK (one at most)"
    if [ "$nr" = 1 ]; then
        [ "$NATT" = 1 ] || die "$RETRYF lists $STAGE $TAG $TASK, but this is not its one retry (starts so far: $NATT)"
        TMAX=$(awk -v s=$STAGE -v t=$TAG -v k=$TASK '$1 == s && $2 == t && $3 == k {print $4}' $RETRYF)
    fi
fi
[ $(secs $TL) -le $(secs $TMAX) ] || die "time limit $TL is above the registered $TMAX"
[ "$MEM" -ge 65536 ] || die "host memory $MEM MB is under 65536 MB"
CUTF=$LOGS/cut_rv46.txt  # lines "<stage> <tag>" the release rule cut; a cut task is refused
[ -f $CUTF ] && grep -qx "$STAGE $TAG" $CUTF && die "$STAGE $TAG is listed as cut in $CUTF"
SCORER=$FP
MEMF=$LOGS/memfix_rv46.txt  # the registered memory fallback (review M4): "o7i", written by the coordinator before the pilot (review 2 M5)
if [ -f $MEMF ]; then
    grep -qvxE 'l3i|mn|q7i|o7i' $MEMF && die "$MEMF holds a line other than a model tag"
    grep -qx "$TAG" $MEMF && SCORER=$FPM
fi
echo "$(hostname) $GPU_NAME; STAGE $STAGE TASK $TASK TAG $TAG SEED $SEED; KIND $KIND; limit $TL (max $TMAX); R $R; SCORER $SCORER${STUB:+; STUB $STUB}; JOB ${SLURM_JOB_ID:-stub}"
DONE=$R/$TAG/.done_${TASK}_s${SEED}
[ -e $DONE ] && die "this task already finished ($DONE); a second run is refused (a retry is only for a task that did not finish)"
[ "$NATT" -ge 2 ] && die "this task has started twice already ($ATTF): its one retry is used, a second retry is refused (the task is missing)"
mkdir -p $R/$TAG; echo "$(date +%s) ${SLURM_JOB_ID:-stub}" >> $ATTF
echo "START $((NATT + 1)) of at most 2$([ $NATT = 1 ] && echo ' (the retry: finished outputs that check are kept)')"
if [ -z "$STUB" ]; then
    LM=/var/tmp/zf93_rv46_${SLURM_JOB_ID}; trap 'rm -rf $LM' EXIT; trap 'rm -rf $LM; exit 143' TERM
    mkdir -p $LM; t0=$(date +%s)
    src=$MD/snapshots/$REV/
    (cd $src && ls | grep -v '^original$' | xargs -P 8 -I{} cp -L {} $LM/) & wait $! || die "staging failed"
    [ "$(cd $src && ls | grep -v '^original$' | xargs stat -L -c '%n %s' | sort)" = "$(cd $LM && stat -c '%n %s' * | sort)" ] || die "staged sizes differ"
    echo "STAGE SECONDS $(( $(date +%s) - t0 ))"
    SMI_LOG=/var/tmp/zf93_rv46_smi_${SLURM_JOB_ID}.txt
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 > $SMI_LOG & SMI=$!; disown $SMI
else
    LM=/var/tmp/stub_rv46_$TAG; SMI_LOG=${STUB_SMI:-/nonexistent}; echo "STAGE SECONDS 0"
fi
STUBENV=()
[ -n "$STUB" ] && STUBENV=(STUB_SCENARIO=$STUB STUB_TAG=$TAG STUB_SEED=$SEED STUB_W=$W "STUB_BREAK=${STUB_BREAK:-}")
py() {  # [SETTING=VALUE ...] -- script args...: one process in a clean environment holding only the model's settings
    local extra=()
    while [ "$1" != -- ]; do extra+=("$1"); shift; done; shift
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 ${LD_LIBRARY_PATH:+LD_LIBRARY_PATH=$LD_LIBRARY_PATH} \
        ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} ${TMPDIR:+TMPDIR=$TMPDIR} \
        HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
        ${STUBENV[@]+"${STUBENV[@]}"} BASE_MODEL=$LM $SET ${extra[@]+"${extra[@]}"} $RUN "$@"
}
if [ -n "$STUB" ]; then CHK="$STUB_PY code/rv46/read_rv46.py"; else CHK="$W/anvenv/bin/python -B code/rv46/read_rv46.py"; fi
WANT_ARITH="float32 with TF32 products (version a1: forms T and SR)"
TRF=$D/train_SR_dc.jsonl; EVF=$D/eval_SR_dc.jsonl
meta() {  # out kind code settings adapter prompts rows t0 t1
    { printf 'kind\t%s\ncode\t%s\ncode_md5\t%s\nsettings\t%s\nmodel\t%s\ntag\t%s\nform\tSR\nseed\t%s\nstage\t%s\ntask\t%s\n' \
          "$2" "$3" "$(md5sum < $3 | cut -c1-32)" "$4" "$HFID" "$TAG" "$SEED" "$STAGE" "$TASK"
      printf 'adapter\t%s\nadapter_md5\t%s\ntrain_file\t%s\ntrain_md5\t%s\n' "$5" "$(md5sum < $5/adapter_model.safetensors | cut -c1-32)" \
          "$TRF" "$(md5sum < $TRF | cut -c1-32)"
      printf 'prompts\t%s\nprompts_md5\t%s\nrows\t%s\n' "$6" "$(md5sum < $6 | cut -c1-32)" "$7"
      printf 'host\t%s\ngpu\t%s\ncard\t%s\njob\t%s\nstarted\t%s\nended\t%s\n' "$(hostname)" "$GPU_NAME" "$CARD" "${SLURM_JOB_ID:-stub}" "$8" "$9"
    } > $1.meta
}
mkdir -p $R/$TAG/probs $RUNS/$TAG
# ---- pilot, every training task: the main design's answers reproduced on this card at full length (rv38's anchors) ----
if [ -n "$PILOT" ] && [ "$TASK" = train ]; then
    case $TAG in
        l3i) rad=runs_r10s/l3i/known_real_s45; ref=results_rv30/l3i/known_real_s45__test_rest19.json; rp=data/prompts_rv30/test_rest19.jsonl ;;
        q7i) rad=runs_r8h1/q7i/known_real_s42; ref=results_rv30/q7i/known_real_s42__test_rest19.json; rp=data/prompts_rv30/test_rest19.jsonl ;;
        o7i) rad=runs_r22/o7i/known_real_s42; ref=results_rv30/o7i/known_real_s42__test_rest19.json; rp=data/prompts_rv30/test_rest19.jsonl ;;
        mn)  rad=runs_rv22/mn/known_real_s42; ref=results_rv22/mn/one_start/known_real_s42__test_known19.json; rp=data/prompts_r7f2/test_known19.jsonl ;;
    esac
    ramd5=$(md5sum < $rad/adapter_model.safetensors | cut -c1-32)
    if [ -f $ref.meta ]; then
        grep -qx "card	$CARD" $ref.meta && grep -qx "kind	$KIND" $ref.meta && grep -qx "adapter	$rad" $ref.meta \
            && grep -qx "adapter_md5	$ramd5" $ref.meta && grep -qx "settings	BASE_MODEL=$HFID${SET:+ $SET}" $ref.meta \
            || die "the reference $ref was not made on the $CARD with KIND $KIND from $rad (adapter md5 $ramd5, settings BASE_MODEL=$HFID${SET:+ $SET})"
    else
        grep -qx "$ref	$CARD	$KIND	$rad	$ramd5" code/rv46/anchor_cards_rv46.tsv || die "no .meta for $ref and no line in code/rv46/anchor_cards_rv46.tsv"
    fi
    o=$R/$TAG/reproduce__$(basename $rp .jsonl).json
    t0=$(date +%s)
    if [ ! -f $o ]; then
        py -- $C --mode qlora --adapter $rad --prompts $rp --out $o.part --limit 8 || die "the reproduction failed"
        mv $o.part $o
    fi
    echo "REPRODUCE SECONDS $(( $(date +%s) - t0 ))"
    $CHK reproduce $o $ref || echo "REPRODUCE MISS (recorded; the registered rule decides)"
fi
# ---- the scorer anchors (pilot): rv38's SR seed-42 adapter of TAG on rv38's own first 40 rows of the four tests ----
if [ "$TASK" = scoreanchor ]; then
    run=runs_rv38/$TAG/SR_s42
    case $TAG in l3i) want=940b810a150aa8d8710bf4dd02d9d380 ;; mn) want=3256fdcb869253a80ce57eb366e403a6 ;; esac
    [ -n "$STUB" ] && want=$(md5sum < $run/adapter_model.safetensors | cut -c1-32)
    [ "$(md5sum < $run/adapter_model.safetensors | cut -c1-32)" = "$want" ] || die "$run is not rv38's pilot adapter (md5 $want)"
    o=$R/$TAG/anchor; [ -d $o ] && mv $o $o.attempt_$(date +%s)  # a retry rescores the anchor whole (the earlier files kept aside)
    mkdir -p $o
    t0=$(date +%s)
    py -- $FP --form SR --adapter $run --out-dir $o --name SR_s42 --limit 40 \
        --prompts data/prompts_rv32/test_all19.jsonl data/prompts_rv32/test_all19_mask.jsonl data/prompts_rv32/test_all25.jsonl data/prompts_rv32/test_all25_mask.jsonl \
        > $o/fp.log 2>&1 || die "the scorer failed: $(tail -3 $o/fp.log)"
    grep -E '^(wrote |PEAK CARD MEMORY|SCORING ARITHMETIC)' $o/fp.log
    [ "$(grep -c '^prefix mismatches: 0$' $o/fp.log)" = 4 ] || die "scorer prefix mismatches"
    grep -q "^SCORING ARITHMETIC $WANT_ARITH;" $o/fp.log || die "the scorer did not run in '$WANT_ARITH'"
    echo "ANCHOR SECONDS $(( $(date +%s) - t0 ))"
    $CHK scoreanchor --new $o --old results_rv38/$TAG/probs --n 40 --out $o/anchor.json || echo "SCORER ANCHOR: see the reading above"
    touch $DONE; [ -n "${SMI:-}" ] && kill $SMI 2>/dev/null; echo "JOB SECONDS $(( $(date +%s) - T_START ))"; echo "RV46 DONE scoreanchor $TAG"; exit 0
fi
# ---- training (pilot, b2, b3; batch 1 finds the pilot's adapter copied in) or the training anchor (rv38's file, no line) ----
if [ "$TASK" = trainanchor ]; then run=$RUNS/$TAG/anchor_SR_s42; TRF=data/prompts_rv38/train_SR.jsonl; EVF=data/prompts_rv38/eval_SR.jsonl
elif [ "$TASK" = noline ]; then run=$RUNS/$TAG/SR_s42  # batch 1's copy of the pilot adapter (runs_rv46; the stand-in tree in a dry run)
else run=$RUNS/$TAG/SR_s${SEED}; fi
INPUTS="$(md5sum < $TR | cut -c1-32) $(md5sum < $TRF | cut -c1-32) $(md5sum < $EVF | cut -c1-32) $HFID $SET SEED=$SEED"
if [ ! -f $run/adapter_model.safetensors ]; then
    [ "$TASK" = noline ] && die "the no-line scoring needs the seed-42 adapter in $run"
    [ "$STAGE" = b1 ] && die "batch 1 must find the pilot's adapter copied into $run"
    t0=$(date +%s)
    py -- $TR --train $TRF --eval $EVF --out $run --seed $SEED || die "training failed"
    echo "TRAIN SECONDS $(( $(date +%s) - t0 ))"
    echo "$INPUTS" > $run/train_inputs_rv46.txt
fi
[ -f $run/train_inputs_rv46.txt ] && [ "$(cat $run/train_inputs_rv46.txt)" = "$INPUTS" ] \
    || die "the adapter in $run was not trained from today's registered code, data and settings (a pilot adapter reused after a change)"
[ -f $run/adapter_model.safetensors ] && [ -f $run/trainer_log.json ] || die "no adapter or trainer log in $run"
$CHK losses $run/trainer_log.json || die "the training loss rule failed in $run"
if [ "$TASK" = trainanchor ]; then
    $CHK anchor $run/trainer_log.json runs_rv38/l3i/SR_s42/trainer_log.json || echo "TRAINING ANCHOR MISS (recorded; Q5 reads 'not completed')"
    touch $DONE; [ -n "${SMI:-}" ] && kill $SMI 2>/dev/null; echo "JOB SECONDS $(( $(date +%s) - T_START ))"; echo "RV46 DONE trainanchor"; exit 0
fi
# ---- the rows (the scorer alone on the card) and the answers (two processes at once, after it) ----
if [ "$TASK" = noline ]; then
    OUTD=$R/$TAG/noline; PFILES="data/prompts_rv32/test_all25.jsonl data/prompts_rv32/test_all25_mask.jsonl"; ANS=""
elif [ -n "$PILOT" ]; then
    OUTD=$R/$TAG/probs
    PFILES="$D/head40_test_all19_dc.jsonl $D/head40_test_all19_mask_dc.jsonl $D/head40_test_all25_dc.jsonl $D/head40_test_all25_mask_dc.jsonl"
    PFILES="$PFILES $D/long_test_all19_dc.jsonl $D/long_test_all19_mask_dc.jsonl $D/long_test_all25_dc.jsonl $D/long_test_all25_mask_dc.jsonl"
    [ -n "$KNOWING" ] && PFILES="$PFILES $D/test_pilot_dc.jsonl"
    ANS="head40_test_all19_dc head40_test_all25_dc"
else
    OUTD=$R/$TAG/probs
    PFILES="$D/test_all19_dc.jsonl $D/test_all19_mask_dc.jsonl $D/test_all25_dc.jsonl $D/test_all25_mask_dc.jsonl"
    ANS="test_all19_dc test_all25_dc"
fi
mkdir -p $OUTD
kept() {  # out prompts kind code: an existing output is kept only if its .meta names this task's kind, code, adapter, training file,
          # prompts, seed and stage, and it passes the reader's check (rv38's rule; review 2, B2)
    local o=$1 p=$2 k=$3 c=$4
    [ -f $o.meta ] || return 1
    grep -qx "kind	$k" $o.meta && grep -qx "code_md5	$(md5sum < $c | cut -c1-32)" $o.meta && grep -qx "train_md5	$(md5sum < $TRF | cut -c1-32)" $o.meta \
        && grep -qx "adapter_md5	$(md5sum < $run/adapter_model.safetensors | cut -c1-32)" $o.meta && grep -qx "prompts_md5	$(md5sum < $p | cut -c1-32)" $o.meta \
        && grep -qx "seed	$SEED" $o.meta && grep -qx "stage	$STAGE" $o.meta || return 1
    if [ $k = probs ]; then $CHK probs $o $p > /dev/null; else $CHK answers $o $p > /dev/null; fi
}
rows() {
    local tmp=$OUTD/.part_SR_s${SEED} t0 t1 p o n todo=""
    for p in $PFILES; do
        o=$OUTD/SR_s${SEED}__$(basename $p .jsonl).json
        if [ -e $o ]; then
            kept $o $p probs $SCORER && { echo "exists, checked $o"; continue; }
            echo "FAILED (an existing output does not check or its record names another task: $o)"; return 1
        fi
        todo="$todo $p"
    done
    [ -z "$todo" ] && { echo "exists, checked every row file"; return 0; }
    rm -rf $tmp; mkdir -p $tmp; t0=$(date +%s)
    py -- $SCORER --form SR --adapter $run --out-dir $tmp --name SR_s${SEED} --prompts $todo > $tmp.log 2>&1 || { echo "FAILED (exit) rows"; tail -5 $tmp.log; return 1; }
    t1=$(date +%s)
    n=$(echo $todo | wc -w)
    [ "$(grep -c '^prefix mismatches: 0$' $tmp.log)" = $n ] || { echo "FAILED (prefix mismatches) rows"; return 1; }
    grep -E '^(wrote |PEAK CARD MEMORY|SCORING ARITHMETIC|MEMORY FALLBACK)' $tmp.log
    grep -q "^SCORING ARITHMETIC $WANT_ARITH;" $tmp.log || { echo "FAILED (scoring arithmetic) not '$WANT_ARITH'"; return 1; }
    mv $tmp.log $OUTD/SR_s${SEED}.log$([ $NATT = 1 ] && echo .retry)
    for p in $todo; do
        o=$OUTD/SR_s${SEED}__$(basename $p .jsonl).json
        $CHK probs $tmp/$(basename $o) $p || { echo "FAILED (rows check) $o"; return 1; }
        mv $tmp/$(basename $o) $o; meta $o probs $SCORER "BASE_MODEL=$HFID $SET" $run $p "$(wc -l < $p | tr -d ' ')" $t0 $t1
        printf 'arithmetic\t%s\n' "$WANT_ARITH" >> $o.meta
    done
    rmdir $tmp
    echo "PROBS SECONDS $((t1 - t0)) ($n files)"
}
answer() {  # stem
    local p=$D/$1.jsonl o=$R/$TAG/SR_s${SEED}__$1.json t0 t1
    if [ -e $o ]; then
        kept $o $p $KIND $C && { echo "exists, checked $o"; return 0; }
        echo "FAILED (an existing answer file does not check or its record names another task: $o)"; return 1
    fi
    t0=$(date +%s)
    py MAX_NEW=24 -- $C --mode qlora --adapter $run --prompts $p --out $o.part || { echo "FAILED (exit) $o"; rm -f $o.part; return 1; }
    t1=$(date +%s)
    $CHK answers $o.part $p || { echo "FAILED (answers check) $o"; rm -f $o.part; return 1; }
    mv $o.part $o; meta $o $KIND $C "BASE_MODEL=$HFID $SET MAX_NEW=24" $run $p "$(wc -l < $p | tr -d ' ')" $t0 $t1
    echo "ANSWER SECONDS $((t1 - t0)) $1"
}
rc=0
rows || rc=1
if [ -n "$STUB" ] && [ "${STUB_BREAK:-}" = die_after_rows ] && [ $rc = 0 ]; then echo "STUB: the task is killed after its rows (a planted time-out)"; exit 143; fi
if [ $rc = 0 ] && [ -n "$ANS" ]; then
    set -- $ANS
    answer $1 & a1=$!; answer $2 & a2=$!
    wait $a1 || rc=1; wait $a2 || rc=1
fi
if [ -n "$PILOT" ] && [ $rc = 0 ]; then  # the full-pass check: a plain forward pass of 3 candidates of 4 prompts on two tests
    t0=$(date +%s); d=$R/$TAG/probs_check; mkdir -p $d
    py -- $FP --form SR --path full --adapter $run --out-dir $d --name full_SR_s42 --limit 4 \
        --prompts $D/head40_test_all19_dc.jsonl $D/head40_test_all25_mask_dc.jsonl > $d/full_SR.log 2>&1 || { echo "FAILED (exit) full pass"; rc=1; }
    echo "PILOT CHECK SECONDS $(( $(date +%s) - t0 ))"
fi
[ -n "${SMI:-}" ] && kill $SMI 2>/dev/null
if [ -f "$SMI_LOG" ]; then
    echo "CARD PEAK MiB $(awk -F', ' '{gsub(/ MiB/, "", $2); if ($2 + 0 > m) m = $2 + 0} END {print m + 0}' $SMI_LOG)"
    [ -z "$STUB" ] && rm -f $SMI_LOG
fi
echo "JOB SECONDS $(( $(date +%s) - T_START ))"
if [ $rc = 0 ]; then touch $DONE; echo "RV46 DONE $TAG $TASK s$SEED"; else echo "RV46 FAILED $TAG $TASK s$SEED"; exit 1; fi
