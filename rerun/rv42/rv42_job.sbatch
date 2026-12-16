#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=65536
#SBATCH --exclude=compsci-cluster-fitz-[01,20,31,32]
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv42/%x-%j.out
# Round rv42, "hide the names" (notes/predictions_rv42_names_hidden.md). One GPU task per job, on an RTX A5000.
#   PART=B TAG=mni  Mistral-Nemo-12B-Instruct forecasters (code/rv17/eval_one_start.py and code/train_adapter.py, unchanged)
#     TASK=p1         pilot: the reproduction anchor (each version-1 adapter s42, s43, s44 answers the first 8 questions of
#                     test_known19_mask; each answer must equal rv28's stored one character for character), then the seed-42
#                     adapter on the first 16 questions of the two counted files (test_rest19_mask, test_rest25_mask)
#     TASK=p2         pilot: version 2's seed-42 forecaster trained in full (names hidden in training), then the first 16
#                     questions of each of the four names-hidden files
#     TASK=anchor     one adapter's 8 anchor answers again (SEED), only after a failed anchor, pinned by the coordinator to the
#                     node that made rv28's file (registration, Reproduction anchor; never after any later output of it is read)
#     TASK=b1 SEED=s  batch 1 (counted): version-1 adapter s on test_rest19_mask and test_rest25_mask in full (180 + 180)
#     TASK=b2 SEED=s  batch 2 (reported): version 2 seed s on the four names-hidden files in full; seed 42's adapter is the pilot's
#                     (copied in by the coordinator, md5 compared), seeds 43 and 44 are trained here
#   PART=C TAG=<l31b|l3b|mn|ms|mi|q7b|o7b>  Part C's base-model probe (code/rv42/club_probe_rv42.py)
#     TASK=pilot      memory check; the first 20 matches of each season, both sides (80 questions); the 40 positive-control
#                     questions; the two scoring checks on 8 questions (2 per file); greedy answers on the 120 questions
#     TASK=batch      all 1,520 questions in the model's wording
# Submit only through code/rv42/submit_rv42.sh (--export=NONE,PART=..,TASK=..,TAG=..[,SEED=..],EXPECT_GPU=a5000).
# STUB=<scenario> (the free dry run, CPU): every model program is code/rv42/stub_rv42.py, the card is STUB_GPU, into *_stub/<scenario>.
# Exit codes: 2 refused (arguments, environment, token, md5, model, adapter, card, time limit, an existing output); 1 a technical
# failure (retried once with the same code and card model); terminal gates, each only after every output, the tables and the output
# md5s are written: 9 Part C same scoring or batching; 10 Part B reproduction; 11 Part B training losses; 12 Part B parse rate.
set -uo pipefail
T_START=$(date +%s)
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W || exit 2
die() { echo "RV42 REFUSED: $*"; exit 2; }
for v in PART TASK TAG EXPECT_GPU; do [ -n "${!v:-}" ] || die "$v must be given (submit with --export=NONE,...)"; done
for v in BASE_MODEL COMPUTE_DTYPE ENABLE_THINKING MERGE_SYSTEM ATTN MAX_NEW REP_PENALTY PROBE_TOKENS LIMIT EPOCHS HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN; do
    [ -z "${!v+x}" ] || die "$v is set in the job's environment; submit with --export=NONE"
done
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
STUB=${STUB:-}; SEED=${SEED:-}
TOKF=("$HOME/.cache/huggingface/token" "$HOME/.huggingface/token" "$W/hf-cache/token" "$HOME/.cache/huggingface/stored_tokens")
[ -n "$STUB" ] && [ -n "${STUB_TOKEN_FILE:-}" ] && TOKF+=("$STUB_TOKEN_FILE")
for f in "${TOKF[@]}"; do [ -e "$f" ] && die "a token file exists ($f)"; done
source code/rv42/models_rv42.sh
# ---- the registered code and data ----
QMD5SUMS=12c69026fe76cbcb226ad441ca978a99   # md5 of data/prompts_rv42/MD5SUMS (the builder's output, rebuilt equal at the dry run)
PINS=code/rv42/PINNED_MD5_rv42.txt
PINS_MD5=e0220197ac507e77457d38a70c4e8a12
declare -A MD5=([code/rv17/eval_one_start.py]=96bc1635ae11cada547e53e9a9930f3b [code/train_adapter.py]=a0df64506cc6f1cc324b0ad097b87cf4)
[ -f $PINS ] || die "no $PINS"
[ "$(md5sum < $PINS | cut -c1-32)" = "$PINS_MD5" ] || die "$PINS is not the registered pin list"
while read -r m f; do MD5[$f]=$m; done < $PINS
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = md5 ] && MD5[code/train_adapter.py]=00000000000000000000000000000000
for f in "${!MD5[@]}"; do [ "$(md5sum < $f 2>/dev/null | cut -c1-32)" = "${MD5[$f]}" ] || die "$f is not the registered code"; done
PR=data/prompts_rv42
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = data ] && PR=${STUB_BAD_DATA:?}
[ "$(md5sum < $PR/MD5SUMS | cut -c1-32)" = "$QMD5SUMS" ] || die "$PR/MD5SUMS is not the registered one"
(cd $PR && md5sum -c --quiet MD5SUMS) || die "a question file differs from MD5SUMS"
# ---- part, task, model ----
case $PART:$TASK in B:p1|B:p2|B:anchor|B:b1|B:b2|C:pilot|C:batch) ;; *) die "PART $PART TASK $TASK" ;; esac
[ "$EXPECT_GPU" = a5000 ] || die "every run is registered on the A5000, not $EXPECT_GPU"
if [ $PART = B ]; then
    [ "$TAG" = mni ] || die "Part B is Mistral-Nemo-Instruct (TAG mni) only"
    case $TASK in p1|p2) [ -z "$SEED" ] || die "the pilots take no SEED" ;;
                  anchor|b1|b2) [[ $SEED =~ ^4[234]$ ]] || die "SEED $SEED (42, 43 or 44)" ;; esac
else
    [[ " $C_TAGS " == *" $TAG "* ]] || die "Part C tag $TAG"
fi
model_of $TAG || die "$TAG is not cached at its pinned revision"
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = model ] && MDIR=$W/hf-cache/no-such-model
[ -f $MDIR/config.json ] || die "$HFID is not cached at $REV"
# Part B's settings: rv22's (bfloat16 compute; MERGE_SYSTEM as the dry run found rv22 trained and rv28 answered; registration)
B_TEST_SET="COMPUTE_DTYPE=bfloat16 MERGE_SYSTEM=1"
B_TRAIN_SET="COMPUTE_DTYPE=bfloat16 MERGE_SYSTEM=1"
declare -A V1MD5=([42]=c3318c69189a3d668f0f2d42ad2d323d [43]=8839cb355aa0665791f61c0792491785 [44]=1391069bc119acae87284c1dcb55abab)
declare -A RV28MD5=([42]=613ae7cfbcea9af6999349e023fa8292 [43]=709bddbed5587bbfce54539ec5db27a2 [44]=ccad3878037068eaaf5e8cdbd2830ffb)
# ---- card, time limit, memory ----
if [ -n "$STUB" ]; then
    [[ $STUB =~ ^[a-z0-9_]+$ ]] || die "STUB $STUB"
    GPU_NAME=${STUB_GPU:?}; TL=${STUB_TL:-$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null | sort -u)}; MEM=${STUB_MEM:-${SLURM_MEM_PER_NODE:-0}}
    RUNPY="$W/anvenv/bin/python code/rv42/stub_rv42.py"
    ROOT=results_rv42_stub/$STUB; RUNS=runs_rv42_stub/$STUB; LOGD=${STUB_LOGD:-/nonexistent}
else
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u)
    MEM=${SLURM_MEM_PER_NODE:-0}; RUNPY=venv/bin/python
    ROOT=results_rv42; RUNS=runs_rv42; LOGD=logs/rv42
fi
case $GPU_NAME in *A5000*) CARD=a5000 ;; *A6000*) CARD=a6000 ;; *"PRO 6000"*) CARD=pro ;; *) die "unknown card $GPU_NAME" ;; esac
[ "$CARD" = "$EXPECT_GPU" ] || die "card $GPU_NAME is not $EXPECT_GPU"
[[ $TL =~ ^([0-9]+:)?[0-9]+:[0-9]+$ ]] || die "time limit $TL: give -t hh:mm:ss under a day"
secs() { local IFS=:; local p=($1); [ ${#p[@]} = 2 ] && p=(0 ${p[@]}); echo $(( 10#${p[0]} * 3600 + 10#${p[1]} * 60 + 10#${p[2]} )); }
PILOT=; case $TASK in p1|p2|pilot|anchor) PILOT=1 ;; esac
STAGE=$([ -n "$PILOT" ] && echo pilot || echo batch)
case $PART:$TASK:$TAG in   # the registered limits: pilots fixed; batches at most these ceilings (1.5 x the registered price)
    B:p1:*) TMAX=0:30:00 ;; B:p2:*) TMAX=0:40:00 ;; B:anchor:*) TMAX=0:20:00 ;;
    C:pilot:mn) TMAX=0:25:00 ;; C:pilot:ms) TMAX=0:35:00 ;; C:pilot:*) TMAX=0:20:00 ;;
    B:b1:*) TMAX=0:26:00 ;; B:b2:*) [ "$SEED" = 42 ] && TMAX=0:50:00 || TMAX=0:59:00 ;;
    C:batch:l31b|C:batch:l3b) TMAX=0:40:00 ;; C:batch:mi) TMAX=0:38:00 ;; C:batch:q7b) TMAX=0:39:00 ;; C:batch:o7b) TMAX=0:42:00 ;;
    C:batch:mn) TMAX=1:00:00 ;; C:batch:ms) TMAX=1:39:00 ;;
esac
if [ -z "$PILOT" ]; then  # the restated batch limit (coordinator, after the re-price): "<part> <task> <tag> <seed|-> <hh:mm:ss> [raised-counted]"
    LIMF=$LOGD/limits_rv42.tsv
    line=$(awk -v p=$PART -v t=$TASK -v g=$TAG -v s=${SEED:--} '$1 == p && $2 == t && $3 == g && $4 == s' $LIMF 2>/dev/null)
    [ -n "$line" ] || die "no restated limit for $PART $TASK $TAG ${SEED:--} in $LIMF"
    LIM=$(echo "$line" | awk '{print $5}'); RAISED=$(echo "$line" | awk '{print $6}')
    if [ "$RAISED" = raised-counted ]; then  # registration, Time limits: only a counted task may go past its ceiling
        case $PART:$TASK:$TAG in B:b1:*|C:batch:l31b|C:batch:l3b|C:batch:mn) TMAX=$LIM ;; *) die "a raised limit for a task that is not counted" ;; esac
    else
        [ $(secs $LIM) -le $(secs $TMAX) ] || die "restated limit $LIM is above the ceiling $TMAX"
        TMAX=$LIM
    fi
fi
[ $(secs $TL) -le $(secs $TMAX) ] || die "time limit $TL is above the registered $TMAX"
[ "$MEM" -ge 65536 ] || die "host memory $MEM MB is under 65536 MB"
CUT=$LOGD/cut_rv42.txt  # lines "<part> <task> <tag> <seed|->" cut by the release rule
[ -f $CUT ] && grep -qx "$PART $TASK $TAG ${SEED:--}" $CUT && die "$PART $TASK $TAG ${SEED:--} is listed as cut in $CUT"
echo "RV42 START $(TZ=America/New_York date '+%F %T %Z') $(hostname) $GPU_NAME; PART $PART TASK $TASK TAG $TAG SEED ${SEED:--}; limit $TL (max $TMAX); ROOT $ROOT${STUB:+; STUB $STUB}; JOB ${SLURM_JOB_ID:-none}"
OUT=$ROOT${PILOT:+_pilot}/$([ $PART = B ] && echo b || echo c/$TAG); RUN_T=$RUNS${PILOT:+_pilot}/mn
WORD=main; WSUF=""   # Part C's wording (registration, candidate-mass rule); fresh read 3 B1: the fallback pilot is its own task
if [ $PART = C ]; then
    WF=$LOGD/wording_rv42.txt   # "<tag> fallback <reason>": the registered candidate-mass switch (coordinator, after the main pilot)
    if [ -f $WF ]; then grep -qvE '^(l31b|l3b|mn|ms|mi|q7b|o7b) fallback .+$' $WF && die "$WF holds a malformed line"; grep -q "^$TAG fallback " $WF && WORD=fb; fi
    if [ $WORD = fb ] && [ $TASK = pilot ]; then
        WSUF=_fb   # the fallback pilot repeats the main pilot once, into the same folder, under its own names and done marker
        [ -f ${ROOT}_pilot/c/$TAG/probe_pilot.log ] || die "the fallback pilot of $TAG repeats the main pilot, which has not run"
    fi
    if [ $WORD = fb ] && [ $TASK = batch ]; then
        [ -f ${ROOT}_pilot/c/$TAG/${TAG}__score_c_19_A_fb.json ] || die "a batch in the fallback wording needs the fallback pilot of $TAG first"
    fi
fi
DONE=$OUT/.done_${PART}_${TASK}_${TAG}_${SEED:--}${WSUF}
[ -e $DONE ] && die "this task already finished ($DONE); a second run is refused"
mkdir -p $OUT $RUN_T
# ---- the model, staged to node disk ----
if [ -z "$STUB" ]; then
    LM=/var/tmp/zf93_rv42_${SLURM_JOB_ID}; trap 'rm -rf $LM' EXIT; trap 'rm -rf $LM; exit 143' TERM
    mkdir -p $LM; t0=$(date +%s)
    (cd $MDIR && ls | grep -v '^original$' | xargs -P 8 -I{} cp -L {} $LM/) & wait $! || die "staging failed"
    [ "$(cd $MDIR && ls | grep -v '^original$' | xargs stat -L -c '%n %s' | sort)" = "$(cd $LM && stat -c '%n %s' * | sort)" ] || die "staged sizes differ"
    echo "STAGE SECONDS $(( $(date +%s) - t0 ))"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 & SMI=$!; disown $SMI
else
    LM=$MDIR
fi
STUBENV=(); [ -n "$STUB" ] && STUBENV=(STUB_SCENARIO=$STUB STUB_W=$W "STUB_BREAK=${STUB_BREAK:-}" STUB_PART=$PART STUB_TASK=$TASK STUB_TAG=$TAG)
py() {  # [SETTING=VALUE ...] -- script args...: one process in a clean environment holding only the model's settings
    local extra=()
    while [ "$1" != -- ]; do extra+=("$1"); shift; done; shift
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 ${LD_LIBRARY_PATH:+LD_LIBRARY_PATH=$LD_LIBRARY_PATH} \
        ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} ${TMPDIR:+TMPDIR=$TMPDIR} \
        HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=$W/code/rv42 \
        "${STUBENV[@]}" "${extra[@]}" $RUNPY "$@"
}
CHK="$W/anvenv/bin/python -B code/rv42/read_rv42.py"
meta() {  # out kind code settings adapter prompts rows t0 t1
    { printf 'kind\t%s\ncode\t%s\ncode_md5\t%s\nsettings\t%s\nmodel\t%s\nrevision\t%s\ntag\t%s\npart\t%s\ntask\t%s\nseed\t%s\n' \
          "$2" "$3" "$(md5sum < $3 | cut -c1-32)" "$4" "$HFID" "$REV" "$TAG" "$PART" "$TASK" "${SEED:--}"
      printf 'adapter\t%s\nadapter_md5\t%s\nprompts\t%s\nprompts_md5\t%s\nrows\t%s\n' "$5" \
          "$( [ -f "$5/adapter_model.safetensors" ] && md5sum < $5/adapter_model.safetensors | cut -c1-32 || echo -)" "$6" "$(md5sum < $6 | cut -c1-32)" "$7"
      printf 'host\t%s\ngpu\t%s\ncard\t%s\njob\t%s\nstarted\t%s\nended\t%s\n' "$(hostname)" "$GPU_NAME" "$CARD" "${SLURM_JOB_ID:-stub}" "$8" "$9"
    } > $1.meta
}
rc=0; GATE=""
# =================================================================================================================================
if [ $PART = B ]; then
    C=code/rv17/eval_one_start.py
    v1() { echo runs_rv42_in/mn/known_real_s$1; }
    for s in 42 43 44; do  # the restored version-1 adapters (restore_rv42.sh; md5 = the restore map's)
        [ "$(md5sum < $(v1 $s)/adapter_model.safetensors 2>/dev/null | cut -c1-32)" = "${V1MD5[$s]}" ] || die "adapter $(v1 $s) is missing or not the registered one"
    done
    [ -n "$STUB" ] && [ "${STUB_BREAK:-}" = adapter ] && die "adapter (stand-in break): refused as registered"
    answer() {  # adapter prompts-name limit|- out-name
        local ad=$1 p=$PR/b/$2.jsonl lim=$3 o=$OUT/$4.json t0 t1 n
        n=$([ "$lim" = - ] && grep -c . $p || echo $lim)
        if [ -e $o ]; then echo "exists $o (kept; never overwritten)"; return 0; fi
        t0=$(date +%s)
        py BASE_MODEL=$LM $B_TEST_SET -- $C --mode qlora --adapter $ad --prompts $p --out $o.part $([ "$lim" = - ] || echo --limit $lim) \
            || { echo "FAILED (exit) $o"; rm -f $o.part; return 1; }
        t1=$(date +%s)
        $CHK answers $o.part $p $n || { echo "FAILED (rows check) $o"; rm -f $o.part; return 1; }
        mv $o.part $o; meta $o one_start $C "BASE_MODEL=$HFID $B_TEST_SET" $ad $p $n $t0 $t1
        echo "ANSWER SECONDS $((t1 - t0)) $4 ($n answers)"
    }
    pair() {  # two answer processes on the card at once (rv22's measured 8.9 GB each); "a|b|c|d" "e|f|g|h"
        local a b p1 p2 r=0
        IFS='|' read -r -a a <<< "$1"; answer "${a[@]}" & p1=$!
        if [ -n "${2:-}" ]; then IFS='|' read -r -a b <<< "$2"; answer "${b[@]}" & p2=$!; fi
        wait $p1 || r=1; [ -n "${2:-}" ] && { wait $p2 || r=1; }
        return $r
    }
    train() {  # seed run
        local run=$2 t0
        local INPUTS="$(md5sum < code/train_adapter.py | cut -c1-32) $(md5sum < $PR/b/train_knownmask_real.jsonl | cut -c1-32) $(md5sum < $PR/b/eval_small.jsonl | cut -c1-32) $HFID@$REV $B_TRAIN_SET SEED=$1"
        if [ ! -f $run/adapter_model.safetensors ]; then
            t0=$(date +%s)
            py BASE_MODEL=$LM $B_TRAIN_SET -- code/train_adapter.py --train $PR/b/train_knownmask_real.jsonl --eval $PR/b/eval_small.jsonl \
                --out $run --seed $1 || { echo "FAILED (training)"; return 1; }
            echo "TRAIN SECONDS $(( $(date +%s) - t0 ))"
            echo "$INPUTS" > $run/train_inputs_rv42.txt
        fi
        [ -f $run/train_inputs_rv42.txt ] && [ "$(cat $run/train_inputs_rv42.txt)" = "$INPUTS" ] || { echo "FAILED: $run was not trained from the registered inputs"; return 1; }
        [ -f $run/trainer_log.json ] || { echo "FAILED: no trainer log in $run"; return 1; }
        $CHK losses $run/trainer_log.json || { rc=11; GATE="${GATE:+$GATE; }training losses ($run)"; }
        return 0
    }
    case $TASK in
    p1|anchor)
        seeds="42 43 44"; [ $TASK = anchor ] && seeds=$SEED
        AN=anchor; [ $TASK = anchor ] && AN=anchor_retry   # a retry never reuses or overwrites the pilot's anchor file
        q=(); for s in $seeds; do q+=("$(v1 $s)|test_known19_mask|8|${AN}_s${s}__test_known19_mask"); done
        if [ $TASK = p1 ]; then q+=("$(v1 42)|test_rest19_mask|16|v1_s42__test_rest19_mask" "$(v1 42)|test_rest25_mask|16|v1_s42__test_rest25_mask"); fi
        i=0; while [ $i -lt ${#q[@]} ]; do pair "${q[$i]}" "${q[$((i + 1))]:-}" || rc=1; i=$((i + 2)); done
        [ $rc = 1 ] && { echo "RV42 FAILED (technical) Part B $TASK"; exit 1; }
        for s in $seeds; do
            ref=results_rv42_in/rv28/mn/known_real_s${s}__test_known19_mask.json
            [ "$(md5sum < $ref | cut -c1-32)" = "${RV28MD5[$s]}" ] || die "rv28's reference $ref is not the restored one"
            $CHK reproduce $OUT/${AN}_s${s}__test_known19_mask.json $ref 8 || { rc=10; GATE="${GATE:+$GATE; }reproduction s$s"; }
        done
        if [ $TASK = p1 ]; then $CHK parse --flag 95 --terminal 80 $OUT/v1_s42__test_rest19_mask.json $OUT/v1_s42__test_rest25_mask.json || { [ $rc = 0 ] && rc=12; GATE="${GATE:+$GATE; }parse rate"; }; fi ;;
    p2)
        train 42 $RUN_T/v2_s42 || { echo "RV42 FAILED (technical) training"; exit 1; }
        if [ $rc = 0 ]; then
            pair "$RUN_T/v2_s42|test_known19_mask|16|v2_s42__test_known19_mask" "$RUN_T/v2_s42|test_rest19_mask|16|v2_s42__test_rest19_mask" || rc=1
            pair "$RUN_T/v2_s42|test_known25_mask|16|v2_s42__test_known25_mask" "$RUN_T/v2_s42|test_rest25_mask|16|v2_s42__test_rest25_mask" || rc=1
            [ $rc = 1 ] && { echo "RV42 FAILED (technical) Part B p2 answers"; exit 1; }
            $CHK parse --flag 95 --terminal 80 $OUT/v2_s42__test_*.json || { rc=12; GATE="parse rate"; }
        fi ;;
    b1)
        pair "$(v1 $SEED)|test_rest19_mask|-|v1_s${SEED}__test_rest19_mask" "$(v1 $SEED)|test_rest25_mask|-|v1_s${SEED}__test_rest25_mask" \
            || { echo "RV42 FAILED (technical) Part B b1 s$SEED"; exit 1; }
        $CHK parse --flag 95 --terminal 80 --season-gap 5 $OUT/v1_s${SEED}__test_rest19_mask.json $OUT/v1_s${SEED}__test_rest25_mask.json || { rc=12; GATE="parse rate"; }
        [ "$SEED" = 42 ] && { $CHK samehead $OUT/v1_s42__test_rest19_mask.json ${ROOT}_pilot/b/v1_s42__test_rest19_mask.json 16 \
            && $CHK samehead $OUT/v1_s42__test_rest25_mask.json ${ROOT}_pilot/b/v1_s42__test_rest25_mask.json 16 || echo "FLAG: batch 1's first 16 answers differ from the pilot's (recorded)"; } ;;
    b2)
        run=$RUN_T/v2_s$SEED
        if [ "$SEED" = 42 ]; then
            [ -f $run/adapter_model.safetensors ] || die "batch 2 seed 42 must find the pilot's adapter copied into $run"
            [ "$(md5sum < $run/adapter_model.safetensors | cut -c1-32)" = "$(md5sum < ${RUNS}_pilot/mn/v2_s42/adapter_model.safetensors | cut -c1-32)" ] \
                || die "$run is not the pilot's seed-42 adapter"
        fi
        train $SEED $run || { echo "RV42 FAILED (technical) training"; exit 1; }
        if [ $rc = 0 ]; then
            pair "$run|test_known19_mask|-|v2_s${SEED}__test_known19_mask" "$run|test_rest19_mask|-|v2_s${SEED}__test_rest19_mask" || rc=1
            pair "$run|test_known25_mask|-|v2_s${SEED}__test_known25_mask" "$run|test_rest25_mask|-|v2_s${SEED}__test_rest25_mask" || rc=1
            [ $rc = 1 ] && { echo "RV42 FAILED (technical) Part B b2 answers"; exit 1; }
            $CHK parse --flag 95 --terminal 80 --season-gap 5 $OUT/v2_s${SEED}__test_*.json || { rc=12; GATE="parse rate"; }
        fi ;;
    esac
    $CHK dist-b $OUT --json $OUT/dist_${TASK}_${SEED:--}.json || echo "FLAG: an answer-distribution flag (recorded; see above)"
# =================================================================================================================================
else
    SPLITF=$LOGD/split_rv42.txt  # "<tag> <2|4|8>": the registered memory fallback (a larger split only)
    if [ -f $SPLITF ] && grep -q "^$TAG " $SPLITF; then
        k=$(awk -v t=$TAG '$1 == t {print $2}' $SPLITF | tail -1); [[ $k =~ ^(2|4|8)$ ]] && [ $k -gt $SPLIT ] || die "$SPLITF: split $k for $TAG"; SPLIT=$k
    fi
    PATH_C=cached; PF=$LOGD/plain_rv42.txt  # "<tag> plain <reason>": the registered fallback after a same-scoring failure with no code fault
    [ -f $PF ] && grep -q "^$TAG plain " $PF && PATH_C=plain
    Q() { echo $PR/c/c_${1}_${WORD}.jsonl; }
    if [ $TASK = pilot ]; then
        PLAN=$(printf '[{"mode":"memcheck","files":["%s","%s","%s","%s"]},{"mode":"score","files":["%s","%s","%s","%s"],"limit":20},{"mode":"score","files":["%s"],"limit":null},{"mode":"check","files":["%s","%s","%s","%s"],"limit":2},{"mode":"gen","files":["%s","%s","%s","%s"],"limit":20},{"mode":"gen","files":["%s"],"limit":null}]' \
            $(Q 19_A) $(Q 19_B) $(Q 25_A) $(Q 25_B) $(Q 19_A) $(Q 19_B) $(Q 25_A) $(Q 25_B) $PR/c/c_pc.jsonl $(Q 19_A) $(Q 19_B) $(Q 25_A) $(Q 25_B) \
            $(Q 19_A) $(Q 19_B) $(Q 25_A) $(Q 25_B) $PR/c/c_pc.jsonl)
    else
        PLAN=$(printf '[{"mode":"score","files":["%s","%s","%s","%s"],"limit":null}]' $(Q 19_A) $(Q 19_B) $(Q 25_A) $(Q 25_B))
    fi
    echo "$PLAN" > $OUT/plan_${TASK}${WSUF}.json
    echo "settings: $HFID@$REV wording $WORD split $SPLIT path $PATH_C"
    t0=$(date +%s)
    py -- code/rv42/club_probe_rv42.py --model $LM --tag $TAG --cands $PR/c/candidates.json --plan $OUT/plan_${TASK}${WSUF}.json --out-dir $OUT \
        --device cuda --split $SPLIT --path $PATH_C > $OUT/probe_${TASK}${WSUF}.log 2>&1
    prc=$?; t1=$(date +%s)
    grep -E '^(prefix mismatches|SCORING|MEMCHECK|wrote|PEAK|exists)' $OUT/probe_${TASK}${WSUF}.log
    [ $prc = 0 ] || { echo "RV42 FAILED (technical) Part C $TAG $TASK exit $prc: $(tail -3 $OUT/probe_${TASK}${WSUF}.log)"; exit 1; }
    echo "PROBE SECONDS $((t1 - t0))"
    grep -q "^SCORING ARITHMETIC float32 with TF32 products; SCORING PATH $PATH_C" $OUT/probe_${TASK}${WSUF}.log || { echo "RV42 FAILED: the scorer's arithmetic or path line is not the registered one"; exit 1; }
    $CHK cfiles $OUT $TAG $TASK $WORD $PR || { echo "RV42 FAILED (technical) Part C rows"; exit 1; }
    for f in $OUT/${TAG}__*.json; do [ -e $f.meta ] && continue; meta $f probe code/rv42/club_probe_rv42.py "wording $WORD split $SPLIT path $PATH_C" - $PR/c/candidates.json - $t0 $t1; done
    if [ $TASK = pilot ]; then
        $CHK same $OUT $TAG || { rc=9; GATE="same scoring or batching"; }
        $CHK mass $OUT $TAG $WORD || echo "WORDING: the candidate-mass rule asks for the switch (registered; coordinator)"
        $CHK pc $OUT $TAG || echo "POOL ENTRY: the positive control is below 0.5 (registered; this model cannot enter the pool)"
        $CHK greedy $OUT $TAG $PR || echo "FLAG: greedy format below 80% (recorded)"
    else
        $CHK mass $OUT $TAG $WORD --batch || echo "FLAG: a batch file's mean candidate mass is below 0.5 (recorded)"
    fi
    $CHK dist-c $OUT $TAG $PR --json $OUT/dist_${TASK}${WSUF}.json || echo "FLAG: a club is top-1 for more than 25% of a file (recorded)"
fi
[ -n "${SMI:-}" ] && kill $SMI 2>/dev/null
(cd $OUT && md5sum *.json 2>/dev/null) > $OUT.MD5_OUTPUTS_${TASK}_${SEED:--}${WSUF}
echo "JOB SECONDS $(( $(date +%s) - T_START ))"
[ $rc = 0 ] || { echo "RV42 FAILED: terminal gate ($GATE), exit $rc; every output, the tables and the output md5s are written"; exit $rc; }
touch $DONE
echo "RV42 DONE $(TZ=America/New_York date '+%F %T %Z') PART $PART TASK $TASK TAG $TAG SEED ${SEED:--}: PASS"
