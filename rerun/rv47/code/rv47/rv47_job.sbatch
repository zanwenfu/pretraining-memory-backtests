#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=compsci-cluster-fitz-01,compsci-cluster-fitz-20,compsci-cluster-fitz-31,compsci-cluster-fitz-32,compsci-cluster-fitz-33,compsci-cluster-fitz-34
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv47/%x-%j.out
# Round rv47 (notes/predictions_rv47_cpi_forecaster.md): one model, one stage, one seed, on one card. Submit only through
# code/rv47/submit_rv47.sh, which sets the name (fin-rv47-<stage>-<tag>), the card (--gres=gpu:a5000:1; Mistral-Small
# --gres=gpu:a6000:1, review M4), the node exclusions (also above, in the script itself: review minor 2) and the limit (-t hh:mm:ss).
#   TAG    l3b | l31b | mi | q7b | mn | ms | f24
#   STAGE  pilot (train seed 42; the pilot's prompts; the scorer check) | b1 (seed 42's pilot adapter; every P and A prompt)
#          b2 (train seed 43; every prompt) | b3 (train seed 44; every prompt)
# Two processes on the card: training (code/rv47/train_rv47.py; not at b1), then answering (code/rv47/answer_rv47.py, which imports
# rv45's probe read-only after its md5 check). The model's files are first copied to the node's local disk (rv38's staging), so the
# second load reads local disk (review minor 1: two loads per job).
#   RETRY=1         the one registered retry after a technical failure: the stage's output (and, at a training stage, its adapter)
#                   are moved aside, never deleted
#   MEM_FALLBACK=1  Mistral-Small only: the one registered retry after an out-of-memory in TRAINING (paged 8-bit AdamW, embeddings in
#                   bfloat16; review M4); used for every later Mistral-Small stage once used; refused at b1, which trains nothing
# Windows (the secondary measures) run only if the model's pilot gate file says the cached scorer's check passed and the pilot
# wrote its windows (logs/rv47/gates/pilot_<tag>.json); at the pilot the answer script decides. Any window error drops the windows,
# never the answers (review 2, B1).
# Free dry run only: STUB=1 uses code/rv47/stub_rv47.py in place of both programs, no card is checked, and RV47_W, RV47_ANPY,
# RESULTS_DIR, RUNS_DIR, PROMPTS_DIR, HUB_CACHE_OVERRIDE, TOKEN_CHECK_EXTRA, PIN_FILE, GATES_DIR, STUB_TL and STUB_CARD may point at
# test values. Bash 3.2 compatible (the laptop's), so the stand-in chain also runs on the laptop.
# Exit codes: 2 bad arguments, 3 a token, 4 model missing, 5 a pinned file differs (code, prompts, rv45's probe), 6 an existing output,
# 7 the read check failed (technical), 8 the wrong card, 9 the time limit is not the registered one, 10 no pilot adapter for b1 or an
# adapter trained from other inputs, 11 training failed (technical), 12 a span check failed, 14 out of memory at the memory check,
# 15 the arithmetic is not float32.
set -uo pipefail
STUB=${STUB:-}
if [ -n "$STUB" ]; then
    W=${RV47_W:-/usr/project/xtmp/zf93/parser-rescue-dec7}; cd $W || exit 2
    ANPY=${RV47_ANPY:-$W/anvenv/bin/python}; GPY=$ANPY; HF_HUB_CACHE=${HUB_CACHE_OVERRIDE:-$W/hf-cache}
else
    source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh   # W, cd $W, HF_HUB_CACHE, Hub offline, no token variables
    ANPY=$W/anvenv/bin/python; GPY=$W/venv/bin/python
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
QMD5SUMS=45b08a766ff8b081799b31af23b73003   # DRAW build (Dec 14, 10:50 am ET, after the owner approved the BLS download); md5 of data/prompts_rv47/MD5SUMS (written after the real build; the dry run checks it)
T_START=$(date +%s)
echo "RV47 START $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_JOB_ID:-none} on $(hostname) TAG=${TAG:-} STAGE=${STAGE:-} STUB=${STUB:-0} RETRY=${RETRY:-0} MEM_FALLBACK=${MEM_FALLBACK:-0}"
case ${TAG:-} in
    l3b)  HUB=meta-llama/Meta-Llama-3-8B;            REV=8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920; CARD=a5000; TMAXP=00:45:00 ;;
    l31b) HUB=meta-llama/Llama-3.1-8B;               REV=d04e592bb4f6aa9cfee91e2e20afa771667e1d4b; CARD=a5000; TMAXP=00:45:00 ;;
    mi)   HUB=mistralai/Mistral-7B-v0.3;             REV=caa1feb0e54d415e2df31207e5f4e273e33509b1; CARD=a5000; TMAXP=00:45:00 ;;
    q7b)  HUB=Qwen/Qwen2.5-7B;                       REV=d149729398750b98c0af14eb82c78cfe92750796; CARD=a5000; TMAXP=00:45:00 ;;
    mn)   HUB=mistralai/Mistral-Nemo-Base-2407;      REV=a4477a2f977929a969745b69bbd62e03043551a5; CARD=a5000; TMAXP=01:00:00 ;;
    ms)   HUB=mistralai/Mistral-Small-24B-Base-2501; REV=b0a2e4ed093c26997495ae625528f81ea04b749f; CARD=a6000; TMAXP=01:30:00 ;;
    f24)  HUB=Diamegs/PIT-4B-FT-202412;              REV=c82f0c11e583b5a95202ccf1ecba09ab8463c75a; CARD=a5000; TMAXP=00:45:00 ;;
    *) echo "RV47 REFUSED: unknown TAG '${TAG:-}'"; exit 2 ;;
esac
case ${STAGE:-} in
    pilot) SEED=42; TRAIN=1 ;;
    b1)    SEED=42; TRAIN= ;;
    b2)    SEED=43; TRAIN=1 ;;
    b3)    SEED=44; TRAIN=1 ;;
    *) echo "RV47 REFUSED: unknown STAGE '${STAGE:-}'"; exit 2 ;;
esac
[ -n "${MEM_FALLBACK:-}" ] && [ "$TAG" != ms ] && { echo "RV47 REFUSED: MEM_FALLBACK is Mistral-Small's registered retry only"; exit 2; }
[ -n "${MEM_FALLBACK:-}" ] && [ -z "$TRAIN" ] && { echo "RV47 REFUSED: MEM_FALLBACK follows an out-of-memory in TRAINING; b1 trains nothing (review 2, minor 10)"; exit 2; }
PR=data/prompts_rv47; RESULTS=rv47/results; RUNS=rv47/runs; PINS=code/rv47/PINNED_MD5_rv47.txt; GATES=logs/rv47/gates
LIMF=logs/rv47/limits_rv47.tsv; NOQ=logs/rv47/noquant_f24.txt; MEMF=logs/rv47/mem_fallback_ms.txt
if [ -n "$STUB" ]; then
    PR=${PROMPTS_DIR:-$PR}; RESULTS=${RESULTS_DIR:-dryrun_rv47/results}; RUNS=${RUNS_DIR:-dryrun_rv47/runs}; PINS=${PIN_FILE:-$PINS}
    GATES=${GATES_DIR:-dryrun_rv47/gates}; LIMF=${STUB_LIMITS:-/nonexistent}; NOQ=/nonexistent; MEMF=${STUB_MEMF:-/nonexistent}
    [ "$QMD5SUMS" = FILL_AFTER_BUILD ] && QMD5SUMS=${STUB_QMD5SUMS:-FILL_AFTER_BUILD}
fi
# 1. no token anywhere
for v in HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN; do
    eval "val=\${$v:-}"; [ -n "$val" ] && { echo "RV47 REFUSED: token variable $v is set"; exit 3; }
done
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token" "$HF_HUB_CACHE/token" "$HOME/.cache/huggingface/stored_tokens" ${TOKEN_CHECK_EXTRA:-}; do
    [ -e "$f" ] && { echo "RV47 REFUSED: token file $f exists"; exit 3; }
done
# 2. the model, at the pinned revision, in the cache
HUBD=$(echo $HUB | sed 's#/#--#g'); MD=$HF_HUB_CACHE/models--$HUBD
if [ ! -f "$MD/snapshots/$REV/config.json" ] || [ "$(cat "$MD/refs/main" 2>/dev/null)" != "$REV" ]; then
    echo "RV47 REFUSED: $HUB at $REV is not in $HF_HUB_CACHE"; exit 4
fi
# 3. the pinned code, the prompt files and rv45's probe
[ -f $PINS ] || { echo "RV47 REFUSED: no $PINS"; exit 5; }
while read -r m f; do
    [ -f "$f" ] && [ "$(md5sum < $f | cut -c1-32)" = "$m" ] || { echo "RV47 REFUSED: $f is not the pinned one"; exit 5; }
done < $PINS
[ -f $PR/MD5SUMS ] && [ "$(md5sum < $PR/MD5SUMS | cut -c1-32)" = "$QMD5SUMS" ] || { echo "RV47 REFUSED: $PR/MD5SUMS is not the fixed one"; exit 5; }
(cd $PR && md5sum -c --quiet MD5SUMS) || { echo "RV47 REFUSED: a prompt file differs from MD5SUMS"; exit 5; }
[ "$(md5sum < code/rv45/probe_rv45.py | cut -c1-32)" = 9b88348f60b4a89fdad6b285fa00a1d4 ] || { echo "RV47 REFUSED: rv45's probe is not the pinned one"; exit 5; }
# 4. the card and the time limit
if [ -n "$STUB" ]; then GPU_NAME=${STUB_CARD:-RTX $CARD}; TL=${STUB_TL:-$TMAXP}; else
    GPU_NAME=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1); TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u); fi
echo "card: $GPU_NAME; limit $TL"
case $GPU_NAME in *A5000*) GOT=a5000 ;; *A6000*) GOT=a6000 ;; *a5000*) GOT=a5000 ;; *a6000*) GOT=a6000 ;; *) GOT=other ;; esac
[ "$GOT" = "$CARD" ] || { echo "RV47 FAILED: $TAG runs on the $CARD, not '$GPU_NAME'"; exit 8; }
secs() { local IFS=:; set -- $1; if [ $# = 2 ]; then echo $(( 10#$1 * 60 + 10#$2 )); else echo $(( 10#$1 * 3600 + 10#$2 * 60 + 10#$3 )); fi; }
case $TL in *-*) echo "RV47 REFUSED: limit $TL is a day or more"; exit 9 ;; esac
if [ $STAGE = pilot ]; then TMAX=$TMAXP; else
    TMAX=$(awk -v s=$STAGE -v t=$TAG '$1 == s && $2 == t {print $3}' $LIMF 2>/dev/null | tail -1)
    [ -n "$TMAX" ] || { echo "RV47 REFUSED: no registered limit for $STAGE $TAG in $LIMF"; exit 9; }
fi
[ $(secs $TL) -le $(secs $TMAX) ] || { echo "RV47 REFUSED: limit $TL is above the registered $TMAX"; exit 9; }
[ $(secs $TL) -ge 600 ] || { echo "RV47 REFUSED: limit $TL is under ten minutes (an hh:mm:ss slip?)"; exit 9; }
# 5. outputs: never overwritten; the one retry moves them aside
OUT=$RESULTS/$TAG/$STAGE; RUN=$RUNS/$TAG/s$SEED
if [ -e $OUT ]; then
    if [ "${RETRY:-}" = 1 ]; then mv $OUT ${OUT}_old_$(date +%Y%m%d_%H%M%S); echo "RETRY: the earlier output folder moved aside"
    else echo "RV47 REFUSED: $OUT exists (RETRY=1 moves it aside)"; exit 6; fi
fi
if [ -n "$TRAIN" ] && [ -e $RUN/adapter_model.safetensors ]; then
    if [ "${RETRY:-}" = 1 ]; then mv $RUN ${RUN}_old_$(date +%Y%m%d_%H%M%S); echo "RETRY: the earlier adapter moved aside"
    else echo "RV47 REFUSED: $RUN already holds an adapter (RETRY=1 moves it aside)"; exit 6; fi
fi
mkdir -p $OUT $RUN
# the fallbacks recorded by the coordinator (registration): PIT-4B unquantised if its 4-bit load failed at the CPU dry run;
# Mistral-Small's memory fallback for every stage after the one that ran out of memory
EXTRA=""
[ $TAG = f24 ] && [ -f $NOQ ] && grep -qx "NO_QUANT=1" $NOQ && EXTRA="NO_QUANT=1"
[ $TAG = ms ] && { [ "${MEM_FALLBACK:-}" = 1 ] || { [ -f $MEMF ] && grep -qx "MEM_FALLBACK=1" $MEMF; }; } && EXTRA="MEM_FALLBACK=1"
INPUTS="$(md5sum < code/rv47/train_rv47.py | cut -c1-32) $(md5sum < $PR/train_rv47.jsonl | cut -c1-32) $(md5sum < $PR/eval_rv47.jsonl | cut -c1-32) $HUB $REV SEED=$SEED COMPUTE_DTYPE=bfloat16 $EXTRA"
# 6. staging (the model's files to the node's local disk)
if [ -z "$STUB" ]; then
    src=$MD/snapshots/$REV/; t0=$(date +%s)
    # the files a load reads: the snapshot's top-level files only (never a folder such as original/, and never Mistral's
    # consolidated.* copy of the weights, which the library does not read; review 2, minor 12)
    files=$(cd $src && find -L . -maxdepth 1 -type f ! -name 'consolidated*' -printf '%f\n' | sort)
    need=$(cd $src && echo "$files" | xargs du -Lbc 2>/dev/null | tail -1 | cut -f1)
    free=$(df --output=avail -B1 /var/tmp 2>/dev/null | tail -1 | tr -d ' ')
    if [ -n "$files" ] && [ -n "$need" ] && [ -n "$free" ] && [ "$free" -gt $(( need + need / 10 )) ]; then
        LM=/var/tmp/zf93_rv47_${SLURM_JOB_ID}; trap 'rm -rf $LM' EXIT; trap 'rm -rf $LM; exit 143' TERM
        mkdir -p $LM
        (cd $src && echo "$files" | xargs -P 8 -I{} cp -L {} $LM/) || { echo "RV47 FAILED: staging"; exit 11; }
        # amendment_rv47_staging_dec14: compare the SAME file list on both sides (the shell's * skipped .gitattributes)
        [ "$(cd $src && echo "$files" | xargs stat -L -c '%n %s' | sort)" = "$(cd $LM && echo "$files" | xargs stat -c '%n %s' | sort)" ] || { echo "RV47 FAILED: staged sizes differ"; exit 11; }
    else  # the node's local disk lacks room (Mistral-Small's files are about 47 GB): both loads read the cache (changes no value)
        LM=$src; echo "STAGING SKIPPED: local disk free ${free:-unknown} bytes, model ${need:-unknown} bytes; the loads read the cache"
    fi
    echo "STAGING SECONDS $(( $(date +%s) - t0 ))"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 & SMI=$!; disown $SMI
    TRP="$GPY code/rv47/train_rv47.py"; ANS="$GPY code/rv47/answer_rv47.py"
else
    LM=$MD/snapshots/$REV; echo "STAGING SECONDS 0"
    TRP="$ANPY code/rv47/stub_rv47.py train"; ANS="$ANPY code/rv47/stub_rv47.py"
fi
for f in train_rv47.py answer_rv47.py read_rv47.py tok_rv47.py cpi_rv47.py stub_rv47.py; do echo "md5 $f $(md5sum < code/rv47/$f | cut -c1-32)"; done
# 7. training (process 1)
if [ -n "$TRAIN" ]; then
    t0=$(date +%s)
    env COMPUTE_DTYPE=bfloat16 $EXTRA $TRP --tag $TAG --model $LM --train $PR/train_rv47.jsonl --eval $PR/eval_rv47.jsonl --out $RUN --seed $SEED \
        || { echo "RV47 FAILED: training exit $?"; exit 11; }
    echo "TRAIN SECONDS $(( $(date +%s) - t0 ))"
    [ -f $RUN/adapter_model.safetensors ] || { echo "RV47 FAILED: training wrote no adapter"; exit 11; }
    echo "$INPUTS" > $RUN/train_inputs_rv47.txt
fi
[ -f $RUN/adapter_model.safetensors ] || { echo "RV47 REFUSED: no adapter in $RUN (b1 needs the pilot's)"; exit 10; }
[ "$(cat $RUN/train_inputs_rv47.txt 2>/dev/null)" = "$INPUTS" ] || { echo "RV47 REFUSED: the adapter in $RUN was trained from other inputs"; exit 10; }
# 8. answers (process 2)
WIN=yes
if [ $STAGE != pilot ]; then
    # windows only if the pilot's scorer check passed AND the pilot wrote its windows (review 2, B1: a window memory error at the pilot)
    $ANPY -c "import json,sys; m = json.load(open('$GATES/pilot_$TAG.json'))['measures']; sys.exit(0 if m.get('scorer_check') == 'PASS' and m.get('windows_written') else 1)" 2>/dev/null || WIN=no
fi
echo "settings: $HUB @ $REV stage $STAGE seed $SEED windows $WIN ${EXTRA:-}"
t0=$(date +%s)
$ANS run --tag $TAG --stage $STAGE --model $LM --adapter $RUN --prompts $PR --out $OUT --rv45-code code/rv45 --windows $WIN
rc=$?
echo "ANSWER STAGE SECONDS $(( $(date +%s) - t0 )) (exit $rc)"
[ -n "${SMI:-}" ] && kill $SMI 2>/dev/null
[ $rc = 0 ] || { echo "RV47 FAILED: answers exit $rc"; exit $rc; }
# 9. the read check (technical) and the truth-free gates
$ANPY code/rv47/read_rv47.py check --out $OUT --prompts $PR --stage $STAGE || { echo "RV47 FAILED: read check"; exit 7; }
$ANPY code/rv47/read_rv47.py gate --tag $TAG --stage $STAGE --out $OUT --adapter $RUN --prompts $PR --json $OUT.gate.json || true
echo "JOB SECONDS $(( $(date +%s) - T_START ))"
echo "RV47 DONE $(TZ=America/New_York date '+%F %T %Z') $TAG $STAGE"
