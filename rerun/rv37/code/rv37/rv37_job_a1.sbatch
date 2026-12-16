#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv37/%x-%j.out
# Round rv37 (notes/predictions_rv37_probes.md): one base model, one stage. The card (--gres) and the time limit (-t) come from
# code/rv37/submit_rv37_a1.sh; nothing else is set there.
# Amendment 1 version (notes/amendment_rv37_W_fallback_dec7.md): rv37_job.sbatch with the question list's new pinned md5 (the 14 W
# files in the registered fallback wording), the stage wpilot (W's pilot repeated) and read_rv37_a1.py. Nothing else differs.
#   TAG    l31b | l3b | mn | ms | mi | q7b | o7b
#   STAGE  pilot (first 16 questions of all 41 files, greedy on every W/L/T file, the same-scoring check, reproduction)
#          wpilot (amendment 1: W's pilot repeated in the fallback wording: the first 16 questions of every W, L and T file, scored in
#                 the pilot's passes, the memory check first, greedy W only; no form S, no grid or reproduction check)
#          b1 (A19: S, W, L, T real and fictional, open-book, both examples; greedy W, L, T on the 200 real questions)
#          b2 (B19 and B25: S, W, L, T real and fictional, both examples)
#   CARD   a5000 | pro6000 (Llama-3.1-8B, Llama-3-8B and Mistral-7B may use either; the others only a5000)
#   RETRY=1  after a technical failure: keep finished files and run only the missing ones (otherwise an existing output refuses)
# Free dry run only (STUB=1): the stand-in code/rv37/stub_rv37.py replaces both programs, no card is checked, nothing is copied
# to node disk, and RESULTS, PROMPTS_DIR, HUB_CACHE_OVERRIDE and TOKEN_CHECK_EXTRA may point at test folders.
# Exit codes: 2 bad arguments, 3 a token file or token variable, 4 model missing, 5 a question file with the wrong md5,
# 6 an existing output, 7 a failed read check (technical failure), 8 the wrong card, and the terminal gates (review 3, M1; each
# after every output, the distribution tables and the output md5s are written): 9 same scoring, 10 reproduction on the anchor's
# card (pilot), 11 a stored known count on the same card model (batch 1). submit_rv37.sh lets the next stage through only after
# the gate's PASS line in this log and a verified backup.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh   # W, cd $W, HF_HUB_CACHE=$W/hf-cache, Hub offline, no token vars
STUB=${STUB:-}
QMD5SUMS=f02a29d39ba6a829b882ab4d541ecfe7   # md5 of data/prompts_rv37/MD5SUMS after amendment 1 (W in the fallback wording; was 3197b903c4c1045966e3c03c0e794e0e)
ANPY=$W/anvenv/bin/python
echo "RV37 START $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_JOB_ID:-none} on $(hostname) TAG=${TAG:-} STAGE=${STAGE:-} CARD=${CARD:-} STUB=${STUB:-0} RETRY=${RETRY:-0} (job script rv37_job_a1.sbatch, amendment 1)"

case ${TAG:-} in
    l31b) HUB=meta-llama/Llama-3.1-8B;               REV=d04e592bb4f6aa9cfee91e2e20afa771667e1d4b; DT=float16;  CARDS="pro6000 a5000" ;;
    l3b)  HUB=meta-llama/Meta-Llama-3-8B;            REV=8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920; DT=float16;  CARDS="pro6000 a5000" ;;
    mn)   HUB=mistralai/Mistral-Nemo-Base-2407;      REV=a4477a2f977929a969745b69bbd62e03043551a5; DT=bfloat16; CARDS="a5000" ;;
    ms)   HUB=mistralai/Mistral-Small-24B-Base-2501; REV=b0a2e4ed093c26997495ae625528f81ea04b749f; DT=bfloat16; CARDS="a5000" ;;
    mi)   HUB=mistralai/Mistral-7B-v0.3;             REV=caa1feb0e54d415e2df31207e5f4e273e33509b1; DT=float16;  CARDS="pro6000 a5000" ;;
    q7b)  HUB=Qwen/Qwen2.5-7B;                       REV=d149729398750b98c0af14eb82c78cfe92750796; DT=float16;  CARDS="a5000" ;;
    o7b)  HUB=allenai/OLMo-2-1124-7B;                REV=7df9a82518afdecae4e8c026b27adccc8c1f0032; DT=bfloat16; CARDS="a5000" ;;
    *) echo "RV37 FAILED: unknown TAG '${TAG:-}'"; exit 2 ;;
esac
case ${STAGE:-} in pilot|wpilot|b1|b2) ;; *) echo "RV37 FAILED: unknown STAGE '${STAGE:-}'"; exit 2 ;; esac
case " $CARDS " in *" ${CARD:-none} "*) ;; *) echo "RV37 FAILED: card '${CARD:-}' not allowed for $TAG (allowed: $CARDS)"; exit 2 ;; esac
# the paper's probe settings of each model's anchor: compute type as above, sdpa attention; OLMo's anchor scored the grid 12 at a time
export COMPUTE_DTYPE=$DT ATTN=sdpa
if [ "$TAG" = o7b ]; then export GRID_BATCH=12; else unset GRID_BATCH; fi

PR=data/prompts_rv37; RESULTS=results_rv37; HC=$HF_HUB_CACHE
if [ -n "$STUB" ]; then
    PR=${PROMPTS_DIR:-$PR}; RESULTS=${RESULTS_DIR:-dryrun_rv37/results}; HC=${HUB_CACHE_OVERRIDE:-$HC}; export HF_HUB_CACHE=$HC
fi

# 1. no token anywhere in the account or the environment
for v in HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN; do
    [ -n "${!v:-}" ] && { echo "RV37 REFUSED: token variable $v is set"; exit 3; }
done
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token" "${HF_HOME:-$HOME/.cache/huggingface}/token" "$W/hf-cache/token" \
         "$HOME/.cache/huggingface/stored_tokens" ${TOKEN_CHECK_EXTRA:-}; do
    [ -e "$f" ] && { echo "RV37 REFUSED: token file $f exists"; exit 3; }
done

# 2. the model, at the pinned revision, in the cache
MD=$HC/models--${HUB//\//--}
if [ ! -f "$MD/snapshots/$REV/config.json" ] || [ "$(cat "$MD/refs/main" 2>/dev/null)" != "$REV" ]; then
    echo "RV37 REFUSED: $HUB at $REV is not in $HC"; exit 4
fi

# 3. every question file of the stage has its fixed md5
[ -f $PR/MD5SUMS ] || { echo "RV37 REFUSED: $PR/MD5SUMS missing"; exit 5; }
[ "$(md5sum < $PR/MD5SUMS | cut -c1-32)" = "$QMD5SUMS" ] || { echo "RV37 REFUSED: MD5SUMS is not the fixed one"; exit 5; }
(cd $PR && md5sum -c --quiet MD5SUMS) || { echo "RV37 REFUSED: a question file differs from MD5SUMS"; exit 5; }
[ "$(grep -c jsonl $PR/MD5SUMS)" = 41 ] || { echo "RV37 REFUSED: MD5SUMS does not list 41 files"; exit 5; }

# 4. outputs: never overwrite; a retry keeps finished files
OUT=$RESULTS/$TAG/$STAGE
if [ -d $OUT ] && [ -n "$(ls -A $OUT 2>/dev/null)" ] && [ "${RETRY:-}" != 1 ]; then
    echo "RV37 REFUSED: $OUT already holds outputs (RETRY=1 keeps them and runs only what is missing)"; exit 6
fi
mkdir -p $OUT

# 5. the card
if [ -n "$STUB" ]; then
    export STUB_CARD=$CARD; echo "card (stand-in, not checked): $CARD"
else
    GPU=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1); echo "card: $GPU"
    case $CARD in
        a5000) echo "$GPU" | grep -q "RTX A5000" || { echo "RV37 FAILED: expected an RTX A5000"; exit 8; } ;;
        pro6000) echo "$GPU" | grep -qi "PRO 6000" || { echo "RV37 FAILED: expected an RTX Pro 6000"; exit 8; } ;;
    esac
fi
$W/venv/bin/python -c "import torch, transformers, bitsandbytes; print('versions: torch', torch.__version__, 'transformers', transformers.__version__, 'bitsandbytes', bitsandbytes.__version__)" 2>/dev/null || echo "versions: (venv not imported)"

# 6. the model folder: Pro 6000 jobs copy it to node disk first, as round 19's did
M=$HUB
if [ "$CARD" = pro6000 ]; then
    LOCAL=/var/tmp/zf93_rv37_${SLURM_JOB_ID:-$$}; trap 'rm -rf $LOCAL' EXIT; mkdir -p $LOCAL; t0=$(date +%s)
    if [ -n "$STUB" ]; then
        (cd $MD/snapshots/$REV && cp -L *.json $LOCAL/)
        echo "STAGE (stand-in): copied the $(ls $LOCAL | wc -l) json files; would copy $(ls $MD/snapshots/$REV | grep -vc '^original$') files, $(du -shL $MD/snapshots/$REV | cut -f1)"
    else
        (cd $MD/snapshots/$REV && ls | grep -v '^original$' | xargs -P 8 -I{} cp -L {} $LOCAL/)
    fi
    echo "STAGE SECONDS $(( $(date +%s) - t0 ))"
    M=$LOCAL
fi

if [ -n "$STUB" ]; then
    PY_S="$ANPY code/rv37/stub_rv37.py r19_audit"; PY_F="$ANPY code/rv37/stub_rv37.py rv37_forms"
else
    PY_S="$W/venv/bin/python code/r19_audit.py"; PY_F="$W/venv/bin/python code/rv37/rv37_forms.py"
fi
LIMIT=""; case $STAGE in pilot|wpilot) LIMIT=16 ;; esac
SF=$($ANPY code/rv37/read_rv37_a1.py sfiles --stage $STAGE --prompts $PR)
$ANPY code/rv37/read_rv37_a1.py plan --stage $STAGE --prompts $PR > $OUT.plan_forms.json   # beside the output folder, not in it
echo "settings: model $M ($HUB @ $REV) compute $COMPUTE_DTYPE attn $ATTN GRID_BATCH ${GRID_BATCH:-all} limit ${LIMIT:-none} Hub offline $HF_HUB_OFFLINE/$TRANSFORMERS_OFFLINE"

# 7. form S: the paper's probe, unchanged (one model load); not repeated at the W re-pilot (amendment 1)
t0=$(date +%s)
if [ $STAGE != wpilot ]; then
    $PY_S --model $M --style plain --modes gen grid --prompts $SF --out-dir $OUT --tag $TAG ${LIMIT:+--limit $LIMIT} || { echo "RV37 FAILED: form S exit $?"; exit 7; }
else
    echo "form S not run at stage wpilot (amendment 1: form S is unchanged and passed its terminal gates at the pilot)"
fi
echo "S SECONDS $(( $(date +%s) - t0 ))"
# 8. forms W, L, T (and the pilot's greedy answers and grid check) in one model load
t0=$(date +%s)
$PY_F --model $M --plan $OUT.plan_forms.json --out-dir $OUT --tag $TAG ${LIMIT:+--limit $LIMIT} || { echo "RV37 FAILED: forms exit $?"; exit 7; }
echo "F SECONDS $(( $(date +%s) - t0 ))"

# 9. read: completeness, order, finite values, no duplicate output (technical failures)
$ANPY code/rv37/read_rv37_a1.py check --stage $STAGE --tag $TAG --out-dir $OUT --prompts $PR || { echo "RV37 FAILED: read check"; exit 7; }
# 10. the terminal gates (registration, Stop rules): each sets its exit code; the job still writes every table first
rc=0; GATE=""
if [ $STAGE = pilot ]; then
    $ANPY code/rv37/read_rv37_a1.py same --tag $TAG --out-dir $OUT || { rc=9; GATE="same scoring"; }
    if ! $ANPY code/rv37/read_rv37_a1.py repro --tag $TAG --card $CARD --out-dir $OUT --prompts $PR --anchors $W/anchors_rv37; then
        echo "RV37 PILOT: a reproduction check failed on the anchor's card (terminal unless an environment difference, recorded in the run log before any later output of this model is read, explains it)"
        [ $rc = 0 ] && rc=10; GATE="${GATE:+$GATE; }reproduction on the anchor's card"
    fi
fi
if [ $STAGE = b1 ]; then
    if ! $ANPY code/rv37/read_rv37_a1.py b1check --tag $TAG --card $CARD --out-dir $OUT --prompts $PR --anchors $W/anchors_rv37; then
        echo "RV37 BATCH 1: a stored known count differs on the same card model (terminal for this model)"
        rc=11; GATE="stored known count on the same card model"
    fi
fi
$ANPY code/rv37/read_rv37_a1.py dist --stage $STAGE --tag $TAG --out-dir $OUT --prompts $PR --json $OUT.dist.json
(cd $OUT && md5sum *.json) > $OUT.MD5_OUTPUTS
[ $rc = 0 ] || { echo "RV37 FAILED: terminal gate ($GATE), exit $rc; every output, the distribution tables and the output md5s are written"; exit $rc; }
echo "RV37 DONE $(TZ=America/New_York date '+%F %T %Z') $TAG $STAGE: $(ls $OUT | wc -l) outputs"
