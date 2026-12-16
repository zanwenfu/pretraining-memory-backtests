#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv40/%x-%j.out
# Round rv40 (notes/predictions_rv40_finance_probe.md): one model, one stage, on one RTX A5000. The name (fin-rv40-<stage>-<tag>), the
# card (--gres=gpu:a5000:1), the node exclusions and the time limit (-t) come from code/rv40/submit_rv40.sh.
#   TAG    l3b | l31b | mi | mn | ms | q7b | o7b | f18 | f24
#   STAGE  pilot (the first 16 items of B, M and A; greedy; the pilot-only checks)
#          tg    (Llama-3.1-8B only: the pilot's items in 4-bit NF4, its football probe's quantisation, scoring only; the T-g load
#                 check against its registered unquantised bfloat16 pilot; sixth revision, open point 6; since the precision change,
#                 Dec 8, both compute in float32)
# Arithmetic (precision change, Dec 8): every load computes in float32 with TF32 products (probe_rv40.py, float32_arithmetic); every
# output record says so, and the read check refuses a record that does not.
#          b1 (B) | b2 (A; and M for f18, f24) | b3 (M, the seven main models)
#   RETRY=1  the one registered retry after a technical failure: the stage's old output folder is moved aside (never deleted)
#   PASSES=3 passes of 20 rows (the registered fallback after an out-of-memory at the memory check; logged before batch 1)
# Free dry run only (STUB=1): code/rv40/stub_rv40.py replaces the probe, no card is checked, and RESULTS_DIR, PROMPTS_DIR,
# HUB_CACHE_OVERRIDE, TOKEN_CHECK_EXTRA and PIN_DIR (the folder whose probe_rv40.py and read_rv40.py the md5 pins check; sixth
# revision, so the dry run can plant a changed probe or reader and see the refusal) may point at test folders.
# Exit codes: 2 bad arguments, 3 a token file or variable, 4 model missing, 5 a question file, the frozen format sets, the probe or the
# reader with the wrong md5, 6 an existing output, 7 the read check failed (technical), 8 the wrong card, 12 a span check failed, 13 a format token set
# differs from the frozen one, 14 out of memory at the memory check, 15 the arithmetic is not float32 (the probe's arithmetic check).
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh   # W, cd $W, HF_HUB_CACHE=$W/hf-cache, Hub offline, no token vars
STUB=${STUB:-}
QMD5SUMS=c17000cc7e3acf13e6d451df82de8708   # md5 of data/prompts_rv40/MD5SUMS (refilled after the sixth revision's rebuild; the dry run checks it)
PMD5=fe6a938ad31c7c06350e9e8bcbfcd203       # md5 of code/rv40/probe_rv40.py (pinned, fresh read 3 minor 12; refilled for the precision change, Dec 8)
RMD5=c7ce5c38a3f063ea737a80ccdbd5606a       # md5 of code/rv40/read_rv40.py (pinned likewise; refilled for the precision change's arithmetic check, Dec 8)
FMD5=b353d549829e653a9288fe55af0fab1b           # md5 of code/rv40/format_sets_rv40.json (frozen at the tokenizer check)
ANPY=$W/anvenv/bin/python
echo "RV40 START $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_JOB_ID:-none} on $(hostname) TAG=${TAG:-} STAGE=${STAGE:-} STUB=${STUB:-0} RETRY=${RETRY:-0} PASSES=${PASSES:-1}"
case ${TAG:-} in
    l3b)  HUB=meta-llama/Meta-Llama-3-8B;            REV=8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920 ;;
    l31b) HUB=meta-llama/Llama-3.1-8B;               REV=d04e592bb4f6aa9cfee91e2e20afa771667e1d4b ;;
    mi)   HUB=mistralai/Mistral-7B-v0.3;             REV=caa1feb0e54d415e2df31207e5f4e273e33509b1 ;;
    mn)   HUB=mistralai/Mistral-Nemo-Base-2407;      REV=a4477a2f977929a969745b69bbd62e03043551a5 ;;
    ms)   HUB=mistralai/Mistral-Small-24B-Base-2501; REV=b0a2e4ed093c26997495ae625528f81ea04b749f ;;
    q7b)  HUB=Qwen/Qwen2.5-7B;                       REV=d149729398750b98c0af14eb82c78cfe92750796 ;;
    o7b)  HUB=allenai/OLMo-2-1124-7B;                REV=7df9a82518afdecae4e8c026b27adccc8c1f0032 ;;
    f18)  HUB=Diamegs/PIT-4B-FT-201812;              REV=a93820f680b7dd91732ed769e92b47b8fe3986c0 ;;
    f24)  HUB=Diamegs/PIT-4B-FT-202412;              REV=c82f0c11e583b5a95202ccf1ecba09ab8463c75a ;;
    *) echo "RV40 FAILED: unknown TAG '${TAG:-}'"; exit 2 ;;
esac
LOAD=registered; LIMIT=""
case ${STAGE:-} in
    pilot) SETS=B,M,A; LIMIT=16 ;;
    tg)    [ "$TAG" = l31b ] || { echo "RV40 FAILED: the tg stage is Llama-3.1-8B's"; exit 2; }; SETS=B,M,A; LIMIT=16; LOAD=other ;;
    b1)    SETS=B ;;
    b2)    case $TAG in f18|f24) SETS=A,M ;; *) SETS=A ;; esac ;;
    b3)    case $TAG in f18|f24) echo "RV40 FAILED: the PIT pair runs M in batch 2"; exit 2 ;; esac; SETS=M ;;
    *) echo "RV40 FAILED: unknown STAGE '${STAGE:-}'"; exit 2 ;;
esac
PR=data/prompts_rv40; RESULTS=rv40/results; HC=$HF_HUB_CACHE; FS=code/rv40/format_sets_rv40.json; PIN=code/rv40
if [ -n "$STUB" ]; then
    PR=${PROMPTS_DIR:-$PR}; RESULTS=${RESULTS_DIR:-dryrun_rv40/results}; HC=${HUB_CACHE_OVERRIDE:-$HC}; export HF_HUB_CACHE=$HC
    PIN=${PIN_DIR:-$PIN}
fi

# 1. no token anywhere
for v in HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN; do
    [ -n "${!v:-}" ] && { echo "RV40 REFUSED: token variable $v is set"; exit 3; }
done
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token" "${HF_HOME:-$HOME/.cache/huggingface}/token" "$W/hf-cache/token" \
         "$HOME/.cache/huggingface/stored_tokens" ${TOKEN_CHECK_EXTRA:-}; do
    [ -e "$f" ] && { echo "RV40 REFUSED: token file $f exists"; exit 3; }
done
# 2. the model, at the pinned revision, in the cache
MD=$HC/models--${HUB//\//--}
if [ ! -f "$MD/snapshots/$REV/config.json" ] || [ "$(cat "$MD/refs/main" 2>/dev/null)" != "$REV" ]; then
    echo "RV40 REFUSED: $HUB at $REV is not in $HC"; exit 4
fi
# 3. the question files and the frozen format token sets have their fixed md5s
[ -f $PR/MD5SUMS ] || { echo "RV40 REFUSED: $PR/MD5SUMS missing"; exit 5; }
[ "$(md5sum < $PR/MD5SUMS | cut -c1-32)" = "$QMD5SUMS" ] || { echo "RV40 REFUSED: MD5SUMS is not the fixed one"; exit 5; }
(cd $PR && md5sum -c --quiet MD5SUMS) || { echo "RV40 REFUSED: a question file differs from MD5SUMS"; exit 5; }
[ "$(md5sum < $FS | cut -c1-32)" = "$FMD5" ] || { echo "RV40 REFUSED: $FS is not the frozen format token sets"; exit 5; }
[ "$(md5sum < $PIN/probe_rv40.py | cut -c1-32)" = "$PMD5" ] || { echo "RV40 REFUSED: $PIN/probe_rv40.py is not the pinned one"; exit 5; }
[ "$(md5sum < $PIN/read_rv40.py | cut -c1-32)" = "$RMD5" ] || { echo "RV40 REFUSED: $PIN/read_rv40.py is not the pinned one"; exit 5; }
# 4. outputs: never overwrite; the one retry moves the old folder aside
OUT=$RESULTS/$TAG/$STAGE
if [ -e $OUT/checks.json ] || [ -n "$(ls -A $OUT 2>/dev/null)" ]; then
    if [ "${RETRY:-}" = 1 ]; then
        mv $OUT ${OUT}_old_$(date +%Y%m%d_%H%M%S); echo "RETRY: the earlier output folder moved aside"
    else
        echo "RV40 REFUSED: $OUT already holds outputs (RETRY=1 moves them aside)"; exit 6
    fi
fi
mkdir -p $OUT
# 5. the card
if [ -n "$STUB" ]; then
    echo "card (stand-in, not checked): a5000"
else
    GPU=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1); echo "card: $GPU"
    echo "$GPU" | grep -q "RTX A5000" || { echo "RV40 FAILED: expected an RTX A5000"; exit 8; }
fi
echo "settings: $HUB @ $REV sets $SETS limit ${LIMIT:-none} load $LOAD Hub offline $HF_HUB_OFFLINE/$TRANSFORMERS_OFFLINE"
for f in probe_rv40.py read_rv40.py stub_rv40.py; do echo "md5 $f $(md5sum < code/rv40/$f | cut -c1-32)"; done
t0=$(date +%s)
if [ -n "$STUB" ]; then
    $ANPY code/rv40/stub_rv40.py run --tag $TAG --stage $STAGE --sets $SETS --prompts $PR --out $OUT ${LIMIT:+--limit $LIMIT} --load $LOAD --format-sets $FS
else
    $W/venv/bin/python code/rv40/probe_rv40.py run --tag $TAG --stage $STAGE --sets $SETS --prompts $PR --out $OUT ${LIMIT:+--limit $LIMIT} --load $LOAD --format-sets $FS
fi
rc=$?
echo "STAGE SECONDS $(( $(date +%s) - t0 )) (probe exit $rc)"
[ $rc = 0 ] || { echo "RV40 FAILED: probe exit $rc"; exit $rc; }
# 6. the read check (T-e) and the truth-free gates
$ANPY code/rv40/read_rv40.py check --out $OUT --prompts $PR --sets $SETS ${LIMIT:+--limit $LIMIT} --stage $STAGE || { echo "RV40 FAILED: read check"; exit 7; }
$ANPY code/rv40/read_rv40.py gate --tag $TAG --stage $STAGE --out $OUT --json $OUT.gate.json || true
echo "RV40 DONE $(TZ=America/New_York date '+%F %T %Z') $TAG $STAGE"
