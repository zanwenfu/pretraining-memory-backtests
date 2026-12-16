#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=compsci-cluster-fitz-01,compsci-cluster-fitz-20,compsci-cluster-fitz-31,compsci-cluster-fitz-32
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv43/%x-%j.out
# Round rv43 (notes/predictions_rv43_names_hidden_repeat.md): rv30_queue.sbatch (md5 56d97b6abbdbe9692baf24134bcf20d2) with only what
# must change: the Dec 7 folder; outputs in results_rv43 or results_rv43_pilot; messages say RV43; the four excluded nodes; the plan
# must be one of this round's (code/rv43/plans/, pilot_*.tsv or plan_*.tsv; rv24's do-not-run list is gone with the old folder);
# Mistral-Nemo (tag mn, rv42's stored settings) added; caps added for the Qwen models and OLMo-2 on the Pro (8, set from their size
# against the measured 8 of Llama-3-8B; the pilot measures the memory) and for Mistral-Nemo on the A5000 (2, rv22/rv42's measured);
# the stand-ins are this round's byte copies of rv24's stub.sh and stub_model.py. Everything else, every refusal included, is rv30's.
#
# Submit only this way (every value explicit; nothing is inherited from the submitting shell):
#   sbatch --export=NONE,PLAN=code/rv43/plans/<plan>.tsv,KIND=<one_start|original>,ROOT=<results_rv43|results_rv43_pilot>,SLOTS=<n>,EXPECT_GPU=<a5000|pro>[,LIMIT=<n>][,STAGE=1] \
#          --gres=gpu:<a5000|rtx_pro_6000>:1 -t hh:mm:ss [--mem=128G] code/rv43/rv43_queue.sbatch
#   then check the limit in squeue. This form was run through real sbatch (audit R1, job 13485454, STUB=py below): every value arrived, and
#   REP_PENALTY and BASE_MODEL exported in the submitting shell did not; with --export=ALL an inherited setting is refused (job 13485443).
#   PLAN   tab-separated rows "tag mode adapter prompts out stored env"; mode qlora, icl (adapter = demonstrations), base or cot (no adapter; the
#          World Cup study's chain of thought);
#          env "-" or comma-separated settings of the stored round, only REP_PENALTY, MAX_NEW and COMPUTE_DTYPE
#   KIND   one_start (code/rv17/eval_one_start.py: Llama-3-8B, Mistral-Nemo) or original (code/eval_adapter.py, the stored code of the
#          Qwen models and OLMo-2)
#   SLOTS  processes at once, at most the measured cap for the card and every model in the plan (CAP below)
#   EXPECT_GPU  the card type the plan must run on; the job stops if nvidia-smi names another
#   LIMIT  answers per file (pilots and repeats), or - for all;  STAGE=1 copies Llama-3.1-70B to the node's disk (required for the 70B)
# The job refuses to start if: a required value is missing; the plan is not one of this round's
# plans; any setting the answer code reads (BASE_MODEL, COMPUTE_DTYPE, ENABLE_THINKING,
# MERGE_SYSTEM, ATTN, MAX_NEW, REP_PENALTY, PROBE_TOKENS) is set in its environment; KIND and ROOT do not match; the card is not EXPECT_GPU;
# its time limit is a day or more (the partition default is four days); SLOTS passes the cap; the 70B is planned without STAGE=1 or with
# less host memory than its runs used (128G on the Pro, 96G on the A6000); eight Gemma processes run with less than 96G.
# Each process gets a clean environment (env -i) holding only the paths it needs, its model's stored settings and the row's settings.
# Each answer file is written under a temporary name and renamed only after the process ends well and the file loads with the expected
# number of answers. Beside it, <out>.meta records the code and its md5, KIND, every setting passed, the adapter's or demonstrations' md5,
# the prompt file's md5, the host, the card, the job and the times; rv24_check.py requires it. An existing output is skipped only if it
# loads with the expected number of answers and its .meta names the same KIND and code; otherwise the job stops. Any failed process fails
# the job. The Hub is off; no token is read.
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W
die() { echo "RV43 REFUSED: $*"; exit 2; }
for v in PLAN KIND ROOT SLOTS EXPECT_GPU; do [ -n "${!v:-}" ] || die "$v must be given (submit with --export=NONE,...)"; done
for v in BASE_MODEL COMPUTE_DTYPE ENABLE_THINKING MERGE_SYSTEM ATTN MAX_NEW REP_PENALTY PROBE_TOKENS; do
    [ -z "${!v+x}" ] || die "$v is set in the job's environment; submit with --export=NONE"
done
LIMIT=${LIMIT:--}; STUB=${STUB:-}
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
[ -f "$PLAN" ] || die "no plan $PLAN"
case $PLAN in code/rv43/plans/pilot_*.tsv|code/rv43/plans/plan_*.tsv) ;; *) die "$PLAN is not one of this round's plans" ;; esac
[[ $SLOTS =~ ^[1-9]$ ]] || die "SLOTS $SLOTS"
[[ $LIMIT == - || $LIMIT =~ ^[1-9][0-9]*$ ]] || die "LIMIT $LIMIT"
case $KIND in
    one_start) C=code/rv17/eval_one_start.py ;;
    original)  C=code/eval_adapter.py ;;
    *) die "KIND $KIND" ;;
esac
case $(basename $ROOT) in results_rv43|results_rv43_pilot) ;; *) die "rv43 writes only to results_rv43 or results_rv43_pilot" ;; esac
case $KIND:$(cut -f1 "$PLAN" | grep . | sort -u | tr '\n' ' ') in
    one_start:*q7i*|one_start:*q14i*|one_start:*q3\ *|one_start:*o7i*) die "the Qwen models and OLMo-2 run KIND original (their stored code)" ;;
    original:*l31i*|original:*l3i*|original:*mi\ *|original:*g2i*|original:*g3i*|original:*l70i*|original:*mn\ *) die "the re-decoded models run KIND one_start" ;;
esac
if [ "$STUB" = py ]; then  # the real-sbatch test (audit R1): the real Python and answer code with the model call stubbed (stub_model.py);
    # only the card's name is a stand-in, the time limit and the memory are the job's own
    RUN="venv/bin/python code/rv43/stub_model.py"; GPU_NAME=${STUB_GPU:?}; : ${STUBLOG:?}
    TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l); MEM=${SLURM_MEM_PER_NODE:-0}
elif [ -n "$STUB" ]; then  # the free test of this script: a stand-in for Python and for the card, the time limit and the memory
    RUN=code/rv43/stub.sh; GPU_NAME=${STUB_GPU:?}; TL=${STUB_TL:?}; MEM=${STUB_MEM:?}
else
    RUN=venv/bin/python; GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l); MEM=${SLURM_MEM_PER_NODE:-0}
fi
case $GPU_NAME in *A5000*) CARD=a5000 ;; *A6000*) CARD=a6000 ;; *"PRO 6000"*) CARD=pro ;; *) die "unknown card $GPU_NAME" ;; esac
[ "$CARD" = "$EXPECT_GPU" ] || die "card $GPU_NAME is not $EXPECT_GPU"
[[ $TL =~ ^([0-9]+:)?[0-9]+:[0-9]+$ ]] || die "time limit $TL: give -t hh:mm:ss under a day"
declare -A CAP=([pro:l31i]=8 [pro:l3i]=8 [pro:mi]=8 [pro:g2i]=8 [pro:g3i]=8 [pro:l70i]=2
                [a5000:l31i]=3 [a5000:l3i]=3 [a5000:mi]=4 [a5000:g2i]=2 [a5000:g3i]=2 [a5000:l70i]=0
                [a5000:q7i]=3 [a5000:q3]=3 [a5000:o7i]=3 [a5000:q14i]=2 [a5000:mn]=2
                [pro:q7i]=8 [pro:q3]=8 [pro:o7i]=8 [pro:q14i]=8
                [a6000:l31i]=4 [a6000:l3i]=4 [a6000:mi]=4 [a6000:g2i]=4 [a6000:g3i]=4 [a6000:l70i]=1)
TAGS=$(cut -f1 "$PLAN" | grep . | sort -u | tr '\n' ' ')
for t in $TAGS; do
    c=${CAP[$CARD:$t]:-0}
    [ "$SLOTS" -le "$c" ] || die "SLOTS $SLOTS passes the cap $c for $t on the $CARD"
done
if [[ " $TAGS" == *" l70i "* ]]; then
    [ -n "${STAGE:-}" ] || die "the 70B needs STAGE=1"
    need=$([ $CARD = pro ] && echo 131072 || echo 98304)
    [ "$MEM" -ge $need ] || die "host memory $MEM MB is under ${need} MB for the 70B"
fi
if [[ " $TAGS" == *" g3i "* || " $TAGS" == *" g2i "* ]] && [ "$SLOTS" -ge 6 ]; then
    [ "$MEM" -ge 98304 ] || die "host memory $MEM MB is under 96G for $SLOTS Gemma processes"
fi
CODE_MD5=$(md5sum $C | cut -c1-32)
L70=meta-llama/Llama-3.1-70B-Instruct
echo "$(hostname) $GPU_NAME; plan $PLAN; KIND $KIND; ROOT $ROOT; SLOTS $SLOTS; LIMIT $LIMIT; code $C $CODE_MD5; time limit $TL; memory $MEM"
if [ -n "${STAGE:-}" ] && [ -z "$STUB" ]; then
    L70=/var/tmp/zf93_rv43_$SLURM_JOB_ID; trap 'rm -rf $L70' EXIT; trap 'rm -rf $L70; exit 143' TERM
    mkdir -p $L70; t0=$(date +%s)
    src=$(ls -d $W/hf-cache/models--meta-llama--Llama-3.1-70B-Instruct/snapshots/*/ | head -1)
    (cd $src && ls | grep -v '^original$' | xargs -P 8 -I{} cp -L {} $L70/) & wait $! || die "staging failed"
    [ "$(cd $src && ls | grep -v '^original$' | xargs stat -L -c '%n %s' | sort)" = "$(cd $L70 && stat -c '%n %s' * | sort)" ] || die "staged sizes differ"
    echo "STAGE SECONDS $(( $(date +%s) - t0 ))"
fi
[ -z "$STUB" ] && { nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 & SMI=$!; disown $SMI; }
CHK=$W/anvenv/bin/python
loads() {  # file expected-rows: the file is a JSON list of that many answers
    $CHK -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if isinstance(d, list) and len(d) == int(sys.argv[2]) else 1)' "$1" "$2" 2>/dev/null
}
settings() {  # tag env: the model's stored settings, then the row's
    local s
    case $1 in
        l31i) s="BASE_MODEL=meta-llama/Llama-3.1-8B-Instruct" ;;
        l3i)  s="BASE_MODEL=meta-llama/Meta-Llama-3-8B-Instruct" ;;
        mi)   s="BASE_MODEL=mistralai/Mistral-7B-Instruct-v0.3" ;;
        g2i)  s="BASE_MODEL=google/gemma-2-9b-it MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16 ATTN=eager" ;;
        g3i)  s="BASE_MODEL=google/gemma-3-12b-it MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16" ;;
        l70i) s="BASE_MODEL=$L70" ;;
        q7i)  s="BASE_MODEL=Qwen/Qwen2.5-7B-Instruct" ;;
        q14i) s="BASE_MODEL=Qwen/Qwen2.5-14B-Instruct" ;;
        q3)   s="BASE_MODEL=Qwen/Qwen3-8B ENABLE_THINKING=0" ;;
        o7i)  s="BASE_MODEL=allenai/OLMo-2-1124-7B-Instruct COMPUTE_DTYPE=bfloat16" ;;
        mn)   s="BASE_MODEL=mistralai/Mistral-Nemo-Instruct-2407 COMPUTE_DTYPE=bfloat16 MERGE_SYSTEM=1" ;;
        *) return 1 ;;
    esac
    if [ "$2" != - ]; then
        for kv in ${2//,/ }; do
            [[ $kv =~ ^(REP_PENALTY=1\.[01]|MAX_NEW=[0-9]+|COMPUTE_DTYPE=bfloat16)$ ]] || return 1
            s="$s $kv"
        done
    fi
    echo $s
}
job() {  # tag mode adapter prompts out env n: one answer file, written under a temporary name, renamed when it loads, then its .meta
    local o=$5 tmp=$5.part a=() l=() s w0 w1 rc
    s=$(settings $1 $6)
    case $2 in qlora) a=(--adapter $3) ;; icl) a=(--demos $3) ;; esac
    [ "$LIMIT" != - ] && l=(--limit $LIMIT)
    w0=$(date +%s)
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 ${LD_LIBRARY_PATH:+LD_LIBRARY_PATH=$LD_LIBRARY_PATH} \
        ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} ${TMPDIR:+TMPDIR=$TMPDIR} \
        HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ${STUB:+STUBLOG=$STUBLOG ${FAILME:+FAILME=$FAILME} ${STUBTRUNC:+STUBTRUNC=$STUBTRUNC}} \
        $s $RUN $C --mode $2 "${a[@]}" --prompts $4 --out $tmp "${l[@]}"
    rc=$?; w1=$(date +%s)
    if [ $rc != 0 ]; then echo "FAILED (exit $rc) $o"; rm -f $tmp; return 1; fi
    if ! loads $tmp $7; then echo "FAILED (not $7 answers) $o"; rm -f $tmp; return 1; fi
    mv $tmp $o
    { printf 'kind\t%s\ncode\t%s\ncode_md5\t%s\nsettings\t%s\nmode\t%s\n' "$KIND" "$C" "$CODE_MD5" "$s" "$2"
      printf 'adapter\t%s\nadapter_md5\t%s\n' "$3" "$( [ "$2" = qlora ] && md5sum $3/adapter_model.safetensors | cut -c1-32 || { [ "$2" = icl ] && md5sum $3 | cut -c1-32; } || echo -)"
      printf 'prompts\t%s\nprompts_md5\t%s\nlimit\t%s\nrows\t%s\n' "$4" "$(md5sum $4 | cut -c1-32)" "$LIMIT" "$7"
      printf 'host\t%s\ngpu\t%s\ncard\t%s\njob\t%s\nslots\t%s\nstarted\t%s\nended\t%s\n' "$(hostname)" "$GPU_NAME" "$CARD" "${SLURM_JOB_ID:-stub}" "$SLOTS" "$w0" "$w1"
    } > $o.meta
    echo "wrote $o ($7 answers, $((w1 - w0)) s)"
}
rc=0; n=0
while IFS=$'\t' read -r tag mode adapter prompts out stored env; do
    [ -z "$tag" ] && continue
    [ "${out%%/*}" = "$(basename $ROOT)" ] || die "row $stored: output $out is not under $(basename $ROOT)"
    o=$ROOT/${out#*/}
    settings $tag $env > /dev/null || die "row $stored: model $tag or settings $env not allowed"
    case $mode in
        qlora) [ -f "$adapter/adapter_model.safetensors" ] || die "row $stored: no adapter $adapter" ;;
        icl)   [ -f "$adapter" ] || die "row $stored: no demonstrations $adapter" ;;
        base)  ;;
        cot)   [ "$adapter" = - ] || die "row $stored: cot takes no adapter" ;;  # the World Cup study's chain of thought
        *) die "row $stored: mode $mode" ;;
    esac
    [ -f "$prompts" ] || die "row $stored: no prompts $prompts"
    want=$([ "$LIMIT" = - ] && wc -l < $prompts || echo $LIMIT)
    if [ -e "$o" ]; then
        loads $o $want || die "existing output $o does not load with $want answers (truncated?); move it away and rerun"
        grep -qx "kind	$KIND" $o.meta 2>/dev/null && grep -qx "code_md5	$CODE_MD5" $o.meta || die "existing output $o has no matching .meta"
        echo "exists, checked $o"; continue
    fi
    if [ $n -ge $SLOTS ]; then wait -n || rc=1; n=$((n - 1)); fi
    mkdir -p $(dirname $o)
    job $tag $mode $adapter $prompts $o $env $want &
    n=$((n + 1))
done < "$PLAN"
while [ $n -gt 0 ]; do wait -n || rc=1; n=$((n - 1)); done
[ -n "${SMI:-}" ] && kill $SMI 2>/dev/null
if [ $rc = 0 ]; then echo RV43 DONE; else echo RV43 FAILED; exit 1; fi
