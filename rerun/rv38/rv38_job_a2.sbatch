#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=65536
#SBATCH --exclude=compsci-cluster-fitz-[01,20,31,32]
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv38/%x-%A_%a.out
# Round rv38, the answer-form test (notes/predictions_rv38_answerform.md, Option C). rv32_job.sbatch's design, for four forms:
# VERSION a1 (Dec 8, 2026; notes/run_rv38_scoring_fix.md): rv38_job.sbatch (md5 33d0e992f241a81da61bae535b11b3c1) with three names
# changed: the scorer code/rv38/form_probs_a1.py (forms T and SR scored in float32 arithmetic), the pins code/rv38/PINNED_MD5_a1.txt,
# and the dry run's stand-in code/rv38/stub_rv38_a1.py; and one layout change: form SR's float32 scorer needs about 14-15 GB of the
# card, so in every model it runs alone, then the two answer processes at once (Mistral-Nemo's layout, registration "Cards and jobs",
# which changes no value; SLOTS 1 in the log header, so the re-price adds the two parts). Nothing else changed.
# VERSION a2 (Dec 8, 2026; notes/amendment_rv38_scoring_dec8.md): rv38_job_a1.sbatch (md5 4ae0bc70cc08c81683067bad5db61554) with the
# amendment's changes, the scorer unchanged (code/rv38/form_probs_a1.py, md5 c944aa0a83fd9476c94d46bc81dd0ba1):
#   - node fitz-32 excluded as well (slow model staging, 649 s once; a scheduling choice that changes no value);
#   - pins code/rv38/PINNED_MD5_a2.txt; the dry run's stand-in code/rv38/stub_rv38_a2.py;
#   - every probability file's .meta records the scorer's own "SCORING ARITHMETIC" line (arithmetic: float32 with TF32 products
#     for T and SR, as registered for L and W), and the job fails a scoring whose line is not the one its form needs;
#   - RESCORE=1 (pilot, forms T and SR only): the amendment's time limits for the rescore of the pilot's T and SR tasks, and the
#     reuse of the confirmation's one-at-a-time check rows (scorefix_rv38/confirm) only when the rescore's batched rows equal the
#     confirmation's exactly, the confirmation's log names the same scorer md5 and the adapter's md5 is the pilot's; otherwise the
#     one-at-a-time rows are computed here, as registered;
#   - logs/rv38/alone_rv38.txt (lines "<tag> <form>", written by the coordinator only after a memory stop, the registered fallback):
#     that run's scorer runs alone, then its two answer processes.
#   TASK=train  (default) one run: TAG's form FORMS[i % n] at seed SEEDS[i / n]: train (code/train_adapter.py, unchanged; batch 1 finds
#               the pilot's adapter copied in and skips, except the contingency's form-L reruns of l3i and q7i, which train in every
#               batch; they run only for a tag listed in logs/rv38/contingency_rv38.txt, written by the coordinator under the registered
#               rule), then the sampled answers on the two names-shown tests (eval_one_start.py for
#               l3i and mn, eval_adapter.py for q7i and o7i; MAX_NEW 16 for L and T, 24 for W and SR) and the teacher-forced rows of
#               the form on all four tests (code/rv38/form_probs_a1.py). Processes on the card, the scorer counted: l3i, q7i, o7i the
#               scorer and two answer processes at once (forms L, W and T); mn in every form, and every model in form SR (version a1),
#               the scorer alone, then its two answer processes.
#   TASK=check  (pilot) rv32's form-L seed-42 adapter of TAG (l3i, q7i): result_probs.py (unchanged) and form_probs.py's form L.
#   TASK=anchor (pilot) rv32's Llama-3-8B form-L run retrained at seed 42 (its trainer log is compared with rv32's by the reader).
#   PILOT stage: 40 prompts per test, into results_rv38_pilot / runs_rv38_pilot; the first training task of each model first
#   reproduces 8 saved answers of the main design on this card (its adapter, code and settings, full length).
# Submit only through code/rv38/submit_rv38_a2.sh (--export=NONE,TAG=..,FORMS=..,SEEDS=..,STAGE=..,EXPECT_GPU=a5000[,TASK=..][,RESCORE=1]).
# STUB=<scenario> (dry run, no GPU): model calls are code/rv38/stub_rv38_a2.py, the card is STUB_GPU, into *_stub/<scenario> trees.
set -uo pipefail
T_START=$(date +%s)
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W || exit 2
die() { echo "RV38 REFUSED: $*"; exit 2; }
for v in TAG FORMS SEEDS STAGE EXPECT_GPU; do [ -n "${!v:-}" ] || die "$v must be given (submit with --export=NONE,...)"; done
for v in BASE_MODEL COMPUTE_DTYPE ENABLE_THINKING MERGE_SYSTEM ATTN MAX_NEW REP_PENALTY PROBE_TOKENS GRID_LEAD MULTIMODAL LIMIT EPOCHS SLOTS HF_TOKEN HUGGING_FACE_HUB_TOKEN; do
    [ -z "${!v+x}" ] || die "$v is set in the job's environment; submit with --export=NONE"
done
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] || die "run as an array task"
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
STUB=${STUB:-}; TASK=${TASK:-train}; RESCORE=${RESCORE:-}
case $STAGE in pilot) PILOT=1 ;; b1|b2|b3) PILOT= ;; *) die "STAGE $STAGE" ;; esac
case $TASK in train|check|anchor) ;; *) die "TASK $TASK" ;; esac
case $RESCORE in "") ;; 1) [ -n "$PILOT" ] && [ "$TASK" = train ] || die "RESCORE=1 is the pilot's T and SR training tasks only" ;; *) die "RESCORE $RESCORE" ;; esac
TESTS=(test_all19 test_all19_mask test_all25 test_all25_mask); SHOWN=(test_all19 test_all25)
N=380; [ -n "$PILOT" ] && N=40
LIM=(); [ -n "$PILOT" ] && LIM=(--limit 40)
case $TAG in
    l3i) KIND=one_start; SLOTS=3; HFID=meta-llama/Meta-Llama-3-8B-Instruct; SET=""; REV=8afb486c1db24fe5011ec46dfbe5b5dccdb575c2 ;;
    mn)  KIND=one_start; SLOTS=1; HFID=mistralai/Mistral-Nemo-Instruct-2407; SET="MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16"; REV=04d8a90549d23fc6bd7f642064003592df51e9b3 ;;
    q7i) KIND=original;  SLOTS=3; HFID=Qwen/Qwen2.5-7B-Instruct; SET=""; REV=a09a35458c702b33eeacc393d103063234e8bc28 ;;
    o7i) KIND=original;  SLOTS=3; HFID=allenai/OLMo-2-1124-7B-Instruct; SET="COMPUTE_DTYPE=bfloat16"; REV=470b1fba1ae01581f270116362ee4aa1b97f4c84 ;;
    *) die "TAG $TAG (only l3i, mn, q7i, o7i)" ;;
esac
CONTF=logs/rv38/contingency_rv38.txt  # tags whose rv32 label runs are rerun (the registered contingency); written by the coordinator
[ -n "$STUB" ] && CONTF=${STUB_CONTINGENCY:-/nonexistent}  # the dry run never reads the real one
if [ -f $CONTF ]; then grep -qvxE 'l3i|q7i' $CONTF && die "$CONTF holds a line other than l3i or q7i"; fi
CONT=; [ -f $CONTF ] && grep -qx "$TAG" $CONTF && [ "$TASK" = train ] && [ -z "$PILOT" ] && CONT=1
case $TAG in l3i|q7i) FORMS_OK="W T SR${CONT:+ L}" ;; *) FORMS_OK="L W T SR" ;; esac
if [ "$TASK" = check ]; then
    FORMS_OK="L"; [[ $TAG =~ ^(l3i|q7i)$ ]] || die "check tasks are l3i and q7i only"; [ -n "$PILOT" ] || die "check tasks run at the pilot only"
fi
if [ "$TASK" = anchor ]; then
    FORMS_OK="L"; [ "$TAG" = l3i ] || die "the training anchor is l3i only"; [ -n "$PILOT" ] || die "the anchor runs at the pilot only"
fi
[ "$EXPECT_GPU" = a5000 ] || die "every run is registered on the A5000, not $EXPECT_GPU"
MD=$W/hf-cache/models--${HFID/\//--}  # the registered revision only (the Nov 18 manifest's), never another snapshot
[ "$(cat $MD/refs/main 2>/dev/null)" = "$REV" ] && [ -f $MD/snapshots/$REV/config.json ] || die "$HFID is not cached at the registered revision $REV"
case $KIND in one_start) C=code/rv17/eval_one_start.py ;; original) C=code/eval_adapter.py ;; esac
TR=code/train_adapter.py; FP=code/rv38/form_probs_a1.py; RP=code/result_probs.py
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = oldscorer ] && FP=code/rv38/form_probs.py  # dry run only: the first pilot's scorer, for the rescore path
# the registered code and data (md5 recorded in the registration before the stamp)
declare -A MD5=([code/rv17/eval_one_start.py]=96bc1635ae11cada547e53e9a9930f3b [code/eval_adapter.py]=de9a3ae29ff893004ef8535d87f02ad9
                [code/train_adapter.py]=a0df64506cc6f1cc324b0ad097b87cf4 [code/result_probs.py]=f4b5ba5df4c84e3969b9768145348a2a
                [code/r9g_grid.py]=fb35af387104aac286e8b29a8ec6d383
                [data/prompts_rv32/train_known_real.jsonl]=76f55ef60bbdc12aebfcd1362c02bb81 [data/prompts_rv32/eval_small.jsonl]=db7dbe4a6cd78947570d7a45baec7f4c
                [data/prompts_rv32/test_all19.jsonl]=f09079d5793a7f5f2773f8cfb1bf6655 [data/prompts_rv32/test_all19_mask.jsonl]=475ad151d248dfb104f4dafd34bcdcbc
                [data/prompts_rv32/test_all25.jsonl]=3c95856d02526400cedc0cd0711eac96 [data/prompts_rv32/test_all25_mask.jsonl]=a2bb39617607ef2afe3f84e7dddbbae2)
PINS=code/rv38/PINNED_MD5_a2.txt  # md5 of every rv38 code and data file in use (amendment of Dec 8; md5sum format)
[ -f $PINS ] || die "no $PINS"
while read -r m f; do MD5[$f]=$m; done < $PINS
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = md5 ] && MD5[code/train_adapter.py]=00000000000000000000000000000000  # dry run: must refuse
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = md5data ] && MD5[data/prompts_rv32/test_all19.jsonl]=00000000000000000000000000000000
for f in "${!MD5[@]}"; do [ "$(md5sum < $f | cut -c1-32)" = "${MD5[$f]}" ] || die "$f is not the registered code or data"; done
read -r -a forms <<< "$FORMS"; read -r -a seeds <<< "$SEEDS"
for f in "${forms[@]}"; do [[ " $FORMS_OK " == *" $f "* ]] || die "form $f is not registered for $TAG ($TASK)"; done
if [ -n "$RESCORE" ]; then for f in "${forms[@]}"; do [[ $f =~ ^(T|SR)$ ]] || die "RESCORE=1 rescores forms T and SR only, not $f"; done; fi
for s in "${seeds[@]}"; do [[ $s =~ ^4[234]$ ]] || die "seed $s (only 42, 43, 44)"; done
case $STAGE in pilot) [ "${seeds[*]}" = 42 ] || die "the pilot is seed 42" ;; b1) [ "${seeds[*]}" = 42 ] || die "batch 1 is seed 42" ;;
               b2) [ "${seeds[*]}" = 43 ] || die "batch 2 is seed 43" ;; b3) [ "${seeds[*]}" = 44 ] || die "batch 3 is seed 44" ;; esac
i=$SLURM_ARRAY_TASK_ID; [ $i -lt $(( ${#forms[@]} * ${#seeds[@]} )) ] || die "array task $i is past the forms and seeds"
FORM=${forms[$((i % ${#forms[@]}))]}; SEED=${seeds[$((i / ${#forms[@]}))]}
[ "$FORM" = SR ] && [ "$TASK" = train ] && SLOTS=1  # version a1: form SR's float32 scorer alone, then the two answer processes
ALONEF=logs/rv38/alone_rv38.txt  # version a2: "<tag> <form>" lines, the registered fallback after a memory stop (coordinator only)
[ -n "$STUB" ] && ALONEF=${STUB_ALONE:-/nonexistent}
if [ -f $ALONEF ]; then
    grep -qvxE '(l3i|q7i|o7i|mn) (L|W|T|SR)' $ALONEF && die "$ALONEF holds a line other than '<tag> <form>'"
    grep -qx "$TAG $FORM" $ALONEF && [ "$TASK" = train ] && SLOTS=1
fi
CUT=logs/rv38/cut_rv38.txt  # lines "<form> <seed>" the run log lists as cut (release rule); a cut run is refused
LIMF=logs/rv38/limits_rv38.tsv  # the restated batch limits
[ -n "$STUB" ] && { CUT=${STUB_CUT:-/nonexistent}; LIMF=${STUB_LIMITS:-/nonexistent}; }  # the dry run never reads or writes the real ones
[ -f $CUT ] && grep -qx "$FORM $SEED" $CUT && die "$FORM seed $SEED is listed as cut in $CUT"
if [ -n "$STUB" ]; then
    [[ $STUB =~ ^[a-z0-9_]+$ ]] || die "STUB $STUB"
    RUN="$W/anvenv/bin/python code/rv38/stub_rv38_a2.py"; GPU_NAME=${STUB_GPU:?}
    TL=${STUB_TL:-$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u)}; MEM=${STUB_MEM:-${SLURM_MEM_PER_NODE:-0}}
    R=results_rv38_stub/$STUB${PILOT:+_pilot}; RUNS=runs_rv38_stub/$STUB${PILOT:+_pilot}
else
    RUN=venv/bin/python; GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u); MEM=${SLURM_MEM_PER_NODE:-0}
    R=results_rv38${PILOT:+_pilot}; RUNS=runs_rv38${PILOT:+_pilot}
fi
case $GPU_NAME in *A5000*) CARD=a5000 ;; *A6000*) CARD=a6000 ;; *"PRO 6000"*) CARD=pro ;; *) die "unknown card $GPU_NAME" ;; esac
[ "$CARD" = "$EXPECT_GPU" ] || die "card $GPU_NAME is not $EXPECT_GPU"
[[ $TL =~ ^([0-9]+:)?[0-9]+:[0-9]+$ ]] || die "time limit $TL: give -t hh:mm:ss under a day"
secs() { local IFS=:; local p=($1); [ ${#p[@]} = 2 ] && p=(0 ${p[@]}); echo $(( 10#${p[0]} * 3600 + 10#${p[1]} * 60 + 10#${p[2]} )); }
if [ -n "$PILOT" ]; then  # the registered pilot limits
    case $TASK:$TAG in train:mn) TMAX=0:40:00 ;; train:*) TMAX=0:30:00 ;; check:*) TMAX=0:20:00 ;; anchor:*) TMAX=0:20:00 ;; esac
    if [ -n "$RESCORE" ] && [ "$FORM" = SR ]; then  # version a2: the amendment's rescore limits for form SR (measured a1 times x 1.3 + 0:10:00)
        case $TAG in l3i) TMAX=0:40:00 ;; q7i) TMAX=0:38:00 ;; o7i) TMAX=0:42:00 ;; mn) TMAX=0:53:00 ;; esac
    fi
else
    TMAX=$(awk -v s=$STAGE -v t=$TAG -v f=$FORM '$1 == s && $2 == t && $3 == f {print $4}' $LIMF 2>/dev/null)
    [ -n "$TMAX" ] || die "no restated limit for $STAGE $TAG $FORM in $LIMF"
fi
[ $(secs $TL) -le $(secs $TMAX) ] || die "time limit $TL is above the registered $TMAX"
[ "$MEM" -ge 65536 ] || die "host memory $MEM MB is under 65536 MB"
CONT_L=; [ -n "$CONT" ] && [ "$FORM" = L ] && CONT_L=1  # a contingency rerun of rv32's label run (trains in every batch)
echo "$(hostname) $GPU_NAME; STAGE $STAGE TASK $TASK TAG $TAG FORM $FORM SEED $SEED; KIND $KIND; SLOTS $SLOTS; N $N; limit $TL (max $TMAX); R $R${STUB:+; STUB $STUB}${RESCORE:+; RESCORE}${CONT_L:+; CONTINGENCY RERUN}; JOB ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-none}}_$i"
DONE=$R/$TAG/.done_${TASK}_${FORM}_s${SEED}
[ -e $DONE ] && die "this task already finished ($DONE); a second run is refused (a retry is only for a task that did not finish)"
if [ -z "$STUB" ]; then
    LM=/var/tmp/zf93_rv38_${SLURM_JOB_ID}_$i; trap 'rm -rf $LM' EXIT; trap 'rm -rf $LM; exit 143' TERM
    mkdir -p $LM; t0=$(date +%s)
    src=$MD/snapshots/$REV/
    (cd $src && ls | grep -v '^original$' | xargs -P 8 -I{} cp -L {} $LM/) & wait $! || die "staging failed"
    [ "$(cd $src && ls | grep -v '^original$' | xargs stat -L -c '%n %s' | sort)" = "$(cd $LM && stat -c '%n %s' * | sort)" ] || die "staged sizes differ"
    echo "STAGE SECONDS $(( $(date +%s) - t0 ))"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 & SMI=$!; disown $SMI
else
    LM=/var/tmp/stub_rv38_$TAG
fi
STUBENV=()
[ -n "$STUB" ] && STUBENV=(STUB_SCENARIO=$STUB STUB_TAG=$TAG STUB_FORM=$FORM STUB_SEED=$SEED STUB_W=$W "STUB_BREAK=${STUB_BREAK:-}"
                           "STUB_LOG=${STUB_LOG:-}" "STUB_GPU=$GPU_NAME")
py() {  # [SETTING=VALUE ...] -- script args...: one process in a clean environment holding only the model's settings
    local extra=()
    while [ "$1" != -- ]; do extra+=("$1"); shift; done; shift
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 ${LD_LIBRARY_PATH:+LD_LIBRARY_PATH=$LD_LIBRARY_PATH} \
        ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} ${TMPDIR:+TMPDIR=$TMPDIR} \
        HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
        "${STUBENV[@]}" BASE_MODEL=$LM $SET "${extra[@]}" $RUN "$@"
}
CHK="$W/anvenv/bin/python -B code/rv38/read_rv38.py"
CHK2="$W/anvenv/bin/python -B code/rv38/read_rv38_a2.py"  # version a2: the scoring-arithmetic line and the reuse of the confirmation's rows
case $FORM in T|SR) WANT_ARITH="float32 with TF32 products (version a1: forms T and SR)" ;; *) WANT_ARITH="as registered" ;; esac
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = oldscorer ] && WANT_ARITH=none  # dry run only: the first pilot's scorer printed no such line
existing() {  # out kind code: an existing output is kept only if its .meta names the same kind, code and training file (rv32's rule)
    grep -qx "kind	$2" $1.meta 2>/dev/null && grep -qx "code_md5	$(md5sum < $3 | cut -c1-32)" $1.meta \
        && grep -qx "train_md5	$(md5sum < $TRF | cut -c1-32)" $1.meta || die "existing output $1 has no matching .meta (kind, code, training file)"
}
case $FORM in L) TRF=data/prompts_rv32/train_known_real.jsonl; EVF=data/prompts_rv32/eval_small.jsonl ;;
              *) TRF=data/prompts_rv38/train_$FORM.jsonl; EVF=data/prompts_rv38/eval_$FORM.jsonl ;; esac
case $FORM in L|T) MAXNEW=16 ;; W|SR) MAXNEW=24 ;; esac
meta() {  # out kind code settings adapter prompts rows t0 t1
    { printf 'kind\t%s\ncode\t%s\ncode_md5\t%s\nsettings\t%s\nmodel\t%s\ntag\t%s\nform\t%s\nseed\t%s\nstage\t%s\ntask\t%s\n' \
          "$2" "$3" "$(md5sum < $3 | cut -c1-32)" "$4" "$HFID" "$TAG" "$FORM" "$SEED" "$STAGE" "$TASK"
      printf 'adapter\t%s\nadapter_md5\t%s\ntrain_file\t%s\ntrain_md5\t%s\n' "$5" "$(md5sum < $5/adapter_model.safetensors | cut -c1-32)" \
          "$TRF" "$(md5sum < $TRF | cut -c1-32)"
      printf 'prompts\t%s\nprompts_md5\t%s\nrows\t%s\n' "$6" "$(md5sum < $6 | cut -c1-32)" "$7"
      printf 'host\t%s\ngpu\t%s\ncard\t%s\njob\t%s\ntask_id\t%s\nslots\t%s\nstarted\t%s\nended\t%s\n' "$(hostname)" "$GPU_NAME" "$CARD" \
          "${SLURM_JOB_ID:-stub}" "$i" "$SLOTS" "$8" "$9"
    } > $1.meta
}
mkdir -p $R/$TAG/probs $RUNS/$TAG
# ---- pilot, first training task of each model: the main design's answers reproduced on this card at full length ----
if [ -n "$PILOT" ] && [ "$TASK" = train ] && [ $i = 0 ]; then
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
        grep -qx "$ref	$CARD	$KIND	$rad	$ramd5" code/rv38/anchor_cards_rv38.tsv || die "no .meta for $ref and no line in code/rv38/anchor_cards_rv38.tsv"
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
# ---- the check tasks (pilot): rv32's form-L adapter through result_probs.py and form_probs.py ----
if [ "$TASK" = check ]; then
    run=runs_rv32/$TAG/known_real_s42; o=$R/$TAG/check; mkdir -p $o
    t0=$(date +%s)
    py -- $RP --adapter $run --out-dir $o --name rp_L_s42 "${LIM[@]}" --prompts $(for t in "${TESTS[@]}"; do echo data/prompts_rv32/$t.jsonl; done) \
        > $o/rp.log 2>&1 || die "result_probs.py failed: $(tail -3 $o/rp.log)"
    [ "$(grep -c '^prefix mismatches: 0$' $o/rp.log)" = 4 ] || die "result_probs.py prefix mismatches"
    py -- $FP --form L --adapter $run --out-dir $o --name fp_L_s42 "${LIM[@]}" --prompts $(for t in "${TESTS[@]}"; do echo data/prompts_rv32/$t.jsonl; done) \
        > $o/fp.log 2>&1 || die "form_probs.py failed: $(tail -3 $o/fp.log)"
    echo "CHECK SECONDS $(( $(date +%s) - t0 ))"
    $CHK check $o $TAG --w $W --n $N || die "the check task's comparison could not be read"
    touch $DONE; echo "RV38 DONE check $TAG"; exit 0
fi
# ---- training ----
if [ "$TASK" = anchor ]; then run=$RUNS/$TAG/anchor_L_s42; else run=$RUNS/$TAG/${FORM}_s${SEED}; fi
# what the adapter was trained from: training code, data files, model and settings (batch 1 refuses a pilot adapter trained otherwise)
INPUTS="$(md5sum < $TR | cut -c1-32) $(md5sum < $TRF | cut -c1-32) $(md5sum < $EVF | cut -c1-32) $HFID $SET SEED=$SEED"
if [ ! -f $run/adapter_model.safetensors ]; then
    [ "$STAGE" = b1 ] && [ "$TASK" = train ] && [ -z "$CONT_L" ] && die "batch 1 must find the pilot's adapter copied into $run"
    t0=$(date +%s)
    py -- $TR --train $TRF --eval $EVF --out $run --seed $SEED || die "training failed"
    echo "TRAIN SECONDS $(( $(date +%s) - t0 ))"
    echo "$INPUTS" > $run/train_inputs_rv38.txt
fi
[ -f $run/train_inputs_rv38.txt ] && [ "$(cat $run/train_inputs_rv38.txt)" = "$INPUTS" ] \
    || die "the adapter in $run was not trained from today's registered code, data and settings (a pilot adapter reused after a change)"
[ -f $run/adapter_model.safetensors ] && [ -f $run/trainer_log.json ] || die "no adapter or trainer log in $run"
$CHK losses $run/trainer_log.json || die "the training loss rule failed in $run"
if [ "$TASK" = anchor ]; then
    $CHK anchor $run/trainer_log.json runs_rv32/l3i/known_real_s42/trainer_log.json || echo "TRAINING ANCHOR MISS (recorded; the contingency rule decides)"
    touch $DONE; echo "RV38 DONE anchor"; exit 0
fi
# ---- answers (names shown) and the form's rows (all four tests) ----
answer() {  # test
    local t=$1 o=$R/$TAG/${FORM}_s${SEED}__$1.json p=data/prompts_rv32/$1.jsonl t0 t1
    if [ -e $o ]; then $CHK answers $o $p $N $FORM || die "existing $o does not check"; existing $o $KIND $C; echo "exists, checked $o"; return 0; fi
    t0=$(date +%s)
    py MAX_NEW=$MAXNEW -- $C --mode qlora --adapter $run --prompts $p --out $o.part "${LIM[@]}" || { echo "FAILED (exit) $o"; rm -f $o.part; return 1; }
    t1=$(date +%s)
    $CHK answers $o.part $p $N $FORM || { echo "FAILED (answers check) $o"; rm -f $o.part; return 1; }
    mv $o.part $o; meta $o $KIND $C "BASE_MODEL=$HFID $SET MAX_NEW=$MAXNEW" $run $p $N $t0 $t1
    echo "ANSWER SECONDS $((t1 - t0)) $t"
}
rows() {
    local tmp=$R/$TAG/probs/.part_${FORM}_s${SEED} t0 t1 t todo=()
    for t in "${TESTS[@]}"; do
        o=$R/$TAG/probs/${FORM}_s${SEED}__$t.json
        if [ -e $o ]; then $CHK probs $o data/prompts_rv32/$t.jsonl $N $FORM || die "existing $o does not check"; existing $o probs $FP; else todo+=($t); fi
    done
    [ ${#todo[@]} = 0 ] && { echo "exists, checked the rows"; return 0; }
    rm -rf $tmp; mkdir -p $tmp; t0=$(date +%s)
    py -- $FP --form $FORM --adapter $run --out-dir $tmp --name ${FORM}_s${SEED} "${LIM[@]}" \
        --prompts $(for t in "${todo[@]}"; do echo data/prompts_rv32/$t.jsonl; done) > $tmp.log 2>&1 || { echo "FAILED (exit) rows"; tail -5 $tmp.log; return 1; }
    t1=$(date +%s)
    [ "$(grep -c '^prefix mismatches: 0$' $tmp.log)" = ${#todo[@]} ] || { echo "FAILED (prefix mismatches) rows"; return 1; }
    grep -E '^(wrote |PEAK CARD MEMORY|SCORING ARITHMETIC)' $tmp.log  # the scorer's own timing and arithmetic lines
    local arith; arith=$(grep -m1 '^SCORING ARITHMETIC ' $tmp.log | sed 's/^SCORING ARITHMETIC //; s/; load .*//')
    [ -n "$arith" ] || arith=none
    [ "$arith" = "$WANT_ARITH" ] || { echo "FAILED (scoring arithmetic) form $FORM was scored '$arith', not '$WANT_ARITH'"; return 1; }
    mv $tmp.log $R/$TAG/probs/${FORM}_s${SEED}.log
    for t in "${todo[@]}"; do
        o=$R/$TAG/probs/${FORM}_s${SEED}__$t.json
        $CHK probs $tmp/$(basename $o) data/prompts_rv32/$t.jsonl $N $FORM || { echo "FAILED (rows check) $o"; return 1; }
        mv $tmp/$(basename $o) $o; meta $o probs $FP "BASE_MODEL=$HFID $SET" $run data/prompts_rv32/$t.jsonl $N $t0 $t1
        [ "$arith" = none ] || printf 'arithmetic\t%s\n' "$arith" >> $o.meta  # (none: the dry run's first-pilot scorer, which wrote no such line)
    done
    rmdir $tmp
    echo "PROBS SECONDS $((t1 - t0)) (${#todo[@]} tests)"
}
pilotchecks() {  # pilot only: the batched-scoring checks (one-at-a-time rows for T and SR; a full pass on 3 candidates of 8 prompts)
    local d=$R/$TAG/probs_check; mkdir -p $d
    # on the names-shown 2019-20 and names-hidden 2025-26 tests: one-at-a-time against batched on the 40 prompts (T, SR), and a full
    # pass of 3 candidates (first, middle, last) on 4 + 4 prompts (every form)
    if [ $FORM = T ] || [ $FORM = SR ]; then
        local reused=
        if [ -n "$RESCORE" ]; then  # version a2: the confirmation's one-at-a-time rows, only under the amendment's four conditions
            $CHK2 reuse-one --w $W --tag $TAG --form $FORM --root $R --run $run --confirm-root $CONF_ROOT --confirm-logs $CONF_LOGS \
                --adapter-md5 "$(pilot_adapter_md5)" --scorer $FP > $d/reuse_one_$FORM.log 2>&1; local rr=$?
            cat $d/reuse_one_$FORM.log
            case $rr in 0) reused=1 ;; 3) ;; *) echo "FAILED (reuse check exit $rr)"; return 1 ;; esac
        fi
        if [ -n "$reused" ]; then echo "PILOT CHECK ONE-AT-A-TIME REUSED from $CONF_ROOT/$TAG (amendment of Dec 8)"
        else
            [ -n "$RESCORE" ] && echo "PILOT CHECK ONE-AT-A-TIME COMPUTED (a reuse condition failed; see above)"
            py -- $FP --form $FORM --path one --adapter $run --out-dir $d --name one_${FORM}_s${SEED} --limit 40 \
                --prompts data/prompts_rv32/test_all19.jsonl data/prompts_rv32/test_all25_mask.jsonl > $d/one_$FORM.log 2>&1 || { echo "FAILED (exit) one-at-a-time"; return 1; }
        fi
    fi
    py -- $FP --form $FORM --path full --adapter $run --out-dir $d --name full_${FORM}_s${SEED} --limit 4 \
        --prompts data/prompts_rv32/test_all19.jsonl data/prompts_rv32/test_all25_mask.jsonl > $d/full_$FORM.log 2>&1 || { echo "FAILED (exit) full pass"; return 1; }
    echo "PILOT CHECK ROWS written ($FORM)"
}
# version a2: the confirmation of Dec 8 (four GPU jobs, scorer form_probs_a1.py) and the pilot adapters' md5s (notes/run_rv38_pilot.md)
CONF_ROOT=scorefix_rv38/confirm; CONF_LOGS=scorefix_rv38/logs
[ -n "$STUB" ] && { CONF_ROOT=${STUB_CONFIRM_ROOT:-/nonexistent}; CONF_LOGS=${STUB_CONFIRM_LOGS:-/nonexistent}; }
pilot_adapter_md5() {
    if [ -n "$STUB" ]; then awk -v t=$TAG -v f=$FORM '$1 == t && $2 == f {print $3}' ${STUB_ADAPTER_TABLE:-/nonexistent} 2>/dev/null; return; fi
    case $TAG:$FORM in
        l3i:T) echo 3476ec25525eecfe70f71d69ad7f2609 ;; l3i:SR) echo 940b810a150aa8d8710bf4dd02d9d380 ;;
        q7i:T) echo 657dd9427690ab784093444b89972112 ;; q7i:SR) echo 8738401377c2da82a874377ffa107ad4 ;;
        o7i:T) echo 972a35f40cea53bd034788b81ff24799 ;; o7i:SR) echo e4847b75adc682381b1fa0acf5f67674 ;;
        mn:T) echo c14d1847c0ba0db96193220bbf11e84c ;; mn:SR) echo 3256fdcb869253a80ce57eb366e403a6 ;;
        *) echo none ;;
    esac
}
rc=0
if [ $SLOTS = 1 ]; then  # Mistral-Nemo, form SR in every model (a1), and any run in alone_rv38.txt (a2): the scorer alone, then the answers
    rows || rc=1
    answer ${SHOWN[0]} & a1=$!; answer ${SHOWN[1]} & a2=$!
    wait $a1 || rc=1; wait $a2 || rc=1
else
    rows & p0=$!; answer ${SHOWN[0]} & a1=$!; answer ${SHOWN[1]} & a2=$!
    wait $p0 || rc=1; wait $a1 || rc=1; wait $a2 || rc=1
fi
if [ -n "$PILOT" ] && [ $rc = 0 ]; then t0=$(date +%s); pilotchecks || rc=1; echo "PILOT CHECK SECONDS $(( $(date +%s) - t0 ))"; fi
[ -n "${SMI:-}" ] && kill $SMI 2>/dev/null
echo "JOB SECONDS $(( $(date +%s) - T_START ))"
if [ $rc = 0 ]; then touch $DONE; echo "RV38 DONE $TAG $FORM s$SEED"; else echo "RV38 FAILED $TAG $FORM s$SEED"; exit 1; fi
