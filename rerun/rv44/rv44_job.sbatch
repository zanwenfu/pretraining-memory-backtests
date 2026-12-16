#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=65536
#SBATCH --exclude=compsci-cluster-fitz-[01,20,31,32]
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv44/%x-%j.out
# Round rv44, the redesigned club probe (notes/predictions_rv44_reidentify.md). One GPU task per job, on an RTX A5000. A trimmed copy
# of rv42_job.sbatch's Part C (md5 ad8ac242ce7dfc844252b36812169a9f); the scorer is rv42's club_probe_rv42.py, unchanged.
#   TAG=<l31b|l3b|mn|q7b>
#     TASK=pilot   main wording: memory check; the 80 out-of-set pilot questions (p_ files: rows 20-39 of each season's 200, both
#                  sides); the 40 positive-control questions; the two scoring checks on 8 questions (2 per pilot file); greedy answers
#                  on the 120 questions. Fallback wording (a counted model named in logs/rv44/wording_rv44.txt): memory check and the
#                  80 pilot questions with their greedy answers, into the same folder under its own names and done marker
#     TASK=batch   the 720 counted questions (c_ files: the other 180 matches of each season, both sides) in the model's wording
# Submit only through code/rv44/submit_rv44.sh (--export=NONE,TASK=..,TAG=..,EXPECT_GPU=a5000).
# STUB=<scenario> (the free dry run, CPU): the scorer is code/rv42/stub_rv42.py, the card is STUB_GPU, into results_rv44_stub/<scenario>.
# Exit codes: 2 refused; 1 a technical failure (retried once with the same code and card model); 9 the terminal same-scoring or
# batching gate, only after every output, the tables and the output md5s are written.
set -uo pipefail
T_START=$(date +%s)
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W || exit 2
die() { echo "RV44 REFUSED: $*"; exit 2; }
for v in TASK TAG EXPECT_GPU; do [ -n "${!v:-}" ] || die "$v must be given (submit with --export=NONE,...)"; done
for v in PART SEED BASE_MODEL COMPUTE_DTYPE ATTN HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN; do
    [ -z "${!v+x}" ] || die "$v is set in the job's environment; submit with --export=NONE"
done
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
STUB=${STUB:-}
TOKF=("$HOME/.cache/huggingface/token" "$HOME/.huggingface/token" "$W/hf-cache/token" "$HOME/.cache/huggingface/stored_tokens")
[ -n "$STUB" ] && [ -n "${STUB_TOKEN_FILE:-}" ] && TOKF+=("$STUB_TOKEN_FILE")
for f in "${TOKF[@]}"; do [ -e "$f" ] && die "a token file exists ($f)"; done
# ---- the registered code and data ----
QMD5SUMS=79901f1bdaa62dcad227452784c43183   # md5 of data/prompts_rv44/MD5SUMS (the builder's output, rebuilt equal at the dry run)
PINS=code/rv44/PINNED_MD5_rv44.txt
PINS_MD5=087e7018ae242411e501e90c74c38fa7
[ -f $PINS ] || die "no $PINS"
[ "$(md5sum < $PINS | cut -c1-32)" = "$PINS_MD5" ] || die "$PINS is not the registered pin list"
declare -A MD5=()
while read -r m f; do MD5[$f]=$m; done < $PINS
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = md5 ] && MD5[code/rv42/club_probe_rv42.py]=00000000000000000000000000000000
for f in "${!MD5[@]}"; do [ "$(md5sum < $f 2>/dev/null | cut -c1-32)" = "${MD5[$f]}" ] || die "$f is not the registered code"; done
PR=data/prompts_rv44
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = data ] && PR=${STUB_BAD_DATA:?}
[ "$(md5sum < $PR/MD5SUMS | cut -c1-32)" = "$QMD5SUMS" ] || die "$PR/MD5SUMS is not the registered one"
(cd $PR && md5sum -c --quiet MD5SUMS) || die "a question file differs from MD5SUMS"
source code/rv44/models_rv44.sh
case $TASK in pilot|batch) ;; *) die "TASK $TASK" ;; esac
[ "$EXPECT_GPU" = a5000 ] || die "every run is registered on the A5000, not $EXPECT_GPU"
[[ " $C_TAGS " == *" $TAG "* ]] || die "tag $TAG"
model_of44 $TAG || die "$TAG is not cached at its pinned revision"
[ -n "$STUB" ] && [ "${STUB_BREAK:-}" = model ] && MDIR=$W/hf-cache/no-such-model
[ -f $MDIR/config.json ] || die "$HFID is not cached at $REV"
# ---- card, time limit, memory ----
if [ -n "$STUB" ]; then
    [[ $STUB =~ ^[a-z0-9_]+$ ]] || die "STUB $STUB"
    GPU_NAME=${STUB_GPU:?}; TL=${STUB_TL:-$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null | sort -u)}; MEM=${STUB_MEM:-${SLURM_MEM_PER_NODE:-0}}
    RUNPY="$W/anvenv/bin/python code/rv42/stub_rv42.py"
    ROOT=results_rv44_stub/$STUB; LOGD=${STUB_LOGD:-/nonexistent}
else
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u)
    MEM=${SLURM_MEM_PER_NODE:-0}; RUNPY=venv/bin/python
    ROOT=results_rv44; LOGD=logs/rv44
fi
case $GPU_NAME in *A5000*) CARD=a5000 ;; *A6000*) CARD=a6000 ;; *"PRO 6000"*) CARD=pro ;; *) die "unknown card $GPU_NAME" ;; esac
[ "$CARD" = "$EXPECT_GPU" ] || die "card $GPU_NAME is not $EXPECT_GPU"
[[ $TL =~ ^([0-9]+:)?[0-9]+:[0-9]+$ ]] || die "time limit $TL: give -t hh:mm:ss under a day"
secs() { local IFS=:; local p=($1); [ ${#p[@]} = 2 ] && p=(0 ${p[@]}); echo $(( 10#${p[0]} * 3600 + 10#${p[1]} * 60 + 10#${p[2]} )); }
case $TASK:$TAG in   # the registered limits: pilots fixed; batch ceilings (1.5 x the price in the wording of record)
    pilot:mn) TMAX=0:20:00 ;; pilot:*) TMAX=0:15:00 ;;
    batch:l31b|batch:l3b) TMAX=0:26:00 ;; batch:mn) TMAX=0:35:00 ;; batch:q7b) TMAX=0:16:00 ;;
esac
if [ $TASK = batch ]; then  # the restated batch limit (coordinator, after the re-price): "batch <tag> <hh:mm:ss>"
    line=$(awk -v g=$TAG '$1 == "batch" && $2 == g' $LOGD/limits_rv44.tsv 2>/dev/null)
    [ "$(echo "$line" | grep -c .)" = 1 ] || die "no single restated limit for batch $TAG in $LOGD/limits_rv44.tsv"
    LIM=$(echo "$line" | awk '{print $3}')
    [ $(secs $LIM) -le $(secs $TMAX) ] || die "restated limit $LIM is above the ceiling $TMAX"
    TMAX=$LIM
fi
[ $(secs $TL) -le $(secs $TMAX) ] || die "time limit $TL is above the registered $TMAX"
[ "$MEM" -ge 65536 ] || die "host memory $MEM MB is under 65536 MB"
CUT=$LOGD/cut_rv44.txt  # lines "<task> <tag>" cut by the release rule
[ -f $CUT ] && grep -qx "$TASK $TAG" $CUT && die "$TASK $TAG is listed as cut in $CUT"
echo "RV44 START $(TZ=America/New_York date '+%F %T %Z') $(hostname) $GPU_NAME; TASK $TASK TAG $TAG; limit $TL (max $TMAX); ROOT $ROOT${STUB:+; STUB $STUB}; JOB ${SLURM_JOB_ID:-none}"
PILOTD=${ROOT}_pilot/c/$TAG
OUT=$([ $TASK = pilot ] && echo $PILOTD || echo $ROOT/c/$TAG)
WORD=main; WSUF=""
WF=$LOGD/wording_rv44.txt   # "<tag> fallback <reason>": the registered candidate-mass switch, counted models only
if [ -f $WF ]; then grep -qvE '^(l31b|l3b|mn) fallback .+$' $WF && die "$WF holds a malformed line"; grep -q "^$TAG fallback " $WF && WORD=fb; fi
if [ $WORD = fb ] && [ $TASK = pilot ]; then
    WSUF=_fb
    [ -f $PILOTD/probe_pilot.log ] || die "the fallback pilot of $TAG repeats the main pilot, which has not run"
fi
if [ $WORD = fb ] && [ $TASK = batch ]; then
    [ -f $PILOTD/${TAG}__score_p_19_A_fb.json ] || die "a batch in the fallback wording needs the fallback pilot of $TAG first"
fi
DONE=$OUT/.done_${TASK}_${TAG}${WSUF}
[ -e $DONE ] && die "this task already finished ($DONE); a second run is refused"
mkdir -p $OUT
# ---- the model, staged to node disk ----
if [ -z "$STUB" ]; then
    LM=/var/tmp/zf93_rv44_${SLURM_JOB_ID}; trap 'rm -rf $LM' EXIT; trap 'rm -rf $LM; exit 143' TERM
    mkdir -p $LM; t0=$(date +%s)
    (cd $MDIR && ls | grep -v '^original$' | xargs -P 8 -I{} cp -L {} $LM/) & wait $! || die "staging failed"
    [ "$(cd $MDIR && ls | grep -v '^original$' | xargs stat -L -c '%n %s' | sort)" = "$(cd $LM && stat -c '%n %s' * | sort)" ] || die "staged sizes differ"
    echo "STAGE SECONDS $(( $(date +%s) - t0 ))"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 & SMI=$!; disown $SMI
else
    LM=$MDIR
fi
STUBENV=(); [ -n "$STUB" ] && STUBENV=(STUB_SCENARIO=$STUB STUB_W=$W "STUB_BREAK=${STUB_BREAK:-}" STUB_PART=C STUB_TASK=$TASK STUB_TAG=$TAG)
py() {
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 ${LD_LIBRARY_PATH:+LD_LIBRARY_PATH=$LD_LIBRARY_PATH} \
        ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} ${TMPDIR:+TMPDIR=$TMPDIR} \
        HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=$W/code/rv42 \
        "${STUBENV[@]}" $RUNPY "$@"
}
CHK="env RV42_PR=$PR $W/anvenv/bin/python -B code/rv44/read_rv44.py"
meta() {  # out code settings prompts t0 t1
    { printf 'kind\tprobe\ncode\t%s\ncode_md5\t%s\nsettings\t%s\nmodel\t%s\nrevision\t%s\ntag\t%s\ntask\t%s\n' \
          "$2" "$(md5sum < $2 | cut -c1-32)" "$3" "$HFID" "$REV" "$TAG" "$TASK"
      printf 'prompts\t%s\nprompts_md5\t%s\nhost\t%s\ngpu\t%s\ncard\t%s\njob\t%s\nstarted\t%s\nended\t%s\n' "$4" "$(md5sum < $4 | cut -c1-32)" \
          "$(hostname)" "$GPU_NAME" "$CARD" "${SLURM_JOB_ID:-stub}" "$5" "$6"
    } > $1.meta
}
rc=0; GATE=""
SPLITF=$LOGD/split_rv44.txt  # "<tag> <2|4|8>": the registered memory fallback (a larger split only)
if [ -f $SPLITF ] && grep -q "^$TAG " $SPLITF; then
    k=$(awk -v t=$TAG '$1 == t {print $2}' $SPLITF | tail -1); [[ $k =~ ^(2|4|8)$ ]] && [ $k -gt $SPLIT ] || die "$SPLITF: split $k for $TAG"; SPLIT=$k
fi
Q() { echo $PR/c/${1}_${WORD}.jsonl; }
if [ $TASK = pilot ] && [ $WORD = main ]; then
    PLAN=$(printf '[{"mode":"memcheck","files":["%s","%s","%s","%s"]},{"mode":"score","files":["%s","%s","%s","%s"],"limit":null},{"mode":"score","files":["%s"],"limit":null},{"mode":"check","files":["%s","%s","%s","%s"],"limit":2},{"mode":"gen","files":["%s","%s","%s","%s"],"limit":null},{"mode":"gen","files":["%s"],"limit":null}]' \
        $(Q c_19_A) $(Q c_19_B) $(Q c_25_A) $(Q c_25_B) $(Q p_19_A) $(Q p_19_B) $(Q p_25_A) $(Q p_25_B) $PR/c/c_pc.jsonl \
        $(Q p_19_A) $(Q p_19_B) $(Q p_25_A) $(Q p_25_B) $(Q p_19_A) $(Q p_19_B) $(Q p_25_A) $(Q p_25_B) $PR/c/c_pc.jsonl)
elif [ $TASK = pilot ]; then   # the fallback pilot: no scoring checks (the main pilot ran them with the same scorer and model)
    PLAN=$(printf '[{"mode":"memcheck","files":["%s","%s","%s","%s"]},{"mode":"score","files":["%s","%s","%s","%s"],"limit":null},{"mode":"gen","files":["%s","%s","%s","%s"],"limit":null}]' \
        $(Q c_19_A) $(Q c_19_B) $(Q c_25_A) $(Q c_25_B) $(Q p_19_A) $(Q p_19_B) $(Q p_25_A) $(Q p_25_B) $(Q p_19_A) $(Q p_19_B) $(Q p_25_A) $(Q p_25_B))
else
    PLAN=$(printf '[{"mode":"score","files":["%s","%s","%s","%s"],"limit":null}]' $(Q c_19_A) $(Q c_19_B) $(Q c_25_A) $(Q c_25_B))
fi
echo "$PLAN" > $OUT/plan_${TASK}${WSUF}.json
echo "settings: $HFID@$REV wording $WORD split $SPLIT path cached"
t0=$(date +%s)
py code/rv42/club_probe_rv42.py --model $LM --tag $TAG --cands $PR/c/candidates.json --plan $OUT/plan_${TASK}${WSUF}.json --out-dir $OUT \
    --device cuda --split $SPLIT --path cached > $OUT/probe_${TASK}${WSUF}.log 2>&1
prc=$?; t1=$(date +%s)
grep -E '^(prefix mismatches|SCORING|MEMCHECK|wrote|PEAK|exists)' $OUT/probe_${TASK}${WSUF}.log
[ $prc = 0 ] || { echo "RV44 FAILED (technical) $TAG $TASK exit $prc: $(tail -3 $OUT/probe_${TASK}${WSUF}.log)"; exit 1; }
echo "PROBE SECONDS $((t1 - t0))"
grep -q "^SCORING ARITHMETIC float32 with TF32 products; SCORING PATH cached split $SPLIT" $OUT/probe_${TASK}${WSUF}.log || { echo "RV44 FAILED: the scorer's arithmetic, path or split line is not the registered one"; exit 1; }
$CHK cfiles $OUT $TAG $TASK $WORD $PR || { echo "RV44 FAILED (technical) rows"; exit 1; }
for f in $OUT/${TAG}__*.json; do [ -e $f.meta ] && continue; meta $f code/rv42/club_probe_rv42.py "wording $WORD split $SPLIT path cached" $PR/c/candidates.json $t0 $t1; done
if [ $TASK = pilot ]; then
    [ $WORD = main ] && { $CHK same $OUT $TAG || { rc=9; GATE="same scoring or batching"; }; }
    $CHK mass $OUT $TAG $WORD || echo "WORDING: the candidate-mass rule asks for the switch (registered; counted models only; coordinator)"
    [ $WORD = main ] && { $CHK pc $OUT $TAG || echo "POOL ENTRY: the positive control is below 0.5 (registered; this model cannot enter the pool)"; }
    $CHK greedy $OUT $TAG $PR $WORD || echo "FLAG: greedy format below 80%, or copies of an example answer above 10% (recorded)"
else
    $CHK mass $OUT $TAG $WORD --batch || echo "FLAG: a batch file's mean candidate mass is below 0.5 (recorded)"
fi
$CHK dist-c $OUT $TAG $PR --json $OUT/dist_${TASK}${WSUF}.json || echo "FLAG: a club is top-1 for more than 25% of a file (recorded)"
[ -n "${SMI:-}" ] && kill $SMI 2>/dev/null
(cd $OUT && md5sum *.json 2>/dev/null) > $OUT.MD5_OUTPUTS_${TASK}${WSUF}
echo "JOB SECONDS $(( $(date +%s) - T_START ))"
[ $rc = 0 ] || { echo "RV44 FAILED: terminal gate ($GATE), exit $rc; every output, the tables and the output md5s are written"; exit $rc; }
touch $DONE
echo "RV44 DONE $(TZ=America/New_York date '+%F %T %Z') TASK $TASK TAG $TAG WORDING $WORD: PASS"
