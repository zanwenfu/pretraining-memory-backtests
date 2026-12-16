#!/bin/bash
# Round rv38's only way to submit GPU jobs (notes/predictions_rv38_answerform.md: Pilot, Batches, The guard, Release rule). Run on the
# VERSION a1 (Dec 8, 2026; notes/run_rv38_scoring_fix.md): submit_rv38.sh (md5 3d65b692457fd78b9a5522c858a36e56) with the job
# code/rv38/rv38_job_a1.sbatch and the pins code/rv38/PINNED_MD5_a1.txt, and one new stage, pilot-rescore: the pilot's T and SR tasks
# of the four models again (8 tasks in 4 arrays, the registered pilot limits, job name pr-rv38-pilot, STAGE=pilot in the job), after
# the code fix. Training is skipped (the adapters exist). Form T's answers are written again (same code; with the float32 scorer and
# the two answer processes on the card at once, as in the batches, so the card's memory is tested before batch 1); form SR's answers
# are kept (same code; SR's scorer runs alone, so they test nothing new, and keeping them leaves Mistral-Nemo's SR task inside its
# 40-minute pilot limit; read_rv38_a1.py reprice takes their times from the first logs). It refuses unless the coordinator has moved
# aside every T and SR finished marker, probability file and pilot-check file of the pilot and form T's two answer files, and unless
# form SR's two answer files are in place; it runs once.
# cluster login node from the workspace, with bash:
#   bash code/rv38/submit_rv38_a1.sh pilot          the 17 pilot tasks in 7 arrays (one per time limit and model)
#   bash code/rv38/submit_rv38_a1.sh pilot-rescore  the pilot's T and SR tasks again, with the fixed scorer (4 arrays, 8 tasks)
#   bash code/rv38/submit_rv38_a1.sh b1|b2|b3         one batch (seed 42, 43, 44), limits from logs/rv38/limits_rv38.tsv
#   bash code/rv38/submit_rv38_a1.sh copy-pilot       before batch 1: the pilot's 14 adapters copied into runs_rv38, md5 compared and logged
# Every submission: the guard's self-test (refuses on a failure; both guards' md5s printed), the stage gate (the stage before was read,
# released and backed up: lines in logs/rv38/released_rv38.txt and logs/rv38/backups_rv38.tsv), cut runs left out (logs/rv38/cut_rv38.txt),
# then budget_rv38.py with the stage's full limits; the time limit read back from squeue (cancelled on a mismatch). The jobs refuse
# anything unregistered themselves.
#   DRY=1        print every sbatch command and the guard's verdict; submit nothing (the free dry run)
#   DRY_LOGS=D   (with DRY=1 only) read the stage gate, limits, cuts and contingency from folder D instead of logs/rv38 (dry run)
#   RESCORE_ROOT=D (with DRY=1 only) the pilot tree whose T and SR files pilot-rescore checks (default results_rv38_pilot)
#   PART="..."   a batch in parts (registered order SR, L, T, W across all four models): only these forms, e.g. PART="SR"
# The arrays of a batch go in the registered part order, SR, then L (the contingency's reruns of l3i and q7i, for the tags listed in
# logs/rv38/contingency_rv38.txt, which the coordinator writes under the registered rule), then T, then W, each across the four models.
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W || exit 2
ANPY=$W/anvenv/bin/python
STAGE=${1:?stage}
LOGS=logs/rv38; mkdir -p $LOGS
JOBS=$LOGS/jobs_rv38.tsv
JOB=code/rv38/rv38_job_a1.sbatch
PINS=code/rv38/PINNED_MD5_a1.txt
die() { echo "REFUSED: $*"; exit 1; }
if [ -n "${DRY_LOGS:-}" ]; then [ -n "${DRY:-}" ] || die "DRY_LOGS only with DRY=1"; LOGS=$DRY_LOGS; fi
CONTF=$LOGS/contingency_rv38.txt
if [ -f $CONTF ]; then grep -qvxE 'l3i|q7i' $CONTF && die "$CONTF holds a line other than l3i or q7i"; fi
[ -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}" ] || die "a token is set in this shell"
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
# the registered code: every pinned file, the job script included
[ -f $PINS ] || die "no $PINS"
md5sum -c --quiet $PINS || die "a pinned file differs from $PINS"
grep -q " $JOB$" $PINS || die "the job script $JOB is not pinned in $PINS"
echo "job script $(md5sum < $JOB | cut -c1-32); pins $(md5sum < $PINS | cut -c1-32)"
$ANPY -B code/rv38/budget_rv38.py --self-test || die "the guard's self-test failed"
echo "guards: shared $(md5sum < code/budget_dec7.py | cut -c1-32), round $(md5sum < code/rv38/budget_rv38.py | cut -c1-32)"

if [ "$STAGE" = copy-pilot ]; then
    [ -z "${DRY:-}" ] || die "copy-pilot has no dry mode (it copies)"
    grep -qx "b1" $LOGS/released_rv38.txt 2>/dev/null || die "batch 1 is not released (no line 'b1' in $LOGS/released_rv38.txt)"
    n=0
    for d in runs_rv38_pilot/*/*_s42; do
        tag=$(basename $(dirname $d)); run=$(basename $d)
        case $tag:$run in l3i:anchor_L_s42) continue ;; esac
        dst=runs_rv38/$tag/$run
        [ -e $dst ] && die "$dst exists; nothing copied over it"
        mkdir -p runs_rv38/$tag && cp -rp $d $dst
        a=$(cd $d && find . -type f | sort | xargs md5sum | md5sum | cut -c1-32); b=$(cd $dst && find . -type f | sort | xargs md5sum | md5sum | cut -c1-32)
        [ "$a" = "$b" ] || die "copy of $d differs"
        printf '%s\t%s\t%s\t%s\n' "$(TZ=America/New_York date '+%F %T')" $d $dst "$(md5sum < $dst/adapter_model.safetensors | cut -c1-32)" >> $LOGS/pilot_adapters_copied_rv38.tsv
        n=$((n + 1))
    done
    [ $n = 14 ] || die "copied $n adapters, not 14"
    echo "COPIED 14 pilot adapters into runs_rv38 (md5 in $LOGS/pilot_adapters_copied_rv38.tsv)"; exit 0
fi

case $STAGE in pilot|pilot-rescore) PREV= ;; b1) PREV=pilot ;; b2) PREV=b1 ;; b3) PREV=b2 ;; *) die "stage $STAGE" ;; esac
if [ -n "$PREV" ]; then  # the stage gate: the stage before was read, released and backed up
    grep -qx "$STAGE" $LOGS/released_rv38.txt 2>/dev/null || die "$STAGE is not released (no line '$STAGE' in $LOGS/released_rv38.txt)"
    awk -F'\t' -v p=$PREV '$2 == p' $LOGS/backups_rv38.tsv 2>/dev/null | grep -q . || die "no backup of $PREV in $LOGS/backups_rv38.tsv"
fi
if [ -z "${DRY:-}" ] && awk -F'\t' -v s=$STAGE '$4 == s' $JOBS 2>/dev/null | grep -q .; then
    die "$STAGE was already submitted (see $JOBS); a retry is a single task, submitted by hand under the retry rule"
fi
case $STAGE in pilot|pilot-rescore|b1) SEED=42 ;; b2) SEED=43 ;; b3) SEED=44 ;; esac
cut_of() { [ -f $LOGS/cut_rv38.txt ] && grep -qx "$1 $SEED" $LOGS/cut_rv38.txt; }
# the arrays: (tag, task, forms, limit)
ARR=()
if [ $STAGE = pilot ]; then
    ARR=("l3i train W_T_SR 0:30:00" "q7i train W_T_SR 0:30:00" "o7i train L_W_T_SR 0:30:00" "mn train L_W_T_SR 0:40:00"
         "l3i check L 0:20:00" "q7i check L 0:20:00" "l3i anchor L 0:20:00")
elif [ $STAGE = pilot-rescore ]; then  # the pilot's T and SR tasks again, at the registered pilot limits
    [ -n "${RESCORE_ROOT:-}" ] && [ -z "${DRY:-}" ] && die "RESCORE_ROOT only with DRY=1"
    RR=${RESCORE_ROOT:-results_rv38_pilot}
    left=()
    for tag in l3i q7i o7i mn; do for f in T SR; do
        for x in $RR/$tag/.done_train_${f}_s42 $RR/$tag/probs/${f}_s42__test_all19.json $RR/$tag/probs/${f}_s42__test_all19_mask.json \
                 $RR/$tag/probs/${f}_s42__test_all25.json $RR/$tag/probs/${f}_s42__test_all25_mask.json \
                 $RR/$tag/probs_check/one_${f}_s42__test_all19.json $RR/$tag/probs_check/one_${f}_s42__test_all25_mask.json \
                 $RR/$tag/probs_check/full_${f}_s42__test_all19.json $RR/$tag/probs_check/full_${f}_s42__test_all25_mask.json; do
            [ -e $x ] && left+=($x)
        done
        for t in test_all19 test_all25; do  # the answers: T's written again (moved aside), SR's kept
            if [ $f = T ]; then [ -e $RR/$tag/T_s42__$t.json ] && left+=($RR/$tag/T_s42__$t.json)
            else [ -e $RR/$tag/SR_s42__$t.json ] && [ -e $RR/$tag/SR_s42__$t.json.meta ] || die "pilot-rescore: form SR's answers $RR/$tag/SR_s42__$t.json (and .meta) must stay in place"; fi
        done
    done; done
    [ ${#left[@]} = 0 ] || die "pilot-rescore: ${#left[@]} T or SR file(s) of the first scoring are still in place (move them aside first), e.g. ${left[0]}"
    ARR=("l3i train T_SR 0:30:00" "q7i train T_SR 0:30:00" "o7i train T_SR 0:30:00" "mn train T_SR 0:40:00")
else
    for f in SR L T W; do  # the registered part order, each step across all four models
        cut_of $f && { echo "cut: $f seed $SEED (run log)"; continue; }
        [ -n "${PART:-}" ] && [[ " $PART " != *" $f "* ]] && continue
        for tag in l3i q7i o7i mn; do
            if [ $f = L ] && [[ $tag =~ ^(l3i|q7i)$ ]]; then [ -f $CONTF ] && grep -qx $tag $CONTF || continue; fi
            lim=$(awk -v s=$STAGE -v t=$tag -v f=$f '$1 == s && $2 == t && $3 == f {print $4}' $LOGS/limits_rv38.tsv 2>/dev/null)
            [ -n "$lim" ] && [ $(echo "$lim" | wc -l) = 1 ] || die "no single restated limit for $STAGE $tag $f in $LOGS/limits_rv38.tsv"
            ARR+=("$tag train $f $lim")
        done
    done
fi
hrs() { $ANPY -c "h, m, s = map(int, '$1'.split(':')); print(h + m / 60 + s / 3600)"; }
TOT=0
for a in "${ARR[@]}"; do
    read -r tag task forms lim <<< "$a"; n=$(echo ${forms//_/ } | wc -w)
    TOT=$($ANPY -c "print($TOT + $n * $(hrs $lim))")
done
echo "== $STAGE: ${#ARR[@]} arrays, $TOT GPU-hours held at full limits"
$ANPY -B code/rv38/budget_rv38.py --stage ${STAGE%-rescore} --new-hours $TOT || die "the GPU-hour guard refuses $STAGE ($TOT GPU-hours)"
for a in "${ARR[@]}"; do
    read -r tag task forms lim <<< "$a"; fl=${forms//_/ }; n=$(echo $fl | wc -w)
    JST=$STAGE; [ $STAGE = pilot-rescore ] && JST=pilot  # the rescore runs as the pilot stage in the job (same limits, same tree)
    CMD=(sbatch --parsable -J pr-rv38-$JST -p compsci-gpu --gres=gpu:a5000:1 -t $lim --array=0-$((n - 1))
         --export=NONE,TAG=$tag,FORMS="$fl",SEEDS=$SEED,STAGE=$JST,EXPECT_GPU=a5000,TASK=$task $JOB)
    if [ -n "${DRY:-}" ]; then echo "DRY: ${CMD[*]}"; continue; fi
    id=$("${CMD[@]}") || die "sbatch failed for $a"
    sleep 1
    got=$(squeue -h -r -j $id -o %l | sort -u)
    $ANPY -c "
import sys
def h(x):
    p = [int(v) for v in x.split(':')]
    p = [0] * (3 - len(p)) + p
    return p[0] + p[1] / 60 + p[2] / 3600
sys.exit(0 if '$got' and all(abs(h(g) - h('$lim')) < 1e-6 for g in '$got'.split()) else 1)" || { echo "TIME LIMIT MISMATCH: asked $lim, squeue shows $got; cancelling $id"; scancel $id; exit 1; }
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(TZ=America/New_York date '+%F %T')" $id $tag $STAGE $task "$fl" $lim >> $JOBS
    echo "submitted $id ($tag $task [$fl] $STAGE, a5000, limit $got)"
done
echo "SUBMIT $STAGE DONE"
