#!/bin/bash
# Round rv48's only way to submit GPU jobs (notes/predictions_rv48_skill_2000.md: The gate, Batches, Price). A copy of
# rerun/rv46/submit_rv46.sh (md5 d4eeb660dd21ffecb51a96017385091d). Changed, and only this: the round's names (logs/rv48, code/rv48,
# results_rv48[_pilot], runs_rv48[_pilot], pr-rv48-); the guard code/rv48/budget_rv48.py (cap 18.3; football 80); the stages and tasks:
#   bash code/rv48/submit_rv48.sh pilot        the gate: 1 job, Mistral-Nemo train 2:17:00 (with ANCHOR=1 also its scorer anchor
#                                              0:30:00, only if the cluster's package versions differ from Dec 13's list)
#   bash code/rv48/submit_rv48.sh copy-pilot   before batch 1: the gate's seed-42 adapter into runs_rv48/mn, md5 compared and logged
#   bash code/rv48/submit_rv48.sh b1|b2|b3     one batch (seed 42, 43, 44): mn and q7i, limits from logs/rv48/limits_rv48.tsv
#                                              (Qwen2.5-7B trains its seed-42 adapter in batch 1; it has no gate task)
#   bash code/rv48/submit_rv48.sh retry STAGE TAG TASK   rv46's one retry of one task, unchanged
# Unchanged from rv46: the pins checked, the guard's self-test, the stage gate (released and backed up), cut tasks left out, the guard
# on the stage's full limits, each limit read back from squeue, one line per job in jobs_rv48.tsv, DRY=1, DRY_W, DRY_PY.
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
die() { echo "REFUSED: $*"; exit 1; }
if [ -n "${DRY_W:-}" ]; then [ -n "${DRY:-}" ] || die "DRY_W only with DRY=1"; W=$DRY_W; fi
cd "$W" || exit 2
ANPY=$W/anvenv/bin/python
if [ -n "${DRY_PY:-}" ]; then [ -n "${DRY:-}" ] || die "DRY_PY only with DRY=1"; ANPY=$DRY_PY; fi
STAGE=${1:?stage}
LOGS=logs/rv48; mkdir -p $LOGS
JOBS=$LOGS/jobs_rv48.tsv
JOB=code/rv48/rv48_job.sbatch
PINS=code/rv48/PINNED_MD5_rv48.txt
GUARD=code/rv48/budget_rv48.py
[ -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}" ] || die "a token is set in this shell"
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
[ -f $PINS ] || die "no $PINS"
md5sum -c --quiet $PINS || die "a pinned file differs from $PINS"
for f in $JOB $GUARD code/rv48/read_rv48.py code/rv48/budget_rv46.py; do grep -q "  $f\$" $PINS || die "$f is not pinned in $PINS"; done
echo "job script $(md5sum < $JOB | cut -c1-32); pins $(md5sum < $PINS | cut -c1-32); guard $(md5sum < $GUARD | cut -c1-32); shared $(md5sum < code/budget_dec7.py | cut -c1-32)"
$ANPY -B $GUARD --self-test > /dev/null || die "the guard's self-test failed"
echo "guard self-test passed"

if [ "$STAGE" = copy-pilot ]; then
    [ -z "${DRY:-}" ] || die "copy-pilot has no dry mode (it copies)"
    grep -qx "b1" $LOGS/released_rv48.txt 2>/dev/null || die "batch 1 is not released (no line 'b1' in $LOGS/released_rv48.txt)"
    n=0
    for tag in mn; do
        d=runs_rv48_pilot/$tag/SR_s42; dst=runs_rv48/$tag/SR_s42
        [ -f $d/adapter_model.safetensors ] || die "no pilot adapter in $d"
        [ -e $dst ] && die "$dst exists; nothing copied over it"
        mkdir -p runs_rv48/$tag && cp -rp $d $dst
        a=$(cd $d && find . -type f | sort | xargs md5sum | md5sum | cut -c1-32); b=$(cd $dst && find . -type f | sort | xargs md5sum | md5sum | cut -c1-32)
        [ "$a" = "$b" ] || die "copy of $d differs"
        printf '%s\t%s\t%s\t%s\n' "$(TZ=America/New_York date '+%F %T')" $d $dst "$(md5sum < $dst/adapter_model.safetensors | cut -c1-32)" >> $LOGS/pilot_adapters_copied_rv48.tsv
        n=$((n + 1))
    done
    echo "COPIED $n gate adapter into runs_rv48 (md5 in $LOGS/pilot_adapters_copied_rv48.tsv)"; exit 0
fi

if [ "$STAGE" = retry ]; then
    RS=${2:?stage}; RT=${3:?tag}; RK=${4:?task}
    line=$(awk -F'\t' -v s=$RS -v t=$RT -v k=$RK '$4 == s && $3 == t && $5 == k && $7 != "retry"' $JOBS 2>/dev/null)
    [ -n "$line" ] && [ "$(echo "$line" | wc -l | tr -d ' ')" = 1 ] || die "$RS $RT $RK was not submitted exactly once (see $JOBS)"
    awk -F'\t' -v s=$RS -v t=$RT -v k=$RK '$4 == s && $3 == t && $5 == k && $7 == "retry"' $JOBS | grep -q . \
        && die "$RS $RT $RK was retried once already; a second retry is refused (the task is missing)"
    case $RS in pilot) RR=results_rv48_pilot ;; *) RR=results_rv48 ;; esac
    case $RS in pilot|b1) SD=42 ;; b2) SD=43 ;; b3) SD=44 ;; *) die "stage $RS" ;; esac
    [ -e $RR/$RT/.done_${RK}_s$SD ] && die "$RS $RT $RK finished ($RR/$RT/.done_${RK}_s$SD); there is nothing to retry"
    [ -f $RR/$RT/.attempts_${RK}_s$SD ] && [ "$(wc -l < $RR/$RT/.attempts_${RK}_s$SD | tr -d ' ')" = 1 ] || die "$RS $RT $RK has not started exactly once"
    lim=$(echo "$line" | cut -f6)
    h=$($ANPY -B $GUARD --check-retry $LOGS/retry_rv48.tsv $RS $RT $RK) || die "the retry file is refused: $h"
    [ "$h" != none ] && lim=$(awk -v s=$RS -v t=$RT -v k=$RK '$1 == s && $2 == t && $3 == k {print $4}' $LOGS/retry_rv48.tsv)
    H=$($ANPY -c "h, m, s = map(int, '$lim'.split(':')); print(h + m / 60 + s / 3600)")
    $ANPY -B $GUARD --new-hours $H || die "the GPU-hour guard refuses the retry ($H GPU-hours)"
    name=pr-rv48-$RS-$RT; [ $RK = scoreanchor ] && name=$name-$RK
    CMD=(sbatch --parsable -J $name -p compsci-gpu --gres=gpu:a5000:1 -t $lim --export=NONE,TAG=$RT,STAGE=$RS,TASK=$RK,EXPECT_GPU=a5000 $JOB)
    if [ -n "${DRY:-}" ]; then echo "DRY: ${CMD[*]}"; echo "SUBMIT retry DONE (dry)"; exit 0; fi
    id=$("${CMD[@]}") || die "sbatch failed for the retry"
    sleep 1
    got=$(squeue -h -j $id -o %l | sort -u)
    $ANPY -c "
import sys
def h(x):
    p = [int(v) for v in x.split(':')]
    p = [0] * (3 - len(p)) + p
    return p[0] + p[1] / 60 + p[2] / 3600
sys.exit(0 if '$got' and all(abs(h(g) - h('$lim')) < 1e-6 for g in '$got'.split()) else 1)" || { echo "TIME LIMIT MISMATCH: asked $lim, squeue shows $got; cancelling $id"; scancel $id; exit 1; }
    printf '%s\t%s\t%s\t%s\t%s\t%s\tretry\n' "$(TZ=America/New_York date '+%F %T')" $id $RT $RS $RK $lim >> $JOBS
    echo "submitted the retry $id ($name, a5000, limit $got)"; exit 0
fi
case $STAGE in pilot) PREV= ;; b1) PREV=pilot ;; b2) PREV=b1 ;; b3) PREV=b2 ;; *) die "stage $STAGE" ;; esac
if [ -n "$PREV" ]; then  # the stage gate
    grep -qx "$STAGE" $LOGS/released_rv48.txt 2>/dev/null || die "$STAGE is not released (no line '$STAGE' in $LOGS/released_rv48.txt)"
    awk -F'\t' -v p=$PREV '$2 == p' $LOGS/backups_rv48.tsv 2>/dev/null | grep -q . || die "no backup of $PREV in $LOGS/backups_rv48.tsv"
fi
if [ "$STAGE" = b1 ]; then
    for tag in mn; do [ -f runs_rv48/$tag/SR_s42/adapter_model.safetensors ] || die "batch 1 needs copy-pilot first (no runs_rv48/$tag/SR_s42)"; done
fi
if awk -F'\t' -v s=$STAGE '$4 == s' $JOBS 2>/dev/null | grep -q .; then
    die "$STAGE was already submitted (see $JOBS); a retry is a single task, submitted by hand under the retry rule"
fi
# the jobs: "tag task limit"
ARR=()
if [ $STAGE = pilot ]; then
    ARR=("mn train 2:17:00")
    [ -n "${ANCHOR:-}" ] && ARR+=("mn scoreanchor 0:30:00")
else
    TAGS="mn q7i"; TASK=train
    for tag in $TAGS; do
        if [ -f $LOGS/cut_rv48.txt ] && grep -qx "$STAGE $tag" $LOGS/cut_rv48.txt; then echo "cut: $STAGE $tag (run log)"; continue; fi
        lim=$(awk -v s=$STAGE -v t=$tag '$1 == s && $2 == t {print $3}' $LOGS/limits_rv48.tsv 2>/dev/null)
        [ -n "$lim" ] && [ $(echo "$lim" | wc -l) = 1 ] || die "no single restated limit for $STAGE $tag in $LOGS/limits_rv48.tsv"
        ARR+=("$tag $TASK $lim")
    done
fi
TOT=$($ANPY -c "
import sys
t = 0.0
for x in sys.argv[1:]:
    h, m, s = map(int, x.split()[2].split(':')); t += h + m / 60 + s / 3600
print(round(t, 6))" "${ARR[@]}")
echo "== $STAGE: ${#ARR[@]} jobs, $TOT GPU-hours held at full limits"
$ANPY -B $GUARD --new-hours $TOT || die "the GPU-hour guard refuses $STAGE ($TOT GPU-hours)"
for a in "${ARR[@]}"; do
    read -r tag task lim <<< "$a"
    name=pr-rv48-$STAGE-$tag; [ $task = scoreanchor ] && name=$name-$task
    CMD=(sbatch --parsable -J $name -p compsci-gpu --gres=gpu:a5000:1 -t $lim --export=NONE,TAG=$tag,STAGE=$STAGE,TASK=$task,EXPECT_GPU=a5000 $JOB)
    if [ -n "${DRY:-}" ]; then echo "DRY: ${CMD[*]}"; continue; fi
    id=$("${CMD[@]}") || die "sbatch failed for $a"
    sleep 1
    got=$(squeue -h -j $id -o %l | sort -u)
    $ANPY -c "
import sys
def h(x):
    p = [int(v) for v in x.split(':')]
    p = [0] * (3 - len(p)) + p
    return p[0] + p[1] / 60 + p[2] / 3600
sys.exit(0 if '$got' and all(abs(h(g) - h('$lim')) < 1e-6 for g in '$got'.split()) else 1)" || { echo "TIME LIMIT MISMATCH: asked $lim, squeue shows $got; cancelling $id"; scancel $id; exit 1; }
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(TZ=America/New_York date '+%F %T')" $id $tag $STAGE $task $lim >> $JOBS
    echo "submitted $id ($name, a5000, limit $got)"
done
echo "SUBMIT $STAGE DONE"
