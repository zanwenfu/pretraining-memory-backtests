#!/bin/bash
# Round rv46's only way to submit GPU jobs (notes/predictions_rv46_skill_forecaster.md: Pilot, Batches, Budget). Built from
# rerun/rv38/submit_rv38_a2.sh (md5 ed07062ef7f215b83d1d53a6fc58fd7a): one job per task (no arrays), the stages below, the guard
# code/rv46/budget_rv46.py (cap 20; football 80; fin-rv47- jobs never counted), the pins code/rv46/PINNED_MD5_rv46.txt.
# Run on the cluster login node from the workspace, with bash:
#   bash code/rv46/submit_rv46.sh pilot        7 jobs: 4 training tasks (l3i 0:50:00, mn 1:00:00, q7i and o7i 0:45:00), 2 scorer
#                                              anchors (l3i 0:25:00, mn 0:30:00), 1 training anchor (l3i 0:25:00)
#   bash code/rv46/submit_rv46.sh copy-pilot   before batch 1: the pilot's 4 seed-42 adapters into runs_rv46, md5 compared and logged
#   bash code/rv46/submit_rv46.sh b1|b2|b3     one batch (seed 42, 43, 44), one job per model, limits from logs/rv46/limits_rv46.tsv
#   bash code/rv46/submit_rv46.sh noline       after batch 3, only if released: l3i and mn seed 42 on rv38's 2025-26 files (no line)
#   bash code/rv46/submit_rv46.sh retry STAGE TAG TASK   the one retry of one task that started once and did not finish (draft 2,
#                                              second review B2): at its original limit, or at the one line of logs/rv46/retry_rv46.tsv
#                                              for it (checked by the guard); a second retry is refused; the job keeps finished outputs
# Every submission: the pinned files checked (md5sum -c), the guard's self-test, the stage gate (the stage before was read, released and
# backed up: a line in logs/rv46/released_rv46.txt and in logs/rv46/backups_rv46.tsv), cut tasks left out (logs/rv46/cut_rv46.txt),
# the guard on the stage's full limits, each limit read back from squeue (cancelled on a mismatch), one line per job in jobs_rv46.tsv.
# A stage is submitted once; a retry is one task, submitted by hand under the retry rule (the registration's command, logged).
#   DRY=1       print every sbatch command and the guard's verdict; submit nothing (the free dry run)
#   DRY_W=D     (with DRY=1 only) the workspace (a stand-in tree on the laptop or the dry-run folder)
#   DRY_PY=P    (with DRY=1 only) the Python that runs the guard and the md5 tool (the laptop has no anvenv)
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
die() { echo "REFUSED: $*"; exit 1; }
if [ -n "${DRY_W:-}" ]; then [ -n "${DRY:-}" ] || die "DRY_W only with DRY=1"; W=$DRY_W; fi
cd "$W" || exit 2
ANPY=$W/anvenv/bin/python
if [ -n "${DRY_PY:-}" ]; then [ -n "${DRY:-}" ] || die "DRY_PY only with DRY=1"; ANPY=$DRY_PY; fi
STAGE=${1:?stage}
LOGS=logs/rv46; mkdir -p $LOGS
JOBS=$LOGS/jobs_rv46.tsv
JOB=code/rv46/rv46_job.sbatch
PINS=code/rv46/PINNED_MD5_rv46.txt
GUARD=code/rv46/budget_rv46.py
[ -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}" ] || die "a token is set in this shell"
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
[ -f $PINS ] || die "no $PINS"
md5sum -c --quiet $PINS || die "a pinned file differs from $PINS"
for f in $JOB $GUARD code/rv46/read_rv46.py; do grep -q "  $f\$" $PINS || die "$f is not pinned in $PINS"; done
echo "job script $(md5sum < $JOB | cut -c1-32); pins $(md5sum < $PINS | cut -c1-32); guard $(md5sum < $GUARD | cut -c1-32); shared $(md5sum < code/budget_dec7.py | cut -c1-32)"
$ANPY -B $GUARD --self-test > /dev/null || die "the guard's self-test failed"
echo "guard self-test passed"

if [ "$STAGE" = copy-pilot ]; then
    [ -z "${DRY:-}" ] || die "copy-pilot has no dry mode (it copies)"
    grep -qx "b1" $LOGS/released_rv46.txt 2>/dev/null || die "batch 1 is not released (no line 'b1' in $LOGS/released_rv46.txt)"
    n=0
    for tag in l3i mn q7i o7i; do
        d=runs_rv46_pilot/$tag/SR_s42; dst=runs_rv46/$tag/SR_s42
        [ -f $d/adapter_model.safetensors ] || die "no pilot adapter in $d"
        [ -e $dst ] && die "$dst exists; nothing copied over it"
        mkdir -p runs_rv46/$tag && cp -rp $d $dst
        a=$(cd $d && find . -type f | sort | xargs md5sum | md5sum | cut -c1-32); b=$(cd $dst && find . -type f | sort | xargs md5sum | md5sum | cut -c1-32)
        [ "$a" = "$b" ] || die "copy of $d differs"
        printf '%s\t%s\t%s\t%s\n' "$(TZ=America/New_York date '+%F %T')" $d $dst "$(md5sum < $dst/adapter_model.safetensors | cut -c1-32)" >> $LOGS/pilot_adapters_copied_rv46.tsv
        n=$((n + 1))
    done
    echo "COPIED $n pilot adapters into runs_rv46 (md5 in $LOGS/pilot_adapters_copied_rv46.tsv)"; exit 0
fi

if [ "$STAGE" = retry ]; then
    RS=${2:?stage}; RT=${3:?tag}; RK=${4:?task}
    line=$(awk -F'\t' -v s=$RS -v t=$RT -v k=$RK '$4 == s && $3 == t && $5 == k && $7 != "retry"' $JOBS 2>/dev/null)
    [ -n "$line" ] && [ "$(echo "$line" | wc -l | tr -d ' ')" = 1 ] || die "$RS $RT $RK was not submitted exactly once (see $JOBS)"
    awk -F'\t' -v s=$RS -v t=$RT -v k=$RK '$4 == s && $3 == t && $5 == k && $7 == "retry"' $JOBS | grep -q . \
        && die "$RS $RT $RK was retried once already; a second retry is refused (the task is missing)"
    case $RS in pilot) RR=results_rv46_pilot ;; *) RR=results_rv46 ;; esac
    case $RS in pilot|b1|noline) SD=42 ;; b2) SD=43 ;; b3) SD=44 ;; *) die "stage $RS" ;; esac
    [ -e $RR/$RT/.done_${RK}_s$SD ] && die "$RS $RT $RK finished ($RR/$RT/.done_${RK}_s$SD); there is nothing to retry"
    [ -f $RR/$RT/.attempts_${RK}_s$SD ] && [ "$(wc -l < $RR/$RT/.attempts_${RK}_s$SD | tr -d ' ')" = 1 ] || die "$RS $RT $RK has not started exactly once"
    lim=$(echo "$line" | cut -f6)
    h=$($ANPY -B $GUARD --check-retry $LOGS/retry_rv46.tsv $RS $RT $RK) || die "the retry file is refused: $h"
    [ "$h" != none ] && lim=$(awk -v s=$RS -v t=$RT -v k=$RK '$1 == s && $2 == t && $3 == k {print $4}' $LOGS/retry_rv46.tsv)
    H=$($ANPY -c "h, m, s = map(int, '$lim'.split(':')); print(h + m / 60 + s / 3600)")
    $ANPY -B $GUARD --new-hours $H || die "the GPU-hour guard refuses the retry ($H GPU-hours)"
    name=pr-rv46-$RS-$RT; [ $RK = scoreanchor ] || [ $RK = trainanchor ] && name=$name-$RK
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
case $STAGE in pilot) PREV= ;; b1) PREV=pilot ;; b2) PREV=b1 ;; b3) PREV=b2 ;; noline) PREV=b3 ;; *) die "stage $STAGE" ;; esac
if [ -n "$PREV" ]; then  # the stage gate
    grep -qx "$STAGE" $LOGS/released_rv46.txt 2>/dev/null || die "$STAGE is not released (no line '$STAGE' in $LOGS/released_rv46.txt)"
    awk -F'\t' -v p=$PREV '$2 == p' $LOGS/backups_rv46.tsv 2>/dev/null | grep -q . || die "no backup of $PREV in $LOGS/backups_rv46.tsv"
fi
if [ "$STAGE" = b1 ]; then
    for tag in l3i mn q7i o7i; do [ -f runs_rv46/$tag/SR_s42/adapter_model.safetensors ] || die "batch 1 needs copy-pilot first (no runs_rv46/$tag/SR_s42)"; done
fi
if awk -F'\t' -v s=$STAGE '$4 == s' $JOBS 2>/dev/null | grep -q .; then
    die "$STAGE was already submitted (see $JOBS); a retry is a single task, submitted by hand under the retry rule"
fi
# the jobs: "tag task limit"
ARR=()
if [ $STAGE = pilot ]; then
    ARR=("l3i train 0:50:00" "mn train 1:00:00" "q7i train 0:45:00" "o7i train 0:45:00"
         "l3i scoreanchor 0:25:00" "mn scoreanchor 0:30:00" "l3i trainanchor 0:25:00")
else
    TAGS="l3i mn q7i o7i"; TASK=train
    [ $STAGE = noline ] && { TAGS="l3i mn"; TASK=noline; }
    for tag in $TAGS; do
        if [ -f $LOGS/cut_rv46.txt ] && grep -qx "$STAGE $tag" $LOGS/cut_rv46.txt; then echo "cut: $STAGE $tag (run log)"; continue; fi
        lim=$(awk -v s=$STAGE -v t=$tag '$1 == s && $2 == t {print $3}' $LOGS/limits_rv46.tsv 2>/dev/null)
        [ -n "$lim" ] && [ $(echo "$lim" | wc -l) = 1 ] || die "no single restated limit for $STAGE $tag in $LOGS/limits_rv46.tsv"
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
    name=pr-rv46-$STAGE-$tag; [ $task = scoreanchor ] || [ $task = trainanchor ] && name=$name-$task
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
