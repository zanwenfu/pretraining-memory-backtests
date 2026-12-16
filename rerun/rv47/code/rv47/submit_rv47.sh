#!/bin/bash
# Round rv47 (notes/predictions_rv47_cpi_forecaster.md): submit one stage for one or more models, each its own job on its own card,
# side by side. From the login node:  bash code/rv47/submit_rv47.sh STAGE TAG [TAG ...]     (STAGE pilot | b1 | b2 | b3)
# rv45's submit script with rv47's stages, cards, cap and release rule. Every stage needs logs/rv47/stamp_rv47.txt (the coordinator
# writes the registration's md5 there after the OpenTimestamps stamp), so no GPU job can start before the stamp. Stage gates:
#   b1: the model's pilot gate file logs/rv47/gates/pilot_<tag>.json says "PASS"; logs/rv47/backups_rv47.tsv holds a verified backup
#       labelled "pilot" written after the model's pilot job ended; logs/rv47/pilot_read_rv47.txt holds both lines "NO PILOT STOP" (the
#       truth-free stop) and "NO SKILL STOP" (review M5), written by the coordinator after the laptop read; and the release file
#       logs/rv47/release_rv47.txt holds "release <re-priced round total>" with the total at or under 13;
#   b2: the same with "b1" (gate, backup) and a NEW release file logs/rv47/release_b2_rv47.txt (used + b2 + b3 expected);
#   b3: the same with "b2" and logs/rv47/release_b3_rv47.txt (used + b3 expected). Mistral-Small's batch-3 job is refused while any
#       other fin-rv47-b3- job is pending or running (review section 5: it goes last, after the others release their held hours).
# A "<tag> <stage>" line in logs/rv47/cut_rv47.txt (the cut order applied by the release rule) refuses that job. A "<tag> <stage>" line
# in logs/rv47/dropped_rv47.txt (written by the coordinator after a second technical failure at b1, b2 or b3; review 2, M5) refuses
# that stage and lets the model's next seed go on the pilot's gate and backup (a second failure at the pilot leaves the model "not
# measured": no stage after it is submitted).
# Cards: --gres=gpu:a5000:1, Mistral-Small --gres=gpu:a6000:1 (review M4). Limits (hh:mm:ss only; review minor 1): pilots fixed
# (00:45:00 for the 7-8B models and PIT-4B, 01:00:00 Mistral-Nemo, 01:30:00 Mistral-Small); batches 1.3 x the pilot-based expected time
# + 00:15:00, rounded up to the minute (read_rv47.py limit), written to logs/rv47/limits_rv47.tsv, which the job reads. Before any sbatch,
# code/rv47/budget_rv47.py (its self-test first) must accept the whole call's limits, then each job's (cap 13, fin-rv47- jobs only).
# After each sbatch, squeue's limit must equal the one asked for. Node exclusions fitz-01, -20, -31, -32, -33, -34 (also in the job
# script): a scheduling choice that changes no value.
#   DRY=1      print every sbatch command and the guard's verdict, submit nothing (STAMP_FILE, GATES_DIR, BACKUPS_FILE, PILOT_LOG_DIR,
#              RELEASE_FILE, RELEASE_B2_FILE, RELEASE_B3_FILE, PILOT_READ_FILE, CUT_FILE, LIMITS_FILE, DRY_SQUEUE, DRY_END, RV47_W and
#              RV47_ANPY may point at test values in DRY runs only)
#   RETRY=1    the one registered retry after a technical failure (the job moves the old output aside)
#   MEM_FALLBACK=1  Mistral-Small's one registered retry after an out-of-memory at the card
set -euo pipefail
if [ -n "${DRY:-}" ]; then W=${RV47_W:-/usr/project/xtmp/zf93/parser-rescue-dec7}; else W=/usr/project/xtmp/zf93/parser-rescue-dec7; fi
cd $W
ANPY=$W/anvenv/bin/python; [ -n "${DRY:-}" ] && ANPY=${RV47_ANPY:-$ANPY}
STAGE=${1:?stage}; shift
case $STAGE in pilot|b1|b2|b3) ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
mkdir -p logs/rv47/gates
STAMP=logs/rv47/stamp_rv47.txt; GATES=logs/rv47/gates; BACKUPS=logs/rv47/backups_rv47.tsv; JOBS=logs/rv47/jobs_rv47.tsv; PLOGS=logs/rv47
PREAD=logs/rv47/pilot_read_rv47.txt; CUT=logs/rv47/cut_rv47.txt; LIMF=logs/rv47/limits_rv47.tsv; DROP=logs/rv47/dropped_rv47.txt
REL=logs/rv47/release_rv47.txt; REL2=logs/rv47/release_b2_rv47.txt; REL3=logs/rv47/release_b3_rv47.txt
if [ -n "${DRY:-}" ]; then
    STAMP=${STAMP_FILE:-$STAMP}; GATES=${GATES_DIR:-$GATES}; BACKUPS=${BACKUPS_FILE:-$BACKUPS}; PLOGS=${PILOT_LOG_DIR:-$PLOGS}
    PREAD=${PILOT_READ_FILE:-$PREAD}; CUT=${CUT_FILE:-$CUT}; LIMF=${LIMITS_FILE:-$LIMF}; JOBS=${JOBS_FILE:-$JOBS}; DROP=${DROPPED_FILE:-$DROP}
    REL=${RELEASE_FILE:-$REL}; REL2=${RELEASE_B2_FILE:-$REL2}; REL3=${RELEASE_B3_FILE:-$REL3}
fi
touch $JOBS
EXCL=compsci-cluster-fitz-01,compsci-cluster-fitz-20,compsci-cluster-fitz-31,compsci-cluster-fitz-32,compsci-cluster-fitz-33,compsci-cluster-fitz-34
[ -s "$STAMP" ] || { echo "REFUSED: no stamp record ($STAMP): the registration is not time-stamped"; exit 1; }
$ANPY code/rv47/budget_rv47.py --self-test >/dev/null || { echo "REFUSED: the guard's self-test fails"; exit 1; }
echo "guard md5 $(md5sum < code/rv47/budget_rv47.py | cut -c1-32)"

prev_of() { case $1 in b1) echo pilot ;; b2) echo b1 ;; b3) echo b2 ;; *) echo "" ;; esac; }
card_of() { [ $1 = ms ] && echo a6000 || echo a5000; }
job_end() {  # the end time (epoch) of the tag's last job of a stage, from sacct
    local id; id=$(awk -F'\t' -v t=$1 -v s=$2 '$2 == t && $3 == s {i = $1} END {print i}' $JOBS)
    [ -n "$id" ] || { echo 0; return; }
    if [ -n "${DRY:-}" ]; then echo ${DRY_END:-0}; return; fi
    local e; e=$(sacct -n -X -j $id -o End%25 | head -1 | tr -d ' ')
    date -d "$e" +%s 2>/dev/null || echo 0
}
others_b3() {  # pending or running fin-rv47-b3- jobs other than Mistral-Small's
    if [ -n "${DRY:-}" ]; then cat ${DRY_SQUEUE:-/dev/null}; return; fi
    squeue -u zf93 -h -o %j | grep '^fin-rv47-b3-' | grep -v '^fin-rv47-b3-ms$' || true
}
gate() {  # tag stage
    if [ -f $CUT ] && grep -qx "$1 $2" $CUT; then echo "  gate: $1 $2 is cut ($CUT)"; return 1; fi
    if [ -f $DROP ] && grep -qx "$1 $2" $DROP; then echo "  gate: $1 $2 was dropped after a second technical failure ($DROP)"; return 1; fi
    local p; p=$(prev_of $2)
    [ -z "$p" ] && return 0
    # a seed dropped after a second technical failure at b1 or b2 (review 2, M5: only that seed is lost) does not hold back the next
    # seed: the next stage then needs the model's pilot gate PASS and the pilot's verified backup instead
    if [ $p != pilot ] && [ -f $DROP ] && grep -qx "$1 $p" $DROP; then echo "  gate: $1 $p was dropped (second failure); checking the pilot instead"; p=pilot; fi
    local g=$GATES/${p}_$1.json
    [ -f $g ] || { echo "  gate: $g missing"; return 1; }
    $ANPY -c "import json,sys; sys.exit(0 if json.load(open('$g'))['verdict'] == 'PASS' else 1)" || { echo "  gate: $g is not PASS"; return 1; }
    local end; end=$(job_end $1 $p)
    awk -F'\t' -v l=$p -v e=$end '$2 == l && $3 >= e && $4 == "VERIFIED" {ok = 1} END {exit ok ? 0 : 1}' $BACKUPS 2>/dev/null || {
        echo "  gate: no verified backup labelled $p after the $p job ended"; return 1; }
    if [ $2 = b1 ]; then
        grep -qx "NO PILOT STOP" $PREAD 2>/dev/null && grep -qx "NO SKILL STOP" $PREAD 2>/dev/null || {
            echo "  gate: $PREAD lacks 'NO PILOT STOP' and 'NO SKILL STOP' (the pilot's two stop rules, read on the laptop)"; return 1; }
    fi
    local f; case $2 in b1) f=$REL ;; b2) f=$REL2 ;; b3) f=$REL3 ;; esac
    $ANPY -c "
import sys
w = open('$f').read().split()
sys.exit(0 if len(w) == 2 and w[0] == 'release' and float(w[1]) <= 13.0 else 1)" 2>/dev/null || { echo "  gate: the stage is not released ($f)"; return 1; }
    if [ $1 = ms ] && [ $2 = b3 ] && [ -n "$(others_b3)" ]; then
        echo "  gate: Mistral-Small's batch 3 goes last; other fin-rv47-b3- jobs are pending or running"; return 1
    fi
    return 0
}
limit_of() {  # tag stage
    if [ $2 = pilot ]; then $ANPY code/rv47/read_rv47.py limit --tag $1 --stage pilot; return; fi
    local log; log=$(ls -t $PLOGS/fin-rv47-pilot-$1-*.out 2>/dev/null | head -1)
    [ -n "$log" ] || { echo "no pilot log for $1" >&2; return 1; }
    $ANPY code/rv47/read_rv47.py limit --tag $1 --stage $2 --pilot-log $log --prompts data/prompts_rv47 | cut -d' ' -f1
}
REFUSED=""; TAGS=""; N=0
if [ $STAGE = b3 ] && [ $# -gt 1 ] && echo " $* " | grep -q " ms "; then
    echo "REFUSED: Mistral-Small's batch 3 is submitted alone, after the other batch-3 jobs have ended"; exit 1
fi
# pass 1: the gates and every limit first, so the guard sees the whole call's limits before the first sbatch
for TAG in "$@"; do
    case $TAG in l3b|l31b|mi|q7b|mn|ms|f24) ;; *) echo "unknown tag $TAG"; exit 2 ;; esac
    if ! gate $TAG $STAGE; then echo "REFUSED by the stage gate: $TAG $STAGE not submitted"; REFUSED="$REFUSED $TAG"; continue; fi
    T=$(limit_of $TAG $STAGE) || { echo "REFUSED: no limit for $TAG $STAGE"; REFUSED="$REFUSED $TAG"; continue; }
    echo "$T" | grep -qE '^[0-9]{2}:[0-9]{2}:[0-9]{2}$' || { echo "REFUSED: limit '$T' for $TAG is not hh:mm:ss"; REFUSED="$REFUSED $TAG"; continue; }
    TAGS="$TAGS $TAG:$T"; N=$((N + 1))
done
hrs() { $ANPY -c "h, m, s = map(int, '$1'.split(':')); print(h + m / 60 + s / 3600)"; }
if [ $N -gt 0 ]; then
    TOT=$($ANPY -c "import sys; print(sum(int(a) + int(b) / 60 + int(c) / 3600 for a, b, c in (x.split(':')[1:] for x in sys.argv[1:])))" $TAGS)
    if [ -n "${DRY:-}" ]; then
        echo "DRY: guard for the whole call ($N jobs, $TOT GPU-hours held): $ANPY code/rv47/budget_rv47.py --new-hours $TOT"
    else
        $ANPY code/rv47/budget_rv47.py --new-hours $TOT || { echo "REFUSED by the rv47 guard (cap 13): the call's $TOT GPU-hours do not fit; nothing submitted"; exit 1; }
    fi
fi
# pass 2: record the batch limits the job will read, then submit, each job again through the guard
for x in $TAGS; do
    TAG=${x%%:*}; T=${x#*:}; H=$(hrs $T); CARD=$(card_of $TAG)
    if [ $STAGE != pilot ]; then
        old=$(awk -v s=$STAGE -v t=$TAG '$1 == s && $2 == t {print $3}' $LIMF 2>/dev/null | tail -1)
        if [ -n "$old" ] && [ "$old" != "$T" ] && [ -z "${RETRY:-}" ]; then echo "REFUSED: $LIMF already holds $STAGE $TAG $old (not $T)"; exit 1; fi
        [ "$old" = "$T" ] || printf '%s\t%s\t%s\n' $STAGE $TAG $T >> $LIMF
    fi
    echo "== $TAG $STAGE: $CARD, limit $T ($H GPU-hours held)"
    if [ -n "${DRY:-}" ]; then
        echo "DRY: guard: $ANPY code/rv47/budget_rv47.py --new-hours $H"
    else
        $ANPY code/rv47/budget_rv47.py --new-hours $H || { echo "REFUSED by the rv47 guard (cap 13): $TAG $STAGE not submitted"; exit 1; }
    fi
    EXP="ALL,TAG=$TAG,STAGE=$STAGE"; [ -n "${RETRY:-}" ] && EXP="$EXP,RETRY=1"; [ -n "${MEM_FALLBACK:-}" ] && EXP="$EXP,MEM_FALLBACK=1"
    [ -n "${MEM_FALLBACK:-}" ] && { [ $TAG != ms ] || [ $STAGE = b1 ]; } && { echo "REFUSED: MEM_FALLBACK is Mistral-Small's retry after a training out-of-memory"; exit 1; }
    CMD="sbatch --parsable -J fin-rv47-$STAGE-$TAG -p compsci-gpu --gres=gpu:$CARD:1 --exclude=$EXCL -c 8 --mem=64G -t $T --export=$EXP code/rv47/rv47_job.sbatch"
    if [ -n "${DRY:-}" ]; then echo "DRY: $CMD"; continue; fi
    id=$($CMD)
    got=$(squeue -h -j $id -o %l)
    $ANPY -c "
import sys
def h(x):
    d = 0
    if '-' in x: d, x = x.split('-'); d = int(d)
    p = [int(v) for v in x.split(':')]
    while len(p) < 3: p.insert(0, 0)
    return d * 24 * 3600 + p[0] * 3600 + p[1] * 60 + p[2]
sys.exit(0 if h('$got') == h('$T') else 1)" || { echo "LIMIT MISMATCH: asked $T, squeue shows $got for job $id; cancel it"; exit 1; }
    printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$TAG" "$STAGE" "$T" "$(TZ=America/New_York date '+%F %T')" >> $JOBS
    echo "SUBMITTED $id fin-rv47-$STAGE-$TAG limit $got"
done
[ -z "$REFUSED" ] || { echo "refused:$REFUSED"; exit 1; }
