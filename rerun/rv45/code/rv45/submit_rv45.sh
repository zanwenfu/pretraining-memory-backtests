#!/bin/bash
# Round rv45 (notes/predictions_rv45_cpi_probe.md): submit one stage for one or more models, each its own job on its own RTX A5000,
# side by side. From the login node:  bash code/rv45/submit_rv45.sh STAGE TAG [TAG ...]     (STAGE pilot | b1 | b2)
# rv40's submit script with rv45's stages, cap and release rule. Every stage needs logs/rv45/stamp_rv45.txt (the coordinator writes the
# registration's md5 there after the OpenTimestamps stamp), so no GPU job can start before the stamp. Stage gates (registration, Stop
# rules):
#   b1: the model's pilot gate file logs/rv45/gates/pilot_<tag>.json says "PASS" (read on the laptop with the item table, then put
#       here), logs/rv45/backups_rv45.tsv holds a verified backup line labelled "pilot" written after the pilot job ended, and the
#       coordinator's release file logs/rv45/release_rv45.txt holds "release <re-priced round total>" with the total at or under 5.166,
#       or "release <total> football-confirmed reserved" with the total at or under 10 (the owner's confirmation to use football hours,
#       and the overflow above 5.166 already reserved in the football ledger; review major 6);
#   b2: the same for "b1" (gate and backup) and a NEW release file logs/rv45/release_b2_rv45.txt written from batch 1's measured use
#       (used + batch 2's expected), with the same rule (review major 6).
# Time limits (hh:mm:ss): pilots fixed (0:30:00 for the 7-8B models, 0:35:00 Nemo, 0:45:00 Small, 0:40:00 PIT); batches 1.3 x the
# pilot-based expected time plus a fixed 0:15:00 load allowance, rounded up to the minute (read_rv45.py limit). Before each sbatch,
# code/rv45/budget_rv45.py (its self-test first) must accept the job's full limit (cap 10, fin-rv45- jobs only). After each sbatch,
# squeue's limit must equal the one asked for. Node exclusions as in rv40 (fitz-01, fitz-20, fitz-31, fitz-32): a scheduling choice
# that changes no value.
#   DRY=1      print every sbatch command and the guard's verdict, submit nothing (STAMP_FILE, GATES_DIR, BACKUPS_FILE, PILOT_LOG_DIR
#              may point at test files in DRY runs only)
#   RETRY=1    the one registered retry after a technical failure (the job moves the old output aside)
#   PASSES=3   passes of 20 rows (after an out-of-memory at the memory check)
set -euo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W
ANPY=$W/anvenv/bin/python
STAGE=${1:?stage}; shift
case $STAGE in pilot|b1|b2) ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
mkdir -p logs/rv45/gates
STAMP=logs/rv45/stamp_rv45.txt; GATES=logs/rv45/gates; BACKUPS=logs/rv45/backups_rv45.tsv; JOBS=logs/rv45/jobs_rv45.tsv; PLOGS=logs/rv45
if [ -n "${DRY:-}" ]; then STAMP=${STAMP_FILE:-$STAMP}; GATES=${GATES_DIR:-$GATES}; BACKUPS=${BACKUPS_FILE:-$BACKUPS}; PLOGS=${PILOT_LOG_DIR:-$PLOGS}; fi
touch $JOBS
EXCL=compsci-cluster-fitz-01,compsci-cluster-fitz-20,compsci-cluster-fitz-31,compsci-cluster-fitz-32
[ -s "$STAMP" ] || { echo "REFUSED: no stamp record ($STAMP): the registration is not time-stamped"; exit 1; }
$ANPY code/rv45/budget_rv45.py --self-test >/dev/null || { echo "REFUSED: the guard's self-test fails"; exit 1; }
echo "guard md5 $(md5sum < code/rv45/budget_rv45.py | cut -c1-32); shared football guard md5 $(md5sum < code/budget_dec7.py | cut -c1-32) (read only)"

prev_of() { case $1 in b1) echo pilot ;; b2) echo b1 ;; *) echo "" ;; esac; }
job_end() {  # the end time (epoch) of the tag's last job of a stage, from sacct
    local id; id=$(awk -F'\t' -v t=$1 -v s=$2 '$2 == t && $3 == s {i = $1} END {print i}' $JOBS)
    [ -n "$id" ] || { echo 0; return; }
    if [ -n "${DRY:-}" ] && [ -n "${DRY_END:-}" ]; then echo $DRY_END; return; fi
    local e; e=$(sacct -n -X -j $id -o End%25 | head -1 | tr -d ' ')
    date -d "$e" +%s 2>/dev/null || echo 0
}
gate() {  # tag stage
    local p; p=$(prev_of $2)
    [ -z "$p" ] && return 0
    local g=$GATES/${p}_$1.json
    [ -f $g ] || { echo "  gate: $g missing"; return 1; }
    $ANPY -c "import json,sys; sys.exit(0 if json.load(open('$g'))['verdict'] == 'PASS' else 1)" || { echo "  gate: $g is not PASS"; return 1; }
    local end; end=$(job_end $1 $p)
    awk -F'\t' -v l=$p -v e=$end '$2 == l && $3 >= e && $4 == "VERIFIED" {ok = 1} END {exit ok ? 0 : 1}' $BACKUPS 2>/dev/null || {
        echo "  gate: no verified backup labelled $p after the $p job ended"; return 1; }
    # fresh read 3, minor 13b: P2 needs both vintages, so neither PIT vintage runs a batch unless both PIT pilot gates say PASS
    case $1 in f18|f24)
        for v in f18 f24; do
            $ANPY -c "import json,sys; sys.exit(0 if json.load(open('$GATES/pilot_$v.json'))['verdict'] == 'PASS' else 1)" 2>/dev/null || {
                echo "  gate: the PIT pair runs batches only when both pilot gates PASS ($GATES/pilot_$v.json is not PASS)"; return 1; }
        done ;;
    esac
    local f=logs/rv45/release_rv45.txt; [ -n "${DRY:-}" ] && f=${RELEASE_FILE:-$f}
    if [ $2 = b2 ]; then f=logs/rv45/release_b2_rv45.txt; [ -n "${DRY:-}" ] && f=${RELEASE_B2_FILE:-$f}; fi
    $ANPY -c "
import sys
w = open('$f').read().split()
ok = len(w) >= 2 and w[0] == 'release' and (float(w[1]) <= 5.166 or (w[2:4] == ['football-confirmed', 'reserved'] and float(w[1]) <= 10))
sys.exit(0 if ok else 1)" 2>/dev/null || { echo "  gate: the batches are not released ($f)"; return 1; }
    return 0
}
limit_of() {  # tag stage
    if [ $2 = pilot ]; then $ANPY code/rv45/read_rv45.py limit --tag $1 --stage $2; return; fi
    local log; log=$(ls -t $PLOGS/fin-rv45-pilot-$1-*.out 2>/dev/null | head -1)
    [ -n "$log" ] || { echo "no pilot log for $1" >&2; return 1; }
    $ANPY code/rv45/read_rv45.py limit --tag $1 --stage $2 --pilot-log $log --prompts data/prompts_rv45 | cut -d' ' -f1
}
REFUSED=(); TAGS=(); LIMS=(); HRS=()
# pass 1: the gates and every limit first, so the guard sees the whole call's limits before the first sbatch (fresh read 3, minor 13a:
# a refusal partway through a multi-model call would leave the models already submitted running)
for TAG in "$@"; do
    case $TAG in l3b|l31b|mi|mn|ms|q7b|o7b|f18|f24) ;; *) echo "unknown tag $TAG"; exit 2 ;; esac
    if ! gate $TAG $STAGE; then echo "REFUSED by the stage gate: $TAG $STAGE not submitted"; REFUSED+=($TAG); continue; fi
    T=$(limit_of $TAG $STAGE) || { echo "REFUSED: no limit for $TAG $STAGE"; REFUSED+=($TAG); continue; }
    TAGS+=($TAG); LIMS+=($T); HRS+=($($ANPY -c "h, m, s = map(int, '$T'.split(':')); print(h + m / 60 + s / 3600)"))
done
if [ ${#TAGS[@]} -gt 0 ]; then
    TOT=$($ANPY -c "import sys; print(sum(map(float, sys.argv[1:])))" "${HRS[@]}")
    if [ -n "${DRY:-}" ]; then
        echo "DRY: guard for the whole call (${#TAGS[@]} jobs, $TOT GPU-hours held): $ANPY code/rv45/budget_rv45.py --new-hours $TOT"
    else
        $ANPY code/rv45/budget_rv45.py --new-hours $TOT || { echo "REFUSED by the rv45 guard (cap 10): the call's $TOT GPU-hours do not fit; nothing submitted"; exit 1; }
    fi
fi
# pass 2: submit, each job again through the guard
for i in "${!TAGS[@]}"; do
    TAG=${TAGS[$i]}; T=${LIMS[$i]}; H=${HRS[$i]}
    echo "== $TAG $STAGE: RTX A5000, limit $T ($H GPU-hours held)"
    if [ -n "${DRY:-}" ]; then
        echo "DRY: guard: $ANPY code/rv45/budget_rv45.py --new-hours $H"
    else
        $ANPY code/rv45/budget_rv45.py --new-hours $H || { echo "REFUSED by the rv45 guard (cap 10): $TAG $STAGE not submitted"; exit 1; }
    fi
    CMD=(sbatch --parsable -J fin-rv45-$STAGE-$TAG -p compsci-gpu --gres=gpu:a5000:1 --exclude=$EXCL -c 4 --mem=48G -t $T
         --export=ALL,TAG=$TAG,STAGE=$STAGE${RETRY:+,RETRY=1}${PASSES:+,PASSES=$PASSES} code/rv45/rv45_job.sbatch)
    if [ -n "${DRY:-}" ]; then echo "DRY: ${CMD[*]}"; continue; fi
    id=$("${CMD[@]}")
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
    echo "SUBMITTED $id fin-rv45-$STAGE-$TAG limit $got"
done
[ ${#REFUSED[@]} = 0 ] || { echo "refused: ${REFUSED[*]}"; exit 1; }
