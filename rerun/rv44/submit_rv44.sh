#!/bin/bash
# Round rv44's only way to submit a GPU job (notes/predictions_rv44_reidentify.md, "Checks and stop rules" and "Price, cap and guard").
# Run on the cluster's login node: bash code/rv44/submit_rv44.sh STAGE [TAG]. A trimmed copy of submit_rv42.sh's Part C stages.
#   pilot      the main-wording pilot of every model not cut; needs logs/rv44/stamped_rv44.txt (the registration's md5 after its stamp)
#   cfb TAG    the fallback pilot of one COUNTED model (l31b, l3b, mn), only if its main pilot printed "WORDING SWITCH" and
#              logs/rv44/wording_rv44.txt holds "<TAG> fallback <reason>"; once per model; job pr-rv44-cpilotfb-TAG, the pilot's limit
#   c          the batch, one task per model not cut, after a verified backup labelled "pilot" (and "pilotfb" if a fallback pilot ran)
#              and the release record "c" in logs/rv44/released_rv44.txt. A model enters only if its pilot of record (the fallback pilot
#              if wording_rv44.txt names it, else the main pilot) printed its PASS line AND "WORDING PASS (<TAG>, wording <main|fb>)",
#              and its main pilot printed "POOL ENTRY yes" (the positive control; a model below it is not measured, so not run).
# Every job: --export=NONE, -p compsci-gpu, one A5000, the registered limit (pilots fixed; batches from logs/rv44/limits_rv44.tsv),
# the four excluded nodes (in the job script), and the guard (code/rv44/budget_rv44.py --new-hours with the stage's full limits) before
# anything is submitted; the limit is read back from squeue after each submission. DRY=1 prints the sbatch commands and the guard's
# verdict and submits nothing.
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W || exit 2
die() { echo "SUBMIT RV44 REFUSED: $*"; exit 2; }
STAGE=${1:-}; JOB=code/rv44/rv44_job.sbatch; L=${SUBMIT_LOGS:-logs/rv44}  # SUBMIT_LOGS: the dry run only (with DRY=1)
source code/rv44/models_rv44.sh
[ -n "${SUBMIT_LOGS:-}" ] && [ -z "${DRY:-}" ] && die "SUBMIT_LOGS is for the dry run (DRY=1) only"
[ -f $L/stamped_rv44.txt ] || die "no $L/stamped_rv44.txt: the registration is not time-stamped"
secs() { local IFS=:; local p=($1); [ ${#p[@]} = 2 ] && p=(0 ${p[@]}); echo $(( 10#${p[0]} * 3600 + 10#${p[1]} * 60 + 10#${p[2]} )); }
cut() { [ -f $L/cut_rv44.txt ] && grep -qx "$1 $2" $L/cut_rv44.txt; }
backed() { awk -F'\t' -v p=$1 '$2 == p' $L/backups_rv44.tsv 2>/dev/null | grep -q .; }
released() { [ -f $L/released_rv44.txt ] && grep -qx "$1" $L/released_rv44.txt; }
plim() { [ $1 = mn ] && echo 0:20:00 || echo 0:15:00; }
JOBS=()   # "task tag limit name"
case $STAGE in
    pilot)
        for t in $C_TAGS; do cut pilot $t && continue; JOBS+=("pilot $t $(plim $t) pr-rv44-cpilot-$t"); done ;;
    cfb)
        t=${2:-}; [[ " $COUNTED " == *" $t "* ]] || die "cfb TAG (a counted model: $COUNTED)"
        [ -f $L/wording_rv44.txt ] && grep -q "^$t fallback .\+" $L/wording_rv44.txt || die "no line \"$t fallback <reason>\" in $L/wording_rv44.txt"
        grep -qh "^WORDING SWITCH ($t, wording main)" $L/pr-rv44-cpilot-$t-*.out 2>/dev/null || die "the main pilot of $t did not ask for the switch"
        ls $L/pr-rv44-cpilotfb-$t-*.out >/dev/null 2>&1 && die "the fallback pilot of $t has already run (registered: once)"
        JOBS+=("pilot $t $(plim $t) pr-rv44-cpilotfb-$t") ;;
    c)
        backed pilot || die "no verified backup labelled pilot"; released c || die "no release record c"
        if ls $L/pr-rv44-cpilotfb-*.out >/dev/null 2>&1; then backed pilotfb || die "a fallback pilot ran: no verified backup labelled pilotfb"; fi
        for t in $C_TAGS; do
            cut batch $t && continue
            w=main; logs=$(ls $L/pr-rv44-cpilot-$t-*.out 2>/dev/null)
            if [ -f $L/wording_rv44.txt ] && grep -q "^$t fallback " $L/wording_rv44.txt; then w=fb; logs=$(ls $L/pr-rv44-cpilotfb-$t-*.out 2>/dev/null); fi
            [ -n "$logs" ] || { echo "C $t: no $w pilot log; not submitted"; continue; }
            grep -qh "POOL ENTRY yes" $L/pr-rv44-cpilot-$t-*.out 2>/dev/null || { echo "C $t: the positive control is below 20 of 40 (or not read): not measured (registered); not submitted"; continue; }
            grep -qh "^RV44 DONE .* TASK pilot TAG $t WORDING $w: PASS$" $logs || { echo "C $t: no $w pilot PASS line; not submitted (not measured)"; continue; }
            if ! grep -qh "^WORDING PASS ($t, wording $w)" $logs; then
                if [ $w = main ] && [[ " $COUNTED " == *" $t "* ]]; then echo "C $t: the main pilot asks for the fallback wording; run stage cfb first; not submitted"
                else echo "C $t: below the mass bar in its last wording: not measured (registered); not submitted"; fi
                continue
            fi
            lim=$(awk -v g=$t '$1 == "batch" && $2 == g {print $3}' $L/limits_rv44.tsv 2>/dev/null | tail -1); [ -n "$lim" ] || die "no limit for batch $t"
            JOBS+=("batch $t $lim pr-rv44-cbatch-$t")
        done ;;
    *) die "STAGE $STAGE (pilot, cfb, c)" ;;
esac
[ ${#JOBS[@]} -gt 0 ] || die "nothing to submit"
H=0
for j in "${JOBS[@]}"; do read -r t g lim n <<< "$j"; H=$(awk -v h=$H -v s=$(secs $lim) 'BEGIN {printf "%.6f", h + s / 3600}'); done
echo "stage $STAGE: ${#JOBS[@]} jobs, ${H} GPU-hours at full limits"
anvenv/bin/python -B code/rv44/budget_rv44.py --new-hours $H || die "the guard refuses ${H} GPU-hours"
for j in "${JOBS[@]}"; do
    read -r t g lim n <<< "$j"
    CMD=(sbatch --parsable -J $n -p compsci-gpu --gres=gpu:a5000:1 -t $lim --export=NONE,TASK=$t,TAG=$g,EXPECT_GPU=a5000 $JOB)
    if [ -n "${DRY:-}" ]; then echo "DRY: ${CMD[*]}"; continue; fi
    id=$("${CMD[@]}") || die "sbatch failed for $n"
    got=$(squeue -h -j $id -o %l | sort -u)
    [ $(secs $got) = $(secs $lim) ] || echo "WARNING: $n ($id) has limit $got, not $lim"
    echo "submitted $n as $id (limit $got)"
done
