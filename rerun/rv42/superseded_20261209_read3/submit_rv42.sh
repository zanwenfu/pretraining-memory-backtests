#!/bin/bash
# Round rv42's only way to submit a GPU job (notes/predictions_rv42_names_hidden.md, "Checks and stop rules" and "Price, cap and
# guard"). Run on the cluster's login node from the workspace: bash code/rv42/submit_rv42.sh STAGE [ARGS]
#   pilot              Part B P1 and P2, and Part C's pilot of every model not cut; needs logs/rv42/stamped_rv42.txt (the
#                      registration's md5 after its time stamp, written by the coordinator)
#   b1                 Part B batch 1: one task per version-1 adapter that passed its anchor (seeds 42-44, minus
#                      logs/rv42/excluded_rv42.txt lines "mni s<seed>"), after P1's PASS line, a verified backup labelled "pilot"
#                      and the release record "b1" in logs/rv42/released_rv42.txt
#   c                  Part C's batch, one task per model that passed its pilot and is not cut, after the same three conditions
#                      (release record "c")
#   b2                 Part B batch 2 (version 2), after every batch-1 task's PASS line, P2's PASS line, a verified backup labelled
#                      "b1" and the release record "b2"
#   anchor SEED NODE   one anchor again on rv28's node (registration, Reproduction anchor), only if that adapter's anchor failed
# Every job: --export=NONE, -p compsci-gpu, one A5000, the registered limit (pilots fixed; batches from logs/rv42/limits_rv42.tsv),
# the four excluded nodes (in the job script), and a guard check (code/rv42/budget_rv42.py --new-hours with the stage's full limits)
# before anything is submitted; the limit is read back from squeue after each submission. Cut tasks (logs/rv42/cut_rv42.txt) are
# left out. DRY=1 prints every sbatch command and the guard's verdict and submits nothing.
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W || exit 2
die() { echo "SUBMIT RV42 REFUSED: $*"; exit 2; }
STAGE=${1:-}; JOB=code/rv42/rv42_job.sbatch; L=${SUBMIT_LOGS:-logs/rv42}  # SUBMIT_LOGS: the dry run only (with DRY=1)
source code/rv42/models_rv42.sh
[ -n "${SUBMIT_LOGS:-}" ] && [ -z "${DRY:-}" ] && die "SUBMIT_LOGS is for the dry run (DRY=1) only"
[ -f $L/stamped_rv42.txt ] || die "no $L/stamped_rv42.txt: the registration is not time-stamped"
secs() { local IFS=:; local p=($1); [ ${#p[@]} = 2 ] && p=(0 ${p[@]}); echo $(( 10#${p[0]} * 3600 + 10#${p[1]} * 60 + 10#${p[2]} )); }
cut() { [ -f $L/cut_rv42.txt ] && grep -qx "$1 $2 $3 $4" $L/cut_rv42.txt; }
passed() { grep -l "^RV42 DONE .* PART $1 TASK $2 TAG $3 SEED $4: PASS$" $L/pr-rv42-*.out 2>/dev/null | grep -q .; }
backed() { awk -F'\t' -v p=$1 '$2 == p' $L/backups_rv42.tsv 2>/dev/null | grep -q .; }
released() { [ -f $L/released_rv42.txt ] && grep -qx "$1" $L/released_rv42.txt; }
limit_of() {  # part task tag seed
    awk -v p=$1 -v t=$2 -v g=$3 -v s=$4 '$1 == p && $2 == t && $3 == g && $4 == s {print $5}' $L/limits_rv42.tsv 2>/dev/null | tail -1
}
JOBS=()   # "part task tag seed limit name [extra sbatch args]"
case $STAGE in
    pilot)
        JOBS+=("B p1 mni - 0:30:00 pr-rv42-bp1" "B p2 mni - 0:40:00 pr-rv42-bp2")
        for t in $C_TAGS; do
            cut C pilot $t - && continue
            case $t in mn) lim=0:25:00 ;; ms) lim=0:35:00 ;; *) lim=0:20:00 ;; esac
            JOBS+=("C pilot $t - $lim pr-rv42-cpilot-$t")
        done ;;
    b1)
        passed B p1 mni - || grep -lE "^RV42 FAILED: terminal gate \((reproduction s4[234](; )?)+\), exit 10" $L/pr-rv42-bp1-*.out >/dev/null 2>&1 \
            || die "no PASS line of P1, and P1 did not stop on reproduction alone"
        backed pilot || die "no verified backup labelled pilot"; released b1 || die "no release record b1"
        for s in 42 43 44; do
            [ -f $L/excluded_rv42.txt ] && grep -qx "mni s$s" $L/excluded_rv42.txt && continue
            cut B b1 mni $s && continue
            lim=$(limit_of B b1 mni $s); [ -n "$lim" ] || die "no limit for B b1 s$s"
            JOBS+=("B b1 mni $s $lim pr-rv42-bb1-s$s")
        done ;;
    c)
        backed pilot || die "no verified backup labelled pilot"; released c || die "no release record c"
        for t in $C_TAGS; do
            cut C batch $t - && continue
            passed C pilot $t - || { echo "C $t: no pilot PASS line; not submitted (registered: not measured unless the cause is fixed)"; continue; }
            lim=$(limit_of C batch $t -); [ -n "$lim" ] || die "no limit for C batch $t"
            JOBS+=("C batch $t - $lim pr-rv42-cbatch-$t")
        done ;;
    b2)
        passed B p2 mni - || die "no PASS line of P2"
        for s in 42 43 44; do
            [ -f $L/excluded_rv42.txt ] && grep -qx "mni s$s" $L/excluded_rv42.txt && continue
            passed B b1 mni $s || die "batch 1 seed $s has no PASS line"
        done
        backed b1 || die "no verified backup labelled b1"; released b2 || die "no release record b2"
        for s in 42 43 44; do
            cut B b2 mni $s && continue
            lim=$(limit_of B b2 mni $s); [ -n "$lim" ] || die "no limit for B b2 s$s"
            JOBS+=("B b2 mni $s $lim pr-rv42-bb2-s$s")
        done ;;
    anchor)
        s=${2:-}; node=${3:-}; [[ $s =~ ^4[234]$ ]] && [[ $node =~ ^compsci-cluster-fitz-[0-9]+$ ]] || die "anchor SEED NODE"
        case $node in compsci-cluster-fitz-01|compsci-cluster-fitz-20|compsci-cluster-fitz-31|compsci-cluster-fitz-32) die "$node is excluded" ;; esac
        grep -q "^REPRODUCE same raw output on [0-7] of 8 (anchor_s${s}__" $L/pr-rv42-bp1-*.out 2>/dev/null || die "seed $s's anchor did not fail; no retry"
        JOBS+=("B anchor mni $s 0:20:00 pr-rv42-banchor-s$s --nodelist=$node") ;;
    *) die "STAGE $STAGE (pilot, b1, c, b2, anchor)" ;;
esac
[ ${#JOBS[@]} -gt 0 ] || die "nothing to submit"
H=0
for j in "${JOBS[@]}"; do read -r p t g s lim n x <<< "$j"; H=$(awk -v h=$H -v s=$(secs $lim) 'BEGIN {printf "%.6f", h + s / 3600}'); done
echo "stage $STAGE: ${#JOBS[@]} jobs, ${H} GPU-hours at full limits"
anvenv/bin/python -B code/rv42/budget_rv42.py --new-hours $H || die "the guard refuses ${H} GPU-hours"
for j in "${JOBS[@]}"; do
    read -r p t g s lim n x <<< "$j"
    EXP="NONE,PART=$p,TASK=$t,TAG=$g,EXPECT_GPU=a5000"; [ "$s" != - ] && EXP="$EXP,SEED=$s"
    CMD=(sbatch --parsable -J $n -p compsci-gpu --gres=gpu:a5000:1 -t $lim ${x:-} --export=$EXP $JOB)
    if [ -n "${DRY:-}" ]; then echo "DRY: ${CMD[*]}"; continue; fi
    id=$("${CMD[@]}") || die "sbatch failed for $n"
    got=$(squeue -h -j $id -o %l | sort -u)
    [ $(secs $got) = $(secs $lim) ] || echo "WARNING: $n ($id) has limit $got, not $lim"
    echo "submitted $n as $id (limit $got)"
done
