#!/bin/bash
# Round rv42's only way to submit a GPU job (notes/predictions_rv42_names_hidden.md, "Checks and stop rules" and "Price, cap and
# guard"). Run on the cluster's login node from the workspace: bash code/rv42/submit_rv42.sh STAGE [ARGS]
#   pilot              Part B P1 and P2, and Part C's pilot of every model not cut; needs logs/rv42/stamped_rv42.txt (the
#                      registration's md5 after its time stamp, written by the coordinator)
#   b1                 Part B batch 1: one task per version-1 adapter that passed its anchor (seeds 42-44, minus
#                      logs/rv42/excluded_rv42.txt lines "mni s<seed>"), after P1's PASS line, a verified backup labelled "pilot"
#                      and the release record "b1" in logs/rv42/released_rv42.txt. An adapter whose P1 anchor read fewer than 8 of 8
#                      enters only if its pinned retry (stage anchor) printed its PASS line (fresh read 3, M2); otherwise it is
#                      left out and named as excluded.
#   cfb TAG            Part C's fallback pilot of one model (the registered candidate-mass rule; fresh read 3, B1): only if that
#                      model's main pilot printed "WORDING SWITCH" and logs/rv42/wording_rv42.txt holds "<TAG> fallback <reason>";
#                      once per model (a second fallback pilot is refused); job name pr-rv42-cpilotfb-TAG, the pilot's limit
#   c                  Part C's batch, one task per model that is not cut, after a verified backup labelled "pilot" (and "pilotfb"
#                      if any fallback pilot ran) and the release record "c". A model enters only if its pilot of record (the
#                      fallback pilot if wording_rv42.txt names it, else the main pilot) printed its PASS line, or stopped only on
#                      the same-scoring gate (exit 9) with a "<TAG> plain <reason>" line in logs/rv42/plain_rv42.txt (the registered
#                      plain fallback), AND printed "WORDING PASS (<TAG>, wording <main|fb>)". A main pilot that asks for the switch
#                      without a fallback pilot is not submitted (run cfb first); a fallback pilot below the mass bar is "not
#                      measured" (registered) and is not submitted.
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
            if grep -qh "^REPRODUCE same raw output on [0-7] of 8 (anchor_s${s}__" $L/pr-rv42-bp1-*.out 2>/dev/null; then
                passed B anchor mni $s || { echo "B b1 s$s: its anchor failed and no pinned retry passed; excluded (registered; write \"mni s$s\" to excluded_rv42.txt)"; continue; }
            fi
            cut B b1 mni $s && continue
            lim=$(limit_of B b1 mni $s); [ -n "$lim" ] || die "no limit for B b1 s$s"
            JOBS+=("B b1 mni $s $lim pr-rv42-bb1-s$s")
        done ;;
    cfb)
        t=${2:-}; [[ " $C_TAGS " == *" $t "* ]] || die "cfb TAG (one of $C_TAGS)"
        cut C pilot $t - && die "C pilot $t is cut"
        [ -f $L/wording_rv42.txt ] && grep -q "^$t fallback .\+" $L/wording_rv42.txt || die "no line \"$t fallback <reason>\" in $L/wording_rv42.txt"
        grep -qh "^WORDING SWITCH ($t, wording main)" $L/pr-rv42-cpilot-$t-*.out 2>/dev/null || die "the main pilot of $t did not ask for the switch"
        ls $L/pr-rv42-cpilotfb-$t-*.out >/dev/null 2>&1 && die "the fallback pilot of $t has already run (registered: repeated once)"
        case $t in mn) lim=0:25:00 ;; ms) lim=0:35:00 ;; *) lim=0:20:00 ;; esac
        JOBS+=("C pilot $t - $lim pr-rv42-cpilotfb-$t") ;;
    c)
        backed pilot || die "no verified backup labelled pilot"; released c || die "no release record c"
        if ls $L/pr-rv42-cpilotfb-*.out >/dev/null 2>&1; then backed pilotfb || die "a fallback pilot ran: no verified backup labelled pilotfb"; fi
        for t in $C_TAGS; do
            cut C batch $t - && continue
            w=main; logs=$(ls $L/pr-rv42-cpilot-$t-*.out 2>/dev/null)
            if [ -f $L/wording_rv42.txt ] && grep -q "^$t fallback " $L/wording_rv42.txt; then w=fb; logs=$(ls $L/pr-rv42-cpilotfb-$t-*.out 2>/dev/null); fi
            [ -n "$logs" ] || { echo "C $t: no $w pilot log; not submitted"; continue; }
            if grep -qh "^RV42 DONE .* PART C TASK pilot TAG $t SEED -: PASS$" $logs; then :
            elif [ -f $L/plain_rv42.txt ] && grep -q "^$t plain .\+" $L/plain_rv42.txt && grep -qh "^RV42 FAILED: terminal gate (same scoring or batching), exit 9" $logs; then
                echo "C $t: the registered plain fallback (same-scoring gate failed; plain_rv42.txt)"
            else
                echo "C $t: no $w pilot PASS line (and no registered plain fallback); not submitted (registered: not measured unless the cause is fixed)"; continue
            fi
            if ! grep -qh "^WORDING PASS ($t, wording $w)" $logs; then
                [ $w = main ] && echo "C $t: the main pilot asks for the fallback wording; run stage cfb first; not submitted" \
                              || echo "C $t: the fallback pilot is below the mass bar too: not measured (registered); not submitted"
                continue
            fi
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
    *) die "STAGE $STAGE (pilot, cfb, b1, c, b2, anchor)" ;;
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
