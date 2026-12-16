#!/bin/bash
# Round rv39: the only way to submit rv39_job_a1.sbatch (notes/predictions_rv39_pit_remedy.md, Gates and The limit; amendment 1,
# notes/amendment_rv39_g0_fix_dec8.md: this is submit_rv39.sh 5b7dcbd89e1eb3326e40817124c22cab with the job script rv39_job_a1.sbatch
# in place of the original one, nothing else changed). On the cluster:
#   bash rv39/code/submit_rv39_a1.sh STAGE "TASKS" hh:mm:ss [PRICE_HOURS_PER_TASK]
# STAGE g0 g1 repro b1 b2 g3 b3; TASKS the array indices (for example "0 1 2"): g0 0-2, g1 0-1, repro 0, b1 0-1 (one per vintage),
# b2 0-5 (per vintage three groups: tasks 0-1 and 3-4 train three adapters, 2 and 5 train two), g3 0-1, b3 0-1. G0, G1, the
# reproduction and G3 take their registered limits only (0:50:00 base / 0:30:00 FT at G0; 0:40:00 at G1; 0:15:00 reproduction;
# 0:30:00 at G3). Batches need the measured price per task (budget_rv39.py --price-from-logs) and a limit of at most 1.5 times it.
# Every job runs on an A5000. Before submitting: the md5 of the job script, the shared guard and rv39's guard wrapper are checked;
# the guard (budget_rv39.py, revision 4) must fit every task's full limit under this round's cap for the stage (10 before batch 3,
# 12.5 for g3 and b3 with the owner's yes) and the 80 in all; afterwards, the limit squeue shows is checked. G3 and batch 3 also need
# the owner's yes recorded before batch 1, G0 passed and batches 1-2 without an integrity failure; batch 3 also G3 passed
# (budget_rv39.py --b3-ready). Every value reaches the job through --export=NONE.
# Registered fallbacks, logged in the job: FB_NOQUANT=1 (no 4-bit), FB_NOCKPT=1 (no checkpointing), DROP25=1 (batches without the
# other 180 of 2025-26), FB_GRID1=1 (probe grids one row at a time, after a T6 failure), FB_TRAIN1=1 (trainings one after another,
# after a shared training ran out of GPU memory), each given in the caller's environment. STUB=<scenario>: the same submission as a
# CPU job, named pr-rv39stub-. SUBMIT_DRY=1 (the dry run only): every check runs, then the sbatch command is printed instead of
# submitted; only then may DRY_LEDGER and DRY_CHECKS name a test ledger and checks folder.
set -euo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7; cd $W
[ $# -ge 3 ] || { echo "usage: submit_rv39_a1.sh STAGE TASKS hh:mm:ss [PRICE]"; exit 1; }
STAGE=$1; TASKS=$2; T=$3; PRICE=${4:-}
[[ $T =~ ^[0-9]{2}:[0-5][0-9]:[0-5][0-9]$ ]] || { echo "time limit $T: write hh:mm:ss"; exit 1; }
sec() { echo $1 | awk -F: '{print $1 * 3600 + $2 * 60 + $3}'; }
# the files this submission relies on (minor 10; md5 filled at the free dry run)
declare -A SMD5=([rv39/code/rv39_job_a1.sbatch]=JOB_A1_MD5 [code/budget_dec7.py]=d47a47cc5426f024797e85148a68f34f
                 [rv39/code/budget_rv39.py]=de634b1a2c9429bdf00561b55c2349f1)
for f in "${!SMD5[@]}"; do [ "$(md5sum < $W/$f | cut -c1-32)" = "${SMD5[$f]}" ] || { echo "REFUSED: $f is not the registered file"; exit 1; }; done
LEDGER=$W/budget_dec7_ledger.json; CHECKS=$W/rv39/results/checks
if [ -n "${DRY_LEDGER:-}${DRY_CHECKS:-}" ]; then
    [ -n "${SUBMIT_DRY:-}" ] || { echo "REFUSED: DRY_LEDGER and DRY_CHECKS are for SUBMIT_DRY=1 only"; exit 1; }
    LEDGER=${DRY_LEDGER:-$LEDGER}; CHECKS=${DRY_CHECKS:-$CHECKS}
fi
for x in $TASKS; do [[ $x =~ ^[0-9]+$ ]] || { echo "task $x"; exit 1; }; done
case $STAGE in
    g0) for x in $TASKS; do want=00:50:00; [ $x = 2 ] && want=00:30:00; [ $x -le 2 ] && [ "$T" = $want ] || { echo "G0 task $x takes $want"; exit 1; }; done ;;
    g1) for x in $TASKS; do [ $x -le 1 ] && [ "$T" = 00:40:00 ] || { echo "G1 takes tasks 0-1 at 00:40:00"; exit 1; }; done ;;
    repro) [ "$TASKS" = 0 ] && [ "$T" = 00:15:00 ] || { echo "the reproduction is task 0 at 00:15:00"; exit 1; } ;;
    g3) for x in $TASKS; do [ $x -le 1 ] && [ "$T" = 00:30:00 ] || { echo "G3 takes tasks 0-1 at 00:30:00"; exit 1; }; done ;;
    b1|b2|b3)
        [ -n "$PRICE" ] || { echo "batches need the measured price per task (hours)"; exit 1; }
        awk -v t=$(sec $T) -v p=$PRICE 'BEGIN { exit !(t <= 1.5 * p * 3600 + 1e-6) }' || { echo "limit $T is over 1.5 x the price $PRICE h"; exit 1; }
        max=1; [ $STAGE = b2 ] && max=5
        for x in $TASKS; do [ $x -le $max ] || { echo "$STAGE has tasks 0-$max"; exit 1; }; done ;;
    *) echo "STAGE $STAGE"; exit 1 ;;
esac
GUARD="$W/anvenv/bin/python $W/rv39/code/budget_rv39.py --ledger $LEDGER"
if [ $STAGE = b3 ] || [ $STAGE = g3 ]; then
    [ -n "${STUB:-}" ] || $W/anvenv/bin/python -c "import json,sys,os; p=sys.argv[1]; sys.exit(0 if os.path.exists(p) and json.load(open(p)).get('rv39_cap_12_5') else 1)" $LEDGER \
        || { echo "REFUSED: batch 3 needs the owner's yes (rv39_cap_12_5) in the guard's ledger"; exit 1; }
    [ -n "${STUB:-}" ] || $GUARD --b3-ready --stage $STAGE --checks $CHECKS || { echo "REFUSED: batch 3's release conditions are not met"; exit 1; }
fi
n=$(echo $TASKS | wc -w); arr=$(echo $TASKS | tr ' ' ',')
h=$(awk -v n=$n -v s=$(sec $T) 'BEGIN {print n * s / 3600}')
ex="NONE,STAGE=$STAGE,EXPECT_GPU=a5000${FB_NOQUANT:+,FB_NOQUANT=1}${FB_NOCKPT:+,FB_NOCKPT=1}${DROP25:+,DROP25=1}${FB_GRID1:+,FB_GRID1=1}${FB_TRAIN1:+,FB_TRAIN1=1}"
if [ -n "${STUB:-}" ]; then
    j=$(sbatch --parsable --export="$ex,STUB=$STUB,STUB_GPU=${STUB_GPU:?},STUB_MEM=${STUB_MEM:?}${STUB_BREAK:+,STUB_BREAK=$STUB_BREAK}" -p compsci -c 2 --mem=4G \
        -t $T --array=$arr --job-name=pr-rv39stub-$STAGE -o logs/rv39/pr-rv39stub-%x-%A_%a.out rv39/code/rv39_job_a1.sbatch)
    echo "$j STUB $STUB $STAGE tasks=[$TASKS] t=$T" | tee -a rv39/rv39_jobs.txt
    exit 0
fi
$GUARD --stage $STAGE --new-hours $h || { echo "REFUSED: past this round's cap for $STAGE or the 80 in all"; exit 1; }
name=pr-rv39-$STAGE
if [ -n "${SUBMIT_DRY:-}" ]; then
    echo "WOULD SUBMIT: sbatch --export=$ex -p compsci-gpu --gres=gpu:a5000:1 -c 8 --mem=64G -t $T --array=$arr --job-name=$name rv39/code/rv39_job_a1.sbatch"
    exit 0
fi
j=$(sbatch --parsable --export="$ex" -p compsci-gpu --exclude=compsci-cluster-fitz-31,linux[41-45] --gres=gpu:a5000:1 -c 8 --mem=64G -t $T \
    --array=$arr --job-name=$name -o logs/rv39/$name-%A_%a.out rv39/code/rv39_job_a1.sbatch)
sleep 2
lim=$(squeue -h -r -j $j -o %l | sort -u)
[ "$(echo "$lim" | wc -l)" = 1 ] && [ "$(sec $(echo $lim | awk -F: '{if (NF == 2) print "00:" $0; else print $0}'))" = "$(sec $T)" ] \
    || echo "WARNING: squeue shows the limit '$lim', not $T: cancel and check"
echo "$j $name tasks=[$TASKS] t=$T gpu-hours held $h $(TZ=America/New_York date '+%F %T %Z')" | tee -a rv39/rv39_jobs.txt
