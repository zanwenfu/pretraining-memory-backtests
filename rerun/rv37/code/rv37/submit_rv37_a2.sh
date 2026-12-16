#!/bin/bash
# Round rv37 (notes/predictions_rv37_probes.md): submit one stage for one or more models, each as its own GPU job, side by side.
#   bash code/rv37/submit_rv37_a2.sh STAGE TAG [TAG ...]   (from the login node; STAGE pilot | wpilot | b1 | b2)
# Version a2 (notes/run_rv37_batch1.md, gate section): submit_rv37_a1.sh plus the change amendment 1, section 5, describes in advance.
#   - The wording rule before batch 1 runs read_rv37_a2.py wording with the drop record logs/rv37/dropped_rv37.txt. It also lets
#     batch 1 through when W's fallback fell below 0.5 in the complete repeated pilot (W dropped as registered) AND the coordinator
#     recorded the drop there as "w dropped <reason>"; a record the outputs do not show refuses. Batch 1 runs as built (W's questions
#     stay in the passes, unread; analysis/rv37_s.py --dropped W). The jobs, the limits and the re-price are unchanged
#     (rv37_job_a1.sbatch, read_rv37_a1.py).
#   - DRY runs only: DROP_FILE replaces the drop record; with nothing planted (no WPILOT_STATE and no PREV_STATE), a DRY run reads
#     each model's real W re-pilot job, as it already reads the real pilot job, so the real state can be dry-run in full.
# Amendment 1 version (notes/amendment_rv37_W_fallback_dec7.md): submit_rv37.sh plus
#   - stage wpilot: W's pilot repeated in the fallback wording (rv37_job_a1.sbatch), on the card in cards_rv37.txt, with the model's
#     fixed pilot limit, after the same gate as batch 1's (the pilot's terminal PASS lines and a verified pilot backup);
#   - the registered wording rule before batch 1, round-wide (read_rv37_a1.py wording: refuses every model unless no form fired, or
#     W fired and its repeated pilot holds every W file of all seven models at or above 0.5 with the live W files in the fallback
#     wording), and per model: a wpilot job of the model, if any, must have COMPLETED and been backed up (label wpilot) after it ended;
#   - the measured wpilot GPU-hours added to the re-priced round total; jobs run rv37_job_a1.sbatch and read with read_rv37_a1.py.
#   DRY runs only: WORDING_RESULTS / WORDING_PROMPTS (the folders the wording rule reads), WPILOT_STATE "STATE EXITCODE",
#   WPILOT_END, WPILOT_SECONDS (a model's wpilot job; unset means no wpilot job).
#   DRY=1      print every sbatch command and the guard's verdict, submit nothing
#   RETRY=1    resubmit after a technical failure (same code and card model; finished files kept); the guard may then pass the
#              round's cap inside the 80, and says so
#   CONTINUE=1 needed for b1/b2 when the re-priced round passes 8.5 GPU-hours (the coordinator's decision, registration: Time)
#   Batch limits and the re-price use each pilot's measured seconds per component (form S, W/L/T scoring, greedy) and its measured
#   fixed time (start-up, copy, loads, the pilot-only checks), read_rv37_a1.py limit / reprice (review 3, minor 5).
# Stage gates (review 3, M1; registration, Stop rules): a batch is submitted for a model only if the model's previous stage
#   - ended COMPLETED and its log holds the terminal PASS lines: for b1, the pilot's "REPRO <tag> <card>: terminal checks PASS" and
#     "SAME SCORING <tag>: ...: PASS"; for b2, batch 1's "BATCH-1 STORED VALUES <tag> <card>: terminal checks PASS";
#   - was backed up: a line of logs/rv37/backups_rv37.tsv, written by backup_rv37.sh after "BACKUP VERIFIED", whose label is the
#     previous stage (or starts with it and "_" or "-"), whose paths include results_rv37 and logs/rv37, and whose backup started
#     after the previous stage's job ended.
#   The one registered exception: a pilot that failed only the reproduction check (exit 10) passes the b1 gate if
#   logs/rv37/override_rv37.txt holds a line "<tag> repro <the environment difference, as recorded in the run log>". Nothing else
#   can be overridden. A refused model is reported and skipped; the others are submitted; the script then exits 1.
# Cards: Llama-3.1-8B, Llama-3-8B and Mistral-7B ask for an RTX Pro 6000 at the pilot; if a pilot has not started 60 minutes after
# submission, the coordinator cancels it and writes "<tag> a5000" into logs/rv37/cards_rv37.txt before any output of that model is
# read; every stage then uses that card model. Batches read the card from that file (the pilot's card is written there when the
# pilot finishes: "<tag> <card>"). Time limits (hh:mm:ss, checked in squeue after each submission): pilots fixed (0:12:00 for the
# 7-8B models, 0:15:00 Mistral-Nemo, 0:20:00 Mistral-Small); batches = the pilot's expected seconds for the stage x 1.3, rounded up
# to the minute, at least 10 minutes and never above 1.5 x the registered price (rounded down). Before each sbatch, the shared Dec 7
# guard's self-test must pass (its md5 is printed for the run log; review 3, minor 9) and code/rv37/budget.py must accept the job's
# full limit.
set -euo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W
ANPY=$W/anvenv/bin/python
STAGE=${1:?stage}; shift
case $STAGE in pilot|wpilot|b1|b2) ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
mkdir -p logs/rv37
CARDS=logs/rv37/cards_rv37.txt; JOBS=logs/rv37/jobs_rv37.tsv
OVERRIDE=logs/rv37/override_rv37.txt; BACKUPS=logs/rv37/backups_rv37.tsv
DROPS=logs/rv37/dropped_rv37.txt   # version a2: the coordinator's record of W's drop
if [ -n "${DRY:-}" ]; then OVERRIDE=${OVERRIDE_FILE:-$OVERRIDE}; BACKUPS=${BACKUPS_FILE:-$BACKUPS}; DROPS=${DROP_FILE:-$DROPS}; fi   # test files only in DRY runs
touch $CARDS $JOBS
declare -A PILOT=([l31b]=00:12:00 [l3b]=00:12:00 [mi]=00:12:00 [q7b]=00:12:00 [o7b]=00:12:00 [mn]=00:15:00 [ms]=00:20:00)

card_of() {  # tag (DRY runs may set DRY_CARD)
    if [ -n "${DRY:-}" ] && [ -n "${DRY_CARD:-}" ]; then echo $DRY_CARD; return; fi
    local c; c=$(awk -v t=$1 '$1 == t {c = $2} END {print c}' $CARDS)
    if [ -n "$c" ]; then echo $c; return; fi
    [ $STAGE = pilot ] || { echo "no card recorded for $1 in $CARDS (the pilot's card is written there)" >&2; exit 2; }
    case $1 in l31b|l3b|mi) echo pro6000 ;; *) echo a5000 ;; esac
}
has_override() {  # tag -> 0 if the registered reproduction exception is recorded for it
    [ -f $OVERRIDE ] && awk -v t=$1 '$1 == t && $2 == "repro" && NF >= 3 {f = 1} END {exit !f}' $OVERRIDE
}
last_job() {  # tag stage -> the id of its last submitted job (or nothing)
    awk -F'\t' -v t=$1 -v s=$2 '$3 == t && $4 == s {i = $2} END {print i}' $JOBS
}
job_info() {  # id -> "STATE EXITCODE END_EPOCH ELAPSED" (DRY runs may set PREV_STATE "STATE EXITCODE", PREV_END, PILOT_SECONDS)
    if [ -n "${DRY:-}" ] && [ -n "${PREV_STATE:-}" ]; then echo "$PREV_STATE ${PREV_END:-0} ${PILOT_SECONDS:-0}"; return; fi
    local l st ec end el ee=0
    l=$(sacct -X -n -P -j $1 -o State,ExitCode,End,ElapsedRaw | tail -1)
    IFS='|' read -r st ec end el <<< "$l"
    if [ -n "$end" ] && [ "$end" != Unknown ]; then ee=$(date -d "$end" +%s 2>/dev/null || echo 0); fi
    echo "${st%% *} ${ec:-none} $ee ${el:-0}"
}
pilot_of() {  # tag -> "elapsed_seconds log_path" of its last pilot, if it completed (or failed only reproduction, with the override)
    if [ -n "${DRY:-}" ] && [[ " ${DRY_MISSING:-} " == *" $1 "* ]]; then return 0; fi   # DRY runs may mark pilots as missing
    if [ -n "${DRY:-}" ] && [ -n "${PILOT_SECONDS:-}" ]; then echo "$PILOT_SECONDS $PILOT_LOG"; return; fi
    local id st ec end el; id=$(last_job $1 pilot)
    [ -n "$id" ] || return 0
    read -r st ec end el <<< "$(job_info $id)"
    if [ "$st" = COMPLETED ] || { [ "$st" = FAILED ] && [ "$ec" = 10:0 ] && has_override $1; }; then
        echo "$el logs/rv37/pr-rv37-$1-pilot-$id.out"
    fi
}
wpilot_info() {  # tag -> "STATE EXITCODE END_EPOCH ELAPSED" of its last wpilot job, or nothing (amendment 1)
    if [ -n "${DRY:-}" ] && [ -n "${WPILOT_STATE:-}${PREV_STATE:-}" ]; then   # a2: a DRY run with nothing planted reads the real job
        [ -n "${WPILOT_STATE:-}" ] && echo "$WPILOT_STATE ${WPILOT_END:-0} ${WPILOT_SECONDS:-0}"; return 0
    fi
    local id; id=$(last_job $1 wpilot)
    [ -n "$id" ] && job_info $id
    return 0
}
backed_up() {  # label end_epoch -> 0 if a verified backup with that label (or label_ / label-) started after end_epoch
    awk -F'\t' -v p=$1 -v e=$2 '($2 == p || index($2, p "_") == 1 || index($2, p "-") == 1) && $1 + 0 > e + 0 && e + 0 > 0 \
        && index($5, "results_rv37") && index($5, "logs/rv37") {f = 1} END {exit !f}' $BACKUPS 2>/dev/null
}
gate() {  # tag card -> 0 if the model's previous stage passed its terminal gates and was backed up after it ended (review 3, M1)
    local tag=$1 card=$2 prev id log st ec end el
    case $STAGE in pilot) return 0 ;; wpilot) prev=pilot ;; b1) prev=pilot ;; b2) prev=b1 ;; esac
    if [ -n "${DRY:-}" ] && [ -n "${PREV_LOG:-}" ]; then
        id=dry; log=$PREV_LOG
    else
        id=$(last_job $tag $prev)
        [ -n "$id" ] || { echo "GATE: no $prev job of $tag in $JOBS"; return 1; }
        log=logs/rv37/pr-rv37-$tag-$prev-$id.out
    fi
    read -r st ec end el <<< "$(job_info $id)"
    [ -f "$log" ] || { echo "GATE: $log is missing"; return 1; }
    if [ $prev = pilot ]; then
        grep -q "^SAME SCORING $tag: .*: PASS$" $log || { echo "GATE: no same-scoring PASS line for $tag in $log"; return 1; }
        if [ "$st" = COMPLETED ] && grep -q "^REPRO $tag $card: terminal checks PASS" $log; then
            :
        elif [ "$st" = FAILED ] && [ "$ec" = 10:0 ] && has_override $tag; then
            echo "GATE: $tag's pilot failed the reproduction check; let through under the registered exception: $(awk -v t=$tag '$1 == t && $2 == "repro"' $OVERRIDE)"
        else
            echo "GATE: $tag's pilot ($st, exit $ec) has no 'REPRO $tag $card: terminal checks PASS' line in $log and no registered override"
            return 1
        fi
    else
        if ! { [ "$st" = COMPLETED ] && grep -q "^BATCH-1 STORED VALUES $tag $card: terminal checks PASS" $log; }; then
            echo "GATE: $tag's batch 1 ($st, exit $ec) has no 'BATCH-1 STORED VALUES $tag $card: terminal checks PASS' line in $log"
            return 1
        fi
    fi
    if ! awk -F'\t' -v p=$prev -v e=$end '($2 == p || index($2, p "_") == 1 || index($2, p "-") == 1) && $1 + 0 > e + 0 && e + 0 > 0 \
            && index($5, "results_rv37") && index($5, "logs/rv37") {f = 1} END {exit !f}' $BACKUPS 2>/dev/null; then
        echo "GATE: no verified backup of stage $prev started after $tag's $prev job ended (epoch $end) in $BACKUPS"
        return 1
    fi
    if [ $STAGE = b1 ]; then   # amendment 1: a W re-pilot of this model, if any, must have completed and been backed up after it ended
        local w; w=$(wpilot_info $tag)
        if [ -n "$w" ]; then
            read -r st ec end el <<< "$w"
            [ "$st" = COMPLETED ] || { echo "GATE: $tag's W re-pilot (wpilot) is $st, exit $ec, not COMPLETED"; return 1; }
            backed_up wpilot $end || { echo "GATE: no verified backup labelled wpilot started after $tag's wpilot job ended (epoch $end) in $BACKUPS"; return 1; }
            echo "GATE: $tag's W re-pilot completed and was backed up after it ended"
        fi
    fi
    echo "GATE: $tag $prev passed its terminal gates and was backed up after it ended"
}
limit_of() {  # tag card -> hh:mm:ss
    local tag=$1 card=$2
    if [ $STAGE = pilot ] || [ $STAGE = wpilot ]; then echo ${PILOT[$tag]}; return; fi   # wpilot: the model's fixed pilot limit
    local p; p=$(pilot_of $tag); [ -n "$p" ] || { echo "the pilot of $tag has not completed" >&2; return 1; }
    set -- $p
    $ANPY code/rv37/read_rv37_a1.py limit --tag $tag --card $card --stage $STAGE --elapsed $1 --log $2
}
reprice() {  # the round's expected total from the pilots' measured components and fixed times, and the missing ones
    local e=() miss=()
    for t in l31b l3b mn ms mi q7b o7b; do
        local p; p=$(pilot_of $t)
        if [ -n "$p" ]; then set -- $p; e+=("$t:$1:$2"); else miss+=($t); fi
    done
    local tot=0; [ ${#e[@]} -gt 0 ] && tot=$($ANPY code/rv37/read_rv37_a1.py reprice --entries "${e[@]}")
    local ws=0 w   # amendment 1: the W re-pilot's measured GPU-hours (sacct ElapsedRaw, one GPU per job) count in the round's total
    for t in l31b l3b mn ms mi q7b o7b; do
        w=$(wpilot_info $t); [ -n "$w" ] && ws=$(( ws + $(echo $w | awk '{print $4 + 0}') ))
    done
    tot=$($ANPY -c "print(round($tot + $ws / 3600, 3))")
    echo "$tot $(IFS=,; echo "${miss[*]:--}")"
}
echo "shared guard code/budget_dec7.py md5 $(md5sum < code/budget_dec7.py | cut -c1-32) (registered d47a47cc5426f024797e85148a68f34f; another version must pass the self-test, and its md5 goes in the run log)"
$ANPY code/rv37/budget.py --self-test > /dev/null || { echo "REFUSED: the GPU-hour guard's self-test fails; nothing submitted"; exit 1; }
if [ $STAGE = b1 ]; then   # amendment 1: the registered wording rule, round-wide, before any batch-1 job
    WR=results_rv37; WP=data/prompts_rv37
    if [ -n "${DRY:-}" ]; then WR=${WORDING_RESULTS:-$WR}; WP=${WORDING_PROMPTS:-$WP}; fi
    if ! $ANPY code/rv37/read_rv37_a2.py wording --results $WR --prompts $WP --drop-record $DROPS; then
        echo "REFUSED by the wording rule: batch 1 not submitted for any model"; exit 1
    fi
fi
if [ $STAGE = b1 ] || [ $STAGE = b2 ]; then
    read -r EXP MISS <<< "$(reprice)"
    echo "re-priced round total from the pilots: $EXP GPU-hours (pilots missing: $MISS$([ "$MISS" = - ] || echo '; a lower bound'))"
    if $ANPY -c "import sys; sys.exit(0 if $EXP > 8.5 else 1)" && [ "${CONTINUE:-}" != 1 ]; then   # the partial sum too (review 3, minor 6)
        echo "PAUSED: the re-priced round passes 8.5 GPU-hours; the coordinator decides (CONTINUE=1) inside the cap of 10"; exit 1
    fi
fi
REFUSED=()
for TAG in "$@"; do
    case $TAG in l31b|l3b|mn|ms|mi|q7b|o7b) ;; *) echo "unknown tag $TAG"; exit 2 ;; esac
    CARD=$(card_of $TAG); GRES=$([ $CARD = pro6000 ] && echo rtx_pro_6000 || echo a5000)
    if ! gate $TAG $CARD; then echo "REFUSED by the stage gate: $TAG $STAGE not submitted"; REFUSED+=($TAG); continue; fi
    T=$(limit_of $TAG $CARD) || { echo "REFUSED: no limit for $TAG $STAGE"; REFUSED+=($TAG); continue; }
    H=$($ANPY -c "h, m, s = map(int, '$T'.split(':')); print(h + m / 60 + s / 3600)")
    echo "== $TAG $STAGE: card $CARD, limit $T ($H GPU-hours held)"
    $ANPY code/rv37/budget.py check --hours $H ${RETRY:+--retry} || { echo "REFUSED by the GPU-hour guard: $TAG $STAGE not submitted"; exit 1; }
    CMD=(sbatch --parsable -J pr-rv37-$TAG-$STAGE -p compsci-gpu --gres=gpu:$GRES:1 -c 4 --mem=48G -t $T
         --export=ALL,TAG=$TAG,STAGE=$STAGE,CARD=$CARD${RETRY:+,RETRY=1} code/rv37/rv37_job_a1.sbatch)
    if [ -n "${DRY:-}" ]; then echo "DRY: ${CMD[*]}"; continue; fi
    id=$("${CMD[@]}")
    got=$(squeue -h -j $id -o %l)
    $ANPY -c "
import sys
def h(x):
    d = 0
    if '-' in x: d, x = x.split('-'); d = int(d)
    p = [int(v) for v in x.split(':')]
    p = [0] * (3 - len(p)) + p
    return d * 24 + p[0] + p[1] / 60 + p[2] / 3600
sys.exit(0 if abs(h('$got') - h('$T')) < 1e-6 else 1)" || { echo "TIME LIMIT MISMATCH: asked $T, squeue shows $got; cancelling $id"; scancel $id; exit 1; }
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(TZ=America/New_York date '+%F %T')" $id $TAG $STAGE $CARD $T >> $JOBS
    echo "submitted $id ($TAG $STAGE, $CARD, limit $got)"
done
[ ${#REFUSED[@]} = 0 ] || { echo "NOT SUBMITTED (stage gate or limit): ${REFUSED[*]}"; exit 1; }
