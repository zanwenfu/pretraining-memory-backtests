#!/bin/bash
# Round rv43 (rv30's submit.sh, with rv42's release record and guard): submit this round's plans by name, on the cluster.
#   bash code/rv43/submit_rv43.sh NAME [NAME ...]      (plan names without .tsv; DRY=1 prints the sbatch lines and submits nothing)
# KIND and card come from the name. Pilots: LIMIT 16 (8 for pilot_original_a5000) into results_rv43_pilot, fixed time limits.
# Batches: into results_rv43, each refused unless logs/rv43/released_rv43.txt names it (the coordinator writes that line only after the
# pilots' PASS lines, the guard's RELEASE line and a verified backup) and logs/rv43/limits_rv43.tsv gives its limit. SLOTS: 2 on the
# A5000, 8 on the Pro. Memory 128G for the Pro's original-code plans (eight Qwen or OLMo processes, Qwen2.5-14B among them), 64G
# otherwise. Before every sbatch: the guard (budget_rv43.py --new-hours <this job's limit>). After it: the limit read back from squeue.
set -euo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7; cd $W
EXCL=compsci-cluster-fitz-01,compsci-cluster-fitz-20,compsci-cluster-fitz-31,compsci-cluster-fitz-32
declare -A PILOT_T=([pilot_one_start_a5000]=00:25:00 [pilot_original_a5000]=00:25:00 [pilot_one_start_pro]=00:15:00 [pilot_original_pro]=00:20:00)
key() {  # plan name -> the limits file's task key "B <batch> <job>"
    case $1 in plan_one_start_pro_b1a) echo "B b1 a" ;; plan_one_start_pro_b1b) echo "B b1 b" ;; plan_original_pro_b2a) echo "B b2 a" ;;
        plan_original_pro_b2b) echo "B b2 b" ;; plan_one_start_a5000_b3s4[234]) echo "B b3 s${1: -2}" ;; *) return 1 ;; esac; }
for n in "$@"; do
    p=code/rv43/plans/$n.tsv; [ -f $p ] || { echo "no $p"; exit 1; }
    kind=$(echo $n | grep -q _original_ && echo original || echo one_start)
    card=$(echo $n | grep -q _pro && echo pro || echo a5000)
    gres=$([ $card = pro ] && echo rtx_pro_6000 || echo a5000)
    slots=$([ $card = pro ] && echo 8 || echo 2)
    mem=$([ $card:$kind = pro:original ] && echo 128G || echo 64G)
    if [[ $n == pilot_* ]]; then
        root=results_rv43_pilot; lim=",LIMIT=$([ $n = pilot_original_a5000 ] && echo 8 || echo 16)"; t=${PILOT_T[$n]:?no pilot limit for $n}
    else
        root=results_rv43; lim=""
        k=$(key $n) || { echo "$n is not a batch of this round"; exit 1; }
        grep -qx "RELEASED $n" logs/rv43/released_rv43.txt 2>/dev/null || { echo "REFUSED: $n is not in logs/rv43/released_rv43.txt"; exit 1; }
        t=$(awk -v k="$k" '$1" "$2" "$3 == k {print $4}' logs/rv43/limits_rv43.tsv 2>/dev/null)
        [[ $t =~ ^[0-9]{1,2}:[0-9]{2}:[0-9]{2}$ ]] || { echo "REFUSED: no hh:mm:ss limit for '$k' in logs/rv43/limits_rv43.tsv"; exit 1; }
    fi
    h=$(echo $t | awk -F: '{printf "%.6f", $1 + $2 / 60 + $3 / 3600}')
    cmd=(sbatch --parsable --export=NONE,PLAN=$p,KIND=$kind,ROOT=$root,SLOTS=$slots,EXPECT_GPU=$card$lim -p compsci-gpu --exclude=$EXCL
         --gres=gpu:$gres:1 -c 8 --mem=$mem -t $t --job-name=pr-rv43-${n#plan_} code/rv43/rv43_queue.sbatch)
    if [ -n "${DRY:-}" ]; then echo "DRY: ${cmd[*]}  (guard: --new-hours $h)"; continue; fi
    anvenv/bin/python -I -B code/rv43/budget_rv43.py --new-hours $h || { echo "REFUSED by the guard: $n"; exit 1; }
    j=$("${cmd[@]}")
    got=$(squeue -h -j $j -o %l)
    echo "$j $n $kind $card slots=$slots mem=$mem t=$t squeue_limit=$got $(TZ=America/New_York date '+%F %T %Z')" | tee -a logs/rv43/jobs_rv43.txt
done
