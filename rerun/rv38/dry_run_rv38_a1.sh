#!/bin/bash
#SBATCH -J pr-rv38stub-dryrun
#SBATCH -p compsci
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 04:00:00
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv38/dry_run_rv38_a1_%j.out
# VERSION a1 (Dec 8, 2026; notes/run_rv38_scoring_fix.md): dry_run_rv38.sh (md5 4077329ddef11edb5b07dcd0654b3688) run against the a1 files:
# rv38_job_a1.sbatch (scorer form_probs_a1.py), submit_rv38_a1.sh, stub_rv38_a1.py and PINNED_MD5_a1.txt. Added: every stand-in scorer
# call must be form_probs_a1.py; submit_rv38_a1.sh's pilot-rescore stage (refused while the first scoring's files are in place,
# 4 arrays of T and SR once they are moved aside).
# Round rv38's free dry run on the cluster (notes/predictions_rv38_answerform.md, "Free dry run"): CPU only, no GPU, no model weights
# loaded here. Steps 2 (the real tokenizers) and 3 (the real models on the CPU) run as their own CPU jobs (cpu_real_rv38.sbatch, MODE=tok
# and MODE=real); this job reads their outputs if present (step 2-3 summary) and runs steps 1, 4, 5, 7, 8 and 9:
#   1. the data built again, equal to data/prompts_rv38, and its broken-on-purpose refusals;
#   4. the job with stand-in models through every task of the pilot and all three batches, every refusal, every broken output;
#   5. the registered analysis on the stand-in scenarios (a)-(s), each against its expected readings, and broken on purpose;
#   7. flag calibration; 8. the guard; 9. the weights' revisions, offline, no token.
# Step 6 (known answers and widths) runs on the laptop (analysis/rv38_s.py --known-answer). Every check prints PASS or FAIL; the last line
# says DRY RUN PASS only if all passed. Each dry run writes to its own folder dryrun_rv38/run_<time>; nothing is deleted.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
ANPY=$W/anvenv/bin/python
STAMP=$(date +%H%M%S); S=d$STAMP
DR=dryrun_rv38/run_$(date +%Y%m%d)_$STAMP
mkdir -p $DR/joblogs logs/rv38
NPASS=0; NFAIL=0; FAILED=""
ok() { NPASS=$((NPASS + 1)); echo "PASS $*"; }
no() { NFAIL=$((NFAIL + 1)); FAILED="$FAILED | $*"; echo "FAIL $*"; }
expect() {  # name wanted-exit command...
    local name=$1 want=$2; shift 2
    "$@" > $DR/last.out 2>&1; local rc=$?
    if [ $rc = $want ]; then ok "$name (exit $rc)"; else no "$name (exit $rc, wanted $want)"; tail -6 $DR/last.out; fi
}
echo "DRY RUN START $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_JOB_ID:-none} on $(hostname); folder $DR; stand-in name $S"
echo "== code md5"; md5sum code/rv38/*.py code/rv38/*.sh code/rv38/*.sbatch code/rv38/*.tsv code/rv38/PINNED_MD5.txt code/rv38/PINNED_MD5_a1.txt code/budget_dec7.py \
    code/train_adapter.py code/eval_adapter.py code/rv17/eval_one_start.py code/result_probs.py code/r9g_grid.py
md5sum -c --quiet code/rv38/PINNED_MD5_a1.txt && ok "every pinned file equals code/rv38/PINNED_MD5_a1.txt" || no "pinned files"

# 1. data -----------------------------------------------------------------------------------------------------------------------
echo "== 1. data"
expect "the builder rebuilds forms W, T and SR with every check, rv32's form-L and test files included" 0 \
    $ANPY -B code/rv38/make_rv38_data.py --r7f2 data/prompts_r7f2 --r11s data/prompts_r11s --r19 data/prompts_r19 --rv32 data/prompts_rv32 --out $DR/rebuild
grep -q "BUILD PASSES" $DR/last.out && cat $DR/last.out | grep -E '"(draws|off_grid|max_total|clubs|2019|2025|all|both)' | head -12
cmp -s $DR/rebuild/MD5SUMS data/prompts_rv38/MD5SUMS && ok "the cluster build's MD5SUMS equals data/prompts_rv38's (the laptop build)" || no "MD5SUMS differ"
(cd data/prompts_rv38 && md5sum -c --quiet MD5SUMS) && ok "data/prompts_rv38 matches its MD5SUMS" || no "data/prompts_rv38 vs MD5SUMS"
expect "the builder's broken-on-purpose inputs are all refused (in memory)" 0 \
    $ANPY -B code/rv38/make_rv38_data.py --self-test --r7f2 data/prompts_r7f2 --r19 data/prompts_r19 --rv32 data/prompts_rv32
grep "refused as it should" $DR/last.out
[ "$(grep -c 'refused as it should' $DR/last.out)" = 7 ] && ok "7 broken inputs refused" || no "broken inputs refused: $(grep -c 'refused as it should' $DR/last.out) of 7"
expect "the forms module's self-test" 0 $ANPY -B code/rv38/rv38_forms.py

# 2-3. the real tokenizers and the real models (their own CPU jobs) ----------------------------------------------------------------
echo "== 2-3. token and real-model CPU checks (cpu_real_rv38.sbatch outputs)"
for t in l3i mn q7i o7i; do
    for m in tokcheck cpu_real; do
        f=dryrun_rv38/cpu/${m}_$t.json
        if [ -f $f ]; then
            n=$($ANPY -c "import json; print(len(json.load(open('$f'))['failures']))")
            [ "$n" = 0 ] && ok "$m $t: no failure ($f)" || no "$m $t: $n failures ($f)"
        else
            no "$m $t: no output yet ($f)"
        fi
    done
done

# 4. the job with stand-in models ------------------------------------------------------------------------------------------------
echo "== 4. the job with stand-ins (STUB=$S)"
export STUB_LOG_FILE=$W/$DR/stub_calls.jsonl
LIMITS=$W/$DR/limits.tsv; CUTF=$W/$DR/cut.txt; : > $CUTF
for st in b1 b2 b3; do for tag in l3i q7i o7i mn; do for f in L W T SR; do echo "$st $tag $f 0:45:00"; done; done; done > $LIMITS
job() {  # out STUB-name tag task forms seeds stage tl i [VAR=value ...]
    local out=$1 sn=$2 tag=$3 task=$4 forms=$5 seeds=$6 stage=$7 tl=$8 i=$9; shift 9
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 SLURM_JOB_ID=stub$RANDOM SLURM_ARRAY_TASK_ID=$i STUB=$sn \
        STUB_GPU="NVIDIA RTX A5000" STUB_TL=$tl STUB_MEM=65536 STUB_LOG=$STUB_LOG_FILE STUB_LIMITS=$LIMITS STUB_CUT=$CUTF \
        TAG=$tag FORMS="$forms" SEEDS=$seeds STAGE=$stage EXPECT_GPU=a5000 TASK=$task "$@" bash ${JOBF:-code/rv38/rv38_job_a1.sbatch} > $out 2>&1
}
PILOT=("l3i train W_T_SR 0:30:00" "q7i train W_T_SR 0:30:00" "o7i train L_W_T_SR 0:30:00" "mn train L_W_T_SR 0:40:00"
       "l3i check L 0:20:00" "q7i check L 0:20:00" "l3i anchor L 0:20:00")
npilot=0
for a in "${PILOT[@]}"; do
    read -r tag task forms tl <<< "$a"; fl=${forms//_/ }; n=$(echo $fl | wc -w)
    for ((i = 0; i < n; i++)); do
        o=$DR/joblogs/pr-rv38-pilot-$tag-$task-$i.out
        job $o $S $tag $task "$fl" 42 pilot $tl $i; rc=$?
        if [ $rc = 0 ] && grep -q "^RV38 DONE" $o; then npilot=$((npilot + 1)); else no "pilot stand-in $tag $task $i (exit $rc)"; tail -4 $o; fi
    done
done
[ $npilot = 17 ] && ok "pilot: 17 of 17 stand-in tasks done" || no "pilot: $npilot of 17 done"
# a1 layout: form SR in every model and every form of mn run the scorer alone (SLOTS 1), its rows written before the answers start;
# forms L, W and T of l3i, q7i and o7i keep the scorer and two answer processes at once (SLOTS 3)
nlay=0; nbad=0
for o in $DR/joblogs/pr-rv38-pilot-*-train-*.out; do
    h=$(head -1 $o); f=$(echo "$h" | grep -o ' FORM [A-Z]*' | cut -c7-); t=$(echo "$h" | grep -o ' TAG [a-z0-9]*' | cut -c6-)
    want=3; { [ "$f" = SR ] || [ "$t" = mn ]; } && want=1
    sl=$(echo "$h" | grep -o '; SLOTS [0-9]*;' | tr -dc 0-9)
    pl=$(grep -n '^PROBS SECONDS' $o | head -1 | cut -d: -f1); al=$(grep -n '^ANSWER SECONDS' $o | head -1 | cut -d: -f1)
    if [ "$sl" = $want ] && { [ $want = 3 ] || { [ -n "$pl" ] && [ -n "$al" ] && [ $pl -lt $al ]; }; }; then nlay=$((nlay + 1))
    else nbad=$((nbad + 1)); echo "  layout: $t $f SLOTS $sl (wanted $want), PROBS line $pl, first ANSWER line $al"; fi
done
[ $nlay = 14 ] && [ $nbad = 0 ] && ok "a1 layout: 14 of 14 training tasks; SR and mn SLOTS 1 with the rows before the answers, the rest SLOTS 3" \
    || no "a1 layout: $nlay right, $nbad wrong"
grep -h "^REPRODUCE" $DR/joblogs/pr-rv38-pilot-*.out
expect "pilot reader on the clean stand-ins: no fault" 0 $ANPY -B code/rv38/read_rv38.py pilot --w $W --root results_rv38_stub/${S}_pilot \
    --runs runs_rv38_stub/${S}_pilot --logs $DR/joblogs --out $DR/pilot_read.json
tail -3 $DR/last.out
# batch 1 takes the pilot's adapters (copied with md5), then batches 2 and 3 train
mkdir -p runs_rv38_stub/$S
for d in runs_rv38_stub/${S}_pilot/*/*_s42; do
    tag=$(basename $(dirname $d)); [ "$(basename $d)" = anchor_L_s42 ] && continue
    mkdir -p runs_rv38_stub/$S/$tag && cp -rp $d runs_rv38_stub/$S/$tag/
done
[ "$(ls -d runs_rv38_stub/$S/*/*_s42 | wc -l)" = 14 ] && ok "14 pilot adapters copied for batch 1" || no "pilot adapters copied: $(ls -d runs_rv38_stub/$S/*/*_s42 | wc -l)"
for st in b1 b2 b3; do
    case $st in b1) sd=42 ;; b2) sd=43 ;; b3) sd=44 ;; esac; nb=0
    for tag in l3i q7i o7i mn; do
        case $tag in l3i|q7i) fl="W T SR" ;; *) fl="L W T SR" ;; esac; n=$(echo $fl | wc -w)
        for ((i = 0; i < n; i++)); do
            o=$DR/joblogs/pr-rv38-$st-$tag-$i.out
            job $o $S $tag train "$fl" $sd $st 0:45:00 $i; rc=$?
            if [ $rc = 0 ] && grep -q "^RV38 DONE" $o; then nb=$((nb + 1)); else no "$st stand-in $tag $i (exit $rc)"; tail -4 $o; fi
        done
    done
    [ $nb = 14 ] && ok "$st: 14 of 14 stand-in tasks done" || no "$st: $nb of 14 done"
    grep -q "TRAIN SECONDS" $DR/joblogs/pr-rv38-$st-mn-0.out && tr=trained || tr="not trained"
    echo "  $st: Mistral-Nemo's first task $tr (batch 1 must reuse the pilot's adapter)"
done
grep -q "TRAIN SECONDS" $DR/joblogs/pr-rv38-b1-mn-0.out && no "batch 1 trained instead of reusing the pilot's adapter" || ok "batch 1 reused the pilot's adapters"
grep -q "TRAIN SECONDS" $DR/joblogs/pr-rv38-b2-mn-0.out && ok "batch 2 trained its seed-43 adapters" || no "batch 2 did not train"
echo '{"mn": 0.5, "o7i": 0.5}' > $DR/agree_refs_stub.json
$ANPY -B code/rv38/read_rv38.py batch --w $W --stage b1 --root results_rv38_stub/$S --runs runs_rv38_stub/$S --agree-refs $DR/agree_refs_stub.json \
    --out $DR/b1_read.json > $DR/b1_read.out 2>&1
$ANPY - $DR/b1_read.json <<'EOF' && ok "batch-1 reader on stand-ins: the only faults are the agreement checks (stand-ins know no football)" || no "batch-1 reader: other faults"
import json, sys
r = json.load(open(sys.argv[1]))
other = [f for m in r["models"].values() for x in m["runs"].values() for f in x["faults"]] + [f for m in r["models"].values() for f in m["faults"] if "agreement" not in f]
agree = [m.get("agreement") for m in r["models"].values()]
print("other faults:", other[:5]); print("agreement checks computed for", sum(1 for a in agree if a), "models")
sys.exit(0 if not other and all(agree) else 1)
EOF
for st in b2 b3; do
    expect "$st reader on the clean stand-ins: no fault" 0 $ANPY -B code/rv38/read_rv38.py batch --w $W --stage $st --root results_rv38_stub/$S \
        --runs runs_rv38_stub/$S --cut $DR/cut.txt --out $DR/${st}_read.json
done
# the contingency (third read, M1): rv32's label runs of l3i and q7i rerun in every batch, training in batch 1 too, read by the readers
printf 'l3i\nq7i\n' > $DR/contingency.txt
ncont=0
for st in b1 b2 b3; do
    case $st in b1) sd=42 ;; b2) sd=43 ;; b3) sd=44 ;; esac
    for tag in l3i q7i; do
        o=$DR/joblogs/pr-rv38-$st-$tag-L.out
        job $o $S $tag train "L" $sd $st 0:45:00 0 STUB_CONTINGENCY=$W/$DR/contingency.txt; rc=$?
        if [ $rc = 0 ] && grep -q "^RV38 DONE" $o && grep -q "^TRAIN SECONDS" $o && grep -q "CONTINGENCY RERUN" $o; then ncont=$((ncont + 1))
        else no "contingency stand-in $st $tag L (exit $rc)"; tail -4 $o; fi
    done
done
[ $ncont = 6 ] && ok "contingency: form L of l3i and q7i rerun and trained in every batch, batch 1 included (6 of 6)" || no "contingency: $ncont of 6"
$ANPY -B code/rv38/read_rv38.py batch --w $W --stage b1 --root results_rv38_stub/$S --runs runs_rv38_stub/$S --agree-refs $DR/agree_refs_stub.json \
    --contingency $W/$DR/contingency.txt --out $DR/b1c_read.json > $DR/b1c_read.out 2>&1
$ANPY - $DR/b1c_read.json <<'EOF' && ok "batch-1 reader with the contingency: l3i and q7i read form L too; only the agreement checks fault" || no "batch-1 reader with the contingency"
import json, sys
r = json.load(open(sys.argv[1]))
other = [f for m in r["models"].values() for x in m["runs"].values() for f in x["faults"]] + [f for m in r["models"].values() for f in m["faults"] if "agreement" not in f]
forms = {t: sorted(r["models"][t]["runs"]) for t in ("l3i", "q7i")}
print("other faults:", other[:5], "forms:", forms, "W_vs_L:", [r["models"][t]["agreement"].get("W_vs_L") for t in ("l3i", "q7i")])
sys.exit(0 if not other and all(f == ["L", "SR", "T", "W"] for f in forms.values()) else 1)
EOF
for st in b2 b3; do
    expect "$st reader with the contingency's reruns: no fault" 0 $ANPY -B code/rv38/read_rv38.py batch --w $W --stage $st --root results_rv38_stub/$S \
        --runs runs_rv38_stub/$S --cut $DR/cut.txt --contingency $W/$DR/contingency.txt --out $DR/${st}c_read.json
done
# the reprice reader (third read, M4): its self-test, then the stand-in logs (elapsed from the logs; the stand-ins' times are made up)
expect "reprice self-test (limits worked out by hand, floor and rounding)" 0 $ANPY -B code/rv38/read_rv38.py reprice --self-test
expect "reprice from the stand-in pilot: batch 1's limits and the release command" 0 $ANPY -B code/rv38/read_rv38.py reprice --w $W --stage pilot \
    --logs $DR/joblogs --elapsed-from-log --contingency $W/$DR/contingency.txt --cut $W/$DR/cut.txt --limits-out $W/$DR/limits_from_pilot.tsv --out $DR/reprice_pilot.json
cp $DR/last.out $DR/reprice_pilot.out
[ "$(grep -c '^b1 ' $DR/limits_from_pilot.tsv)" = 16 ] && grep -q "^RELEASE COMMAND python code/rv38/budget_rv38.py --release --left .*--last-held" $DR/reprice_pilot.out \
    && ok "reprice wrote 16 batch-1 limits (14 runs and the contingency's 2) and printed the release command" || no "reprice output ($(grep -c '^b1 ' $DR/limits_from_pilot.tsv) lines)"
RCMD=$(grep "^RELEASE COMMAND" $DR/reprice_pilot.out | sed 's/^RELEASE COMMAND python /$ANPY -B /')
eval "$RCMD" > $DR/last.out 2>&1; rc=$?
# the stand-ins' loop times are made up (and large), so the verdict may be either; the check is that the command runs and gives one
grep -qE "^release sum [0-9.]+ of 32: (RELEASE ALL|RELEASE WITHOUT W SEED 44|RELEASE WITHOUT W AND T SEED 44|NOT RELEASED FOR BUDGET)$" $DR/last.out \
    && [ $rc = 0 -o $rc = 1 ] && ok "the printed release command runs against the real cluster's guard (read-only): $(tail -1 $DR/last.out)" \
    || { no "the printed release command (exit $rc)"; tail -3 $DR/last.out; }
expect "reprice refuses to write over a stage's existing limits" 1 $ANPY -B code/rv38/read_rv38.py reprice --w $W --stage pilot --logs $DR/joblogs \
    --elapsed-from-log --contingency $W/$DR/contingency.txt --cut $W/$DR/cut.txt --limits-out $W/$DR/limits_from_pilot.tsv
expect "reprice from the stand-in batch 1 (its runs without training take the pilot's training time)" 0 $ANPY -B code/rv38/read_rv38.py reprice --w $W --stage b1 \
    --logs $DR/joblogs --pilot-logs $DR/joblogs --elapsed-from-log --contingency $W/$DR/contingency.txt --cut $W/$DR/cut.txt --limits-out $W/$DR/limits_from_b1.tsv
[ "$(grep -c '^b2 ' $DR/limits_from_b1.tsv)" = 16 ] && ok "reprice from batch 1 wrote 16 batch-2 limits" || no "reprice from batch 1: $(grep -c '^b2 ' $DR/limits_from_b1.tsv) lines"
# submit_rv38.sh's batch arrays in the registered part order, with and without the contingency (DRY, a folder of made-up stage records)
FL=$W/$DR/fakelogs; mkdir -p $FL
echo b1 > $FL/released_rv38.txt; printf '0\tpilot\tstub.tar.gz\tstub\tstub\n' > $FL/backups_rv38.tsv
cp $DR/limits_from_pilot.tsv $FL/limits_rv38.tsv; printf 'l3i\nq7i\n' > $FL/contingency_rv38.txt
expect "submit_rv38_a1.sh DRY b1 with the contingency" 0 env DRY=1 DRY_LOGS=$FL bash code/rv38/submit_rv38_a1.sh b1
order=$(grep '^DRY: sbatch' $DR/last.out | sed -E 's/.*TAG=([a-z0-9]+),FORMS=([A-Z]+),.*/\2:\1/' | tr '\n' ' ')
[ "$order" = "SR:l3i SR:q7i SR:o7i SR:mn L:l3i L:q7i L:o7i L:mn T:l3i T:q7i T:o7i T:mn W:l3i W:q7i W:o7i W:mn " ] \
    && ok "batch 1 with the contingency: 16 arrays in the order SR, L, T, W ($order)" || no "array order: $order"
rm -f $FL/contingency_rv38.txt
expect "submit_rv38_a1.sh DRY b1 without the contingency, PART of SR and L" 0 env DRY=1 DRY_LOGS=$FL PART="SR L" bash code/rv38/submit_rv38_a1.sh b1
order=$(grep '^DRY: sbatch' $DR/last.out | sed -E 's/.*TAG=([a-z0-9]+),FORMS=([A-Z]+),.*/\2:\1/' | tr '\n' ' ')
[ "$order" = "SR:l3i SR:q7i SR:o7i SR:mn L:o7i L:mn " ] && ok "a part (SR, L) without the contingency: $order" || no "part order: $order"
# every process: the right program, files, model folder, settings, seeds and the offline Hub
$ANPY - $STUB_LOG_FILE $S <<'EOF' > $DR/calls_check.out 2>&1 && ok "every stand-in call: program, files, settings, seed, offline, no token ($(tail -1 $DR/calls_check.out))" || { no "stand-in calls"; tail -8 $DR/calls_check.out; }
import json, sys
calls = [json.loads(l) for l in open(sys.argv[1])]
S = sys.argv[2]
bad, n = [], 0
EV = {"l3i": "eval_one_start", "mn": "eval_one_start", "q7i": "eval_adapter", "o7i": "eval_adapter"}
SET = {"l3i": (None, None), "q7i": (None, None), "mn": ("1", "bfloat16"), "o7i": (None, "bfloat16")}
TRF = {"L": "data/prompts_rv32/train_known_real.jsonl", "W": "data/prompts_rv38/train_W.jsonl", "T": "data/prompts_rv38/train_T.jsonl",
       "SR": "data/prompts_rv38/train_SR.jsonl"}
for c in calls:
    e, a = c["env"], c["argv"]
    tag, form, seed = e["STUB_TAG"], e["STUB_FORM"], e["STUB_SEED"]
    n += 1
    if e["HF_HUB_OFFLINE"] != "1" or e["TRANSFORMERS_OFFLINE"] != "1" or e["HF_TOKEN"] or e["HUGGING_FACE_HUB_TOKEN"]:
        bad.append(("hub settings", c["prog"], e))
    if e["BASE_MODEL"] != f"/var/tmp/stub_rv38_{tag}":
        bad.append(("model folder", tag, e["BASE_MODEL"]))
    if (e["MERGE_SYSTEM"], e["COMPUTE_DTYPE"]) != SET[tag]:
        bad.append(("settings", tag, e["MERGE_SYSTEM"], e["COMPUTE_DTYPE"]))
    if c["prog"] in ("eval_one_start", "eval_adapter"):
        ad = a[a.index("--adapter") + 1]
        if "runs_rv38" in ad:
            if c["prog"] != EV[tag]:
                bad.append(("answer program", tag, c["prog"]))
            want = "16" if form in ("L", "T") else "24"
            if e["MAX_NEW"] != want:
                bad.append(("MAX_NEW", tag, form, e["MAX_NEW"]))
            if not ad.endswith(f"/{tag}/{form}_s{seed}"):
                bad.append(("adapter", tag, form, seed, ad))
            p = a[a.index("--prompts") + 1]
            if p not in ("data/prompts_rv32/test_all19.jsonl", "data/prompts_rv32/test_all25.jsonl"):
                bad.append(("answer prompts", p))
        elif e["MAX_NEW"] is not None:
            bad.append(("the reproduction must run at full length", tag, e["MAX_NEW"]))
    if c["prog"] == "train_adapter" and c["outputs"]:
        tr = a[a.index("--train") + 1]
        out = a[a.index("--out") + 1]
        if "anchor" in out:
            if tr != TRF["L"] or a[a.index("--seed") + 1] != "42":
                bad.append(("anchor training", tr))
        elif tr != TRF[form] or a[a.index("--seed") + 1] != seed or not out.endswith(f"/{tag}/{form}_s{seed}"):
            bad.append(("training", tag, form, seed, tr, out))
    if c["prog"] == "form_probs":
        bad.append(("the a1 job called the old scorer form_probs.py", tag, form, a))
    if c["prog"] in ("form_probs", "form_probs_a1") and "--form" in a and a[a.index("--form") + 1] != form and "runs_rv32" not in " ".join(a):
        bad.append(("scorer form", tag, form, a))
print("bad:", bad[:10])
print(f"{n} calls checked")
sys.exit(1 if bad else 0)
EOF
# 4b (a1). the rescore path: the first scoring by the registered job (rv38_job.sbatch, form_probs.py), then the pilot's T and SR
# tasks again through rv38_job_a1.sbatch, as the coordinator will run them after the fix
echo "== 4b. the rescore path (a1)"
S2=r$STAMP; OLDLOG=$W/$DR/stub_calls_first.jsonl; RLOG=$W/$DR/stub_calls_rescore.jsonl; mkdir -p $DR/joblogs_first $DR/joblogs_rescore
nfirst=0
for a in "${PILOT[@]}"; do
    read -r tag task forms tl <<< "$a"; fl=${forms//_/ }; n=$(echo $fl | wc -w)
    for ((i = 0; i < n; i++)); do
        o=$DR/joblogs_first/pr-rv38-pilot-$tag-$task-$i.out
        JOBF=code/rv38/rv38_job.sbatch STUB_LOG_FILE=$OLDLOG job $o $S2 $tag $task "$fl" 42 pilot $tl $i; rc=$?
        [ $rc = 0 ] && grep -q "^RV38 DONE" $o && nfirst=$((nfirst + 1)) || { no "first scoring stand-in $tag $task $i (exit $rc)"; tail -4 $o; }
    done
done
[ $nfirst = 17 ] && ok "first scoring by the registered job: 17 of 17 stand-in tasks done" || no "first scoring: $nfirst of 17"
R2=results_rv38_stub/${S2}_pilot
STUB_LOG_FILE=$RLOG job $DR/joblogs_rescore/refuse_done.out $S2 q7i train "T SR" 42 pilot 0:30:00 0; rc=$?
[ $rc = 2 ] && grep -q "already finished" $DR/joblogs_rescore/refuse_done.out && ok "a1 job refuses T while its finished marker is in place (exit 2)" \
    || { no "a1 job with T's marker in place (exit $rc)"; tail -3 $DR/joblogs_rescore/refuse_done.out; }
MA=$DR/moved_aside_first_scoring; mkdir -p $MA/q7i_marker_only
mv $R2/q7i/.done_train_T_s42 $MA/q7i_marker_only/
STUB_LOG_FILE=$RLOG job $DR/joblogs_rescore/refuse_rows.out $S2 q7i train "T SR" 42 pilot 0:30:00 0; rc=$?
[ $rc != 0 ] && grep -q "^RV38 REFUSED: existing output .*no matching .meta" $DR/joblogs_rescore/refuse_rows.out && [ ! -e $R2/q7i/.done_train_T_s42 ] \
    && ok "a1 job refuses T's rows written by form_probs.py (exit $rc, no finished marker)" \
    || { no "a1 job with T's old rows in place (exit $rc)"; tail -3 $DR/joblogs_rescore/refuse_rows.out; }
expect "submit_rv38_a1.sh DRY pilot-rescore refuses while the first scoring's T and SR files are in place" 1 \
    env DRY=1 RESCORE_ROOT=$R2 bash code/rv38/submit_rv38_a1.sh pilot-rescore
nmv=0
(cd $R2 && md5sum */SR_s42__test_all19.json */SR_s42__test_all25.json */SR_s42__test_all19.json.meta */SR_s42__test_all25.json.meta) > $DR/sr_answers_before.md5
for tag in l3i q7i o7i mn; do
    mkdir -p $MA/$tag/probs $MA/$tag/probs_check
    for f in T SR; do
        ans=""; [ $f = T ] && ans="$R2/$tag/T_s42__test_all*"  # T's answers are written again; SR's are kept (submit_rv38_a1.sh)
        for x in $R2/$tag/.done_train_${f}_s42 $R2/$tag/probs/${f}_s42__* $R2/$tag/probs_check/one_${f}_s42__* $R2/$tag/probs_check/full_${f}_s42__* \
                 $R2/$tag/probs_check/one_$f.log $R2/$tag/probs_check/full_$f.log $R2/$tag/probs/${f}_s42.log $ans; do
            [ -e $x ] || continue
            d=$MA/$tag; case $x in */probs/*) d=$MA/$tag/probs ;; */probs_check/*) d=$MA/$tag/probs_check ;; esac
            mv $x $d/ && nmv=$((nmv + 1))
        done
    done
done
echo "  moved aside $nmv files of the first T and SR scoring into $MA"
mkdir -p $MA/sr_answer_test && mv $R2/mn/SR_s42__test_all25.json $MA/sr_answer_test/
expect "submit_rv38_a1.sh DRY pilot-rescore refuses when form SR's answers were moved aside" 1 \
    env DRY=1 RESCORE_ROOT=$R2 bash code/rv38/submit_rv38_a1.sh pilot-rescore
grep -q "form SR's answers .* must stay in place" $DR/last.out && ok "the refusal names SR's answers" || no "SR answers refusal text"
mv $MA/sr_answer_test/SR_s42__test_all25.json $R2/mn/
expect "submit_rv38_a1.sh DRY pilot-rescore prints 4 arrays once the files are moved aside" 0 \
    env DRY=1 RESCORE_ROOT=$R2 bash code/rv38/submit_rv38_a1.sh pilot-rescore
grep "^DRY: sbatch" $DR/last.out | cut -c1-230
[ "$(grep -c '^DRY: sbatch' $DR/last.out)" = 4 ] && [ "$(grep '^DRY: sbatch' $DR/last.out | grep -c 'FORMS=T SR,SEEDS=42,STAGE=pilot,EXPECT_GPU=a5000,TASK=train code/rv38/rv38_job_a1.sbatch')" = 4 ] \
    && [ "$(grep '^DRY: sbatch' $DR/last.out | grep -c -- '-J pr-rv38-pilot ')" = 4 ] && ok "pilot-rescore: 4 arrays of T and SR, STAGE=pilot, the a1 job, named pr-rv38-pilot" \
    || no "pilot-rescore arrays"
nres=0
for a in "l3i 0:30:00" "q7i 0:30:00" "o7i 0:30:00" "mn 0:40:00"; do
    read -r tag tl <<< "$a"
    for i in 0 1; do
        o=$DR/joblogs_rescore/pr-rv38-pilot-$tag-train-T_SR-$i.out
        STUB_LOG_FILE=$RLOG job $o $S2 $tag train "T SR" 42 pilot $tl $i; rc=$?
        if [ $i = 0 ]; then want='grep -q "^ANSWER SECONDS" $o'; else want='! grep -q "^ANSWER SECONDS" $o && [ "$(grep -c "^exists, checked .*/SR_s42__test_all" $o)" = 2 ] && grep -q "; SLOTS 1;" $o'; fi
        if [ $rc = 0 ] && grep -q "^RV38 DONE" $o && ! grep -q "^TRAIN SECONDS" $o && eval "$want"; then nres=$((nres + 1))
        else no "rescore stand-in $tag $i (exit $rc; it must not train; T must answer again, SR must keep its answers with SLOTS 1)"; tail -4 $o; fi
    done
done
[ $nres = 8 ] && ok "rescore: 8 of 8 T and SR tasks done through the a1 job, none trained; T's answers written again, SR's kept (SLOTS 1)" || no "rescore: $nres of 8"
(cd $R2 && md5sum -c --quiet $W/$DR/sr_answers_before.md5) && ok "rescore: SR's 8 answer files and their records unchanged" || no "SR answers changed in the rescore"
$ANPY - $RLOG $R2 $MA <<'EOF' > $DR/rescore_check.out 2>&1 && ok "rescore: every scorer call is form_probs_a1.py; new rows carry its md5; answers equal the first ones ($(tail -1 $DR/rescore_check.out))" || { no "rescore records"; tail -8 $DR/rescore_check.out; }
import hashlib, json, sys
from pathlib import Path
log, R2, MA = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
calls = [json.loads(l) for l in open(log)]
bad = []
sc = [c for c in calls if c["prog"] in ("form_probs", "form_probs_a1", "result_probs")]
bad += [("scorer", c["prog"], c["argv"][:4]) for c in sc if c["prog"] != "form_probs_a1"]
bad += [("form", c["argv"]) for c in sc if c["argv"][c["argv"].index("--form") + 1] not in ("T", "SR")]
a1 = hashlib.md5(open("code/rv38/form_probs_a1.py", "rb").read()).hexdigest()
n = 0
for tag in ("l3i", "q7i", "o7i", "mn"):
    for f in ("T", "SR"):
        for t in ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask"):
            m = dict(l.rstrip("\n").split("\t", 1) for l in open(R2 / tag / "probs" / f"{f}_s42__{t}.json.meta"))
            n += 1
            if m.get("code_md5") != a1 or m.get("code") != "code/rv38/form_probs_a1.py":
                bad.append(("meta", tag, f, t, m.get("code"), m.get("code_md5")))
        for t in ("test_all19", "test_all25"):
            if f != "T":
                continue  # SR's answers were kept (checked by md5 above)
            new, old = R2 / tag / f"{f}_s42__{t}.json", MA / tag / f"{f}_s42__{t}.json"
            if hashlib.md5(new.read_bytes()).hexdigest() != hashlib.md5(old.read_bytes()).hexdigest():
                bad.append(("answers differ", tag, f, t))
print("bad:", bad[:8])
print(f"{len(sc)} scorer calls, {n} row records, 8 T answer files compared")
sys.exit(1 if bad else 0)
EOF
cp $DR/joblogs_first/*.out $DR/joblogs_rescore/ 2>/dev/null
mkdir -p $DR/joblogs_rescore/first_T_SR && for f in $DR/joblogs_rescore/pr-rv38-pilot-*-train-*.out; do
    case $(basename $f) in *T_SR*) ;; *) grep -qE " FORM (T|SR) SEED" $f && mv $f $DR/joblogs_rescore/first_T_SR/ ;; esac; done
expect "pilot reader on the rescored stand-in tree: no fault" 0 $ANPY -B code/rv38/read_rv38.py pilot --w $W --root $R2 \
    --runs runs_rv38_stub/${S2}_pilot --logs $DR/joblogs_rescore --out $DR/pilot_read_rescored.json
tail -3 $DR/last.out
expect "read_rv38_a1.py reprice on the rescored logs, training times from the first logs" 0 $ANPY -B code/rv38/read_rv38_a1.py reprice \
    --w $W --stage pilot --logs $DR/joblogs_rescore --first-logs $DR/joblogs_rescore/first_T_SR --elapsed-from-log --cut $W/$DR/cut.txt \
    --contingency $W/$DR/none.txt --limits-out $W/$DR/limits_rescored.tsv
cp $DR/last.out $DR/reprice_rescored.out
[ "$(grep -c '^REPRICE NOTE .*rescored pilot task' $DR/reprice_rescored.out)" = 8 ] && ! grep -q "not readable" $DR/reprice_rescored.out \
    && [ "$(grep -c '^REPRICE NOTE .* SR: answers kept; answer times' $DR/reprice_rescored.out)" = 4 ] \
    && [ "$(grep -c '^b1 ' $DR/limits_rescored.tsv)" = 14 ] && ok "a1 reprice: 8 rescored tasks take their first training times, SR's 4 also their answer times; 14 batch-1 limits" \
    || { no "a1 reprice on rescored logs"; grep "^REPRICE NOTE" $DR/reprice_rescored.out | head -4; }
$ANPY -B code/rv38/read_rv38_a1.py reprice --w $W --stage pilot --logs $DR/joblogs_rescore --elapsed-from-log --cut $W/$DR/cut.txt \
    --contingency $W/$DR/none.txt --limits-out $W/$DR/limits_rescored_nofirst.tsv > $DR/last.out 2>&1
[ "$(grep -c 'times not readable' $DR/last.out)" = 8 ] && ok "broken on purpose: without --first-logs the 8 rescored tasks cannot be read (fallback named)" \
    || no "reprice without first logs: $(grep -c 'times not readable' $DR/last.out) unreadable, wanted 8"

# refusals: each must stop the job (exit 2, "RV38 REFUSED") before any model call
refuse() {  # name sn tag task forms seeds stage tl i [VAR=value ...]
    local name=$1; shift
    job $DR/last.out "$@"; local rc=$?
    if [ $rc = 2 ] && grep -q "^RV38 REFUSED" $DR/last.out; then ok "refuses: $name ($(grep -m1 '^RV38 REFUSED' $DR/last.out | cut -c15-120))"
    else no "refuses: $name (exit $rc)"; tail -3 $DR/last.out; fi
}
R0=${S}r
refuse "a wrong card" $R0 l3i train "W T SR" 42 pilot 0:30:00 0 STUB_GPU="NVIDIA RTX A6000"
refuse "an unregistered model" $R0 g2i train "L" 42 pilot 0:30:00 0
refuse "an unregistered form (L for Llama-3-8B, whose label runs are reused)" $R0 l3i train "L" 42 pilot 0:30:00 0
refuse "an unregistered seed" $R0 o7i train "L" 45 pilot 0:30:00 0
refuse "a pilot seed other than 42" $R0 o7i train "L" 43 pilot 0:30:00 0
refuse "changed code" $R0 o7i train "L" 42 pilot 0:30:00 0 STUB_BREAK=md5
refuse "changed data" $R0 o7i train "L" 42 pilot 0:30:00 0 STUB_BREAK=md5data
refuse "a setting left in the job's environment" $R0 o7i train "L" 42 pilot 0:30:00 0 BASE_MODEL=x
refuse "HF_TOKEN set" $R0 o7i train "L" 42 pilot 0:30:00 0 HF_TOKEN=x
mkdir -p $DR/fakehome/.cache/huggingface && echo fake > $DR/fakehome/.cache/huggingface/token
refuse "a token file" $R0 o7i train "L" 42 pilot 0:30:00 0 HOME=$W/$DR/fakehome
refuse "a time limit above the registered rule" $R0 o7i train "L" 42 pilot 0:45:00 0
refuse "a time limit above the restated batch limit" $R0 o7i train "L" 43 b2 0:50:00 0
refuse "host memory under 64 GB" $R0 o7i train "L" 42 pilot 0:30:00 0 STUB_MEM=32000
refuse "a second run of a finished task" $S o7i train "L W T SR" 42 pilot 0:30:00 0
refuse "a check task outside l3i and q7i" $R0 mn check "L" 42 pilot 0:15:00 0
refuse "a training anchor outside the pilot" $R0 l3i anchor "L" 42 b1 0:45:00 0
refuse "an array task past the forms" $R0 o7i train "L" 42 pilot 0:30:00 1
cp -rp runs_rv38_stub/${S}_pilot runs_rv38_stub/${S}x_pilot 2>/dev/null; mkdir -p runs_rv38_stub/${S}x/o7i && cp -rp runs_rv38_stub/${S}_pilot/o7i/L_s42 runs_rv38_stub/${S}x/o7i/
echo "tampered" >> runs_rv38_stub/${S}x/o7i/L_s42/train_inputs_rv38.txt
refuse "a pilot adapter reused after a change of its training inputs" ${S}x o7i train "L" 42 b1 0:45:00 0
echo "W 44" > $DR/cut_w44.txt
refuse "a run that the run log lists as cut" ${S}c o7i train "L W T SR" 44 b3 0:45:00 1 STUB_CUT=$W/$DR/cut_w44.txt
refuse "batch 1 without the pilot's adapter" ${S}n o7i train "L" 42 b1 0:45:00 0
refuse "form L for Llama-3-8B at a batch without the contingency file" $R0 l3i train "L" 43 b2 0:45:00 0
echo mn > $DR/cont_bad.txt
refuse "a contingency file with a line other than l3i or q7i" $R0 l3i train "W" 43 b2 0:45:00 0 STUB_CONTINGENCY=$W/$DR/cont_bad.txt
printf 'l3i\nq7i\n' > $DR/contingency_p.txt
refuse "form L for Llama-3-8B at the pilot, even with the contingency file" $R0 l3i train "L" 42 pilot 0:30:00 0 STUB_CONTINGENCY=$W/$DR/contingency_p.txt
refuse "a check task over its 0:20:00 limit" $R0 l3i check "L" 42 pilot 0:21:00 0
# broken outputs: each must be caught (the job fails, or the reader reports the fault)
broken() {  # name break wanted-job-exit reader-fault-pattern [tag task forms tl]
    local name=$1 br=$2 want=$3 pat=$4 tag=${5:-o7i} task=${6:-train} forms=${7:-L} tl=${8:-0:30:00}
    local sn=${S}k$(echo $br | tr -cd 'a-z')
    job $DR/joblogs/pr-rv38-broken-$br.out $sn $tag $task "$forms" 42 pilot $tl 0 STUB_BREAK=$br; local rc=$?
    if [ "$want" = fail ]; then
        if [ $rc != 0 ] && ! grep -q "^RV38 DONE" $DR/joblogs/pr-rv38-broken-$br.out; then ok "catches $name (job exit $rc: $(grep -m1 -E 'FAILED|REFUSED' $DR/joblogs/pr-rv38-broken-$br.out | cut -c1-110))"
        else no "catches $name (job exit $rc)"; tail -3 $DR/joblogs/pr-rv38-broken-$br.out; fi
    else
        $ANPY -B code/rv38/read_rv38.py pilot --w $W --tags $tag --root results_rv38_stub/${sn}_pilot --runs runs_rv38_stub/${sn}_pilot \
            --logs $DR/joblogs --out $DR/broken_$br.json > $DR/broken_$br.out 2>&1
        if grep -q -- "$pat" $DR/broken_$br.out; then ok "catches $name (reader: $(grep -m1 -- "$pat" $DR/broken_$br.out | cut -c1-110))"
        else no "catches $name (reader did not report '$pat')"; tail -4 $DR/broken_$br.out; fi
    fi
}
broken "failed training (a non-finite loss)" train_nan fail ""
broken "a short answer file" short fail ""
broken "answers out of order" order fail ""
broken "a non-finite log-probability" nan fail ""
broken "a prefix mismatch" prefix fail ""
broken "a missing candidate row" missing fail ""
broken "a malformed first line" malformed pass "well formed 0.975"
broken "a reproduction miss" reproduce pass "reproduction 7 of 8"
broken "result_probs.py drifting from rv32's saved openings" rp_drift pass "reuse check" l3i check L 0:15:00
broken "a training anchor that does not reproduce rv32's losses" anchor pass "training anchor miss" l3i anchor L 0:20:00
broken "form SR's result lines holding 0.3 of the probability after a score" rmass pass "result lines' mass after a score 0.300 < 0.5" o7i train SR 0:30:00
grep -q "candidate mass (108 rows) 0.270 < 0.5" $DR/broken_rmass.out && ok "the same run's 108 rows' total (0.27) is caught too" || no "108 rows' total not caught"
# a check task 5e-4 off rv32's openings (inside 1e-3): the registered reading is "environment, continue", not a fault
job $DR/joblogs/pr-rv38-broken-rp_env.out ${S}kenv l3i check "L" 42 pilot 0:20:00 0 STUB_BREAK=rp_env
$ANPY -B code/rv38/read_rv38.py pilot --w $W --tags l3i --root results_rv38_stub/${S}kenv_pilot --runs runs_rv38_stub/${S}kenv_pilot --logs $DR/joblogs \
    --out $DR/broken_rp_env.json > $DR/broken_rp_env.out 2>&1
grep -q "^REUSE READING l3i: environment, continue" $DR/broken_rp_env.out && ! grep -q "FAULT l3i: .*reuse check" $DR/broken_rp_env.out \
    && ok "a check 5e-4 off rv32's openings reads 'environment, continue' with no reuse fault" || { no "environment reading"; grep -E "REUSE|reuse" $DR/broken_rp_env.out | head -3; }
# a retry that finds an output written by other code (its record's code md5 differs) must not keep it
cp -rp results_rv38_stub/${S}_pilot results_rv38_stub/${S}e_pilot && cp -rp runs_rv38_stub/${S}_pilot runs_rv38_stub/${S}e_pilot
rm -f results_rv38_stub/${S}e_pilot/o7i/.done_train_L_s42
sed -i 's/^code_md5\t.*/code_md5\t00000000000000000000000000000000/' results_rv38_stub/${S}e_pilot/o7i/L_s42__test_all19.json.meta
job $DR/joblogs/pr-rv38-broken-existing.out ${S}e o7i train "L W T SR" 42 pilot 0:30:00 0; rc=$?
[ $rc != 0 ] && ! grep -q "^RV38 DONE" $DR/joblogs/pr-rv38-broken-existing.out && grep -q "has no matching .meta" $DR/joblogs/pr-rv38-broken-existing.out \
    && ok "catches an existing output written by other code (job exit $rc: $(grep -m1 'has no matching' $DR/joblogs/pr-rv38-broken-existing.out | cut -c1-100))" \
    || { no "an existing output from other code was kept (exit $rc)"; tail -3 $DR/joblogs/pr-rv38-broken-existing.out; }
# a record whose training-file md5 does not match its slot
cp -rp results_rv38_stub/${S}_pilot results_rv38_stub/${S}m_pilot && cp -rp runs_rv38_stub/${S}_pilot runs_rv38_stub/${S}m_pilot
sed -i 's/^train_md5\t.*/train_md5\t00000000000000000000000000000000/' results_rv38_stub/${S}m_pilot/o7i/probs/W_s42__test_all19.json.meta
$ANPY -B code/rv38/read_rv38.py pilot --w $W --tags o7i --root results_rv38_stub/${S}m_pilot --runs runs_rv38_stub/${S}m_pilot --logs $DR/joblogs \
    --out $DR/broken_slot.json > $DR/broken_slot.out 2>&1
grep -q "does not match the slot" $DR/broken_slot.out && ok "catches a record whose training-file md5 does not match its slot" || no "slot mismatch not caught"

# 5. the registered analysis on stand-in scenarios ---------------------------------------------------------------------------------
echo "== 5. analysis scenarios"
AN=code/rv38/an/analysis
expect "stand-in scenarios written" 0 $ANPY -B code/rv38/stub_rv38_a1.py scenarios --prompts data/prompts_rv32 --out $DR/scen
SC=$DR/scen
run_an() {  # scenario results-dir rv32-dir runs drops out expect-json
    $ANPY -B $AN/rv38_s.py --results $2 --rv32 $3 --prompts data/prompts_rv32 --runs $4 --drops $5 --out $6 ${7:+--expect "$7"}
}
for x in a b c d e e2 f g h i j k l l2 m n o p q r s; do
    want=$($ANPY -c "import json; print(json.dumps(json.load(open('$SC/expect.json'))['$x']))")
    run_an $x $SC/$x/results $SC/$x/rv32 $SC/$x/runs.txt $SC/$x/drops.txt $SC/$x/out.json "$want" > $SC/$x/an.out 2>&1; rc=$?
    grep -E "^READINGS|pooled|EXPECTED" $SC/$x/an.out | sed "s/^/  ($x) /" | cut -c1-260
    [ $rc = 0 ] && ok "scenario ($x): readings as expected" || no "scenario ($x) (exit $rc)"
done
# broken on purpose: another scenario's expected readings against these outputs must fail
for pair in "a b" "b a" "c b" "f b" "g a" "h b" "m b" "l2 l" "e b" "e2 a" "k b" "o a" "p a" "q b" "r b" "s b" "o n"; do
    read -r x y <<< "$pair"
    want=$($ANPY -c "import json; print(json.dumps(json.load(open('$SC/expect.json'))['$y']))")
    run_an $x $SC/$x/results $SC/$x/rv32 $SC/$x/runs.txt $SC/$x/drops.txt $SC/$x/out_wrong.json "$want" > $SC/$x/an_wrong.out 2>&1; rc=$?
    [ $rc = 1 ] && ok "scenario ($x) against ($y)'s expected readings: refused as it should" || no "scenario ($x) against ($y)'s expectation passed (exit $rc)"
done
# scenario (d)'s widths: about twice the registered ones (pooled 90% half-width 0.075, per model 0.093; t at 20 df)
$ANPY - $SC/d/out.json $DR/last_w.out <<'EOF' && ok "scenario (d): widths at least 1.8 times the registered ones ($(tail -1 $DR/last_w.out))" || no "scenario (d): widths too narrow ($(tail -1 $DR/last_w.out))"
import json, sys
c = json.load(open(sys.argv[1]))["cells"]
half = lambda e: (e["ci90_n"][1] - e["ci90_n"][0]) / 2
p = [half(c["pooled"][t]) for t in ("SR-L", "ST-T", "W-L")]
m = [half(c[k][t]) for k in ("l3i", "mn") for t in ("SR-L", "ST-T", "W-L")]
msg = f"pooled mean half-width {sum(p) / 3:.3f} (registered 0.075), per model {sum(m) / 6:.3f} (registered 0.093)"
open(sys.argv[2], "w").write(msg + "\n")
sys.exit(0 if sum(p) / 3 >= 1.8 * 0.075 and sum(m) / 6 >= 1.8 * 0.093 else 1)
EOF
# the contingency (i): both and neither present must be refused; the cut (j): files that differ from the run list must be refused
grep -v contingency $SC/i/runs.txt > $SC/i/runs_no_contingency.txt
expect "contingency with rv32's files also present (both): refused" 3 run_an i $SC/i/results $SC/b/rv32 $SC/i/runs.txt $SC/i/drops.txt $SC/i/x.json ""
expect "no contingency line and no rv32 files (neither): refused" 3 run_an i $SC/i/results $SC/i/rv32 $SC/i/runs_no_contingency.txt $SC/i/drops.txt $SC/i/x.json ""
expect "a run list that still lists the cut W seed 44: refused" 3 run_an j $SC/j/results $SC/j/rv32 $SC/b/runs.txt $SC/j/drops.txt $SC/j/x.json ""
expect "W seed 44 present but not in the run list: refused" 3 run_an b $SC/b/results $SC/b/rv32 $SC/j/runs.txt $SC/b/drops.txt $SC/b/x.json ""
expect "a run with candidate mass under 0.5 that the drop list does not name: refused" 3 run_an n $SC/n/results $SC/n/rv32 $SC/n/runs.txt $SC/b/drops.txt $SC/n/x.json ""
expect "a form-SR run whose result lines hold under 0.5, not in the drop list: refused" 3 run_an q $SC/q/results $SC/q/rv32 $SC/q/runs.txt $SC/b/drops.txt $SC/q/x.json ""

# 7. flag calibration ------------------------------------------------------------------------------------------------------------
echo "== 7. flags"
expect "flag calibration: rv32 and rv36 raise no fault flag, rv33 raises the draw flag" 0 $ANPY -B code/rv38/read_rv38.py calibrate --w $W --out $DR/calibrate.json
tail -1 $DR/last.out
if [ -f dryrun_rv38/refs/o7i_known_real_s42__test_known25.json ]; then
    expect "batch 1's agreement references computed" 0 $ANPY -B code/rv38/read_rv38.py agree-refs --w $W --o7i-ref dryrun_rv38/refs/o7i_known_real_s42__test_known25.json --out $DR/agree_refs_rv38.json
    tail -1 $DR/last.out
fi

# 8. the guard --------------------------------------------------------------------------------------------------------------------
echo "== 8. guard"
expect "budget_rv38.py self-test" 0 $ANPY -B code/rv38/budget_rv38.py --self-test
expect "budget_rv38.py self-test with asserts stripped (python -O)" 0 $ANPY -B -O code/rv38/budget_rv38.py --self-test
expect "the guard on the real cluster refuses 40 GPU-hours for rv38 (cap 32)" 1 $ANPY -B code/rv38/budget_rv38.py --stage b1 --new-hours 40
tail -1 $DR/last.out
expect "the guard on the real cluster lets the pilot's 8.67 through" 0 $ANPY -B code/rv38/budget_rv38.py --stage pilot --new-hours 8.67
tail -1 $DR/last.out
expect "submit_rv38_a1.sh DRY pilot prints 7 arrays and submits nothing" 0 env DRY=1 bash code/rv38/submit_rv38_a1.sh pilot
grep -c "^DRY: sbatch" $DR/last.out | sed 's/^/  sbatch lines: /'; grep "^DRY" $DR/last.out | head -2 | cut -c1-200
expect "submit_rv38_a1.sh refuses batch 1 before it is released" 1 env DRY=1 bash code/rv38/submit_rv38_a1.sh b1

# 9. weights ----------------------------------------------------------------------------------------------------------------------
echo "== 9. weights"
for pair in "meta-llama--Meta-Llama-3-8B-Instruct 8afb486c" "mistralai--Mistral-Nemo-Instruct-2407 04d8a905" "Qwen--Qwen2.5-7B-Instruct a09a3545" \
            "allenai--OLMo-2-1124-7B-Instruct 470b1fba"; do
    read -r m rev <<< "$pair"; got=$(cat hf-cache/models--$m/refs/main 2>/dev/null)
    [[ $got == $rev* ]] && [ -f hf-cache/models--$m/snapshots/$got/config.json ] && ok "$m at $got (registered $rev), snapshot present" || no "$m: refs/main $got, want $rev"
done
ls $HOME/.cache/huggingface/token $HOME/.huggingface/token 2>/dev/null && no "a token file exists" || ok "no token file in the account"

echo "DRY RUN END $(TZ=America/New_York date '+%F %T %Z'): $NPASS passed, $NFAIL failed${FAILED:+ ($FAILED)}"
[ $NFAIL = 0 ] && echo "DRY RUN PASS" || { echo "DRY RUN FAIL"; exit 1; }
