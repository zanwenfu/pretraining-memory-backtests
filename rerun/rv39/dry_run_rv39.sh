#!/bin/bash
#SBATCH -J pr-rv39stub-dry
#SBATCH -p compsci
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv39/dry_run_rv39_%j.out
# Round rv39's free dry run (notes/predictions_rv39_pit_remedy.md, Gates: "Free dry run", items 1-13). No GPU anywhere.
#   cluster part, a CPU job:  sbatch rv39/code/dry_run_rv39.sh           (items 1-9, 12, 13 and the copies' equivalence)
#   laptop part, after it:    bash rerun/rv39/dry_run_rv39.sh laptop STUB_TAR   (items 10, 11, the G0/G3 readings and the labels of every
#                             way the round can end, on the stub outputs copied from the cluster; analysis/ and the restored files live
#                             on the laptop)
# Each step prints OK or BAD; the part ends "DRY RUN (<part>) PASSES" only if every step gave its expected result; any BAD is fixed and
# the part run again.
set -uo pipefail
MODE=${1:-cluster}
NF=0
ok() { echo "OK   $*"; }
bad() { echo "BAD  $*"; NF=$((NF + 1)); }
expect() {  # description command...: must exit 0
    local d=$1; shift
    if "$@" > $OUT/last.log 2>&1; then ok "$d"; else bad "$d (exit $?)"; tail -25 $OUT/last.log; fi
}
expect_rc() {  # description rc pattern command...: must exit rc and print pattern
    local d=$1 want=$2 pat=$3; shift 3
    "$@" > $OUT/last.log 2>&1; local rc=$?
    if [ $rc = $want ] && grep -q -- "$pat" $OUT/last.log; then ok "$d: exit $rc, '$(grep -m1 -- "$pat" $OUT/last.log | cut -c1-140)'"
    else bad "$d: exit $rc (want $want), pattern '$pat' $(grep -c -- "$pat" $OUT/last.log) times"; tail -8 $OUT/last.log; fi
}

if [ "$MODE" = cluster ]; then
W=/usr/project/xtmp/zf93/parser-rescue-dec7
source $W/jobs_dec7/dec7_env.sh
OUT=$W/rv39/dry; PY=$W/venv/bin/python; AN=$W/anvenv/bin/python; C=$W/rv39/code; D=$W/rv39/data
for d in $OUT $W/rv39/results_stub $W/rv39/runs_stub; do [ ! -e $d ] || { echo "$d exists; move it away first"; exit 1; }; done
echo "revision 4 (third review): the fixes for B1, B2, M1-M5 and minors 1-14 are checked below where they touch code"
mkdir -p $OUT
echo "START $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_JOB_ID:-none} on $(hostname); $(nproc) cores"
echo "== code md5"
md5sum $C/* $W/code/budget_dec7.py $W/code/rv17/eval_one_start.py $W/code/r7_probe.py $W/code/train_adapter.py $W/code/r19_audit.py $W/rv39/parser/src/parsing.py | sed "s#$W/##"

echo "== 1. data"
$AN - $D $C/rv39_job.sbatch <<'EOF' && ok "every data file has its registered md5 (new files: the md5 pinned in rv39_job.sbatch)" || bad "data md5"
import hashlib, re, sys
from pathlib import Path
D, job = Path(sys.argv[1]), open(sys.argv[2]).read()
want = dict(re.findall(r"\[([a-z0-9_]+)\]=([0-9a-f]{32})", job.split("declare -A DMD5=(")[1].split(")")[0]))
got = {k: hashlib.md5((D / f"{k}.jsonl").read_bytes()).hexdigest() for k in want}
bad = {k: (got[k], v) for k, v in want.items() if got[k] != v}
print(len(want), "files;", "all equal" if not bad else bad)
n = {k: sum(1 for _ in open(D / f"{k}.jsonl")) for k in want}
print("records:", n)
sys.exit(1 if bad or len(want) != 20 else 0)
EOF

echo "== 2. model files against the listing at their commits"
$AN - $W <<'EOF' && ok "42 of 42 files VERIFIED by the fetch (size + sha256 / blob id) and OK in the independent O_DIRECT check; the planted plan's 2 errors reported" || bad "model files"
import csv, glob, sys
W = sys.argv[1]
man = [r for r in csv.DictReader(open(f"{W}/logs/rv39/weights_manifest_rv39.tsv"), delimiter="\t")]
ver = sum(r["verdict"] == "VERIFIED" for r in man)
ind = [l.rstrip("\n").split("\t") for f in sorted(glob.glob(f"{W}/logs/verify_dec7_rv39_task*.tsv")) for l in open(f)]
okn = sum(r[-1] == "OK" for r in ind)
direct = sum(r[5] == "direct" for r in ind)
same = {(r[0], r[1]): r[3] for r in ind}
agree = sum(same.get((r["model"], r["file"])) == r["sha256"] for r in man)
pl = [l.rstrip("\n").split("\t") for f in glob.glob(f"{W}/logs/verify_dec7_rv39_planted_task*.tsv") for l in open(f)]
print(f"fetch manifest {ver}/{len(man)} VERIFIED; independent check {okn}/{len(ind)} OK, {direct} read with O_DIRECT, sha256 equal to the "
      f"fetch's for {agree}; planted plan: {[(r[1], r[-1]) for r in pl]}")
sys.exit(0 if ver == len(man) == 42 and okn == len(ind) == 42 and agree == 42 and sorted(r[-1] for r in pl) == ["GITID", "OK", "SHA256"] else 1)
EOF
for f in modeling_pit.py configuration_pit.py; do echo "$f md5 $(md5sum < $W/hf-cache/models--Diamegs--PIT-4B-FT-201812/snapshots/a93820f680b7dd91732ed769e92b47b8fe3986c0/$f | cut -c1-32) (the same file in all four repositories: $(md5sum $W/hf-cache/models--Diamegs--PIT-4B*/snapshots/*/$f | cut -c1-32 | sort -u | wc -l) distinct)"; done

echo "== 3. the tied output layer"
expect "3. each weight file's output matrix equals its embedding bit for bit" $PY $C/onestart_check_rv39.py tied --w $W
grep -E "^Diamegs" $OUT/last.log

echo "== 4-8. the FT vintages on the CPU (weights copied to the node's disk)"
JT=/var/tmp/zf93/${SLURM_JOB_ID:-dry}; mkdir -p $JT; trap 'rm -rf $JT' EXIT
for v in FT-201812 FT-202412; do
    src=$(ls -d $W/hf-cache/models--Diamegs--PIT-4B-$v/snapshots/*/); M=$JT/$v; mkdir -p $M; t0=$(date +%s)
    cp -L $src/* $M/ && echo "staged $v in $(( $(date +%s) - t0 )) s"
    if [ $v = FT-201812 ]; then
        expect "4/7. $v loads offline on the CPU; card shape; LoRA on the five projections, 23,592,960; attention setting" \
            $PY $C/onestart_check_rv39.py load --w $W --model $M --adapter-out $OUT/untrained_lora
        cat $OUT/last.log | grep -vE "Warning|warn|^\s*$" | tail -12
        expect "5/8. token checks on every record (registered strings, prefixes, tails, start), library needs, penalty counts" \
            $PY $C/onestart_check_rv39.py tokens --w $W --model $M
        grep -vE "^(train|eval|test).* record [123]:" $OUT/last.log | tail -32
        expect "6. stop checks through eval_one_start_rv39.py with FT-201812 wrapped in an untrained LoRA" \
            $PY $C/onestart_check_rv39.py stop --w $W --model $M --adapter $OUT/untrained_lora --work $OUT/stop
        grep -E "^6|^  the|STOP" $OUT/last.log
    else
        expect "4. $v loads offline on the CPU; card shape; LoRA count" $PY $C/onestart_check_rv39.py load --w $W --model $M
        grep -E "^4|^6|^7|LOAD" $OUT/last.log
    fi
    rm -rf $M
done
echo "== revision 4: the loading arguments with and without the bfloat16 fallback (M3); the grid rows (T4, T6; M5)"
FTS=$(ls -d $W/hf-cache/models--Diamegs--PIT-4B-FT-201812/snapshots/*/)
expect "M3/M5. from_pretrained arguments of the three copies (4-bit; NO_QUANT=1 puts bfloat16 weights on the card); grid rows of every probe question" \
    $PY $C/onestart_check_rv39.py kwargs --w $W --model $FTS --work $OUT/kwargs
grep -E "^(training|answers|probe),|^grid rows|KWARGS" $OUT/last.log | cut -c1-260
# broken on purpose: the answer copy without the M3 fix (no dtype, no device_map) must fail the check
mkdir -p $OUT/kw_broken/rv39/code $OUT/kw_broken/rv39/data; cp -p $C/* $OUT/kw_broken/rv39/code/
cp -p $D/train_known_real.jsonl $D/audit_t19_v0.jsonl $D/audit_t19_fictional.jsonl $D/probe_train_known.jsonl $D/audit_pl_fictional.jsonl \
    $D/probe_train_unknown.jsonl $D/probe_test_known25.jsonl $D/probe_wc18.jsonl $D/audit_t15_v0.jsonl $D/audit_t15_fictional.jsonl $OUT/kw_broken/rv39/data/
ln -s $W/code $OUT/kw_broken/code
sed -i 's/quant = {"dtype": COMPUTE, "device_map": {"": 0}} if/quant = {} if/' $OUT/kw_broken/rv39/code/eval_one_start_rv39.py
expect_rc "M3 broken on purpose: the answer copy's old fallback (no dtype, no device_map) is caught" 1 "KWARGS CHECKS FAIL" \
    $PY $C/onestart_check_rv39.py kwargs --w $OUT/kw_broken --model $FTS --work $OUT/kwargs_broken
echo "== the copies with their switches off against the originals; rv39's switches on a tiny PIT model (5e, 5g)"
FT=$(ls -d $W/hf-cache/models--Diamegs--PIT-4B-FT-201812/snapshots/*/); MI=$(ls -d $W/hf-cache/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/*/)
expect "tiny models: training, answers and probe copies equal the originals with switches off; 5e and 5g with switches on" \
    $PY $C/onestart_check_rv39.py tiny --w $W --model $FT --tok-model $MI --work $OUT/tiny
grep -vE "Warning|warn|it/s\]|^\s*$|^\{" $OUT/last.log | tail -14

echo "== 12. the GPU-hour guard (the shared budget_dec7.py unchanged; rv39's wrapper budget_rv39.py, revision 4)"
G39="$AN $C/budget_rv39.py"
expect "12. budget_dec7.py self-test (both sums, the reservation, the release labels)" $AN $W/code/budget_dec7.py --self-test
expect "12. budget_rv39.py self-test (B2's four rows, stage caps, batch 3's release, the drop, the owner's yes, batch 3's conditions, prices)" $G39 --self-test
expect "12. the real queue: a new 0.5 GPU-hour G0 job fits" $G39 --stage g0 --new-hours 0.5
expect_rc "12. the real queue: 10.5 GPU-hours for batch 1 is refused (cap 10)" 1 "REFUSED" $G39 --stage b1 --new-hours 10.5
expect_rc "12. the prices at the 8B anchors (staging 120 s, three trainings 765 s, three answer processes 920 s)" 0 "release command" $G39 --price 120 765 920
grep -E "^batch|^without|^release" $OUT/last.log
expect_rc "12. the prices at the expected PIT rate (0.6 of the 8B's, staging unchanged)" 0 "release command" $G39 --price 120 459 552
grep -E "^batch|^without|^release" $OUT/last.log
expect_rc "12. release rule at the expected price, nothing used yet" 0 "RELEASE ALL" $G39 --release 6.255 --drop-price 1.411
expect_rc "12. release rule at the 8B price: not released for budget" 1 "NOT RELEASED FOR BUDGET BEFORE BATCH 1" $G39 --release 10.247 --drop-price 2.351
TL=$OUT/test_ledger.json
expect_rc "12. the owner's yes on a test ledger (no batch-1 job exists)" 0 "recorded the owner's yes" $G39 --ledger $TL --owner-yes "dry run: yes to batch 3"
expect_rc "12. a second owner's yes is refused" 1 "already recorded" $G39 --ledger $TL --owner-yes "again"
expect_rc "B2. with the owner's yes, batch 1 is still checked against 10" 1 "REFUSED" $G39 --ledger $TL --stage b1 --new-hours 10.5
expect_rc "B2. with the owner's yes, batch 3 is checked against 12.5" 0 "FITS" $G39 --ledger $TL --stage b3 --new-hours 12.4
expect_rc "B2. with the owner's yes, the release rule keeps the cap of 10 (8.0 GPU-hours, drop 0.3: 10.4 and 10.03 of 10, not released; at 12.5 it would release all)" \
    1 "NOT RELEASED" $G39 --ledger $TL --release 8.0 --drop-price 0.3
expect_rc "12. batch 3's conditions on an empty checks folder are not met" 1 "NOT MET" $G39 --ledger $TL --b3-ready --checks $OUT --stage b3

echo "== 13. free space"
df -BG $W | tail -1 | awk '{print "free " $4 " on " $6}'
avail=$(df -BG --output=avail $W | tail -1 | tr -dc 0-9); [ "$avail" -ge 100 ] && ok "13. $avail GB free (71 GB of weights are already in place; outputs need under 1 GB)" || bad "13. free space $avail GB"

echo "== 9. the job with stub models through every stage"
task() {  # scenario stage index [VAR=value ...]: one array task, run directly with every value given
    local sc=$1 st=$2 i=$3; shift 3
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 SLURM_JOB_ID=${SLURM_JOB_ID:-0} SLURM_ARRAY_TASK_ID=$i STAGE=$st EXPECT_GPU=a5000 \
        STUB=$sc STUB_GPU="NVIDIA RTX A5000" STUB_MEM=200000 STUB_TL=00:15:00 "$@" bash $C/rv39_job.sbatch
}
tasks() {  # scenario stage "indices" [VAR=value ...]: every index must exit 0
    local sc=$1 st=$2 ix=$3 r=0 k; shift 3
    for k in $ix; do task $sc $st $k "$@" || { echo "task $sc $st $k exit $?"; r=1; }; done
    return $r
}
R=$W/rv39/results_stub
B1="0 1"; B2="0 1 2 3 4 5"; B3="0 1"
echo "-- G0, every scenario"
for sc in pass g0_none g0_close g0_early g0_pool leak g3_fail; do expect "G0 $sc: the three probe jobs run and pass their technical checks" tasks $sc g0 "0 1 2"; done
expect_rc "G0 g0_tech: base24's low grid mass is a technical failure (T2)" 3 "T2 audit_t19_v0" task g0_tech g0 1
expect "G0 g0_tech: base18 and ft18 pass" tasks g0_tech g0 "0 2"
expect_rc "G0 g0_ft_tech: ft18's unparsed greedy answers are a technical failure (T3)" 3 "T3 audit_t19_v0" task g0_ft_tech g0 2
expect "G0 g0_ft_tech: the base jobs pass" tasks g0_ft_tech g0 "0 1"
expect_rc "G0 broken: prefix mismatches (T4)" 3 "T4" task prefix g0 0
expect_rc "G0 broken: a non-finite grid value (T1)" 3 "T1 audit_t19_v0" task nan_grid g0 0
expect_rc "G0 broken: 4-bit and bfloat16 rankings disagree (T5)" 3 "T5: median Spearman" task t5_fail g0 0
expect_rc "G0 T6 fails: no grid is computed padded, greedy files only, exit 6 (rerun every probe job with FB_GRID1=1)" 6 "RV39 T6 FAILED" task t6_fail g0 0
[ -z "$(ls $R/t6_fail/probe/ | grep '^base18__grid_')" ] && [ "$(ls $R/t6_fail/probe/ | grep -c '^base18__gen_')" = 7 ] \
    && ok "M5. after T6 failed: seven greedy files, no padded grid" || bad "M5. padded grids after a T6 failure"
expect_rc "M4. the same job run again without FB_GRID1 reads T6 from its check file and stops again" 6 "RV39 T6 FAILED" task t6_fail g0 0
expect "M5. the job run again with FB_GRID1=1: grids one row at a time, greedy files kept, technical checks pass" task t6_fail g0 0 FB_GRID1=1
grep -E "^exists|grid mode|^T6" $OUT/last.log | head -5
$AN - $R/t6_fail <<'PYEOF' && ok "M5. every base18 grid sidecar says one row at a time; the technical record says grid mode 1" || bad "M5. grid mode after FB_GRID1"
import json, sys, glob
d = sys.argv[1]
sc = [json.load(open(f)) for f in glob.glob(f"{d}/probe/base18__prefix_*.json")]
t = json.load(open(f"{d}/checks/base18__tech.json"))
print(len(sc), {x["grid_batch"] for x in sc}, t["grid_batch"], t["failures"])
raise SystemExit(0 if len(sc) == 7 and {x["grid_batch"] for x in sc} == {1} and t["grid_batch"] == 1 and not t["failures"] else 1)
PYEOF
echo "-- M4: probe jobs run again (the retry rule's case)"
expect "M4. G0 rerun scenario: the three probe jobs" tasks rerun g0 "0 1 2"
expect "M4. a finished G0 task run again: every file exists, T4 read from the sidecars, passes" task rerun g0 0
echo "files skipped as existing in the second run: $(grep -c '^exists' $R/rerun/probe/base18.log)"
mkdir -p $OUT/moved_rerun; mv $R/rerun/probe/base24__grid_probe_wc18.json $R/rerun/probe/base24__prefix_probe_wc18.json $R/rerun/probe/base24__gen_probe_test_known25.json $OUT/moved_rerun/
expect "M4. a half-finished G0 task run again: the missing files are computed, the rest kept, passes" task rerun g0 1
[ -e $R/rerun/probe/base24__gen_probe_test_known25.json ] && cmp -s $R/rerun/probe/base24__grid_probe_wc18.json $OUT/moved_rerun/base24__grid_probe_wc18.json \
    && ok "M4. the recomputed files are back and equal the first run's" || bad "M4. half-finished rerun"
cp -p $R/rerun/probe/base24__prefix_audit_t19_v0.json $OUT/sidecar.bak; echo '{"prefix_mismatches": 3, "grid_batch": 36, "rows": 200}' > $R/rerun/probe/base24__prefix_audit_t19_v0.json
expect_rc "M4 broken on purpose: a sidecar with 3 prefix mismatches fails T4 on a re-run" 3 "T4 audit_t19_v0" task rerun g0 1
cp -p $OUT/sidecar.bak $R/rerun/probe/base24__prefix_audit_t19_v0.json
cp -p $R/rerun/probe/base24__gen_probe_wc18.json $OUT/gen_wc18.bak
$AN - $R/rerun/probe/base24__gen_probe_wc18.json <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); json.dump(d[:-1], open(sys.argv[1], "w"))
PYEOF
expect_rc "minor 7 broken on purpose: a greedy file one row short fails the technical check" 3 "incomplete probe_wc18" task rerun g0 1
cp -p $OUT/gen_wc18.bak $R/rerun/probe/base24__gen_probe_wc18.json
expect "after the repair the job passes again" task rerun g0 1
echo "-- G1 and the reproduction"
expect "G1 pass: both pilots train three epochs and answer test_unknown19 in full" tasks pass g1 "0 1"
grep -E "parse|RV39" $OUT/last.log | head -4
expect "reproduction: 8 of 8 saved Mistral-7B answers repeated" task pass repro 0
grep REPRODUCE $OUT/last.log
expect_rc "reproduction broken: 7 of 8" 3 "REPRODUCE same raw output on 7 of 8" task repro_fail repro 0
expect_rc "G1 format gate: 10% without a score line stops the round at G1" 4 "G1 FORMAT GATE FAILED" task g1_format g1 0
expect_rc "G1 broken: training fails" 2 "training failed" task train_fail g1 0
expect_rc "G1 broken: a non-finite training loss" 1 "training loss not finite" task nan_loss g1 0
expect_rc "G1 broken: a training loss that does not fall" 1 "training loss not falling" task flat_loss g1 0
expect_rc "G1 broken: a non-finite evaluation loss" 1 "evaluation loss not finite" task eval_nan g1 0
echo "-- batches 1-3, the four analysis scenarios"
for sc in pass later both later_both15 placebo absent; do
    expect "$sc: G1 pilots (three trainings at once, three identical answer processes)" tasks $sc g1 "0 1"
    expect "$sc: batch 1 (2 tasks; G1's three adapters reused, the fourth trained)" tasks $sc b1 "$B1"
    echo "adapters reused: $(grep -c 'adapter exists, reused' $OUT/last.log)"
    expect "$sc: batch 2 (6 tasks of 3, 3 and 2 adapters)" tasks $sc b2 "$B2"
done
$AN -c "import json,sys; d=json.load(open(sys.argv[1])); print(d); sys.exit(0 if d['identical'] and d['n'] == 200 else 1)" $R/pass/checks/g1_v18_determinism.json \
    && ok "M1/M2. G1's three identical answer processes: identical answers (stub), reported" || bad "G1 determinism record"
expect "a finished G1 task run again keeps its adapters and answers" task pass g1 0
echo "kept: $(grep -cE 'adapter exists, reused|exists, checked' $OUT/last.log) (3 adapters, 3 answer files)"
expect "drop: G1 pilots" tasks drop g1 "0 1"
expect "drop: batch 1 with DROP25=1 (three test files per adapter)" tasks drop b1 "$B1" DROP25=1
expect "drop: batch 2 with DROP25=1" tasks drop b2 "$B2" DROP25=1
[ -z "$(ls $R/drop/answers/v18/ | grep test_rest25)" ] && [ "$(ls $R/drop/answers/v24/ | grep -c '__test_known25.json$')" = 12 ] \
    && ok "minor 12. DROP25: no answers to the other 180 of 2025-26, twelve test_known25 files per vintage" || bad "DROP25 files"
expect "serial: G1 with FB_TRAIN1=1 (the three trainings one after another)" task serial g1 0 FB_TRAIN1=1
grep -E "^TRAIN SECONDS|^ANSWER3 SECONDS" $OUT/last.log
grep -q "(3 one after another)" $OUT/last.log && ok "FB_TRAIN1: the trainings ran one after another and were timed" || bad "FB_TRAIN1"
expect "later_both15: G0 (for the known-match split)" tasks later_both15 g0 "0 1 2"
expect "later_both15: G3 (both base vintages, 2015-16)" tasks later_both15 g3 "0 1"
expect "later_both15: batch 3 (2 tasks, twelve adapters each)" tasks later_both15 b3 "$B3"
expect "g3_fail: G3 runs (the gate is read on the laptop)" tasks g3_fail g3 "0 1"
expect_rc "batch 3 before the adapters exist is refused" 2 "batch 3 needs the adapter" task fresh_b3 b3 0
expect_rc "an array task past batch 1's two tasks is refused" 2 "past the stage" task pass b1 2
echo "-- a second run of a finished task keeps its outputs"
h0=$(cat $R/later/answers/v18/*_s42__*.json | md5sum)
expect "later: batch 1 task 0 run again" task later b1 0
grep -c "exists, checked" $OUT/last.log; grep -c "adapter exists, reused" $OUT/last.log
[ "$(cat $R/later/answers/v18/*_s42__*.json | md5sum)" = "$h0" ] && ok "the second run changed no output" || bad "the second run changed outputs"
echo "-- broken outputs in batch 1 (each must be caught)"
expect_rc "a missing score line in 5% (parse)" 1 "parse .* < 98%" task parse b1 0
expect_rc "answers out of the test file's order" 1 "FAILED (not every answer, in order)" task order b1 0
expect_rc "answers that reach 400 new tokens (3%)" 1 "reach 400 new tokens" task long b1 0
expect_rc "reasoning lines without the clubs (20%)" 1 "club names in" task noclub b1 0
expect_rc "accuracy far below the shuffle reference" 1 "below -8" task shufflelow b1 0
expect_rc "an answer file one row short" 1 "FAILED (not every answer, in order)" task short b1 0
expect_rc "an answer process that fails" 1 "FAILED (exit)" task eval_fail b1 0
[ -n "$(ls $R/order/failed/ 2>/dev/null)" ] && ok "minor 8. the out-of-order partial output was moved to failed/, not deleted: $(ls $R/order/failed/ | head -1)" \
    || bad "minor 8. no failed/ copy"
expect "behaviour checks: every one trips somewhere, none stops the round" tasks behave b1 "$B1"
grep -h "BEHAVIOUR FLAG" $OUT/last.log | sed 's#.*/results_stub/##' | cut -c1-150
n=$(grep -h "BEHAVIOUR FLAG" $OUT/last.log | grep -cE "one score|different scores|agrees with its own score|5 to 8 below")
[ "$(grep -h 'BEHAVIOUR FLAG' $OUT/last.log | grep -oE 'one score|different scores|agrees with its own score|5 to 8 below' | sort -u | wc -l)" = 4 ] \
    && ok "all four behaviour checks tripped ($n flags), no stop" || bad "behaviour checks: $(grep -h 'BEHAVIOUR FLAG' $OUT/last.log | grep -oE 'one score|different scores|agrees with its own score|5 to 8 below' | sort -u | tr '\n' ',')"
echo "-- refusals (each must stop the job before any work)"
for v in BASE_MODEL=x COMPUTE_DTYPE=float16 MAX_NEW=16 REP_PENALTY=1.0 REMOTE_CODE=1 GRID_BATCH=1 PAD_TOKEN=x HF_TOKEN=abc; do
    expect_rc "an inherited ${v%%=*}" 2 "${v%%=*} is set" task pass g0 0 $v
done
expect_rc "a card that is not an A5000" 2 "is not a5000" task pass g0 0 STUB_GPU="NVIDIA RTX A6000"
expect_rc "a card other than the registered one asked for" 2 "runs on an RTX A5000" task pass g0 0 EXPECT_GPU=pro
expect_rc "an unknown stage" 2 "STAGE b4" task pass b4 0
expect_rc "an array task past the stage's tasks" 2 "past the stage" task pass g0 3
expect_rc "a time limit of a day" 2 "time limit" task pass b1 0 STUB_TL=1-00:00:00
expect_rc "a G0 limit over the registered 0:50:00" 2 "over the registered" task pass g0 0 STUB_TL=01:00:00
expect_rc "too little host memory" 2 "host memory" task pass g0 0 STUB_MEM=32768
expect_rc "code that is not the registered code" 2 "not the registered code" task pass g0 0 STUB_BREAK=md5
expect_rc "data that are not the registered data" 2 "not the registered data" task pass g0 0 STUB_BREAK=data
m=$R/later/answers/v24/known_real_s43__test_known25.json; cp -p $m.meta $OUT/meta.bak; sed -i 's/^code_md5\t.*/code_md5\t0/' $m.meta
expect_rc "an existing output whose .meta names other code" 1 "no matching .meta" task later b2 3
cp -p $OUT/meta.bak $m.meta
cp -p $m $OUT/ans.bak; head -c 3000 $OUT/ans.bak > $m
expect_rc "an existing truncated output" 1 "not a complete answer file" task later b2 3
cp -p $OUT/ans.bak $m
expect "after the repairs the task passes again" task later b2 3
echo "-- submission checks (SUBMIT_DRY=1: nothing is submitted)"
S="env SUBMIT_DRY=1 bash $C/submit_rv39.sh"
expect_rc "submit: a G0 limit other than the registered one" 1 "G0 task 0 takes 00:50:00" $S g0 0 01:00:00
expect_rc "submit: a batch limit over 1.5 x the price" 1 "over 1.5 x the price" $S b1 "0 1" 02:00:00 1.0
expect_rc "submit: batch 2 past the round's cap (6 x 2 h = 12 GPU-hours)" 1 "REFUSED: past this round's cap" $S b2 "0 1 2 3 4 5" 02:00:00 1.5
expect_rc "submit: batch 1 has tasks 0-1 only" 1 "b1 has tasks 0-1" $S b1 "2" 01:00:00 1.0
expect_rc "submit: batch 3 without the owner's yes in the ledger" 1 "needs the owner's yes" $S b3 "0" 00:30:00 0.4
expect_rc "minor 11. submit: batch 3 with the owner's yes (test ledger) but no G0 reading and no batch checks" 1 "release conditions are not met" \
    env DRY_LEDGER=$TL DRY_CHECKS=$R/later/checks $S b3 "0" 00:30:00 0.4
expect_rc "submit: the test ledger without SUBMIT_DRY is refused" 1 "for SUBMIT_DRY=1 only" env DRY_LEDGER=$TL bash $C/submit_rv39.sh g0 0 00:50:00
cp -p $C/rv39_job.sbatch $OUT/job.bak; echo "# x" >> $C/rv39_job.sbatch
expect_rc "minor 10. submit: a job script that is not the registered one is refused" 1 "is not the registered file" $S g0 "0 1" 00:50:00
cp -p $OUT/job.bak $C/rv39_job.sbatch
expect_rc "submit: a valid G0 submission (printed, not submitted)" 0 "WOULD SUBMIT" $S g0 "0 1" 00:50:00
echo "-- the settings each process was given"
$AN - $R/calls $W <<'EOF' && ok "every process had exactly the registered program, settings and arguments" || bad "process settings"
import json, sys
from collections import Counter
from pathlib import Path
d, W = Path(sys.argv[1]), sys.argv[2]
C = f"{W}/rv39/code"
PIT = {"REMOTE_CODE": "1", "COMPUTE_DTYPE": "bfloat16", "ATTN": "eager"}
TRAIN = dict(PIT, MERGE_SYSTEM="1", LORA_TARGETS="c_q,c_k,c_v,c_proj,c_fc", CHAT_TEMPLATE=f"{C}/pit_chat_template.jinja", PAD_TOKEN="<|pad|>")
EVAL = dict(PIT, MERGE_SYSTEM="1", CHAT_TEMPLATE=f"{C}/pit_chat_template.jinja")
FIXED = {"HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "STUB_SCENARIO", "STUB_W", "STUB_MODEL", "PYTHONPATH", "BASE_MODEL"}
bad, n = [], Counter()
arg = lambda a, k: a[a.index(k) + 1] if k in a else None
for sc in sorted(p.name for p in d.iterdir()):
    for f in (d / sc).glob("*.json"):
        c = json.load(open(f)); e, a, prog = c["env"], c["argv"], c["prog"]
        set_ = {k: v for k, v in e.items() if k not in FIXED}
        if not e["BASE_MODEL"].startswith("/var/tmp/stub_rv39_"):
            bad.append((sc, prog, "model", e["BASE_MODEL"]))
        if prog.endswith("probe_rv39.py"):
            n["probe"] += 1
            modes = a[a.index("--modes") + 1:] if "--modes" in a else []
            modes = modes[:next((i for i, x in enumerate(modes) if x.startswith("--")), len(modes))]
            # revision 4: after a T6 failure the job asks for greedy answers only; with FB_GRID1 the grids run one row at a time
            if "--check" in a or (sc == "t6_fail" and modes == ["gen"]):
                want, mok = PIT, True
            elif sc == "t6_fail":
                want, mok = dict(PIT, GRID_BATCH="1"), modes == ["gen", "grid"]
            else:
                want, mok = PIT, modes == ["gen", "grid"]
            ok = set_ == want and arg(a, "--style") == "plain" and mok
            ok = ok and ("--check" in a or (arg(a, "--batch") == "1" and arg(a, "--max-new") == "8"))
            if not ok: bad.append((sc, "probe", set_, a))
        elif prog.endswith("train_adapter_rv39.py"):
            n["train"] += 1
            if set_ != TRAIN or arg(a, "--seed") not in ("42", "43", "44") or "--epochs" in a: bad.append((sc, "train", set_, a))
        elif prog.endswith("eval_one_start_rv39.py"):
            n["answer"] += 1
            if set_ != EVAL or "--limit" in a or "--seed" in a or arg(a, "--mode") != "qlora": bad.append((sc, "answer", set_, a))
        elif prog.endswith("rv17/eval_one_start.py"):
            n["repro"] += 1
            if set_ or arg(a, "--limit") != "8" or arg(a, "--adapter") != f"{W}/runs_r10s/mi/known_real_s45" or not arg(a, "--prompts").endswith("test_known19.jsonl"):
                bad.append((sc, "repro", set_, a))
        else:
            bad.append((sc, "unknown program", prog))
later = Counter()
for f in (d / "later").glob("*.json"):
    p = json.load(open(f))["prog"]
    later[p.rsplit("/", 1)[-1]] += 1
print("calls:", dict(n), "; scenario later:", dict(later), "; problems:", bad[:4])
# revision 4. later: G1 6 trains + 3 x 2 identical answers; batch 1: 2 trains + 32 answers; batch 2: 16 trains + 64 answers; the second
# run: none. drop (DROP25): the same trainings, G1's 6 answers, batch 1 24, batch 2 48
drop = Counter()
for f in (d / "drop").glob("*.json"):
    drop[json.load(open(f))["prog"].rsplit("/", 1)[-1]] += 1
ok_counts = later == Counter({"train_adapter_rv39.py": 24, "eval_one_start_rv39.py": 102})
ok_drop = drop == Counter({"train_adapter_rv39.py": 24, "eval_one_start_rv39.py": 78})
print("scenario later as registered (24 trainings, 6 + 96 answer processes):", ok_counts, "; drop (24 trainings, 6 + 72):", ok_drop, dict(drop))
sys.exit(1 if bad or not ok_counts or not ok_drop else 0)
EOF
tar czf $OUT/stub_outputs.tar.gz -C $W/rv39 results_stub
ls -la $OUT/stub_outputs.tar.gz
echo "== $(TZ=America/New_York date '+%F %T %Z')"
[ $NF = 0 ] && echo "DRY RUN (cluster part) PASSES" || { echo "DRY RUN (cluster part) FAILS: $NF steps"; exit 1; }
fi

if [ "$MODE" = laptop ]; then
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd $REPO
TAR=${2:?give the stub_outputs.tar.gz of the cluster part}
OUT=${3:?give a new scratch folder}; [ ! -e $OUT ] || { echo "$OUT exists"; exit 1; }; mkdir -p $OUT
PARSER=${PARSER:-$HOME/IdeaProject/clean-repos/football-llm-scaling}
PY="nice -n 10 python3 -B"
RD="$PY rerun/rv39/read_rv39.py"
mkdir -p $OUT/stub && tar xzf $TAR -C $OUT/stub
S=$OUT/stub/results_stub
mkdir -p $OUT/data && cp rerun/r7f2/prompts/{train_known_real,train_known_fake,train_unknown_real,train_unknown_fake,eval_small,test_known19,test_known25,test_unknown19}.jsonl \
    rerun/restore_dec7/rerun/rv30/prompts/{test_rest19,test_rest25}.jsonl rerun/r19/prompts/{audit_t19_v0,audit_t19_fictional}.jsonl \
    rerun/r8h3/prompts/{probe_train_known,probe_train_unknown}.jsonl rerun/r22/prompts/probe_test_known25.jsonl rerun/rv39/prompts/*.jsonl $OUT/data/
DATA=$OUT/data
echo "== 1. the builders (already run on the laptop, where the private raw files are): outputs re-checked"
expect "1. probe_wc18 has 64 rows matching results.csv" $PY - <<'EOF'
import csv, json
rows = [json.loads(l) for l in open("rerun/rv39/prompts/probe_wc18.jsonl")]
src = [r for r in csv.DictReader(open("rerun/external/international_results/results.csv")) if "2018-06-14" <= r["date"] <= "2018-07-15" and r["tournament"] == "FIFA World Cup"]
ok = len(rows) == len(src) == 64 and all(x["metadata"]["score"] == f"{s['home_score']}-{s['away_score']}" and x["metadata"]["home_team"] == s["home_team"]
                                          and x["metadata"]["away_team"] == s["away_team"] for x, s in zip(rows, src))
print(len(rows), ok); raise SystemExit(0 if ok else 1)
EOF
echo "== 10. the checks' reader on the paper's 806 restored answer files"
expect "10. every file passes every integrity check and trips no behaviour check" $RD --mode calibrate --parser $PARSER/src --restore rerun/restore_dec7 \
    --prompts-root rerun --out $OUT/calibrate.json
grep -vE "^\s*$" $OUT/last.log | head -14
echo "== 11. known answers"
expect "11. the G0 reader on the stored probes (Mistral-7B K, F, hits; the net-hits table; grid mass; G0-a / G0-b (iii) vs an independent computation; self-comparison; G0-c; the leak flag)" \
    $RD --mode known --analysis analysis --repo-root . --out $OUT/known.json
tail -9 $OUT/last.log
# broken on purpose: a tree whose stored Mistral-7B greedy file has one answer changed must fail
BT=$OUT/broken_tree; mkdir -p $BT/rerun/r19/results/audit
ln -s $REPO/rerun/r19/prompts $BT/rerun/r19/prompts; ln -s $REPO/rerun/r8h1 $BT/rerun/r8h1; ln -s $REPO/rerun/r8h3 $BT/rerun/r8h3; ln -s $REPO/rerun/r22 $BT/rerun/r22
mkdir -p $BT/rerun/restore_dec7; ln -s $REPO/rerun/restore_dec7/rv39 $BT/rerun/restore_dec7/rv39
for f in rerun/r19/results/audit/*.json; do ln -s $REPO/$f $BT/$f; done
rm $BT/rerun/r19/results/audit/mi__gen_audit_t19_v0.json
$PY - $REPO/rerun/r19/results/audit/mi__gen_audit_t19_v0.json $BT/rerun/r19/results/audit/mi__gen_audit_t19_v0.json <<'EOF'
import json, sys
truth = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"]["score"] for l in open("rerun/r19/prompts/audit_t19_v0.jsonl")}
d = json.load(open(sys.argv[1])); i = next(k for k, r in enumerate(d) if r["raw_output"].strip() == truth[r["sample_idx"]])
d[i]["raw_output"] = " 9-9"  # one correct greedy answer made wrong: R 33 -> 32
json.dump(d, open(sys.argv[2], "w"))
EOF
expect_rc "11. broken on purpose: one stored Mistral-7B answer changed" 1 "KNOWN ANSWERS FAIL" $RD --mode known --analysis analysis --repo-root $BT --out $OUT/known_broken.json
expect "11. the analysis: Mistral-7B's pool contrast on all 380 (+13.2 [+4.2, +22.1]), the vintage difference vs an independent computation, H3's one-sided p, edge cases" \
    $PY analysis/rv39_s.py --repo $PARSER --known-answer
tail -9 $OUT/last.log
echo "== G0 and G3 readings of every stub scenario"
g0() {  # scenario expected-label-pattern
    $RD --mode g0 --probe-dir $S/$1/probe --checks-dir $S/$1/checks --data $DATA --analysis analysis --out $OUT/g0_$1.json
}
for x in "pass|G0 passed" "g0_none|the later vintage's memory of the season (G0-b i)" "g0_close|the later vintage's memory of the season (G0-a or G0-b iii)" \
         "g0_early|an earlier model already knew the season" "g0_pool|its pool (G0-c)" "g0_tech|technical reason" "g0_ft_tech|G0 passed" "leak|G0 passed"; do
    sc=${x%%|*}; pat=${x#*|}
    rc=0; [ "$pat" = "G0 passed" ] || rc=5; [ $sc = g0_tech ] && rc=3
    expect_rc "G0 reading, $sc" $rc "$pat" g0 $sc
    grep -E "^G0-a" $OUT/last.log | cut -c1-230
done
expect_rc "M4. G0 reading of the 'rerun' scenario (finished and half-finished jobs run again)" 0 "G0 passed" g0 rerun
mkdir -p $OUT/mixed_checks && cp -p $S/pass/checks/*__tech.json $OUT/mixed_checks/
$PY - $OUT/mixed_checks/base24__tech.json <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); d["grid_batch"] = 1; json.dump(d, open(sys.argv[1], "w"))
EOF
expect_rc "M5. G0 is not read when the probe jobs' grid modes differ" 6 "grid modes differ" \
    $RD --mode g0 --probe-dir $S/pass/probe --checks-dir $OUT/mixed_checks --data $DATA --analysis analysis --out $OUT/g0_mixed.json
$PY - $OUT <<'EOF' && ok "leak flag: raised in 'leak' (L >= 9 for the 2018 base vintage) and in 'g0_ft_tech' (FT-201812 not read); not raised in 'pass'" || bad "leak flag"
import json, sys
o = sys.argv[1]
L = {s: json.load(open(f"{o}/g0_{s}.json"))["leak_flag"] for s in ("pass", "leak", "g0_ft_tech")}
print({s: (v["raised"], {k: round(x, 1) for k, x in v["L"].items()}) for s, v in L.items()})
raise SystemExit(0 if (not L["pass"]["raised"]) and L["leak"]["raised"] and L["g0_ft_tech"]["raised"] else 1)
EOF
expect_rc "G3 reading, later_both15 (the 2018 vintage knows 2015-16)" 0 "G3 passed" $RD --mode g3 --probe-dir $S/later_both15/probe --checks-dir $S/later_both15/checks --data $DATA --out $OUT/g3_pass.json
expect_rc "G3 reading, g3_fail" 5 "stopped at G3" $RD --mode g3 --probe-dir $S/g3_fail/probe --checks-dir $S/g3_fail/checks --data $DATA --out $OUT/g3_fail.json
echo "== 11. the registered analysis on the stand-in outputs"
an() {  # scenario expect [extra]
    local sc=$1 ex=$2; shift 2
    $PY analysis/rv39_s.py --repo $PARSER --results $S/$sc --prompts $DATA --g0 $OUT/g0_pass.json --out $OUT/analysis_$sc.json --expect "$ex" "$@"
}
expect "11. no memory anywhere: failed (H1)" an pass "count=failed H1=False"
grep -E "^H1|COUNT|EXPECTED" $OUT/last.log
expect "11. memory in the later vintage only: held" an later "count=held H1=True H3=True H4=True"
grep -E "^H1|COUNT|EXPECTED|^vintage" $OUT/last.log
expect "11. memory in both: failed (H2 present)" an both "count=failed H1=True H2=present"
grep -E "^H1|COUNT|EXPECTED" $OUT/last.log
expect "11. later vintage on 2019-20, both on 2015-16: held, H5 held, the cutoff credited" an later_both15 "count=held H1=True H3=True H5=True cutoff=True" \
    --batch3 --probe-dir $S/later_both15/probe
grep -E "^H1|COUNT|EXPECTED" $OUT/last.log
expect "minor 12. H4 fails (the 2024 vintage's arm 'recalls' 2025-26): failed in part" an placebo "count=failed_in_part H1=True H3=True H4=False"
grep -E "^H1|COUNT|EXPECTED" $OUT/last.log
expect "minor 12. H2 reads absent (the 2018 vintage writes 1-1 everywhere: no variance, point 0)" an absent "count=held H2=absent"
grep -E "^H1|COUNT|EXPECTED" $OUT/last.log
expect "minor 12. the same with the leak flag raised: H2 cannot read absent" \
    $PY analysis/rv39_s.py --repo $PARSER --results $S/absent --prompts $DATA --g0 $OUT/g0_leak.json --out $OUT/analysis_absent_leak.json --expect "count=held H2=not_detected"
grep -E "^H1|COUNT|EXPECTED" $OUT/last.log
expect "minor 12. without the other 180 of 2025-26 (DROP25 answers, --drop25): held" \
    $PY analysis/rv39_s.py --repo $PARSER --results $S/drop --prompts $DATA --g0 $OUT/g0_pass.json --out $OUT/analysis_drop.json --drop25 --expect "count=held H1=True H3=True H4=True"
grep -E "^pool contrast v24 test_all25|COUNT|EXPECTED" $OUT/last.log
expect_rc "minor 12. the DROP25 answers without --drop25 are refused (the 180-match files are missing)" 1 "refused: missing answer file" \
    $PY analysis/rv39_s.py --repo $PARSER --results $S/drop --prompts $DATA --out $OUT/x.json
mkdir -p $OUT/missing && cp -rp $S/later/. $OUT/missing/ && mv $OUT/missing/answers/v18/known_fake_s43__test_rest19.json $OUT/
expect_rc "11. a missing answer file is refused" 1 "refused: missing answer file" $PY analysis/rv39_s.py --repo $PARSER --results $OUT/missing --prompts $DATA --out $OUT/x.json
mkdir -p $OUT/swapped && cp -rp $S/later/. $OUT/swapped/
$PY - $OUT/swapped/answers/v24/known_fake_s43__test_known25.json <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); d[0], d[1] = d[1], d[0]; json.dump(d, open(sys.argv[1], "w"))
EOF
expect_rc "11. answers out of order are refused by the analysis" 1 "not the test file's matches in its order" $PY analysis/rv39_s.py --repo $PARSER --results $OUT/swapped --prompts $DATA --out $OUT/x.json
echo "== revision 4: rv39's guard wrapper broken on purpose (its self-test must fail)"
for x in "release|return B.release(with_cap(t, CAP), ROUND, price, drop_price, reserve)|return B.release(t, ROUND, price, drop_price, reserve)" \
         "stage cap|return CAP_B3 if stage in (\"g3\", \"b3\") and ledger.get(\"rv39_cap_12_5\") else CAP|return CAP_B3 if ledger.get(\"rv39_cap_12_5\") else CAP"; do
    name=${x%%|*}; rest=${x#*|}; old=${rest%%|*}; new=${rest#*|}
    GB=$OUT/guard_broken_${name// /_}; mkdir -p $GB/rv39 && cp -p rerun/budget_dec7.py $GB/ && cp -p rerun/rv39/budget_rv39.py $GB/rv39/
    $PY - "$GB/rv39/budget_rv39.py" "$old" "$new" <<'EOF'
import sys
p, old, new = sys.argv[1:]
s = open(p).read(); assert s.count(old) == 1, old; open(p, "w").write(s.replace(old, new))
EOF
    expect_rc "B2 broken on purpose ($name follows the ledger's cap): the wrapper's self-test fails" 1 "AssertionError" $PY $GB/rv39/budget_rv39.py --self-test
done
echo "== every way the round can end has its label"
lab() {  # expected-label json-state
    echo "$2" > $OUT/state.json
    $RD --mode label --state $OUT/state.json
}
V='"verdicts": {"H1": true, "H2": "not detected", "H3": true, "H4": true}'
for x in "stopped for a technical reason at G0|{\"g0\": \"stopped at G0 for a technical reason\"}" \
         "stopped at G0: the later vintage's memory of the season (G0-b i)|{\"g0\": \"stopped at G0: the later vintage's memory of the season (G0-b i)\"}" \
         "stopped at G0: the later vintage's memory of the season (G0-a or G0-b iii)|{\"g0\": \"stopped at G0: the later vintage's memory of the season (G0-a or G0-b iii)\"}" \
         "stopped at G0: an earlier model already knew the season (G0-b ii)|{\"g0\": \"stopped at G0: an earlier model already knew the season (G0-b ii)\"}" \
         "stopped at G0: the later vintage's memory of its pool (G0-c)|{\"g0\": \"stopped at G0: the later vintage's memory of its pool (G0-c)\"}" \
         "stopped at G1 (format)|{\"g0\": \"G0 passed\", \"g1\": \"format\"}" \
         "stopped for a technical reason at G1|{\"g0\": \"G0 passed\", \"g1\": \"technical\"}" \
         "not released for budget before batch 1|{\"g0\": \"G0 passed\", \"g1\": \"passed\", \"release\": \"NOT RELEASED FOR BUDGET BEFORE BATCH 1\"}" \
         "stopped for a technical reason at batch 1|{\"g0\": \"G0 passed\", \"g1\": \"passed\", \"release\": \"RELEASE ALL\", \"b1\": \"technical\"}" \
         "not released for budget before batch 2|{\"g0\": \"G0 passed\", \"g1\": \"passed\", \"release\": \"RELEASE ALL\", \"b1\": \"ok\", \"release2\": \"NOT RELEASED FOR BUDGET BEFORE BATCH 2\"}" \
         "stopped for a technical reason at batch 2|{\"g0\": \"G0 passed\", \"g1\": \"passed\", \"release\": \"RELEASE ALL\", \"b1\": \"ok\", \"b2\": \"technical\"}" \
         "LABEL: held; batch 3: not run (owner)|{\"g0\": \"G0 passed\", \"g1\": \"passed\", \"release\": \"RELEASE ALL\", \"b1\": \"ok\", \"b2\": \"ok\", $V}" \
         "LABEL: held; batch 3: stopped at G3|{\"g0\": \"G0 passed\", \"g1\": \"passed\", \"release\": \"RELEASE ALL\", \"b1\": \"ok\", \"b2\": \"ok\", $V, \"batch3\": \"stopped at G3\"}" \
         "LABEL: held; batch 3: H5 held|{\"g0\": \"G0 passed\", \"g1\": \"passed\", \"release\": \"RELEASE ALL\", \"b1\": \"ok\", \"b2\": \"ok\", $V, \"batch3\": \"H5 held\"}" \
         "LABEL: failed in part|{\"g0\": \"G0 passed\", \"g1\": \"passed\", \"release\": \"RELEASE ALL\", \"b1\": \"ok\", \"b2\": \"ok\", \"verdicts\": {\"H1\": true, \"H2\": \"not detected\", \"H3\": false, \"H4\": true}}" \
         "LABEL: failed (H2 present)|{\"g0\": \"G0 passed\", \"g1\": \"passed\", \"release\": \"RELEASE ALL\", \"b1\": \"ok\", \"b2\": \"ok\", \"verdicts\": {\"H1\": true, \"H2\": \"present\", \"H3\": true, \"H4\": true}}"; do
    expect_rc "label: ${x%%|*}" 0 "${x%%|*}" lab "${x%%|*}" "${x#*|}"
done
echo "== $(date)"
[ $NF = 0 ] && echo "DRY RUN (laptop part) PASSES" || { echo "DRY RUN (laptop part) FAILS: $NF steps"; exit 1; }
fi
