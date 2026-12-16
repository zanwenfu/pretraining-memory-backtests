#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv47/%x_%j.out
# Round rv47 free dry run, the parts that need no model (a CPU job, no GPU):  sbatch -J fin-rv47-dryrun -t 00:40:00 code/rv47/dry_run_rv47.sh
# Also runs on the laptop against a scratch mirror of the cluster folder (bash 3.2): RV47_W=<mirror> RV47_ANPY="python3 -I -B"
# STUB_QMD5SUMS=<md5 of the mirror's MD5SUMS> bash code/rv47/dry_run_rv47.sh (the mirror holds code/rv47, code/rv45/probe_rv45.py,
# code/budget_dec7.py, data/prompts_rv47, a stand-in hf-cache and logs/rv47).
#  1. the self-tests: the library, the guard (cap 13, fin-rv47- only), the readers;
#  2. the job with the stand-in (STUB=1) for every model through pilot, b1, b2 and b3: the right files, counts, cards and limits;
#  3. the job's refusals and the planted faults, each with its exit code (and the gate's verdict where the job finishes), including
#     review 2's: a cache error in the window memory check (pilot and b1), MEM_FALLBACK at b1, the truth-free batch reader;
#  4. submit_rv47.sh (DRY=1): the stamp, the stage gates, the pilot's two stop lines, the release files (13), the cut file, a dropped
#     seed (review 2, M5), MEM_FALLBACK's limits, Mistral-Small's batch 3 last, the A6000 for Mistral-Small, the limits in hh:mm:ss;
#  5. the analysis self-test (copied to code/rv47/rv47_s.py on the cluster) in the build's mode.
# Prints "DRY RUN rv47: ALL PASS" only if every check gives its expected result.
set -uo pipefail
if [ -n "${RV47_W:-}" ]; then W=$RV47_W; ANPY=${RV47_ANPY:-python3 -I -B}; LAPTOP=1; cd $W || exit 2
else source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh; ANPY=$W/anvenv/bin/python; fi
export RV47_W=$W RV47_ANPY="$ANPY"
D=$W/dryrun_rv47; [ -e $D ] && mv $D ${D}_old_$(date +%Y%m%d_%H%M%S); mkdir -p $D
MODE=${MODE:-draw}
FAILS=0; NPASS=0
ok() { echo "PASS $1"; NPASS=$((NPASS + 1)); }
bad() { echo "FAIL $1"; FAILS=$((FAILS + 1)); }
expect() {  # name, expected exit code, command...
    local name=$1 want=$2; shift 2
    "$@" > $D/last.out 2>&1; local rc=$?
    if [ "$rc" = "$want" ]; then ok "$name (exit $rc)"; else bad "$name: exit $rc, expected $want"; tail -5 $D/last.out; fi
}
J="bash code/rv47/rv47_job.sbatch"
BASE="STUB=1 RESULTS_DIR=$D/results RUNS_DIR=$D/runs GATES_DIR=$D/gates STUB_LIMITS=$D/limits.tsv"
# on the laptop the owner's own Hugging Face login exists, which the job rightly refuses; the stand-in jobs get a scratch HOME there
[ -n "${LAPTOP:-}" ] && { mkdir -p $D/home; BASE="$BASE HOME=$D/home"; }
for f in answer_rv47.py train_rv47.py tok_rv47.py cpi_rv47.py read_rv47.py stub_rv47.py budget_rv47.py rv47_job.sbatch submit_rv47.sh rv47_s.py; do
    echo "md5 $f $(md5sum < code/rv47/$f | cut -c1-32)"
done
echo "md5 MD5SUMS $(md5sum < data/prompts_rv47/MD5SUMS | cut -c1-32)"
# 1
expect "library self-test" 0 $ANPY code/rv47/cpi_rv47.py
expect "guard self-test" 0 $ANPY code/rv47/budget_rv47.py --self-test
expect "reader self-test" 0 $ANPY code/rv47/read_rv47.py selftest --scratch $D/reader
# 2: every model, every stage (batch limits written as the submit script would)
mkdir -p $D/gates
for TAG in l3b l31b mi q7b mn ms f24; do
    for STAGE in pilot b1 b2 b3; do
        [ $STAGE != pilot ] && printf '%s\t%s\t%s\n' $STAGE $TAG 01:00:00 >> $D/limits.tsv
        TL=00:45:00; [ $TAG = mn ] && TL=01:00:00; [ $TAG = ms ] && TL=01:30:00; [ $STAGE != pilot ] && TL=01:00:00
        expect "stand-in $TAG $STAGE" 0 env $BASE STUB_TL=$TL TAG=$TAG STAGE=$STAGE $J
        grep -q "^RV47 DONE" $D/last.out && grep -q "^READ CHECK PASS" $D/last.out || bad "stand-in $TAG $STAGE: no RV47 DONE / READ CHECK PASS"
        grep -q "^GATE $TAG $STAGE: PASS" $D/last.out || bad "stand-in $TAG $STAGE: gate not PASS"
        [ $STAGE = pilot ] && cp $D/results/$TAG/pilot.gate.json $D/gates/pilot_$TAG.json
        n=$($ANPY -c "import json; p = json.load(open('data/prompts_rv47/plan_rv47.json'))['stages']['$STAGE']; print(p['n_answers'], p['n_windows'])")
        got=$(cat $D/results/$TAG/$STAGE/answers_*.jsonl | wc -l | tr -d ' '); gw=$(cat $D/results/$TAG/$STAGE/windows_*.jsonl 2>/dev/null | wc -l | tr -d ' ')
        [ "$got $gw" = "$n" ] || bad "stand-in $TAG $STAGE: $got answers and $gw windows, plan $n"
        case $STAGE in b1) grep -q "^TRAIN SECONDS" $D/last.out && bad "b1 trained" ;; *) grep -q "^TRAIN SECONDS" $D/last.out || bad "$STAGE did not train" ;; esac
    done
done
grep -q "card: RTX a6000" $D/last.out || true
expect "pilot repeated in batch 1 (stand-in)" 0 $ANPY code/rv47/read_rv47.py repeat --pilot $D/results/q7b/pilot --batch $D/results/q7b/b1 --prompts data/prompts_rv47
expect "the truth-free batch reader (review 2, minor 8)" 0 $ANPY code/rv47/read_rv47.py batchread --out $D/results/q7b/b1 --prompts data/prompts_rv47 --stage b1
grep -q '^BATCH READ (truth-free) .*"p_sp1": {"n": 276' $D/last.out && ok "every batch file read without the truth" || bad "batchread output"
# 3: refusals
expect "refuses an existing output" 6 env $BASE STUB_TL=00:45:00 TAG=l3b STAGE=pilot $J
expect "the retry moves the old output and adapter aside" 0 env $BASE STUB_TL=00:45:00 RETRY=1 TAG=l3b STAGE=pilot $J
ls -d $D/results/l3b/pilot_old_* $D/runs/l3b/s42_old_* >/dev/null 2>&1 && ok "old output and adapter kept" || bad "old output or adapter not kept"
expect "refuses a bad stage" 2 env $BASE TAG=l3b STAGE=b4 $J
expect "refuses a bad tag" 2 env $BASE TAG=o7b STAGE=pilot $J
expect "refuses MEM_FALLBACK outside Mistral-Small" 2 env $BASE MEM_FALLBACK=1 TAG=mn STAGE=b2 $J
expect "refuses MEM_FALLBACK at b1, which trains nothing (review 2, minor 10)" 2 env $BASE MEM_FALLBACK=1 TAG=ms STAGE=b1 $J
expect "refuses Mistral-Small on an A5000" 8 env $BASE STUB_CARD="NVIDIA RTX A5000" STUB_TL=01:30:00 RESULTS_DIR=$D/r_bad TAG=ms STAGE=pilot $J
expect "refuses a 7-8B model on an A6000" 8 env $BASE STUB_CARD="NVIDIA RTX A6000" STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad TAG=q7b STAGE=pilot $J
expect "refuses a pilot limit above the registered one" 9 env $BASE STUB_TL=00:50:00 RESULTS_DIR=$D/r_bad TAG=q7b STAGE=pilot $J
expect "refuses a limit read as 30 seconds (0:30, an hh:mm:ss slip)" 9 env $BASE STUB_TL=0:30 RESULTS_DIR=$D/r_bad TAG=q7b STAGE=pilot $J
expect "refuses a batch with no registered limit" 9 env $BASE STUB_LIMITS=$D/nolimits.tsv STUB_TL=01:00:00 RESULTS_DIR=$D/r_bad TAG=q7b STAGE=b2 $J
expect "refuses b1 without the pilot's adapter" 10 env $BASE STUB_TL=01:00:00 RESULTS_DIR=$D/r_b1 RUNS_DIR=$D/runs_empty TAG=q7b STAGE=b1 $J
mkdir -p $D/runs_other/q7b && cp -R $D/runs/q7b/s42 $D/runs_other/q7b/ && echo "other inputs" > $D/runs_other/q7b/s42/train_inputs_rv47.txt
expect "refuses an adapter trained from other inputs" 10 env $BASE STUB_TL=01:00:00 RESULTS_DIR=$D/r_b1b RUNS_DIR=$D/runs_other TAG=q7b STAGE=b1 $J
mkdir -p $D/badprompts && cp data/prompts_rv47/* $D/badprompts/ && $ANPY -c "
p = '$D/badprompts/p_yp.jsonl'; s = open(p).read(); open(p, 'w').write(s.replace('Forecast month', 'Forecast  month', 1))"
expect "refuses a prompt file with a wrong md5" 5 env $BASE STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad PROMPTS_DIR=$D/badprompts TAG=q7b STAGE=pilot $J
cp code/rv47/PINNED_MD5_rv47.txt $D/pins_bad.txt && $ANPY -c "
p = '$D/pins_bad.txt'; L = open(p).read().splitlines(); L[0] = '0' * 32 + L[0][32:]; open(p, 'w').write(chr(10).join(L) + chr(10))"
expect "refuses a program that is not the pinned one" 5 env $BASE STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad PIN_FILE=$D/pins_bad.txt TAG=q7b STAGE=pilot $J
grep -q "is not the pinned one" $D/last.out && ok "the refusal names the program" || bad "the pin refusal message"
# another prompt build: one prompt changed AND its MD5SUMS rewritten to match (internally consistent), so only the fixed md5 of MD5SUMS
# (QMD5SUMS in the job) can refuse it; works whether QMD5SUMS is still FILL_AFTER_BUILD (with STUB_QMD5SUMS) or filled (cluster, Dec 14)
mkdir -p $D/otherbuild && cp data/prompts_rv47/* $D/otherbuild/ && $ANPY -c "
p = '$D/otherbuild/p_yp.jsonl'; s = open(p).read(); open(p, 'w').write(s.replace('Forecast month', 'Forecast  month', 1))" \
    && (cd $D/otherbuild && rm MD5SUMS && for f in $(ls | sort); do echo "$(md5sum < $f | cut -c1-32)  $f"; done > $D/otherbuild.md5 && mv $D/otherbuild.md5 MD5SUMS)
(cd $D/otherbuild && md5sum -c --quiet MD5SUMS) && ok "the planted other build is internally consistent" || bad "the planted other build's MD5SUMS"
expect "refuses another prompt build (MD5SUMS md5)" 5 env $BASE STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad PROMPTS_DIR=$D/otherbuild TAG=q7b STAGE=pilot $J
grep -q "MD5SUMS is not the fixed one" $D/last.out && ok "refused by the fixed md5 of MD5SUMS, not by a file check" || bad "the other-build refusal reason"
mkdir -p $D/emptycache
expect "refuses a missing model" 4 env $BASE HUB_CACHE_OVERRIDE=$D/emptycache STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad TAG=q7b STAGE=pilot $J
touch $D/fake_token
expect "refuses a token file" 3 env $BASE TOKEN_CHECK_EXTRA=$D/fake_token STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad TAG=q7b STAGE=pilot $J
expect "refuses a token variable" 3 env $BASE HF_TOKEN=x STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad TAG=q7b STAGE=pilot $J
# planted faults through the job (fresh folders each)
pl() { local name=$1 plant=$2 want=$3; shift 3
    expect "planted $name" $want env $BASE STUB_PLANT=$plant STUB_TL=00:45:00 RESULTS_DIR=$D/p_$plant/res RUNS_DIR=$D/p_$plant/runs TAG=q7b STAGE=pilot $J; }
pl "training writes no adapter: technical failure" noadapter 11
pl "a span check fails" span 12
pl "out of memory at the memory check" oom 14
pl "an answer file one line short: read check" short 7
grep -q "READ CHECK FAIL" $D/last.out && ok "the short file is named by the read check" || bad "short-file message"
pl "a record in another arithmetic: read check" arith16 7
grep -q "arithmetic 'bfloat16'" $D/last.out && ok "the refusal names the arithmetic" || bad "arithmetic message"
pl "a non-finite training loss: gate TERMINAL" nanloss 0
grep -q "^GATE q7b pilot: TERMINAL.*non-finite" $D/last.out && ok "non-finite loss is terminal" || bad "nanloss gate"
pl "a rising training loss: gate TERMINAL" rising 0
grep -q "^GATE q7b pilot: TERMINAL.*did not fall" $D/last.out && ok "rising loss is terminal" || bad "rising gate"
pl "a quarter of the answers in a wrong form: gate TERMINAL" badparse 0
grep -q "^GATE q7b pilot: TERMINAL.*exact form" $D/last.out && ok "parse share below 95% is terminal" || bad "badparse gate"
pl "the cached scorer's check fails: windows dropped, answers kept" scorerfail 0
grep -q "^GATE q7b pilot: PASS.*window measures are dropped" $D/last.out && ok "scorer failure drops the windows only" || bad "scorerfail gate"
[ -z "$(ls $D/p_scorerfail/res/q7b/pilot/windows_* 2>/dev/null)" ] && ok "no window file written after the failed check" || bad "windows written after a failed check"
# review 2, B1: a cache error in the window memory check (after a passed scorer check) drops the windows, never the answers
pl "a cache error in the window memory check (pilot): windows dropped, answers kept" cacheerr 0
mkdir -p $D/p_cacheerr/gates_b1 && cp $D/p_cacheerr/res/q7b/pilot.gate.json $D/p_cacheerr/gates_b1/pilot_q7b.json 2>/dev/null
grep -q "^GATE q7b pilot: PASS.*window measures are dropped for this model: the window memory check" $D/last.out && ok "the gate names the cache error" || bad "cacheerr gate"
[ -z "$(ls $D/p_cacheerr/res/q7b/pilot/windows_* 2>/dev/null)" ] && [ -n "$(ls $D/p_cacheerr/res/q7b/pilot/answers_* 2>/dev/null)" ] && ok "answers kept, no window file" || bad "cacheerr files"
expect "a cache error in the window memory check (b1, windows on from the pilot): windows dropped, answers kept" 0 env $BASE STUB_PLANT=cacheerr STUB_TL=01:00:00 RESULTS_DIR=$D/p_cacheerr_b1/res TAG=q7b STAGE=b1 $J
grep -q "^WINDOWS DROPPED q7b" $D/last.out && grep -q "^GATE q7b b1: PASS" $D/last.out && ok "b1 goes on without windows" || bad "cacheerr b1"
expect "a pilot whose windows were dropped turns the windows off at b1" 0 env $BASE STUB_TL=01:00:00 RESULTS_DIR=$D/p_cacheerr/res RUNS_DIR=$D/p_cacheerr/runs GATES_DIR=$D/p_cacheerr/gates_b1 TAG=q7b STAGE=b1 $J
grep -q "windows no" $D/last.out && ok "windows off at b1 after the pilot dropped them" || bad "b1 window decision"
mkdir -p $D/gates_copy
for TAG in l3b l31b mi q7b mn ms; do
    TL=00:45:00; [ $TAG = mn ] && TL=01:00:00; [ $TAG = ms ] && TL=01:30:00
    expect "planted copy-last-month answers ($TAG)" 0 env $BASE STUB_PLANT=copy STUB_TL=$TL RESULTS_DIR=$D/p_copy/res RUNS_DIR=$D/p_copy/runs TAG=$TAG STAGE=pilot $J
    cp $D/p_copy/res/$TAG/pilot.gate.json $D/gates_copy/pilot_$TAG.json
done
expect "the truth-free pilot stop fires on copying models" 1 $ANPY code/rv47/read_rv47.py pilot-stop --gates $D/gates_copy
expect "the truth-free pilot stop is silent on the stand-in" 0 $ANPY code/rv47/read_rv47.py pilot-stop --gates $D/gates
# 4: submit (DRY)
S="bash code/rv47/submit_rv47.sh"
mkdir -p $D/sg $D/plogs; : > $D/backups.tsv; echo "registration md5 test" > $D/stamp.txt; : > $D/nostamp.txt; : > $D/sublim.tsv
SUB="DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/sg BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/rel.txt RELEASE_B2_FILE=$D/rel2.txt RELEASE_B3_FILE=$D/rel3.txt PILOT_READ_FILE=$D/pread.txt CUT_FILE=$D/cut.txt LIMITS_FILE=$D/sublim.tsv JOBS_FILE=$D/jobs.tsv DROPPED_FILE=$D/dropped.txt"
expect "submit refuses without the stamp" 1 env DRY=1 STAMP_FILE=$D/nostamp.txt $S pilot l3b
expect "submit pilot, all seven (DRY)" 0 env $SUB $S pilot l3b l31b mi q7b mn ms f24
grep -q "fin-rv47-pilot-ms -p compsci-gpu --gres=gpu:a6000:1 .* -t 01:30:00" $D/last.out && grep -q "fin-rv47-pilot-mn .*gpu:a5000:1 .* -t 01:00:00" $D/last.out \
    && grep -q "fin-rv47-pilot-l3b .*gpu:a5000:1 .* -t 00:45:00" $D/last.out && grep -q "fin-rv47-pilot-f24 .* -t 00:45:00" $D/last.out \
    && grep -q -- "--exclude=compsci-cluster-fitz-01,compsci-cluster-fitz-20,compsci-cluster-fitz-31,compsci-cluster-fitz-32,compsci-cluster-fitz-33,compsci-cluster-fitz-34" $D/last.out \
    && ok "pilot limits (hh:mm:ss), cards and exclusions as registered" || bad "pilot limits or cards"
grep -q "DRY: guard for the whole call (7 jobs" $D/last.out && ok "the guard sees the whole call first" || bad "no whole-call guard line"
expect "submit refuses stage b4" 2 env $SUB $S b4 l3b
cp $D/results/q7b/pilot.gate.json $D/sg/pilot_q7b.json
env $BASE STUB_TL=00:45:00 RESULTS_DIR=$D/r_lim RUNS_DIR=$D/runs_lim TAG=q7b STAGE=pilot $J > $D/plogs/fin-rv47-pilot-q7b-1.out 2>&1
expect "b1 refused without a verified backup" 1 env $SUB $S b1 q7b
printf '%s\tpilot\t%s\tVERIFIED\tgdrive-new:x\tabc\n' "$(date '+%F %T')" "$(date +%s)" > $D/backups.tsv
expect "b1 refused without the pilot's stop lines" 1 env $SUB $S b1 q7b
printf 'NO PILOT STOP\n' > $D/pread.txt
expect "b1 refused with only the truth-free stop line" 1 env $SUB $S b1 q7b
printf 'NO PILOT STOP\nNO SKILL STOP\n' > $D/pread.txt
expect "b1 refused without the release file" 1 env $SUB $S b1 q7b
echo "release 13.2" > $D/rel.txt
expect "b1 refused at 13.2" 1 env $SUB $S b1 q7b
echo "release 9.1" > $D/rel.txt
expect "b1 at 9.1 (DRY)" 0 env $SUB $S b1 q7b
grep -qE "fin-rv47-b1-q7b .* -t [0-9]{2}:[0-9]{2}:00 " $D/last.out && ok "batch limit in hh:mm:ss" || { bad "batch limit form"; grep "b1-q7b" $D/last.out; }
grep -qE "^b1	q7b	[0-9]{2}:[0-9]{2}:00$" $D/sublim.tsv && ok "the batch limit is written for the job to read" || bad "limits file line"
echo '{"verdict": "TERMINAL"}' > $D/sg/pilot_q7b.json
expect "b1 refused with a TERMINAL pilot gate" 1 env $SUB $S b1 q7b
cp $D/results/q7b/pilot.gate.json $D/sg/pilot_q7b.json
echo "q7b b1" > $D/cut.txt
expect "b1 refused for a cut run" 1 env $SUB $S b1 q7b
: > $D/cut.txt
cp $D/results/q7b/b1.gate.json $D/sg/b1_q7b.json; printf '%s\tb1\t%s\tVERIFIED\tgdrive-new:x\tabc\n' "$(date '+%F %T')" "$(date +%s)" >> $D/backups.tsv
expect "b2 refused without its own release file" 1 env $SUB $S b2 q7b
# review 2, M5: a second technical failure drops only that seed
echo "q7b b2" > $D/dropped.txt
expect "a dropped stage is refused" 1 env $SUB $S b2 q7b
echo "q7b b1" > $D/dropped.txt; echo "release 9.4" > $D/rel2.txt; mv $D/sg/b1_q7b.json $D/sg/b1_q7b.json.aside
expect "b2 goes on after b1 was dropped, on the pilot's gate and backup (DRY)" 0 env $SUB $S b2 q7b
grep -q "was dropped (second failure); checking the pilot instead" $D/last.out && ok "the dropped b1 named; the pilot checked instead" || bad "dropped message"
mv $D/sg/b1_q7b.json.aside $D/sg/b1_q7b.json; : > $D/dropped.txt; rm -f $D/rel2.txt; grep -v "^b2	q7b	" $D/sublim.tsv > $D/sublim2.tsv; mv $D/sublim2.tsv $D/sublim.tsv
expect "MEM_FALLBACK refused for a model other than Mistral-Small (submit)" 1 env $SUB MEM_FALLBACK=1 $S pilot q7b
grep -q "MEM_FALLBACK is Mistral-Small's retry after a training out-of-memory" $D/last.out && ok "the MEM_FALLBACK refusal is named" || bad "MEM_FALLBACK message"
echo "release 9.4" > $D/rel2.txt
expect "b2 with its release (DRY)" 0 env $SUB $S b2 q7b
env $BASE STUB_TL=01:30:00 RESULTS_DIR=$D/r_lim RUNS_DIR=$D/runs_lim TAG=ms STAGE=pilot $J > $D/plogs/fin-rv47-pilot-ms-1.out 2>&1
for TAG in ms q7b; do cp $D/results/$TAG/b2.gate.json $D/sg/b2_$TAG.json; done
cp $D/results/ms/pilot.gate.json $D/sg/pilot_ms.json
expect "MEM_FALLBACK refused at b1 for Mistral-Small (submit; b1 trains nothing)" 1 env $SUB MEM_FALLBACK=1 $S b1 ms
grep -q "MEM_FALLBACK is Mistral-Small's retry after a training out-of-memory" $D/last.out && ok "refused for MEM_FALLBACK, not for a gate" || bad "ms b1 MEM_FALLBACK reason"
printf '%s\tb2\t%s\tVERIFIED\tgdrive-new:x\tabc\n' "$(date '+%F %T')" "$(date +%s)" >> $D/backups.tsv; echo "release 10.5" > $D/rel3.txt
expect "b3 refuses Mistral-Small together with others" 1 env $SUB $S b3 q7b ms
echo "fin-rv47-b3-q7b" > $D/sq_others.txt
expect "b3 refuses Mistral-Small while another b3 job is pending" 1 env $SUB DRY_SQUEUE=$D/sq_others.txt $S b3 ms
expect "b3 Mistral-Small alone, the others ended (DRY)" 0 env $SUB DRY_SQUEUE=/dev/null $S b3 ms
grep -q "fin-rv47-b3-ms .*gpu:a6000:1" $D/last.out && ok "Mistral-Small's batch 3 on the A6000" || bad "ms b3 card"
printf 'b3\tms\t00:01:00\n' >> $D/sublim.tsv
expect "refuses to change a written batch limit" 1 env $SUB DRY_SQUEUE=/dev/null $S b3 ms
# 5: the analysis
if [ -f code/rv47/rv47_s.py ] && [ -f data/items_rv47.jsonl ]; then
    expect "analysis self-test ($MODE)" 0 $ANPY code/rv47/rv47_s.py --self-test --items data/items_rv47.jsonl --mode $MODE --scratch $D/analysis_stage
    grep -q "^SELF-TEST PASSES" $D/last.out && ok "every scenario reads as registered" || bad "no SELF-TEST PASSES line"
else
    echo "NOTE: the analysis self-test runs on the laptop (data/items_rv47.jsonl holds the truth and stays there)"
fi
[ -s logs/rv47/stamp_rv47.txt ] && bad "a real stamp record exists before the stamp" || ok "no real stamp record (no GPU job can be submitted)"
echo "DRY RUN rv47: $([ $FAILS = 0 ] && echo "ALL PASS ($NPASS checks)" || echo "$FAILS FAILURES ($NPASS passed)")"
exit $([ $FAILS = 0 ] && echo 0 || echo 1)
