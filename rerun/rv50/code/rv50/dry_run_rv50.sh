#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv50/%x_%j.out
# Round rv50 free dry run, the parts that need no model (a CPU job, no GPU):  sbatch -J fin-rv50-dryrun -t 00:40:00 code/rv50/dry_run_rv50.sh
# Also runs on the laptop against a scratch mirror of the cluster folder (bash 3.2): RV50_W=<mirror> RV50_ANPY="python3 -I -B"
# bash code/rv50/dry_run_rv50.sh (the mirror holds code/rv50, code/rv45/probe_rv45.py, code/budget_dec7.py, data/prompts_rv50, a
# stand-in hf-cache and logs/rv50; on the laptop also code/rv50/rv50_s.py and data/items_rv50.jsonl for the analysis self-test).
# A copy of rv47's dry run (rerun/rv47/code/rv47/dry_run_rv47.sh, md5 7d862c750000c0ec734d72417059b527) with rv50's changes: the four
# models; no window checks and no window plants (scorerfail, cacheerr, span); a line plant; the copying stop at two of three; the
# release file's one form ("release <total>") and the limits file created by the submit script itself (rv47's run lessons).
#  1. the self-tests: the library, the guard (cap 13, fin-rv47- and fin-rv50- together), the readers;
#  2. the job with the stand-in (STUB=1) for every model through pilot, b1, b2 and b3: the right files, counts, cards and limits;
#  3. the job's refusals and the planted faults, each with its exit code (and the gate's verdict where the job finishes);
#  4. submit_rv50.sh (DRY=1): the stamp, the stage gates, the pilot's two stop lines, the release files (13, one form), the cut file,
#     a dropped seed, MEM_FALLBACK's limits, Mistral-Small's batch 3 last, the A6000 for Mistral-Small, the limits in hh:mm:ss, the
#     limits file created when missing;
#  5. the analysis self-test (copied to code/rv50/rv50_s.py) where the items file is (the laptop).
# Prints "DRY RUN rv50: ALL PASS" only if every check gives its expected result.
set -uo pipefail
if [ -n "${RV50_W:-}" ]; then W=$RV50_W; ANPY=${RV50_ANPY:-python3 -I -B}; LAPTOP=1; cd $W || exit 2
else source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh; ANPY=$W/anvenv/bin/python; fi
export RV50_W=$W RV50_ANPY="$ANPY"
D=$W/dryrun_rv50; [ -e $D ] && mv $D ${D}_old_$(date +%Y%m%d_%H%M%S); mkdir -p $D
FAILS=0; NPASS=0
ok() { echo "PASS $1"; NPASS=$((NPASS + 1)); }
bad() { echo "FAIL $1"; FAILS=$((FAILS + 1)); }
expect() {  # name, expected exit code, command...
    local name=$1 want=$2; shift 2
    "$@" > $D/last.out 2>&1; local rc=$?
    if [ "$rc" = "$want" ]; then ok "$name (exit $rc)"; else bad "$name: exit $rc, expected $want"; tail -5 $D/last.out; fi
}
J="bash code/rv50/rv50_job.sbatch"
BASE="STUB=1 RESULTS_DIR=$D/results RUNS_DIR=$D/runs GATES_DIR=$D/gates STUB_LIMITS=$D/limits.tsv"
# on the laptop the owner's own Hugging Face login exists, which the job rightly refuses; the stand-in jobs get a scratch HOME there
[ -n "${LAPTOP:-}" ] && { mkdir -p $D/home; BASE="$BASE HOME=$D/home"; }
for f in answer_rv50.py train_rv50.py tok_rv50.py cpi_rv50.py read_rv50.py stub_rv50.py budget_rv50.py rv50_job.sbatch submit_rv50.sh; do
    echo "md5 $f $(md5sum < code/rv50/$f | cut -c1-32)"
done
echo "md5 MD5SUMS $(md5sum < data/prompts_rv50/MD5SUMS | cut -c1-32)"
# 1
expect "library self-test" 0 $ANPY code/rv50/cpi_rv50.py
expect "guard self-test" 0 $ANPY code/rv50/budget_rv50.py --self-test
expect "reader self-test" 0 $ANPY code/rv50/read_rv50.py selftest --scratch $D/reader
# the guard on saved accounting: rv47's 5.626 GPU-hours used, then a new limit that fits (7.37) and one that does not (7.38)
printf '1|fin-rv47-pilot-ms|COMPLETED|20254|billing=4,cpu=4,gres/gpu=1,mem=48G,node=1|2026-12-14T12:46:00\n2|pr-rv46-b1-x|COMPLETED|36000|billing=4,cpu=4,gres/gpu=1,mem=48G,node=1|2026-12-14T09:00:00\n' > $D/sacct.txt
: > $D/squeue.txt
expect "the guard: rv47's 5.626 used + 7.37 new fits 13" 0 $ANPY code/rv50/budget_rv50.py --from-files $D/sacct.txt $D/squeue.txt --new-hours 7.37
expect "the guard: rv47's 5.626 used + 7.38 new is refused (over 13)" 1 $ANPY code/rv50/budget_rv50.py --from-files $D/sacct.txt $D/squeue.txt --new-hours 7.38
# 2: every model, every stage (batch limits written as the submit script would)
mkdir -p $D/gates
for TAG in mi mn ms f24; do
    for STAGE in pilot b1 b2 b3; do
        [ $STAGE != pilot ] && printf '%s\t%s\t%s\n' $STAGE $TAG 01:00:00 >> $D/limits.tsv
        TL=00:45:00; [ $TAG = mn ] && TL=01:00:00; [ $TAG = ms ] && TL=01:30:00; [ $STAGE != pilot ] && TL=01:00:00
        expect "stand-in $TAG $STAGE" 0 env $BASE STUB_TL=$TL TAG=$TAG STAGE=$STAGE $J
        grep -q "^RV50 DONE" $D/last.out && grep -q "^READ CHECK PASS" $D/last.out || bad "stand-in $TAG $STAGE: no RV50 DONE / READ CHECK PASS"
        grep -q "^GATE $TAG $STAGE: PASS" $D/last.out || bad "stand-in $TAG $STAGE: gate not PASS"
        [ $STAGE = pilot ] && cp $D/results/$TAG/pilot.gate.json $D/gates/pilot_$TAG.json
        n=$($ANPY -c "import json; p = json.load(open('data/prompts_rv50/plan_rv50.json'))['stages']['$STAGE']; print(p['n_answers'])")
        got=$(cat $D/results/$TAG/$STAGE/answers_*.jsonl | wc -l | tr -d ' ')
        [ "$got" = "$n" ] || bad "stand-in $TAG $STAGE: $got answers, plan $n"
        [ -z "$(ls $D/results/$TAG/$STAGE/ | grep -E 'windows_|scorer_check')" ] || bad "stand-in $TAG $STAGE: a window or scorer file was written"
        case $STAGE in b1) grep -q "^TRAIN SECONDS" $D/last.out && bad "b1 trained" ;; *) grep -q "^TRAIN SECONDS" $D/last.out || bad "$STAGE did not train" ;; esac
    done
done
expect "pilot repeated in batch 1 (stand-in)" 0 $ANPY code/rv50/read_rv50.py repeat --pilot $D/results/mi/pilot --batch $D/results/mi/b1 --prompts data/prompts_rv50
expect "the truth-free batch reader" 0 $ANPY code/rv50/read_rv50.py batchread --out $D/results/mi/b1 --prompts data/prompts_rv50 --stage b1
grep -q '^BATCH READ (truth-free) .*"p_sp1": {"n": 276, "parsed": 276, "equals_line": ' $D/last.out && ok "every batch file read without the truth (with the line count)" || bad "batchread output"
# 3: refusals
expect "refuses an existing output" 6 env $BASE STUB_TL=00:45:00 TAG=mi STAGE=pilot $J
expect "the retry moves the old output and adapter aside" 0 env $BASE STUB_TL=00:45:00 RETRY=1 TAG=mi STAGE=pilot $J
ls -d $D/results/mi/pilot_old_* $D/runs/mi/s42_old_* >/dev/null 2>&1 && ok "old output and adapter kept" || bad "old output or adapter not kept"
expect "refuses a bad stage" 2 env $BASE TAG=mi STAGE=b4 $J
expect "refuses a tag that left the round (Qwen2.5-7B)" 2 env $BASE TAG=q7b STAGE=pilot $J
expect "refuses MEM_FALLBACK outside Mistral-Small" 2 env $BASE MEM_FALLBACK=1 TAG=mn STAGE=b2 $J
expect "refuses MEM_FALLBACK at b1, which trains nothing" 2 env $BASE MEM_FALLBACK=1 TAG=ms STAGE=b1 $J
expect "refuses Mistral-Small on an A5000" 8 env $BASE STUB_CARD="NVIDIA RTX A5000" STUB_TL=01:30:00 RESULTS_DIR=$D/r_bad TAG=ms STAGE=pilot $J
expect "refuses Mistral-7B on an A6000" 8 env $BASE STUB_CARD="NVIDIA RTX A6000" STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad TAG=mi STAGE=pilot $J
expect "refuses a pilot limit above the registered one" 9 env $BASE STUB_TL=00:50:00 RESULTS_DIR=$D/r_bad TAG=mi STAGE=pilot $J
expect "refuses a limit read as 30 seconds (0:30, an hh:mm:ss slip)" 9 env $BASE STUB_TL=0:30 RESULTS_DIR=$D/r_bad TAG=mi STAGE=pilot $J
expect "refuses a batch with no registered limit" 9 env $BASE STUB_LIMITS=$D/nolimits.tsv STUB_TL=01:00:00 RESULTS_DIR=$D/r_bad TAG=mi STAGE=b2 $J
expect "refuses b1 without the pilot's adapter" 10 env $BASE STUB_TL=01:00:00 RESULTS_DIR=$D/r_b1 RUNS_DIR=$D/runs_empty TAG=mi STAGE=b1 $J
mkdir -p $D/runs_other/mi && cp -R $D/runs/mi/s42 $D/runs_other/mi/ && echo "other inputs" > $D/runs_other/mi/s42/train_inputs_rv50.txt
expect "refuses an adapter trained from other inputs" 10 env $BASE STUB_TL=01:00:00 RESULTS_DIR=$D/r_b1b RUNS_DIR=$D/runs_other TAG=mi STAGE=b1 $J
mkdir -p $D/badprompts && cp data/prompts_rv50/* $D/badprompts/ && $ANPY -c "
p = '$D/badprompts/p_yp.jsonl'; s = open(p).read(); open(p, 'w').write(s.replace('Forecast month', 'Forecast  month', 1))"
expect "refuses a prompt file with a wrong md5" 5 env $BASE STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad PROMPTS_DIR=$D/badprompts TAG=mi STAGE=pilot $J
cp code/rv50/PINNED_MD5_rv50.txt $D/pins_bad.txt && $ANPY -c "
p = '$D/pins_bad.txt'; L = open(p).read().splitlines(); L[0] = '0' * 32 + L[0][32:]; open(p, 'w').write(chr(10).join(L) + chr(10))"
expect "refuses a program that is not the pinned one" 5 env $BASE STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad PIN_FILE=$D/pins_bad.txt TAG=mi STAGE=pilot $J
grep -q "is not the pinned one" $D/last.out && ok "the refusal names the program" || bad "the pin refusal message"
# another prompt build: one prompt changed AND its MD5SUMS rewritten to match, so only the fixed md5 of MD5SUMS (QMD5SUMS) can refuse it
mkdir -p $D/otherbuild && cp data/prompts_rv50/* $D/otherbuild/ && $ANPY -c "
p = '$D/otherbuild/p_yp.jsonl'; s = open(p).read(); open(p, 'w').write(s.replace('A simple seasonal forecast', 'A simple  seasonal forecast', 1))" \
    && (cd $D/otherbuild && rm MD5SUMS && for f in $(ls | sort); do echo "$(md5sum < $f | cut -c1-32)  $f"; done > $D/otherbuild.md5 && mv $D/otherbuild.md5 MD5SUMS)
(cd $D/otherbuild && md5sum -c --quiet MD5SUMS) && ok "the planted other build is internally consistent" || bad "the planted other build's MD5SUMS"
expect "refuses another prompt build (MD5SUMS md5)" 5 env $BASE STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad PROMPTS_DIR=$D/otherbuild TAG=mi STAGE=pilot $J
grep -q "MD5SUMS is not the fixed one" $D/last.out && ok "refused by the fixed md5 of MD5SUMS, not by a file check" || bad "the other-build refusal reason"
mkdir -p $D/emptycache
expect "refuses a missing model" 4 env $BASE HUB_CACHE_OVERRIDE=$D/emptycache STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad TAG=mi STAGE=pilot $J
touch $D/fake_token
expect "refuses a token file" 3 env $BASE TOKEN_CHECK_EXTRA=$D/fake_token STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad TAG=mi STAGE=pilot $J
expect "refuses a token variable" 3 env $BASE HF_TOKEN=x STUB_TL=00:45:00 RESULTS_DIR=$D/r_bad TAG=mi STAGE=pilot $J
# planted faults through the job (fresh folders each)
pl() { local name=$1 plant=$2 want=$3; shift 3
    expect "planted $name" $want env $BASE STUB_PLANT=$plant STUB_TL=00:45:00 RESULTS_DIR=$D/p_$plant/res RUNS_DIR=$D/p_$plant/runs TAG=mi STAGE=pilot $J; }
pl "training writes no adapter: technical failure" noadapter 11
pl "out of memory at the memory check" oom 14
pl "an answer file one line short: read check" short 7
grep -q "READ CHECK FAIL" $D/last.out && ok "the short file is named by the read check" || bad "short-file message"
pl "a record in another arithmetic: read check" arith16 7
grep -q "arithmetic 'bfloat16'" $D/last.out && ok "the refusal names the arithmetic" || bad "arithmetic message"
pl "a non-finite training loss: gate TERMINAL" nanloss 0
grep -q "^GATE mi pilot: TERMINAL.*non-finite" $D/last.out && ok "non-finite loss is terminal" || bad "nanloss gate"
pl "a rising training loss: gate TERMINAL" rising 0
grep -q "^GATE mi pilot: TERMINAL.*did not fall" $D/last.out && ok "rising loss is terminal" || bad "rising gate"
pl "a quarter of the answers in a wrong form: gate TERMINAL" badparse 0
grep -q "^GATE mi pilot: TERMINAL.*exact form" $D/last.out && ok "parse share below 95% is terminal" || bad "badparse gate"
pl "every answer equals the prompt's line: gate PASS, the line share reported" line 0
# every answer whose prompt shows a line equals it: 226 of the pilot's 296 (the 10 A months with the October 2025 gap show "not published")
$ANPY -c "import json,sys; m = json.load(open('$D/p_line/res/mi/pilot.gate.json'))['measures']; sys.exit(0 if abs(m['line_copy_share'] - 226 / 296) < 1e-9 else 1)" \
    && grep -q "^GATE mi pilot: PASS" $D/last.out && ok "the line-copy share is read without the truth (226 of 296: every prompt that shows a line)" || bad "line plant gate"
$ANPY -c "import json,sys; m = json.load(open('$D/results/mi/pilot.gate.json'))['measures']; sys.exit(0 if m['line_copy_share'] < 0.5 else 1)" \
    && ok "the stand-in's line-copy share is low (the plant is what moved it)" || bad "stand-in line share"
mkdir -p $D/gates_copy
for TAG in mi mn ms; do
    TL=00:45:00; [ $TAG = mn ] && TL=01:00:00; [ $TAG = ms ] && TL=01:30:00
    expect "planted copy-last-month answers ($TAG)" 0 env $BASE STUB_PLANT=copy STUB_TL=$TL RESULTS_DIR=$D/p_copy/res RUNS_DIR=$D/p_copy/runs TAG=$TAG STAGE=pilot $J
    cp $D/p_copy/res/$TAG/pilot.gate.json $D/gates_copy/pilot_$TAG.json
done
expect "the truth-free pilot stop fires on copying models" 1 $ANPY code/rv50/read_rv50.py pilot-stop --gates $D/gates_copy
rm $D/gates_copy/pilot_ms.json $D/gates_copy/pilot_mn.json; cp $D/gates/pilot_mn.json $D/gates/pilot_ms.json $D/gates_copy/
expect "the truth-free pilot stop is silent with one copying model of three" 0 $ANPY code/rv50/read_rv50.py pilot-stop --gates $D/gates_copy
expect "the truth-free pilot stop is silent on the stand-in" 0 $ANPY code/rv50/read_rv50.py pilot-stop --gates $D/gates
# 4: submit (DRY)
S="bash code/rv50/submit_rv50.sh"
mkdir -p $D/sg $D/plogs; : > $D/backups.tsv; echo "registration md5 test" > $D/stamp.txt; : > $D/nostamp.txt
SUB="DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/sg BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/rel.txt RELEASE_B2_FILE=$D/rel2.txt RELEASE_B3_FILE=$D/rel3.txt PILOT_READ_FILE=$D/pread.txt CUT_FILE=$D/cut.txt LIMITS_FILE=$D/sublim.tsv JOBS_FILE=$D/jobs.tsv DROPPED_FILE=$D/dropped.txt"
expect "submit refuses without the stamp" 1 env DRY=1 STAMP_FILE=$D/nostamp.txt $S pilot mi
expect "submit pilot, all four (DRY)" 0 env $SUB $S pilot mi mn ms f24
grep -q "fin-rv50-pilot-ms -p compsci-gpu --gres=gpu:a6000:1 .* -t 01:30:00" $D/last.out && grep -q "fin-rv50-pilot-mn .*gpu:a5000:1 .* -t 01:00:00" $D/last.out \
    && grep -q "fin-rv50-pilot-mi .*gpu:a5000:1 .* -t 00:45:00" $D/last.out && grep -q "fin-rv50-pilot-f24 .* -t 00:45:00" $D/last.out \
    && grep -q -- "--exclude=compsci-cluster-fitz-01,compsci-cluster-fitz-20,compsci-cluster-fitz-31,compsci-cluster-fitz-32,compsci-cluster-fitz-33,compsci-cluster-fitz-34" $D/last.out \
    && ok "pilot limits (hh:mm:ss), cards and exclusions as registered" || bad "pilot limits or cards"
grep -q "DRY: guard for the whole call (4 jobs" $D/last.out && ok "the guard sees the whole call first" || bad "no whole-call guard line"
[ -f $D/sublim.tsv ] && ok "the submit script created the missing limits file at setup (rv47's run lesson)" || bad "limits file not created"
expect "submit refuses a tag that left the round" 2 env $SUB $S pilot l3b
expect "submit refuses stage b4" 2 env $SUB $S b4 mi
cp $D/results/mi/pilot.gate.json $D/sg/pilot_mi.json
env $BASE STUB_TL=00:45:00 RESULTS_DIR=$D/r_lim RUNS_DIR=$D/runs_lim TAG=mi STAGE=pilot $J > $D/plogs/fin-rv50-pilot-mi-1.out 2>&1
expect "b1 refused without a verified backup" 1 env $SUB $S b1 mi
printf '%s\tpilot\t%s\tVERIFIED\tgdrive-new:x\tabc\n' "$(date '+%F %T')" "$(date +%s)" > $D/backups.tsv
expect "b1 refused without the pilot's stop lines" 1 env $SUB $S b1 mi
printf 'NO PILOT STOP\n' > $D/pread.txt
expect "b1 refused with only the truth-free stop line" 1 env $SUB $S b1 mi
printf 'NO PILOT STOP\nNO SKILL STOP\n' > $D/pread.txt
expect "b1 refused without the release file" 1 env $SUB $S b1 mi
echo "release 13.2" > $D/rel.txt
expect "b1 refused at 13.2 (rv47 + rv50 over 13)" 1 env $SUB $S b1 mi
echo "release: 9.1" > $D/rel.txt
expect "b1 refused for a release file not in its one form ('release: 9.1')" 1 env $SUB $S b1 mi
echo "release 9.1 GPU-hours" > $D/rel.txt
expect "b1 refused for a release file with a third word" 1 env $SUB $S b1 mi
rm -f $D/rel.txt
$ANPY -c "
import sys; sys.path.insert(0, 'code/rv50'); import read_rv50 as R
R.write_release('$D/rel.txt', {'release': 'release 9.100'})" && ok "read_rv50.write_release wrote the release file" || bad "write_release"
rm -f $D/sublim.tsv
expect "b1 at 9.1 from the written release file, the limits file missing before the call (DRY)" 0 env $SUB $S b1 mi
grep -qE "fin-rv50-b1-mi .* -t [0-9]{2}:[0-9]{2}:00 " $D/last.out && ok "batch limit in hh:mm:ss" || { bad "batch limit form"; grep "b1-mi" $D/last.out; }
grep -qE "^b1	mi	[0-9]{2}:[0-9]{2}:00$" $D/sublim.tsv && ok "the batch limit is written for the job to read" || bad "limits file line"
echo '{"verdict": "TERMINAL"}' > $D/sg/pilot_mi.json
expect "b1 refused with a TERMINAL pilot gate" 1 env $SUB $S b1 mi
cp $D/results/mi/pilot.gate.json $D/sg/pilot_mi.json
echo "mi b1" > $D/cut.txt
expect "b1 refused for a cut run" 1 env $SUB $S b1 mi
: > $D/cut.txt
cp $D/results/mi/b1.gate.json $D/sg/b1_mi.json; printf '%s\tb1\t%s\tVERIFIED\tgdrive-new:x\tabc\n' "$(date '+%F %T')" "$(date +%s)" >> $D/backups.tsv
expect "b2 refused without its own release file" 1 env $SUB $S b2 mi
echo "mi b2" > $D/dropped.txt
expect "a dropped stage is refused" 1 env $SUB $S b2 mi
echo "mi b1" > $D/dropped.txt; echo "release 9.4" > $D/rel2.txt; mv $D/sg/b1_mi.json $D/sg/b1_mi.json.aside
expect "b2 goes on after b1 was dropped, on the pilot's gate and backup (DRY)" 0 env $SUB $S b2 mi
grep -q "was dropped (second failure); checking the pilot instead" $D/last.out && ok "the dropped b1 named; the pilot checked instead" || bad "dropped message"
mv $D/sg/b1_mi.json.aside $D/sg/b1_mi.json; : > $D/dropped.txt; rm -f $D/rel2.txt; grep -v "^b2	mi	" $D/sublim.tsv > $D/sublim2.tsv; mv $D/sublim2.tsv $D/sublim.tsv
expect "MEM_FALLBACK refused for a model other than Mistral-Small (submit)" 1 env $SUB MEM_FALLBACK=1 $S pilot mi
grep -q "MEM_FALLBACK is Mistral-Small's retry after a training out-of-memory" $D/last.out && ok "the MEM_FALLBACK refusal is named" || bad "MEM_FALLBACK message"
echo "release 9.4" > $D/rel2.txt
expect "b2 with its release (DRY)" 0 env $SUB $S b2 mi
env $BASE STUB_TL=01:30:00 RESULTS_DIR=$D/r_lim RUNS_DIR=$D/runs_lim TAG=ms STAGE=pilot $J > $D/plogs/fin-rv50-pilot-ms-1.out 2>&1
for TAG in ms mi; do cp $D/results/$TAG/b2.gate.json $D/sg/b2_$TAG.json; done
cp $D/results/ms/pilot.gate.json $D/sg/pilot_ms.json
expect "MEM_FALLBACK refused at b1 for Mistral-Small (submit; b1 trains nothing)" 1 env $SUB MEM_FALLBACK=1 $S b1 ms
grep -q "MEM_FALLBACK is Mistral-Small's retry after a training out-of-memory" $D/last.out && ok "refused for MEM_FALLBACK, not for a gate" || bad "ms b1 MEM_FALLBACK reason"
printf '%s\tb2\t%s\tVERIFIED\tgdrive-new:x\tabc\n' "$(date '+%F %T')" "$(date +%s)" >> $D/backups.tsv; echo "release 10.5" > $D/rel3.txt
expect "b3 refuses Mistral-Small together with others" 1 env $SUB $S b3 mi ms
echo "fin-rv50-b3-mi" > $D/sq_others.txt
expect "b3 refuses Mistral-Small while another b3 job is pending" 1 env $SUB DRY_SQUEUE=$D/sq_others.txt $S b3 ms
expect "b3 Mistral-Small alone, the others ended (DRY)" 0 env $SUB DRY_SQUEUE=/dev/null $S b3 ms
grep -q "fin-rv50-b3-ms .*gpu:a6000:1" $D/last.out && ok "Mistral-Small's batch 3 on the A6000" || bad "ms b3 card"
printf 'b3\tms\t00:01:00\n' >> $D/sublim.tsv
expect "refuses to change a written batch limit" 1 env $SUB DRY_SQUEUE=/dev/null $S b3 ms
# 5: the analysis
if [ -f code/rv50/rv50_s.py ] && [ -f data/items_rv50.jsonl ]; then
    expect "analysis self-test (mode all)" 0 $ANPY code/rv50/rv50_s.py --self-test --items data/items_rv50.jsonl --mode all --scratch $D/analysis_stage
    grep -q "^SELF-TEST PASSES" $D/last.out && ok "every scenario reads as registered" || bad "no SELF-TEST PASSES line"
else
    echo "NOTE: the analysis self-test runs on the laptop (data/items_rv50.jsonl holds the truth and stays there)"
fi
[ -s logs/rv50/stamp_rv50.txt ] && bad "a real stamp record exists before the stamp" || ok "no real stamp record (no GPU job can be submitted)"
echo "DRY RUN rv50: $([ $FAILS = 0 ] && echo "ALL PASS ($NPASS checks)" || echo "$FAILS FAILURES ($NPASS passed)")"
exit $([ $FAILS = 0 ] && echo 0 || echo 1)
