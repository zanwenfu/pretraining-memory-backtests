#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv40/%x_%j.out
# Round rv40 free dry run, the parts that need no model (a CPU job; no GPU):  sbatch -J fin-rv40-dryrun -t 00:40:00 code/rv40/dry_run_rv40.sh
#  1. the guard's self-test (cap 20, fin-rv40- jobs only, sacct -X -S from the round's first day, squeue first; the shared football
#     guard's round_of() gives None for fin-rv40- names) and the reader's self-test (planted non-finite, missing, reordered, duplicated
#     and short rows; planted format, format-mass, end-term and path faults);
#  2. the job with the stand-in model (STUB=1) through every model, set and stage: right files, settings, sets and limits;
#  3. the job's refusals: an existing output (6), a question file with a wrong md5 (5), a probe or a reader that is not the pinned one
#     (5; sixth revision, fresh read 3 minor 12: planted copies through PIN_DIR), a missing model (4), a token file (3), a bad stage (2);
#  4. submit_rv40.sh (DRY=1): refuses every stage without the stamp record, batch 1 without the pilot's PASS gate file and without a
#     verified backup after the pilot ended, batch 3 without the release file; with all of them it prints the sbatch command and the
#     guard call; pilot and batch limits as registered.
#  5. the precision change (Dec 8): the arithmetic self-test on tiny random models of every architecture (arith_test_rv40.py, CPU, the
#     GPU environment's python); the job's read check refuses a planted record in another arithmetic (exit 7); the probe refuses the
#     sixth revision's CPU-only compute variable.
# Prints "DRY RUN rv40: ALL PASS" only if every check gives its expected result.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
ANPY=$W/anvenv/bin/python
D=$W/dryrun_rv40; [ -e $D ] && mv $D ${D}_old_$(date +%Y%m%d_%H%M%S); mkdir -p $D
FAILS=0
ok() { echo "PASS $1"; }
bad() { echo "FAIL $1"; FAILS=$((FAILS + 1)); }
expect() {  # name, expected exit code, command...
    local name=$1 want=$2; shift 2
    "$@" > $D/last.out 2>&1; local rc=$?
    if [ "$rc" = "$want" ]; then ok "$name (exit $rc)"; else bad "$name: exit $rc, expected $want"; tail -5 $D/last.out; fi
}
for f in probe_rv40.py stub_rv40.py read_rv40.py budget_rv40.py rv40_job.sbatch submit_rv40.sh cpu_rows_rv40.sbatch cpu_shim_rv40.py tokcheck_rv40.py arith_test_rv40.py; do
    echo "md5 $f $(md5sum < code/rv40/$f | cut -c1-32)"
done
echo "md5 MD5SUMS $(md5sum < data/prompts_rv40/MD5SUMS | cut -c1-32); format sets $(md5sum < code/rv40/format_sets_rv40.json | cut -c1-32)"
# 1
expect "guard self-test" 0 $ANPY code/rv40/budget_rv40.py --self-test
expect "reader self-test" 0 $ANPY code/rv40/read_rv40.py selftest
# 2
for TAG in l3b l31b mi mn ms q7b o7b f18 f24; do
    STAGES="pilot b1 b2"; case $TAG in f18|f24) ;; *) STAGES="$STAGES b3" ;; esac; [ $TAG = l31b ] && STAGES="$STAGES tg"
    for STAGE in $STAGES; do
        expect "stand-in $TAG $STAGE" 0 env STUB=1 RESULTS_DIR=$D/results TAG=$TAG STAGE=$STAGE bash code/rv40/rv40_job.sbatch
        grep -q "^RV40 DONE" $D/last.out && grep -q "^READ CHECK PASS" $D/last.out || bad "stand-in $TAG $STAGE: no RV40 DONE / READ CHECK PASS"
        case $STAGE in pilot|tg) want="B M A"; n=16 ;; b1) want=B ;; b2) want=A; case $TAG in f18|f24) want="A M" ;; esac ;; b3) want=M ;; esac
        for s in $want; do [ -s $D/results/$TAG/$STAGE/scores_$s.jsonl ] || bad "stand-in $TAG $STAGE: scores_$s.jsonl missing"; done
        got=$(ls $D/results/$TAG/$STAGE | grep -c '^scores_'); [ "$got" = "$(echo $want | wc -w)" ] || bad "stand-in $TAG $STAGE: $got score files"
        if [ $STAGE = pilot ] || [ $STAGE = tg ]; then
            for s in B M A; do [ "$(wc -l < $D/results/$TAG/$STAGE/scores_$s.jsonl)" = 16 ] || bad "stand-in $TAG $STAGE $s: not 16 items"; done
        else
            for s in $want; do [ "$(wc -l < $D/results/$TAG/$STAGE/scores_$s.jsonl)" = "$(wc -l < data/prompts_rv40/${s,,}_real.jsonl)" ] || bad "stand-in $TAG $STAGE $s: not every item"; done
        fi
        grep -q "load other" $D/last.out && [ $STAGE != tg ] && bad "stand-in $TAG $STAGE: wrong load"
        [ $STAGE = tg ] && { grep -q "load other" $D/last.out || bad "stand-in tg: not the other load"; }
    done
done
expect "stand-in f18 b3 refused" 2 env STUB=1 RESULTS_DIR=$D/results TAG=f18 STAGE=b3 bash code/rv40/rv40_job.sbatch
expect "stand-in mn tg refused" 2 env STUB=1 RESULTS_DIR=$D/results TAG=mn STAGE=tg bash code/rv40/rv40_job.sbatch
# 3
expect "refuses an existing output" 6 env STUB=1 RESULTS_DIR=$D/results TAG=l3b STAGE=pilot bash code/rv40/rv40_job.sbatch
expect "the retry moves the old output aside" 0 env STUB=1 RETRY=1 RESULTS_DIR=$D/results TAG=l3b STAGE=pilot bash code/rv40/rv40_job.sbatch
ls -d $D/results/l3b/pilot_old_* >/dev/null 2>&1 && ok "old output kept" || bad "old output not kept"
mkdir -p $D/badprompts && cp data/prompts_rv40/* $D/badprompts/ && sed -i '1s/"cands": \["/"cands": ["9/' $D/badprompts/b_real.jsonl
expect "refuses a question file with a wrong md5" 5 env STUB=1 RESULTS_DIR=$D/r_bad PROMPTS_DIR=$D/badprompts TAG=l3b STAGE=b1 bash code/rv40/rv40_job.sbatch
# sixth revision (fresh read 3, minor 12): the md5 pins refuse a probe or a reader changed by one appended line, and accept the
# pinned files read from another folder
mkdir -p $D/pin_probe $D/pin_read $D/pin_same
cp code/rv40/probe_rv40.py code/rv40/read_rv40.py $D/pin_probe/; echo "# planted change" >> $D/pin_probe/probe_rv40.py
cp code/rv40/probe_rv40.py code/rv40/read_rv40.py $D/pin_read/; echo "# planted change" >> $D/pin_read/read_rv40.py
cp code/rv40/probe_rv40.py code/rv40/read_rv40.py $D/pin_same/
expect "refuses a probe that is not the pinned one" 5 env STUB=1 RESULTS_DIR=$D/r_bad PIN_DIR=$D/pin_probe TAG=l3b STAGE=b1 bash code/rv40/rv40_job.sbatch
grep -q "probe_rv40.py is not the pinned one" $D/last.out && ok "the probe refusal names the probe" || bad "the probe refusal message"
expect "refuses a reader that is not the pinned one" 5 env STUB=1 RESULTS_DIR=$D/r_bad PIN_DIR=$D/pin_read TAG=l3b STAGE=b1 bash code/rv40/rv40_job.sbatch
grep -q "read_rv40.py is not the pinned one" $D/last.out && ok "the reader refusal names the reader" || bad "the reader refusal message"
expect "accepts the pinned probe and reader from another folder" 0 env STUB=1 RESULTS_DIR=$D/r_pin PIN_DIR=$D/pin_same TAG=l3b STAGE=b1 bash code/rv40/rv40_job.sbatch
mkdir -p $D/emptycache
expect "refuses a missing model" 4 env STUB=1 RESULTS_DIR=$D/r_bad HUB_CACHE_OVERRIDE=$D/emptycache TAG=l3b STAGE=b1 bash code/rv40/rv40_job.sbatch
touch $D/fake_token
expect "refuses a token file" 3 env STUB=1 RESULTS_DIR=$D/r_bad TOKEN_CHECK_EXTRA=$D/fake_token TAG=l3b STAGE=b1 bash code/rv40/rv40_job.sbatch
expect "refuses a bad stage" 2 env STUB=1 RESULTS_DIR=$D/r_bad TAG=l3b STAGE=b9 bash code/rv40/rv40_job.sbatch
# 4
mkdir -p $D/gates; : > $D/backups.tsv; echo "registration md5 test" > $D/stamp.txt; : > $D/nostamp.txt
expect "submit refuses without the stamp" 1 env DRY=1 STAMP_FILE=$D/nostamp.txt bash code/rv40/submit_rv40.sh pilot l3b
expect "submit pilot with the stamp (DRY)" 0 env DRY=1 STAMP_FILE=$D/stamp.txt bash code/rv40/submit_rv40.sh pilot l3b l31b mi mn ms q7b o7b f18 f24
grep -q "fin-rv40-pilot-ms .*-t 00:45:00" $D/last.out && grep -q "fin-rv40-pilot-mn .*-t 00:35:00" $D/last.out && grep -q "fin-rv40-pilot-f18 .*-t 00:40:00" $D/last.out \
    && grep -q "fin-rv40-pilot-l3b .*-t 00:30:00" $D/last.out && grep -q -- "--gres=gpu:a5000:1 --exclude=compsci-cluster-fitz-01,compsci-cluster-fitz-20,compsci-cluster-fitz-31,compsci-cluster-fitz-32 -c 4" $D/last.out \
    && ok "pilot limits, card and exclusions as registered" || bad "pilot limits or card"
expect "submit tg for l31b (DRY)" 0 env DRY=1 STAMP_FILE=$D/stamp.txt bash code/rv40/submit_rv40.sh tg l31b
grep -q "fin-rv40-tg-l31b .*-t 00:30:00" $D/last.out && ok "tg limit" || bad "tg limit"
expect "submit refuses tg for another model" 1 env DRY=1 STAMP_FILE=$D/stamp.txt bash code/rv40/submit_rv40.sh tg mn
# a stand-in pilot log for the batch limits
mkdir -p $D/plogs
env STUB=1 RESULTS_DIR=$D/results_lim TAG=q7b STAGE=pilot bash code/rv40/rv40_job.sbatch > $D/plogs/fin-rv40-pilot-q7b-1.out 2>&1
expect "submit b1 refused without the pilot gate" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs bash code/rv40/submit_rv40.sh b1 q7b
echo '{"verdict": "TERMINAL"}' > $D/gates/pilot_q7b.json
expect "submit b1 refused with a TERMINAL gate" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs bash code/rv40/submit_rv40.sh b1 q7b
echo '{"verdict": "PASS"}' > $D/gates/pilot_q7b.json
expect "submit b1 refused without a verified backup" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs bash code/rv40/submit_rv40.sh b1 q7b
printf '%s\tpilot\t%s\tVERIFIED\tgdrive-new:x\tabc\n' "$(date '+%F %T')" "$(date +%s)" > $D/backups.tsv
expect "submit b1 with the gate and the backup (DRY)" 0 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs bash code/rv40/submit_rv40.sh b1 q7b
grep -q "fin-rv40-b1-q7b .*-t 00:1[5-9]:00\|fin-rv40-b1-q7b .*-t 00:[2-5][0-9]:00" $D/last.out && ok "batch limit from the pilot (1.3 x expected + 15 min)" || { bad "batch limit"; grep "b1-q7b" $D/last.out; }
grep -q "DRY: guard for the whole call (1 jobs" $D/last.out && ok "the guard sees the whole call before any sbatch" || bad "no whole-call guard line"
# fresh read 3, minor 13b: the PIT pair runs batches only when both PIT pilot gates PASS
env STUB=1 RESULTS_DIR=$D/results_lim TAG=f18 STAGE=pilot bash code/rv40/rv40_job.sbatch > $D/plogs/fin-rv40-pilot-f18-1.out 2>&1
env STUB=1 RESULTS_DIR=$D/results_lim TAG=f24 STAGE=pilot bash code/rv40/rv40_job.sbatch > $D/plogs/fin-rv40-pilot-f24-1.out 2>&1
echo '{"verdict": "PASS"}' > $D/gates/pilot_f18.json; echo '{"verdict": "TERMINAL"}' > $D/gates/pilot_f24.json
expect "submit b1 for f18 refused while f24's pilot gate is TERMINAL" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs bash code/rv40/submit_rv40.sh b1 f18
echo '{"verdict": "PASS"}' > $D/gates/pilot_f24.json
expect "submit b1 for f18 and f24 with both PIT pilot gates (DRY)" 0 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs bash code/rv40/submit_rv40.sh b1 f18 f24
grep -q "DRY: guard for the whole call (2 jobs" $D/last.out && ok "two PIT jobs priced together" || bad "PIT whole-call guard line"
printf '%s\tb2\t%s\tVERIFIED\tgdrive-new:x\tabc\n' "$(date '+%F %T')" "$(date +%s)" >> $D/backups.tsv; echo '{"verdict": "PASS"}' > $D/gates/b2_q7b.json
expect "submit b3 refused without the release file" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs B3_FILE=$D/none.txt bash code/rv40/submit_rv40.sh b3 q7b
echo "release 18.5" > $D/b3.txt
expect "submit b3 refused over 18" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs B3_FILE=$D/b3.txt bash code/rv40/submit_rv40.sh b3 q7b
echo "release 17.9" > $D/b3.txt
expect "submit b3 with the release file (DRY)" 0 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs B3_FILE=$D/b3.txt bash code/rv40/submit_rv40.sh b3 q7b
expect "submit refuses b3 for the PIT pair" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs B3_FILE=$D/b3.txt bash code/rv40/submit_rv40.sh b3 f18
# 5 (precision change, Dec 8)
expect "arithmetic self-test on tiny models (CPU)" 0 env RV40_DEVICE=cpu $W/venv/bin/python code/rv40/arith_test_rv40.py --prompts data/prompts_rv40
grep "^PASS\|^FAIL" $D/last.out | sed "s/^/  (self-test case) /"
grep -q "^ARITH SELFTEST PASSES" $D/last.out && ok "arithmetic self-test line" || bad "no ARITH SELFTEST PASSES line"
expect "the job's read check refuses a record in another arithmetic (planted)" 7 env STUB=1 STUB_PLANT=arith16 RESULTS_DIR=$D/r_arith TAG=l3b STAGE=b1 bash code/rv40/rv40_job.sbatch
grep -q "READ CHECK FAIL.*arithmetic 'bfloat16'" $D/last.out && ok "the refusal names the arithmetic" || bad "the arithmetic refusal message"
expect "the probe refuses the old CPU-only compute variable" 1 env RV40_DEVICE=cpu RV40_CPU_COMPUTE=bfloat16 $W/venv/bin/python code/rv40/probe_rv40.py run --tag l3b --stage dry --sets D --prompts data/prompts_rv40 --out $D/r_cpuc
grep -q "RV40_CPU_COMPUTE is set" $D/last.out && ok "the refusal names the variable" || bad "the CPU compute refusal message"
grep -q '"arith": "float32, TF32 products"' $D/results/l3b/b1/scores_B.jsonl && ok "stand-in records carry the card's arithmetic label" || bad "no arithmetic label in the stand-in records"
[ -s logs/rv40/stamp_rv40.txt ] && bad "a real stamp record exists before the stamp" || ok "no real stamp record (no GPU job can be submitted)"
echo "DRY RUN rv40: $([ $FAILS = 0 ] && echo 'ALL PASS' || echo "$FAILS FAILURES")"
exit $([ $FAILS = 0 ] && echo 0 || echo 1)
