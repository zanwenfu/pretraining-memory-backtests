#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv45/%x_%j.out
# Round rv45 free dry run, the parts that need no model (a CPU job; no GPU):  sbatch -J fin-rv45-dryrun -t 00:40:00 code/rv45/dry_run_rv45.sh
# rv40's dry run with rv45's stages (pilot, b1 = B, b2 = M and A; no tg, no b3), cap 10 and release rule, plus the analysis self-tests:
#  1. the guard's self-test (cap 10, fin-rv45- jobs only, sacct -X -S 2026-12-11, squeue first; the shared football guard's round_of()
#     gives None for fin-rv45- names) and the reader's self-test (planted non-finite, missing, reordered, duplicated and short rows;
#     planted format, format-mass, end-term, window-mass, padding and path faults);
#  2. the job with the stand-in model (STUB=1) through every model and stage: right files, settings, sets and limits;
#  3. the job's refusals: an existing output (6), a question file with a wrong md5 (5), a probe or a reader that is not the pinned one
#     (5), a missing model (4), a token file (3), a bad stage (2, including rv40's tg and b3);
#  4. submit_rv45.sh (DRY=1): refuses every stage without the stamp record; batch 1 without the pilot's PASS gate file, without a
#     verified backup after the pilot ended, and without the release file (at most 5.166, or at most 10 with "football-confirmed");
#     with all of them it prints the sbatch command and the guard call; pilot and batch limits as registered;
#  5. rv40's arithmetic self-test on tiny random models of every architecture (arith_test_rv45.py), the read check's refusal of a
#     record in another arithmetic (exit 7), the probe's refusal of the old CPU-only compute variable;
#  6. the analysis (analysis/rv45_s.py, copied to code/rv45/): the known answers and every planted scenario.
# Prints "DRY RUN rv45: ALL PASS" only if every check gives its expected result.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
ANPY=$W/anvenv/bin/python
D=$W/dryrun_rv45; [ -e $D ] && mv $D ${D}_old_$(date +%Y%m%d_%H%M%S); mkdir -p $D
FAILS=0
ok() { echo "PASS $1"; }
bad() { echo "FAIL $1"; FAILS=$((FAILS + 1)); }
expect() {  # name, expected exit code, command...
    local name=$1 want=$2; shift 2
    "$@" > $D/last.out 2>&1; local rc=$?
    if [ "$rc" = "$want" ]; then ok "$name (exit $rc)"; else bad "$name: exit $rc, expected $want"; tail -5 $D/last.out; fi
}
for f in probe_rv45.py stub_rv45.py read_rv45.py budget_rv45.py rv45_job.sbatch submit_rv45.sh cpu_rows_rv45.sbatch cpu_shim_rv45.py tokcheck_rv45.py arith_test_rv45.py rv45_s.py; do
    echo "md5 $f $(md5sum < code/rv45/$f | cut -c1-32)"
done
echo "md5 MD5SUMS $(md5sum < data/prompts_rv45/MD5SUMS | cut -c1-32); format sets $(md5sum < code/rv45/format_sets_rv45.json | cut -c1-32)"
# 1
expect "guard self-test" 0 $ANPY code/rv45/budget_rv45.py --self-test
expect "reader self-test" 0 $ANPY code/rv45/read_rv45.py selftest
# 2
for TAG in l3b l31b mi mn ms q7b o7b f18 f24; do
    STAGES="pilot b1 b2"
    for STAGE in $STAGES; do
        expect "stand-in $TAG $STAGE" 0 env STUB=1 RESULTS_DIR=$D/results TAG=$TAG STAGE=$STAGE bash code/rv45/rv45_job.sbatch
        grep -q "^RV45 DONE" $D/last.out && grep -q "^READ CHECK PASS" $D/last.out || bad "stand-in $TAG $STAGE: no RV45 DONE / READ CHECK PASS"
        case $STAGE in pilot) want="B M A"; n=16 ;; b1) want=B ;; b2) want="M A" ;; esac
        for s in $want; do [ -s $D/results/$TAG/$STAGE/scores_$s.jsonl ] || bad "stand-in $TAG $STAGE: scores_$s.jsonl missing"; done
        got=$(ls $D/results/$TAG/$STAGE | grep -c '^scores_'); [ "$got" = "$(echo $want | wc -w)" ] || bad "stand-in $TAG $STAGE: $got score files"
        if [ $STAGE = pilot ]; then
            for s in B M A; do [ "$(wc -l < $D/results/$TAG/$STAGE/scores_$s.jsonl)" = 16 ] || bad "stand-in $TAG $STAGE $s: not 16 items"; done
        else
            for s in $want; do [ "$(wc -l < $D/results/$TAG/$STAGE/scores_$s.jsonl)" = "$(wc -l < data/prompts_rv45/${s,,}_real.jsonl)" ] || bad "stand-in $TAG $STAGE $s: not every item"; done
        fi
        grep -q "load other" $D/last.out && bad "stand-in $TAG $STAGE: wrong load"
    done
done
expect "stand-in l3b b3 refused (no b3 in rv45)" 2 env STUB=1 RESULTS_DIR=$D/results TAG=l3b STAGE=b3 bash code/rv45/rv45_job.sbatch
expect "stand-in l31b tg refused (no tg in rv45)" 2 env STUB=1 RESULTS_DIR=$D/results TAG=l31b STAGE=tg bash code/rv45/rv45_job.sbatch
# 3
expect "refuses an existing output" 6 env STUB=1 RESULTS_DIR=$D/results TAG=l3b STAGE=pilot bash code/rv45/rv45_job.sbatch
expect "the retry moves the old output aside" 0 env STUB=1 RETRY=1 RESULTS_DIR=$D/results TAG=l3b STAGE=pilot bash code/rv45/rv45_job.sbatch
ls -d $D/results/l3b/pilot_old_* >/dev/null 2>&1 && ok "old output kept" || bad "old output not kept"
mkdir -p $D/badprompts && cp data/prompts_rv45/* $D/badprompts/ && sed -i '1s/"cands": \["/"cands": ["9/' $D/badprompts/b_real.jsonl
expect "refuses a question file with a wrong md5" 5 env STUB=1 RESULTS_DIR=$D/r_bad PROMPTS_DIR=$D/badprompts TAG=l3b STAGE=b1 bash code/rv45/rv45_job.sbatch
# sixth revision (fresh read 3, minor 12): the md5 pins refuse a probe or a reader changed by one appended line, and accept the
# pinned files read from another folder
mkdir -p $D/pin_probe $D/pin_read $D/pin_same
cp code/rv45/probe_rv45.py code/rv45/read_rv45.py $D/pin_probe/; echo "# planted change" >> $D/pin_probe/probe_rv45.py
cp code/rv45/probe_rv45.py code/rv45/read_rv45.py $D/pin_read/; echo "# planted change" >> $D/pin_read/read_rv45.py
cp code/rv45/probe_rv45.py code/rv45/read_rv45.py $D/pin_same/
expect "refuses a probe that is not the pinned one" 5 env STUB=1 RESULTS_DIR=$D/r_bad PIN_DIR=$D/pin_probe TAG=l3b STAGE=b1 bash code/rv45/rv45_job.sbatch
grep -q "probe_rv45.py is not the pinned one" $D/last.out && ok "the probe refusal names the probe" || bad "the probe refusal message"
expect "refuses a reader that is not the pinned one" 5 env STUB=1 RESULTS_DIR=$D/r_bad PIN_DIR=$D/pin_read TAG=l3b STAGE=b1 bash code/rv45/rv45_job.sbatch
grep -q "read_rv45.py is not the pinned one" $D/last.out && ok "the reader refusal names the reader" || bad "the reader refusal message"
expect "accepts the pinned probe and reader from another folder" 0 env STUB=1 RESULTS_DIR=$D/r_pin PIN_DIR=$D/pin_same TAG=l3b STAGE=b1 bash code/rv45/rv45_job.sbatch
mkdir -p $D/emptycache
expect "refuses a missing model" 4 env STUB=1 RESULTS_DIR=$D/r_bad HUB_CACHE_OVERRIDE=$D/emptycache TAG=l3b STAGE=b1 bash code/rv45/rv45_job.sbatch
touch $D/fake_token
expect "refuses a token file" 3 env STUB=1 RESULTS_DIR=$D/r_bad TOKEN_CHECK_EXTRA=$D/fake_token TAG=l3b STAGE=b1 bash code/rv45/rv45_job.sbatch
expect "refuses a bad stage" 2 env STUB=1 RESULTS_DIR=$D/r_bad TAG=l3b STAGE=b9 bash code/rv45/rv45_job.sbatch
# 4
mkdir -p $D/gates; : > $D/backups.tsv; echo "registration md5 test" > $D/stamp.txt; : > $D/nostamp.txt
expect "submit refuses without the stamp" 1 env DRY=1 STAMP_FILE=$D/nostamp.txt bash code/rv45/submit_rv45.sh pilot l3b
expect "submit pilot with the stamp (DRY)" 0 env DRY=1 STAMP_FILE=$D/stamp.txt bash code/rv45/submit_rv45.sh pilot l3b l31b mi mn ms q7b o7b f18 f24
grep -q "fin-rv45-pilot-ms .*-t 00:45:00" $D/last.out && grep -q "fin-rv45-pilot-mn .*-t 00:35:00" $D/last.out && grep -q "fin-rv45-pilot-f18 .*-t 00:40:00" $D/last.out \
    && grep -q "fin-rv45-pilot-l3b .*-t 00:30:00" $D/last.out && grep -q -- "--gres=gpu:a5000:1 --exclude=compsci-cluster-fitz-01,compsci-cluster-fitz-20,compsci-cluster-fitz-31,compsci-cluster-fitz-32 -c 4" $D/last.out \
    && ok "pilot limits, card and exclusions as registered" || bad "pilot limits or card"
expect "submit refuses the tg stage" 2 env DRY=1 STAMP_FILE=$D/stamp.txt bash code/rv45/submit_rv45.sh tg l31b
expect "submit refuses the b3 stage" 2 env DRY=1 STAMP_FILE=$D/stamp.txt bash code/rv45/submit_rv45.sh b3 l3b
# a stand-in pilot log for the batch limits
mkdir -p $D/plogs
env STUB=1 RESULTS_DIR=$D/results_lim TAG=q7b STAGE=pilot bash code/rv45/rv45_job.sbatch > $D/plogs/fin-rv45-pilot-q7b-1.out 2>&1
expect "submit b1 refused without the pilot gate" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 q7b
echo '{"verdict": "TERMINAL"}' > $D/gates/pilot_q7b.json
expect "submit b1 refused with a TERMINAL gate" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 q7b
echo '{"verdict": "PASS"}' > $D/gates/pilot_q7b.json
expect "submit b1 refused without a verified backup" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 q7b
printf '%s\tpilot\t%s\tVERIFIED\tgdrive-new:x\tabc\n' "$(date '+%F %T')" "$(date +%s)" > $D/backups.tsv
expect "submit b1 refused without the release file" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 q7b
echo "release 5.3" > $D/release.txt
expect "submit b1 refused at 5.3 without football-confirmed" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 q7b
echo "release 10.2 football-confirmed" > $D/release.txt
expect "submit b1 refused at 10.2 even football-confirmed" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 q7b
echo "release 7.5 football-confirmed" > $D/release.txt
expect "submit b1 refused at 7.5 football-confirmed without the football reservation" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 q7b
echo "release 7.5 football-confirmed reserved" > $D/release.txt
expect "submit b1 at 7.5 football-confirmed reserved (DRY)" 0 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 q7b
echo "release 5.1" > $D/release.txt
expect "submit b1 with the gate, the backup and the release (DRY)" 0 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 q7b
grep -q "fin-rv45-b1-q7b .*-t 00:1[5-9]:00\|fin-rv45-b1-q7b .*-t 00:[2-5][0-9]:00" $D/last.out && ok "batch limit from the pilot (1.3 x expected + 15 min)" || { bad "batch limit"; grep "b1-q7b" $D/last.out; }
grep -q "DRY: guard for the whole call (1 jobs" $D/last.out && ok "the guard sees the whole call before any sbatch" || bad "no whole-call guard line"
# fresh read 3, minor 13b: the PIT pair runs batches only when both PIT pilot gates PASS
env STUB=1 RESULTS_DIR=$D/results_lim TAG=f18 STAGE=pilot bash code/rv45/rv45_job.sbatch > $D/plogs/fin-rv45-pilot-f18-1.out 2>&1
env STUB=1 RESULTS_DIR=$D/results_lim TAG=f24 STAGE=pilot bash code/rv45/rv45_job.sbatch > $D/plogs/fin-rv45-pilot-f24-1.out 2>&1
echo '{"verdict": "PASS"}' > $D/gates/pilot_f18.json; echo '{"verdict": "TERMINAL"}' > $D/gates/pilot_f24.json
expect "submit b1 for f18 refused while f24's pilot gate is TERMINAL" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 f18
echo '{"verdict": "PASS"}' > $D/gates/pilot_f24.json
expect "submit b1 for f18 and f24 with both PIT pilot gates (DRY)" 0 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt bash code/rv45/submit_rv45.sh b1 f18 f24
grep -q "DRY: guard for the whole call (2 jobs" $D/last.out && ok "two PIT jobs priced together" || bad "PIT whole-call guard line"
printf '%s\tb1\t%s\tVERIFIED\tgdrive-new:x\tabc\n' "$(date '+%F %T')" "$(date +%s)" >> $D/backups.tsv; echo '{"verdict": "PASS"}' > $D/gates/b1_q7b.json
expect "submit b2 refused without its own release file" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt RELEASE_B2_FILE=$D/release_b2.txt bash code/rv45/submit_rv45.sh b2 q7b
echo "release 5.6" > $D/release_b2.txt
expect "submit b2 refused at 5.6 from batch 1's measured use" 1 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt RELEASE_B2_FILE=$D/release_b2.txt bash code/rv45/submit_rv45.sh b2 q7b
echo "release 5.0" > $D/release_b2.txt
expect "submit b2 with the b1 gate, backup and its release (DRY)" 0 env DRY=1 STAMP_FILE=$D/stamp.txt GATES_DIR=$D/gates BACKUPS_FILE=$D/backups.tsv PILOT_LOG_DIR=$D/plogs RELEASE_FILE=$D/release.txt RELEASE_B2_FILE=$D/release_b2.txt bash code/rv45/submit_rv45.sh b2 q7b
grep -q "fin-rv45-b2-q7b " $D/last.out && ok "b2 command printed" || bad "no b2 command"
# 5 (precision change, Dec 8)
expect "arithmetic self-test on tiny models (CPU)" 0 env RV45_DEVICE=cpu $W/venv/bin/python code/rv45/arith_test_rv45.py --prompts data/prompts_rv45
grep "^PASS\|^FAIL" $D/last.out | sed "s/^/  (self-test case) /"
grep -q "^ARITH SELFTEST PASSES" $D/last.out && ok "arithmetic self-test line" || bad "no ARITH SELFTEST PASSES line"
expect "the job's read check refuses a record in another arithmetic (planted)" 7 env STUB=1 STUB_PLANT=arith16 RESULTS_DIR=$D/r_arith TAG=l3b STAGE=b1 bash code/rv45/rv45_job.sbatch
grep -q "READ CHECK FAIL.*arithmetic 'bfloat16'" $D/last.out && ok "the refusal names the arithmetic" || bad "the arithmetic refusal message"
expect "the probe refuses the old CPU-only compute variable" 1 env RV45_DEVICE=cpu RV45_CPU_COMPUTE=bfloat16 $W/venv/bin/python code/rv45/probe_rv45.py run --tag l3b --stage dry --sets D --prompts data/prompts_rv45 --out $D/r_cpuc
grep -q "RV45_CPU_COMPUTE is set" $D/last.out && ok "the refusal names the variable" || bad "the CPU compute refusal message"
grep -q '"arith": "float32, TF32 products"' $D/results/l3b/b1/scores_B.jsonl && ok "stand-in records carry the card's arithmetic label" || bad "no arithmetic label in the stand-in records"
# 6 the analysis
expect "analysis known answers" 0 $ANPY code/rv45/rv45_s.py --known-answer
expect "analysis planted scenarios" 0 $ANPY code/rv45/rv45_s.py --scenario all
grep -q "^SCENARIOS PASS" $D/last.out && ok "every scenario reads as registered" || bad "no SCENARIOS PASS line"
[ -s logs/rv45/stamp_rv45.txt ] && bad "a real stamp record exists before the stamp" || ok "no real stamp record (no GPU job can be submitted)"
echo "DRY RUN rv45: $([ $FAILS = 0 ] && echo 'ALL PASS' || echo "$FAILS FAILURES")"
exit $([ $FAILS = 0 ] && echo 0 || echo 1)
