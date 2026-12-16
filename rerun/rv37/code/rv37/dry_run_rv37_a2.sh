#!/bin/bash
# Round rv37, version a2 (notes/run_rv37_batch1.md, gate section): the free dry run of the batch-1 gate that accepts a RECORDED drop
# of W (amendment 1, section 5: "The small change that lets the batch-1 check accept a recorded drop is not built; it would get its
# own free dry run, and its md5 would go in the run log, before batch 1"). Login node, light (one core, seconds): no GPU, no model,
# no Slurm job. Nothing can be submitted: every submit call is DRY=1, and sbatch, scancel and scontrol are replaced on PATH by stubs
# that refuse and are counted (the count must be 0).
#   bash code/rv37/dry_run_rv37_a2.sh tests   (1) code identity; (2) the real state (results_rv37, real sacct, real backups) with test
#                                             copies of the drop record; (3) broken on purpose; (4) amendment 1's section-5 tests
#                                             repeated on submit_rv37_a2.sh; (5) batch 1's plan unchanged, W in its passes
#   bash code/rv37/dry_run_rv37_a2.sh final   after the coordinator writes logs/rv37/dropped_rv37.txt: its line is the run log's, and
#                                             the real state with the real record is accepted for all seven models
#   EXPECT_SUBMIT, EXPECT_READ, EXPECT_SELF: the md5s of submit_rv37_a2.sh, read_rv37_a2.py and this file, as in the run log
# Every check prints PASS or FAIL; the last line says DRY RUN A2 <MODE> PASS only if all passed.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
ANPY=$W/anvenv/bin/python
MODE=${1:?tests or final}
case $MODE in tests|final) ;; *) echo "unknown mode $MODE"; exit 2 ;; esac
DR=dryrun_rv37_a2_$MODE
if [ -d $DR ]; then mv $DR ${DR}_old_$(date +%Y%m%d_%H%M%S); fi   # an earlier dry run's folder is kept, never deleted
mkdir -p $DR/bin
for c in sbatch scancel scontrol; do
    printf '#!/bin/bash\necho "STUB %s $*" >> %s/stub_calls.txt\necho "STUB: %s refused in the dry run" >&2\nexit 99\n' $c $W/$DR $c > $DR/bin/$c
    chmod +x $DR/bin/$c
done
: > $DR/stub_calls.txt
export PATH=$W/$DR/bin:$PATH
TAGS="l31b l3b mn ms mi q7b o7b"
declare -A GRES=([l31b]=rtx_pro_6000 [l3b]=rtx_pro_6000 [mi]=rtx_pro_6000 [mn]=a5000 [ms]=a5000 [q7b]=a5000 [o7b]=a5000)
declare -A CARD=([l31b]=pro6000 [l3b]=pro6000 [mi]=pro6000 [mn]=a5000 [ms]=a5000 [q7b]=a5000 [o7b]=a5000)
REC_LINE="w dropped the fallback wording is also below 0.5 in 12 closed-book W files of OLMo-2-7B (0.389 to 0.478) at the repeated W pilot (jobs 14132434-14132440; Qwen2.5-7B retry 14132738); registered wording rule: W is dropped and its readings are not measured (notes/run_rv37_W_repilot.md; notes/run_rv37_batch1.md)"
NPASS=0; NFAIL=0; FAILED=""
ok() { NPASS=$((NPASS + 1)); echo "PASS $*"; }
no() { NFAIL=$((NFAIL + 1)); FAILED="$FAILED | $*"; echo "FAIL $*"; }
run() {  # name wanted-exit command...: output in $DR/last.out; compares the exit code
    local name=$1 want=$2; shift 2
    "$@" > $DR/last.out 2>&1; local rc=$?
    if [ $rc = $want ]; then ok "$name (exit $rc)"; else no "$name (exit $rc, wanted $want)"; tail -8 $DR/last.out; fi
}
has() { grep -qE -- "$1" $DR/last.out; }
hasF() { grep -qF -- "$1" $DR/last.out; }
ndry() { grep -c '^DRY: sbatch' $DR/last.out; }
show() { grep -E '^(W |L |T |the drop|WORDING|REFUSED|GATE|DRY|re-priced|==|NOT SUBMITTED)' $DR/last.out | cut -c1-240 | head -${1:-30}; }
wref() {  # name text: refused by the wording rule, the text present, no sbatch line
    if has "^REFUSED by the wording rule" && has "^WORDING RULE: REFUSED" && [ "$(ndry)" = 0 ] && hasF "$2"; then
        ok "$1: refused by the wording rule ($(grep -F -- "$2" $DR/last.out | head -1 | cut -c1-200))"
    else no "$1: not refused by the wording rule with '$2'"; show 12; fi
}
accepted() {  # name tag...: the wording rule passed with W dropped and recorded; every named model passed its gates and reached sbatch
    local name=$1; shift; local bad=""
    has "^WORDING RULE: PASS; W dropped as registered \(recorded\)" || bad="$bad no-drop-pass-line"
    hasF "the fallback wording is also below 0.5 in 12 files of ['o7b'] (lowest 0.389" || bad="$bad no-12-files-line"
    [ "$(ndry)" = $# ] || bad="$bad sbatch-lines=$(ndry)"
    has "^REFUSED|^NOT SUBMITTED|^PAUSED" && bad="$bad refused-line"
    for t in "$@"; do
        hasF "GATE: $t's W re-pilot completed and was backed up after it ended" || bad="$bad $t-wpilot-gate"
        hasF "GATE: $t pilot passed its terminal gates and was backed up after it ended" || bad="$bad $t-pilot-gate"
        has "^DRY: sbatch --parsable -J pr-rv37-$t-b1 -p compsci-gpu --gres=gpu:${GRES[$t]}:1 -c 4 --mem=48G -t [0-9]{2}:[0-9]{2}:00 --export=ALL,TAG=$t,STAGE=b1,CARD=${CARD[$t]} code/rv37/rv37_job_a1.sbatch$" || bad="$bad $t-sbatch"
    done
    if [ -z "$bad" ]; then ok "$name: accepted; $# models reach sbatch with their recorded cards, STAGE=b1, rv37_job_a1.sbatch"
    else no "$name:$bad"; show 40; fi
}
set_mass() {  # dist.json file-regex mass: set the mean candidate mass of every matching table line; keep the wording-rule flags
              # consistent as the job's reader writes them (a flag exactly when the mass is below 0.5)
    $ANPY - "$@" <<'EOF'
import json, re, sys
p, pat, m = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(p)); hit = []
for i, t in enumerate(d["tables"]):
    g = re.match(r"^(" + pat + r"): likeliest .*; mean candidate mass \S+$", t)
    if g:
        d["tables"][i] = re.sub(r"mean candidate mass \S+$", f"mean candidate mass {m}", t); hit.append(g.group(1))
assert hit, (p, pat)
d["flags"] = [f for f in d["flags"] if not re.match(r"^candidate mass \S+ < 0\.5 in (" + "|".join(hit) + r") \(wording rule\)$", f)]
d["flags"] += [f"candidate mass {m} < 0.5 in {h} (wording rule)" for h in hit if float(m) < 0.5]
json.dump(d, open(p, "w"), indent=1)
print(f"set {len(hit)} files to {m} in {p}")
EOF
}
mk_root() {  # name: copy the REAL pilot and W re-pilot distributions of all seven models into $DR/wr_<name>/<tag>/
    local r=$DR/wr_$1; rm -rf $r
    for t in $TAGS; do mkdir -p $r/$t; cp results_rv37/$t/pilot.dist.json results_rv37/$t/wpilot.dist.json $r/$t/; done
}
echo "DRY RUN A2 $MODE START $(TZ=America/New_York date '+%F %T %Z') on $(hostname)"

# 1. code identity ---------------------------------------------------------------------------------------------------------------
echo "== 1. code"
md5sum code/rv37/submit_rv37_a2.sh code/rv37/read_rv37_a2.py code/rv37/dry_run_rv37_a2.sh code/rv37/submit_rv37_a1.sh \
    code/rv37/read_rv37_a1.py code/rv37/rv37_job_a1.sbatch code/budget_dec7.py data/prompts_rv37/MD5SUMS
m5() { md5sum < $1 | cut -c1-32; }
[ "$(m5 code/rv37/submit_rv37_a2.sh)" = "${EXPECT_SUBMIT:-x}" ] && [ "$(m5 code/rv37/read_rv37_a2.py)" = "${EXPECT_READ:-x}" ] \
    && [ "$(m5 code/rv37/dry_run_rv37_a2.sh)" = "${EXPECT_SELF:-x}" ] \
    && ok "the a2 files on the cluster are the run log's (submit ${EXPECT_SUBMIT:-}, reader ${EXPECT_READ:-}, dry run ${EXPECT_SELF:-})" \
    || no "a2 md5s differ from the expected ones"
[ "$(m5 code/rv37/submit_rv37_a1.sh)" = 2ce62640e1dc6d516d5f44d72bab8ec9 ] && [ "$(m5 code/rv37/read_rv37_a1.py)" = a7e73d8fda15ba2776acc840d25c2daf ] \
    && [ "$(m5 code/rv37/rv37_job_a1.sbatch)" = c22e68b94632b842f80c2ed18ff23053 ] && [ "$(m5 code/budget_dec7.py)" = d47a47cc5426f024797e85148a68f34f ] \
    && [ "$(m5 data/prompts_rv37/MD5SUMS)" = f02a29d39ba6a829b882ab4d541ecfe7 ] \
    && ok "unchanged: submit_rv37_a1.sh, read_rv37_a1.py, rv37_job_a1.sbatch, budget_dec7.py and the question list (amendment 1's md5s)" \
    || no "an amendment-1 file or the question list changed"

if [ $MODE = tests ]; then
echo "-- the a2 diffs against a1 (the whole change)"
diff code/rv37/submit_rv37_a1.sh code/rv37/submit_rv37_a2.sh; diff code/rv37/read_rv37_a1.py code/rv37/read_rv37_a2.py > $DR/reader.diff
echo "reader diff: $(grep -c '^<' $DR/reader.diff) lines out, $(grep -c '^>' $DR/reader.diff) lines in (full diff in $DR/reader.diff)"
same=1
for args in "plan --stage pilot" "plan --stage wpilot" "plan --stage b1" "plan --stage b2" "sfiles --stage b1" "sfiles --stage b2" "price-test" "parser-test"; do
    $ANPY code/rv37/read_rv37_a1.py $args --prompts data/prompts_rv37 > $DR/a1.out 2>&1; r1=$?
    $ANPY code/rv37/read_rv37_a2.py $args --prompts data/prompts_rv37 > $DR/a2.out 2>&1; r2=$?
    cmp -s $DR/a1.out $DR/a2.out && [ $r1 = $r2 ] || { same=0; echo "differs: $args"; }
done
[ $same = 1 ] && ok "read_rv37_a2.py gives read_rv37_a1.py's output for every other command tried (4 plans, 2 S lists, price-test, parser-test)" \
    || no "the a2 reader differs from a1 outside the wording check"

# 2. the real state ----------------------------------------------------------------------------------------------------------------
echo "== 2. the real state: results_rv37, the real pilot and W re-pilot jobs (sacct), the real backups; test copies of the record"
: > $DR/drop_empty.txt
printf '# comment only\n\n' > $DR/drop_comment.txt
printf '%s\n' "$REC_LINE" > $DR/drop_test.txt
run "real state, empty drop record: batch 1 refused for every model" 1 env DRY=1 DROP_FILE=$DR/drop_empty.txt bash code/rv37/submit_rv37_a2.sh b1 $TAGS
show 8
wref "drop NOT recorded (empty record)" "the drop is not recorded"
run "real state, no drop record file: batch 1 refused" 1 env DRY=1 DROP_FILE=$DR/no_such_record.txt bash code/rv37/submit_rv37_a2.sh b1 $TAGS
wref "drop NOT recorded (no record file)" "the drop is not recorded"
run "real state, a record with only a comment: batch 1 refused" 1 env DRY=1 DROP_FILE=$DR/drop_comment.txt bash code/rv37/submit_rv37_a2.sh b1 $TAGS
wref "drop NOT recorded (comment only)" "the drop is not recorded"
run "real state, the drop recorded: batch 1 accepted" 0 env DRY=1 DROP_FILE=$DR/drop_test.txt bash code/rv37/submit_rv37_a2.sh b1 $TAGS
show 40
accepted "the REAL STATE with the drop recorded" $TAGS
cp $DR/last.out $DR/real_state_accepted.out
WS=0; for t in $TAGS; do
    id=$(awk -F'\t' -v t=$t '$3 == t && $4 == "wpilot" {i = $2} END {print i}' logs/rv37/jobs_rv37.tsv)
    WS=$((WS + $(sacct -X -n -P -j $id -o ElapsedRaw | tail -1)))
done
RP=$(grep '^re-priced' $DR/last.out | awk '{print $7}')
$ANPY -c "import sys; sys.exit(0 if abs($RP - (6.24 + $WS / 3600)) < 0.002 and $RP < 8.5 else 1)" \
    && ok "the re-priced round total $RP = the pilots' 6.24 + each model's last W re-pilot job ($WS s); below the 8.5 pause" \
    || no "re-priced total $RP against 6.24 + $WS s"

# 3. broken on purpose: each must be refused --------------------------------------------------------------------------------------
echo "== 3. broken on purpose"
echo "-- the record itself"
printf 'w dropped\n' > $DR/drop_noreason.txt
run "a record line without a reason" 1 env DRY=1 DROP_FILE=$DR/drop_noreason.txt bash code/rv37/submit_rv37_a2.sh b1 ms
wref "'w dropped' with no reason" "that are not 'w dropped <reason>'"
printf 'W drop the fallback failed\n' > $DR/drop_wrongword.txt
run "a record line with another word" 1 env DRY=1 DROP_FILE=$DR/drop_wrongword.txt bash code/rv37/submit_rv37_a2.sh b1 ms
wref "'W drop ...' is not a drop record" "that are not 'w dropped <reason>'"
printf '%s\nl dropped test line\n' "$REC_LINE" > $DR/drop_plus_l.txt
run "the W record plus a line for L" 1 env DRY=1 DROP_FILE=$DR/drop_plus_l.txt bash code/rv37/submit_rv37_a2.sh b1 ms
wref "a second line dropping L" "a dropped L or T would need its own dated, time-stamped amendment"
mkdir -p $DR/drop_is_a_folder
run "a record path that cannot be read" 1 env DRY=1 DROP_FILE=$DR/drop_is_a_folder bash code/rv37/submit_rv37_a2.sh b1 ms
wref "an unreadable record" "cannot be read"
echo "-- the wording check missing or unreadable (the record present)"
sed 's#code/rv37/read_rv37_a2.py wording#code/rv37/read_rv37_a2_MISSING.py wording#' code/rv37/submit_rv37_a2.sh > $DR/submit_nowording.sh
[ "$(diff code/rv37/submit_rv37_a2.sh $DR/submit_nowording.sh | grep -c '^>')" = 1 ] && ok "test copy: only the wording reader's path changed" || no "test copy of the submit script"
run "the wording check missing (its reader absent)" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt bash $DR/submit_nowording.sh b1 $TAGS
if has "^REFUSED by the wording rule" && [ "$(ndry)" = 0 ] && ! has "^WORDING RULE: PASS"; then ok "no wording check, no batch 1 (refused; no sbatch line)"; else no "missing wording check not refused"; show 10; fi
mk_root nowo7b; rm $DR/wr_nowo7b/o7b/wpilot.dist.json
run "OLMo-2-7B's W re-pilot distribution missing" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_nowo7b bash code/rv37/submit_rv37_a2.sh b1 ms
wref "the failing model's re-pilot missing" "no readable repeated-pilot distribution file for o7b"
mk_root nowmn; rm $DR/wr_nowmn/mn/wpilot.dist.json
run "Mistral-Nemo's W re-pilot distribution missing (the drop otherwise shown)" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_nowmn bash code/rv37/submit_rv37_a2.sh b1 ms
wref "a passing model's re-pilot missing" "the repeated pilot is not complete and readable in all seven models"
mk_root nowall; for t in $TAGS; do rm $DR/wr_nowall/$t/wpilot.dist.json; done
run "every W re-pilot distribution missing" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_nowall bash code/rv37/submit_rv37_a2.sh b1 ms
wref "no re-pilot at all" "no readable repeated-pilot distribution file for l31b"
mk_root part; $ANPY -c "
import json; p='$DR/wr_part/q7b/wpilot.dist.json'; d=json.load(open(p)); d['tables']=[t for t in d['tables'] if not t.startswith('w_b25_fict_ex2:')]; json.dump(d, open(p,'w'))"
run "one W file absent from Qwen2.5-7B's re-pilot" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_part bash code/rv37/submit_rv37_a2.sh b1 ms
wref "a W file absent from a re-pilot" "lacks 1 of the 14 W files"
mk_root nan; set_mass $DR/wr_nan/o7b/wpilot.dist.json w_b25_fict_ex1 nan
run "one of OLMo-2-7B's failing W files with no mass (nan)" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_nan bash code/rv37/submit_rv37_a2.sh b1 ms
wref "a non-finite mass" "have no finite mass"
mk_root nopilot; rm $DR/wr_nopilot/ms/pilot.dist.json
run "a model's first-pilot distribution missing" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_nopilot bash code/rv37/submit_rv37_a2.sh b1 ms
wref "no pilot distribution for Mistral-Small" "no readable pilot distribution file for ms"
echo "-- the record present, but the outputs do not show a drop (never assumed)"
mk_root wpass; set_mass $DR/wr_wpass/o7b/wpilot.dist.json 'w_[a-z0-9_]+' 0.600
run "the fallback at or above 0.5 everywhere, a drop recorded" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_wpass bash code/rv37/submit_rv37_a2.sh b1 ms
wref "a recorded drop that the re-pilot does not show" "the record does not match the outputs"
run "control: the same outputs with no record pass (W stays in the round)" 0 env DRY=1 DROP_FILE=$DR/drop_empty.txt WORDING_RESULTS=$DR/wr_wpass bash code/rv37/submit_rv37_a2.sh b1 ms
hasF "W stays in the round in the fallback wording" && has "^WORDING RULE: PASS$" && ok "control: no record, W passes, W stays" || { no "control W stays"; show 10; }
mk_root edge; set_mass $DR/wr_edge/o7b/wpilot.dist.json 'w_(a19|b19|b25)_(real|fict)_ex[12]' 0.500
run "OLMo-2-7B's failing files at exactly 0.500, no flag (at least 0.5: W passes), a drop recorded" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_edge bash code/rv37/submit_rv37_a2.sh b1 ms
wref "0.500 unflagged is not a drop" "the record does not match the outputs"
mk_root flag500; set_mass $DR/wr_flag500/o7b/wpilot.dist.json 'w_(a19|b19|b25)_(real|fict)_ex[12]' 0.500
$ANPY -c "
import json, re; p='$DR/wr_flag500/o7b/wpilot.dist.json'; d=json.load(open(p))
n=[re.match(r'^(\S+): ', t).group(1) for t in d['tables'] if re.match(r'^w_(a19|b19|b25)_(real|fict)_ex[12]: ', t)]
d['flags'] += [f'candidate mass 0.500 < 0.5 in {x} (wording rule)' for x in n]; json.dump(d, open(p, 'w')); print('flagged', len(n))"
run "the same printed 0.500 but flagged below 0.5 by the job (the unrounded mean): a recorded drop is accepted" 0 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_flag500 bash code/rv37/submit_rv37_a2.sh b1 ms
has "^WORDING RULE: PASS; W dropped as registered \(recorded\)" && hasF "below 0.5 in 12 files of ['o7b'] (lowest 0.500" \
    && ok "a printed 0.500 flagged below 0.5 counts as below; the recorded drop is accepted" || { no "flagged 0.500 drop"; show 10; }
PM=$DR/prompts_mainW; rm -rf $PM; mkdir -p $PM; cp data/prompts_rv37/*.jsonl $PM/; cp data/prompts_rv37_superseded_wording_W_dec7/w_*.jsonl $PM/
mk_root nofire; set_mass $DR/wr_nofire/o7b/pilot.dist.json 'w_[a-z0-9_]+' 0.600; for t in $TAGS; do rm $DR/wr_nofire/$t/wpilot.dist.json; done
run "W never fired (main wording live, no re-pilot), a drop recorded" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_nofire WORDING_PROMPTS=$PM bash code/rv37/submit_rv37_a2.sh b1 ms
wref "a recorded drop of a form that never fired" "the rule never fired for W at the pilot"
run "control: the same with no record passes" 0 env DRY=1 DROP_FILE=$DR/drop_empty.txt WORDING_RESULTS=$DR/wr_nofire WORDING_PROMPTS=$PM bash code/rv37/submit_rv37_a2.sh b1 ms
has "^WORDING RULE: PASS$" && ok "control: nothing fired, no record, the rule does not block" || { no "control nothing fired"; show 10; }
echo "-- the other rules still hold with the record present"
mk_root lfired; set_mass $DR/wr_lfired/mi/pilot.dist.json l_a19_real_ex1 0.450
run "L below 0.5 at the pilot, W's drop recorded" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_RESULTS=$DR/wr_lfired bash code/rv37/submit_rv37_a2.sh b1 ms
wref "L fired" "needs its own dated, time-stamped amendment"
run "W's live files in the main wording (swap missing), the drop recorded" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt WORDING_PROMPTS=$PM bash code/rv37/submit_rv37_a2.sh b1 ms
wref "swap missing" "not all in the fallback wording"
echo "-- a model's W re-pilot backup missing (real jobs and the record present)"
grep -vP '^\d+\twpilot\t' logs/rv37/backups_rv37.tsv > $DR/backups_nowpilot.tsv
run "no wpilot backup line at all" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt BACKUPS_FILE=$DR/backups_nowpilot.tsv bash code/rv37/submit_rv37_a2.sh b1 $TAGS
nref=$(grep -c '^REFUSED by the stage gate' $DR/last.out)
[ "$nref" = 7 ] && [ "$(ndry)" = 0 ] && has "^WORDING RULE: PASS; W dropped" && [ "$(grep -c 'no verified backup labelled wpilot started after' $DR/last.out)" = 7 ] \
    && ok "no wpilot backup: all seven refused by the stage gate (the wording rule itself passed)" || { no "no wpilot backup: $nref refused, $(ndry) sbatch"; show 20; }
E1150=$((1796662543 - 343))   # the real wpilot backup started 11:55:43 am ET (epoch 1796662543); 343 s earlier is 11:50:00 am ET
echo "11:50 test epoch $E1150 = $(TZ=America/New_York date -d @$E1150 '+%F %T %Z')"
awk -F'\t' -v OFS='\t' -v e=$E1150 '$2 == "wpilot" {$1 = e} {print}' logs/rv37/backups_rv37.tsv > $DR/backups_wpilot_1150.tsv
run "the wpilot backup started at 11:50 am ET: after six re-pilots ended, before Qwen2.5-7B's retry ended (11:52:59)" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt BACKUPS_FILE=$DR/backups_wpilot_1150.tsv bash code/rv37/submit_rv37_a2.sh b1 $TAGS
show 30
[ "$(grep -c '^REFUSED by the stage gate' $DR/last.out)" = 1 ] && has "^REFUSED by the stage gate: q7b b1 not submitted" \
    && hasF "GATE: no verified backup labelled wpilot started after q7b's wpilot job ended" && [ "$(ndry)" = 6 ] && ! has "DRY: .*TAG=q7b," \
    && ok "only Qwen2.5-7B, whose re-pilot ended after that backup started, is refused; the other six reach sbatch (per-model gate, amendment 1 item 4)" \
    || no "a single model's missing wpilot backup"
awk -F'\t' -v OFS='\t' '$2 == "wpilot" {$5 = "code/rv37 data/prompts_rv37"} {print}' logs/rv37/backups_rv37.tsv > $DR/backups_wpilot_nopaths.tsv
run "a wpilot backup that does not hold results_rv37 and logs/rv37" 1 env DRY=1 DROP_FILE=$DR/drop_test.txt BACKUPS_FILE=$DR/backups_wpilot_nopaths.tsv bash code/rv37/submit_rv37_a2.sh b1 $TAGS
[ "$(grep -c '^REFUSED by the stage gate' $DR/last.out)" = 7 ] && [ "$(ndry)" = 0 ] && ok "a wpilot backup without the results and logs does not count: all seven refused" || { no "wpilot backup without paths"; show 12; }

# 4. amendment 1's section-5 tests, repeated on submit_rv37_a2.sh (no drop recorded) ----------------------------------------------
echo "== 4. amendment 1's section-5 tests (69 checks) on submit_rv37_a2.sh, with an empty drop record"
sed -e 's#code/rv37/submit_rv37_a1.sh#code/rv37/submit_rv37_a2.sh#g' -e "s#^DR=dryrun_rv37_a1_s5\$#DR=$DR/regress_a1_s5#" code/rv37/dry_run_rv37_a1_s5.sh > $DR/regress.sh
n1=$(grep -c 'code/rv37/submit_rv37_a1.sh' code/rv37/dry_run_rv37_a1_s5.sh); n2=$(grep -c 'code/rv37/submit_rv37_a2.sh' $DR/regress.sh)
[ "$n1" = "$n2" ] && ! grep -q 'code/rv37/submit_rv37_a1.sh' $DR/regress.sh && grep -q "^DR=$DR/regress_a1_s5\$" $DR/regress.sh \
    && ok "regression copy: all $n1 calls of the submit script now call code/rv37/submit_rv37_a2.sh (3 text-only mentions of the old name left in labels); its own folder" \
    || no "regression copy ($n1 / $n2)"
env DROP_FILE=$W/$DR/drop_empty.txt FROM=dryrun_rv37_a1 bash $DR/regress.sh > $DR/regress.out 2>&1; rr=$?
tail -3 $DR/regress.out
[ $rr = 0 ] && grep -q '^DRY RUN A1 SECTION 5 PASS: 69 checks passed, 0 failed$' $DR/regress.out \
    && ok "amendment 1's section-5 tests on submit_rv37_a2.sh: 69 of 69 pass, as on submit_rv37_a1.sh" || { no "regression ($rr)"; grep '^FAIL' $DR/regress.out | head; }

# 5. batch 1 as built: W stays in its registered passes ---------------------------------------------------------------------------
echo "== 5. batch 1's plan (the jobs' reader, unchanged) keeps W in its passes"
$ANPY code/rv37/read_rv37.py plan --stage b1 --prompts data/prompts_rv37 > $DR/plan_b1_stamped.json
$ANPY code/rv37/read_rv37_a1.py plan --stage b1 --prompts data/prompts_rv37 > $DR/plan_b1_a1.json
cmp -s $DR/plan_b1_stamped.json $DR/plan_b1_a1.json && ok "batch 1's plan from the jobs' reader equals the stamped reader's" || no "batch-1 plan differs from the stamped reader's"
$ANPY - $DR/plan_b1_a1.json <<'EOF' && ok "batch 1 scores all 6 A19 W files, each in a pass with L (and T for the first example), and makes greedy W answers on A19 real" || no "W not in batch 1's passes"
import json, os, sys
plan = json.load(open(sys.argv[1]))
b = lambda f: os.path.basename(f)[:-6]
score = [[b(f) for f in t["prompts"]] for t in plan if t["mode"] == "score"]
w = [f for s in score for f in s if f.startswith("w_")]
ok = sorted(w) == sorted(f"w_a19_{v}_ex{e}" for v in ("real", "fict", "open") for e in (1, 2))
for s in score:
    if any(f.startswith("w_") for f in s):
        ok &= any(f.startswith("l_") for f in s) and (any(f.startswith("t_") for f in s) or all(f.endswith("ex2") for f in s))
ok &= ["w_a19_real_ex1"] in [[b(f) for f in t["prompts"]] for t in plan if t["mode"] == "gen"]
print("score passes:", score)
sys.exit(0 if ok else 1)
EOF
fi

if [ $MODE = final ]; then
echo "== the real drop record"
REAL=logs/rv37/dropped_rv37.txt
ls -l $REAL; cat $REAL; echo "md5 $(m5 $REAL)"
[ "$(grep -vE '^\s*(#|$)' $REAL)" = "$REC_LINE" ] && ok "the real record holds exactly the run log's line" || no "the real record's line differs from the run log's"
run "the REAL STATE with the REAL record: batch 1 accepted" 0 env DRY=1 bash code/rv37/submit_rv37_a2.sh b1 $TAGS
show 40
accepted "the REAL STATE with the REAL drop record" $TAGS
hasF "the drop is recorded in logs/rv37/dropped_rv37.txt" && ok "the gate names the real record" || no "the real record not named"
cp $DR/last.out $DR/real_state_real_record.out
: > $DR/drop_empty.txt
run "the same with an empty record in its place: refused" 1 env DRY=1 DROP_FILE=$DR/drop_empty.txt bash code/rv37/submit_rv37_a2.sh b1 $TAGS
wref "the real state without the record" "the drop is not recorded"
fi

# the stubs were never called; no job of this account was submitted by this run --------------------------------------------------
[ ! -s $DR/stub_calls.txt ] && ok "sbatch, scancel and scontrol were never called (stub log empty)" || { no "a Slurm command was called"; cat $DR/stub_calls.txt; }
echo "squeue, rv37 jobs of this account now: $(squeue -u zf93 -h -o '%j' | grep -c '^pr-rv37')"
echo "DRY RUN A2 ${MODE^^} $([ $NFAIL = 0 ] && echo PASS || echo FAIL): $NPASS checks passed, $NFAIL failed$FAILED"
echo "END $(TZ=America/New_York date '+%F %T %Z')"
[ $NFAIL = 0 ]
