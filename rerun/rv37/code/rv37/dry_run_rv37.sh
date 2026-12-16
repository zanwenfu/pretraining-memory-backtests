#!/bin/bash
#SBATCH -J pr-rv37stub-dryrun
#SBATCH -p compsci
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv37/dry_run_rv37_%j.out
# Round rv37's free dry run on the cluster (CPU only, no GPU, no model weights loaded): the builder and its planted breaks, the
# tokenizers, the parser, the GPU-hour guard, the cross-card rule on stored pairs, dry submissions, the job with the stand-in model
# through every model and stage, the job's refusals and the reader's planted faults. The weights are checked by fetch_rv37.sbatch
# and the analysis by analysis/rv37_s.py --known-answer and --scenario (laptop). Every check prints PASS or FAIL; the last line
# says DRY RUN PASS only if all passed.
#   EXPECT_MD5SUMS=<md5>   the laptop build's MD5SUMS md5 (the cluster build must equal it)
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
ANPY=$W/anvenv/bin/python; VPY=$W/venv/bin/python
DR=dryrun_rv37
if [ -d $DR ]; then mv $DR ${DR}_old_$(date +%Y%m%d_%H%M%S); fi   # an earlier dry run's folder is kept, never deleted
mkdir -p $DR logs/rv37
NPASS=0; NFAIL=0; FAILED=""
ok() { NPASS=$((NPASS + 1)); echo "PASS $*"; }
no() { NFAIL=$((NFAIL + 1)); FAILED="$FAILED | $*"; echo "FAIL $*"; }
refused() {  # name: the last command was refused by the stage gate, with its reason, and no sbatch line was printed (review 3, M1)
    if grep -q "^REFUSED by the stage gate" $DR/last.out && grep -q "^GATE: " $DR/last.out && ! grep -q "^DRY:" $DR/last.out; then
        ok "$1: refused by the gate ($(grep -m1 '^GATE: ' $DR/last.out | cut -c7-150))"
    else no "$1: not refused by the stage gate"; tail -4 $DR/last.out; fi
}
expect() {  # name wanted-exit command...  (runs the command, compares its exit code)
    local name=$1 want=$2; shift 2
    "$@" > $DR/last.out 2>&1; local rc=$?
    if [ $rc = $want ]; then ok "$name (exit $rc)"; else no "$name (exit $rc, wanted $want)"; tail -5 $DR/last.out; fi
}
echo "DRY RUN START $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_JOB_ID:-none} on $(hostname)"
echo "== code md5"; md5sum code/rv37/* code/budget_dec7.py code/r19_audit.py code/r7_probe.py code/make_r19_prompts.py code/make_league_sft.py \
    code/make_r8h1_prompts.py code/make_r10q_probes.py jobs_dec7/dec7_env.sh jobs_dec7/verify_dec7.sbatch

# 1. builder ------------------------------------------------------------------------------------------------------------------
echo "== 1. builder"
if [ ! -d data/prompts_rv37 ]; then
    $ANPY code/rv37/make_rv37_prompts.py --root $W --fallback $DR/fallback > $DR/builder.out 2>&1; rc=$?
    cat $DR/builder.out
    [ $rc = 0 ] && ok "builder: every check, 41 files written" || no "builder (exit $rc)"
else
    echo "data/prompts_rv37 exists: rebuilding into $DR/rebuild to compare"
    rm -rf $DR/rebuild; $ANPY code/rv37/make_rv37_prompts.py --root $W --out $DR/rebuild > $DR/builder.out 2>&1; rc=$?
    grep -E '^(PASS|FAIL)' $DR/builder.out | grep -c PASS | sed 's/^/builder checks passed: /'
    [ $rc = 0 ] && cmp -s $DR/rebuild/MD5SUMS data/prompts_rv37/MD5SUMS && ok "builder rebuild equals data/prompts_rv37" || no "builder rebuild"
fi
got=$(md5sum < data/prompts_rv37/MD5SUMS | cut -c1-32)
[ "$got" = "${EXPECT_MD5SUMS:-x}" ] && ok "cluster build's MD5SUMS equals the laptop build's ($got)" || no "MD5SUMS $got vs laptop ${EXPECT_MD5SUMS:-unset}"
(cd data/prompts_rv37 && md5sum -c --quiet MD5SUMS) && ok "41 question files match MD5SUMS" || no "question files vs MD5SUMS"
# planted breaks: a reordered rv30 list, a wrong 2018-19 table
for plant in rest19 standings; do
    PRT=$DR/planted_root_$plant; rm -rf $PRT; mkdir -p $PRT/data/api_football $PRT/data
    for d in prompts_r7f2 prompts_r19 prompts_rv30 international_results prompts_r8h1; do ln -s $W/data/$d $PRT/data/$d; done
    ln -s $W/data/api_football/fixtures $PRT/data/api_football/fixtures; ln -s $W/data/api_football/standings $PRT/data/api_football/standings
    if [ $plant = rest19 ]; then
        rm $PRT/data/prompts_rv30; mkdir $PRT/data/prompts_rv30; cp $W/data/prompts_rv30/test_rest25.jsonl $PRT/data/prompts_rv30/
        (sed -n 2p $W/data/prompts_rv30/test_rest19.jsonl; sed -n 1p $W/data/prompts_rv30/test_rest19.jsonl; sed -n '3,$p' $W/data/prompts_rv30/test_rest19.jsonl) > $PRT/data/prompts_rv30/test_rest19.jsonl
    else
        rm $PRT/data/api_football/standings; mkdir -p $PRT/data/api_football/standings; cp $W/data/api_football/standings/L39_S2024.json $PRT/data/api_football/standings/
        $ANPY -c "import json; d=json.load(open('$W/data/api_football/standings/L39_S2018.json')); s=d['response'][0]['league']['standings'][0]; s[5]['rank'], s[6]['rank'] = 7, 6; json.dump(d, open('$PRT/data/api_football/standings/L39_S2018.json','w'))"
    fi
    expect "builder catches a planted $plant" 1 $ANPY code/rv37/make_rv37_prompts.py --root $PRT --out planted_out
    grep -E '^FAIL' $DR/last.out | head -3
done

# 2. tokenizers ----------------------------------------------------------------------------------------------------------------
echo "== 2. tokenizers (seven models, all 41 files)"
$VPY code/rv37/tokcheck_rv37.py --prompts data/prompts_rv37 --out $DR/tokcheck.json > $DR/tokcheck.out 2>&1; rc=$?
grep -vE 'warnings.warn|^\s*$' $DR/tokcheck.out | tail -20
[ $rc = 0 ] && ok "tokenizers: 0 prefix mismatches, distinct answer spans, all seven models" || no "tokenizers (exit $rc)"
TP=$DR/tok_planted; rm -rf $TP; mkdir -p $TP; cp data/prompts_rv37/*.jsonl $TP/
$ANPY -c "
import json; p='$TP/w_a19_real_ex1.jsonl'; rows=[json.loads(l) for l in open(p)]; rows[0]['answers'][3] = rows[0]['answers'][2]
open(p,'w').write(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))"
expect "tokenizer check catches a planted duplicate answer" 1 $VPY code/rv37/tokcheck_rv37.py --prompts $TP --out $DR/tok_planted.json --models o7b=allenai/OLMo-2-1124-7B

# 3. parser, guard, cross-card rule, dry submissions --------------------------------------------------------------------------
echo "== 3. parser, guard, rule, submissions"
expect "greedy parser on the registered planted strings" 0 $ANPY code/rv37/read_rv37.py parser-test; cat $DR/last.out
expect "GPU-hour guard self-test (shared and rv37)" 0 $ANPY code/rv37/budget.py --self-test; cat $DR/last.out
expect "guard on the live cluster: a pilot of 0.2 GPU-hours fits" 0 $ANPY code/rv37/budget.py check --hours 0.2; cat $DR/last.out
expect "guard refuses a job of 10.5 GPU-hours (past the round's cap)" 1 $ANPY code/rv37/budget.py check --hours 10.5
expect "guard refuses 81 GPU-hours even as a retry" 1 $ANPY code/rv37/budget.py check --hours 81 --retry
expect "cross-card rule on the stored round-8 / round-19 Llama pairs (passes; planted +0.05 caught)" 0 $ANPY code/rv37/read_rv37.py rule-test --anchors $W/anchors_rv37 --prompts data/prompts_rv37; cat $DR/last.out
expect "pilot and batch-1 gates on the stored anchors (pass) and planted changes (caught)" 0 $ANPY code/rv37/read_rv37.py anchor-test --anchors $W/anchors_rv37 --prompts data/prompts_rv37; cat $DR/last.out
expect "dry submission of the seven pilots" 0 env DRY=1 bash code/rv37/submit_rv37.sh pilot l31b l3b mn ms mi q7b o7b; grep -E '^(==|DRY)' $DR/last.out
# fake logs for the dry submissions: a pilot's per-component timing lines (S 40 + 12 s, W/L/T scoring 100 s, greedy 30 s, the
# pilot-only grid check 8 s and memory check 3 s) and the terminal PASS lines the stage gates read (review 3, M1 and minor 5)
{ printf 'loaded X\nwrote results_rv37/ms/pilot/ms__grid_s_a19_real.json: 16 items in 40s\nwrote results_rv37/ms/pilot/ms__gen_s_a19_real.json: 16 items in 12s\n'
  printf 'TASK SECONDS memcheck largest_pass 3\nTASK SECONDS score w_a19_real_ex1,l_a19_real_ex1 100\nTASK SECONDS gen w_a19_real_ex1 30\nTASK SECONDS grid s_a19_real 8\n'
  for t in ms o7b q7b; do printf 'SAME SCORING %s: largest difference 0.00e+00: PASS\nREPRO %s a5000: terminal checks PASS; cross-card flags none\n' $t $t; done; } > $DR/fake_pilot.log
{ printf 'TASK SECONDS score w_a19_real_ex1 3\nTASK SECONDS gen w_a19_real_ex1 1\nwrote x: 16 items in 2s\n'
  printf 'SAME SCORING q7b: largest difference 0.00e+00: PASS\nREPRO q7b a5000: terminal checks PASS; cross-card flags none\n'; } > $DR/fake_pilot_fast.log
sed 's/^REPRO q7b a5000: terminal checks PASS/REPRO q7b a5000: terminal checks FAIL/' $DR/fake_pilot.log > $DR/fake_pilot_reprofail.log
grep -v '^SAME SCORING q7b' $DR/fake_pilot_reprofail.log > $DR/fake_pilot_samefail.log; echo 'SAME SCORING q7b: largest difference 3.00e-03: FAIL' >> $DR/fake_pilot_samefail.log
printf 'BATCH-1 STORED VALUES ms a5000: terminal checks PASS; flags none\n' > $DR/fake_b1.log
printf 'BATCH-1 STORED VALUES ms a5000: terminal checks FAIL; flags none\n' > $DR/fake_b1_fail.log
NOW=$(date +%s); END=$((NOW - 3600))   # the previous stage's job ended an hour ago
printf '%s\tpilot\trv37_pilot_x.tar.gz\tmd5\tresults_rv37 logs/rv37 code/rv37 data/prompts_rv37\n%s\tb1\trv37_b1_x.tar.gz\tmd5\tresults_rv37 logs/rv37 code/rv37\n' $((END + 60)) $((END + 60)) > $DR/backups_ok.tsv
printf '%s\tpilot\trv37_pilot_x.tar.gz\tmd5\tresults_rv37 logs/rv37\n%s\tb1\trv37_b1_x.tar.gz\tmd5\tresults_rv37 logs/rv37\n' $((END - 60)) $((END - 60)) > $DR/backups_early.tsv
: > $DR/backups_none.tsv; : > $DR/override_none.txt
printf 'q7b repro the driver differs from the anchor job (recorded in the run log)\n' > $DR/override_q7b.txt
printf 'q7b b1check not an allowed exception\n' > $DR/override_wrong.txt
G1=(DRY=1 DRY_CARD=a5000 PREV_END=$END BACKUPS_FILE=$DR/backups_ok.tsv OVERRIDE_FILE=$DR/override_none.txt)
expect "price arithmetic per component (units, registered rates, greedy cost does not move batch 2, caps, floor, seven models)" 0 $ANPY code/rv37/read_rv37.py price-test; cat $DR/last.out
expect "dry submission of batch 1 (pilot 400 s elapsed; S 52 s, scoring 100 s, greedy 30 s, pilot-only checks 11 s)" 0 env "${G1[@]}" PILOT_SECONDS=400 PILOT_LOG=$DR/fake_pilot.log PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37.sh b1 ms o7b; grep -E '^(==|DRY|re-priced|GATE|shared)' $DR/last.out
grep -q "ms b1: card a5000, limit 00:22:00" $DR/last.out && ok "batch-1 limit from the measured components and fixed time (22 minutes)" || no "batch-1 limit arithmetic"
expect "a re-priced round past 8.5 GPU-hours pauses the batches" 1 env "${G1[@]}" PILOT_SECONDS=9999 PILOT_LOG=$DR/fake_pilot.log PREV_LOG=$DR/fake_b1.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37.sh b2 ms
grep -E '^(re-priced|PAUSED)' $DR/last.out; grep -q '^PAUSED' $DR/last.out && ok "the pause names itself" || no "no PAUSED line"
expect "the re-price pauses on a partial sum past 8.5 too (six pilots missing; review 3, minor 6)" 1 env "${G1[@]}" DRY_MISSING="l31b l3b mn ms mi o7b" PILOT_SECONDS=99999 PILOT_LOG=$DR/fake_pilot.log PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37.sh b1 q7b
grep -E '^(re-priced|PAUSED)' $DR/last.out; grep -q '^PAUSED' $DR/last.out && grep -q 'a lower bound' $DR/last.out && ok "partial sum paused, called a lower bound" || no "partial-sum pause"
expect "dry submission of batch 2 capped at 1.5 x price (CONTINUE=1, very slow pilot)" 0 env "${G1[@]}" CONTINUE=1 PILOT_SECONDS=9999 PILOT_LOG=$DR/fake_pilot.log PREV_LOG=$DR/fake_b1.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37.sh b2 ms; grep -E '^(==|GATE)' $DR/last.out
grep -q "limit 01:25:00" $DR/last.out && ok "batch-2 limit of Mistral-Small capped at 1:25:00" || no "batch-2 cap"
expect "dry submission floors a fast batch at 10 minutes" 0 env "${G1[@]}" PILOT_SECONDS=30 PILOT_LOG=$DR/fake_pilot_fast.log PREV_LOG=$DR/fake_pilot_fast.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37.sh b1 q7b
grep -q "limit 00:10:00" $DR/last.out && ok "10-minute floor" || no "10-minute floor"
# the stage gates (review 3, M1): every refusal path, and the one registered exception
P1=(PILOT_SECONDS=400 PILOT_LOG=$DR/fake_pilot.log)
expect "gate: a planted reproduction failure (exit 10) blocks batch 1" 1 env "${G1[@]}" "${P1[@]}" PREV_LOG=$DR/fake_pilot_reprofail.log PREV_STATE="FAILED 10:0" bash code/rv37/submit_rv37.sh b1 q7b
refused "planted reproduction failure"
expect "gate: a reproduction PASS line from another card does not count" 1 env "${G1[@]}" "${P1[@]}" DRY_CARD=pro6000 PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37.sh b1 q7b
refused "a reproduction PASS line from another card does not count"
expect "gate: the registered override lets a reproduction failure through" 0 env "${G1[@]}" "${P1[@]}" OVERRIDE_FILE=$DR/override_q7b.txt PREV_LOG=$DR/fake_pilot_reprofail.log PREV_STATE="FAILED 10:0" bash code/rv37/submit_rv37.sh b1 q7b
grep -E '^GATE' $DR/last.out; grep -q 'registered exception' $DR/last.out && grep -q '^DRY: sbatch' $DR/last.out && ok "the exception is printed with its reason, and the job reaches sbatch" || no "override not printed"
expect "gate: an override line of another kind is not the exception" 1 env "${G1[@]}" "${P1[@]}" OVERRIDE_FILE=$DR/override_wrong.txt PREV_LOG=$DR/fake_pilot_reprofail.log PREV_STATE="FAILED 10:0" bash code/rv37/submit_rv37.sh b1 q7b
refused "an override line of another kind is not the exception"
expect "gate: the override never covers a same-scoring failure (exit 9)" 1 env "${G1[@]}" "${P1[@]}" OVERRIDE_FILE=$DR/override_q7b.txt PREV_LOG=$DR/fake_pilot_samefail.log PREV_STATE="FAILED 9:0" bash code/rv37/submit_rv37.sh b1 q7b
refused "the override never covers a same-scoring failure (exit 9)"
expect "gate: no verified backup blocks batch 1" 1 env "${G1[@]}" "${P1[@]}" BACKUPS_FILE=$DR/backups_none.tsv PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37.sh b1 q7b
refused "no verified backup blocks batch 1"
expect "gate: a backup started before the job ended does not count" 1 env "${G1[@]}" "${P1[@]}" BACKUPS_FILE=$DR/backups_early.tsv PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37.sh b1 q7b
refused "a backup started before the job ended does not count"
expect "gate: a planted batch-1 stored-count failure (exit 11) blocks batch 2" 1 env "${G1[@]}" "${P1[@]}" PREV_LOG=$DR/fake_b1_fail.log PREV_STATE="FAILED 11:0" bash code/rv37/submit_rv37.sh b2 ms
refused "a planted batch-1 stored-count failure (exit 11) blocks batch 2"
expect "gate: batch 1 still running (no end time) blocks batch 2" 1 env "${G1[@]}" "${P1[@]}" PREV_END=0 PREV_LOG=$DR/fake_b1.log PREV_STATE="RUNNING 0:0" bash code/rv37/submit_rv37.sh b2 ms
refused "batch 1 still running (no end time) blocks batch 2"
expect "gate: batch 2 passes with batch 1's PASS line and a later b1 backup" 0 env "${G1[@]}" "${P1[@]}" PREV_LOG=$DR/fake_b1.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37.sh b2 ms
grep -E '^(GATE|DRY)' $DR/last.out; grep -q '^DRY: sbatch' $DR/last.out && ok "batch 2 reaches sbatch" || no "batch 2 did not reach sbatch"

# 4. the job with the stand-in, every model and stage --------------------------------------------------------------------------
echo "== 4. the job with the stand-in model: 7 models x 3 stages"
rm -rf $DR/results $DR/stub_calls.jsonl; export STUB_LOG=$W/$DR/stub_calls.jsonl
export STUB_ANCHORS=$W/anchors_rv37   # form S of A19 copied from the stored anchors, so the terminal gates pass (review 3, M1)
n=0
for TAG in l31b l3b mn ms mi q7b o7b; do
    case $TAG in l31b|l3b|mi) CARD=pro6000 ;; *) CARD=a5000 ;; esac
    for STAGE in pilot b1 b2; do
        n=$((n + 1))
        env STUB=1 TAG=$TAG STAGE=$STAGE CARD=$CARD RESULTS_DIR=$DR/results SLURM_JOB_ID=stub$n bash code/rv37/rv37_job.sbatch > $DR/job_${TAG}_$STAGE.out 2>&1; rc=$?
        if [ $rc = 0 ] && grep -q "RV37 DONE" $DR/job_${TAG}_$STAGE.out; then ok "stand-in job $TAG $STAGE ($CARD): $(grep 'RV37 DONE' $DR/job_${TAG}_$STAGE.out | sed 's/.*: //')"
        else no "stand-in job $TAG $STAGE (exit $rc)"; tail -8 $DR/job_${TAG}_$STAGE.out; fi
    done
done
env STUB=1 TAG=l31b STAGE=pilot CARD=a5000 RESULTS_DIR=$DR/results_a5000 SLURM_JOB_ID=stubA bash code/rv37/rv37_job.sbatch > $DR/job_l31b_pilot_a5000.out 2>&1 \
    && ok "stand-in pilot of Llama-3.1-8B on the A5000 path" || no "A5000 path"
grep -hE '^(REPRO|BATCH-1|SAME SCORING|MEMCHECK)' $DR/job_l31b_pilot.out $DR/job_l31b_b1.out $DR/job_ms_b1.out $DR/job_l31b_pilot_a5000.out
# planted (review 3, M1), on Mistral-Nemo (stored known count 62; Qwen2.5-7B's is 0, which made-up values also give): without the stored anchors, the made-up values must fail the pilot's reproduction (exit 10) and batch 1's
# stored known count (exit 11), each after every output, the distribution tables and the output md5s are written
for st in pilot b1; do
    want=$([ $st = pilot ] && echo 10 || echo 11)
    env -u STUB_ANCHORS STUB=1 TAG=mn STAGE=$st CARD=a5000 RESULTS_DIR=$DR/results_noanchor SLURM_JOB_ID=stubN$st bash code/rv37/rv37_job.sbatch > $DR/job_noanchor_$st.out 2>&1; rc=$?
    nout=$(ls $DR/results_noanchor/mn/$st | wc -l)
    if [ $rc = $want ] && grep -q "READ CHECK mn $st: PASS" $DR/job_noanchor_$st.out && [ -s $DR/results_noanchor/mn/$st.dist.json ] \
        && [ -s $DR/results_noanchor/mn/$st.MD5_OUTPUTS ] && ! grep -q "RV37 DONE" $DR/job_noanchor_$st.out; then
        ok "planted terminal failure at $st: exit $rc, $nout outputs, distribution tables and md5s written, no DONE line"
    else no "planted terminal failure at $st (exit $rc, wanted $want)"; tail -4 $DR/job_noanchor_$st.out; fi
    grep -E '^RV37 (FAILED|PILOT|BATCH)' $DR/job_noanchor_$st.out
done
grep -E '^(card|settings|STAGE|versions)' $DR/job_l31b_pilot.out $DR/job_o7b_b1.out $DR/job_l31b_pilot_a5000.out
$ANPY - $STUB_LOG <<'EOF' > $DR/calls_check.out 2>&1; rc=$?
import json, sys
calls = [json.loads(l) for l in open(sys.argv[1])]
HUB = {"l31b": ("meta-llama/Llama-3.1-8B", "float16"), "l3b": ("meta-llama/Meta-Llama-3-8B", "float16"),
       "mn": ("mistralai/Mistral-Nemo-Base-2407", "bfloat16"), "ms": ("mistralai/Mistral-Small-24B-Base-2501", "bfloat16"),
       "mi": ("mistralai/Mistral-7B-v0.3", "float16"), "q7b": ("Qwen/Qwen2.5-7B", "float16"), "o7b": ("allenai/OLMo-2-1124-7B", "bfloat16")}
CARD = {"l31b": "pro6000", "l3b": "pro6000", "mi": "pro6000"}
S = {"pilot": ["a19", "b19", "b25"], "b1": ["a19"], "b2": ["b19", "b25"]}
bad, seen = [], set()
for c in calls:
    a = c["argv"]
    tag = a[a.index("--tag") + 1]
    out = a[a.index("--out-dir") + 1]
    stage = out.rstrip("/").split("/")[-1]
    if "results_a5000" in out:
        continue
    seen.add((tag, stage, c["prog"]))
    hub, dt = HUB[tag]
    card = CARD.get(tag, "a5000")
    e = c["env"]
    model = a[a.index("--model") + 1]
    want_model = model.startswith("/var/tmp/zf93_rv37_") if card == "pro6000" else model == hub
    lim = a[a.index("--limit") + 1] if "--limit" in a else None
    checks = {"model": want_model and c["model_ok"], "dtype": e["COMPUTE_DTYPE"] == dt, "attn": e["ATTN"] == "sdpa",
              "grid_batch": e["GRID_BATCH"] == ("12" if tag == "o7b" else None), "offline": e["HF_HUB_OFFLINE"] == "1" and e["TRANSFORMERS_OFFLINE"] == "1",
              "no_token": not e["HF_TOKEN"] and not e["HUGGING_FACE_HUB_TOKEN"], "card": e["STUB_CARD"] == card,
              "limit": lim == ("16" if stage == "pilot" else None)}
    if c["prog"] == "r19_audit":
        files = a[a.index("--prompts") + 1:a.index("--out-dir")]
        want = [f"s_{k}_{v}.jsonl" for k in S[stage] for v in ("real", "fict")]
        checks["files"] = [f.split("/")[-1] for f in files] == want
        checks["style_modes"] = a[a.index("--style") + 1] == "plain" and a[a.index("--modes") + 1:a.index("--modes") + 3] == ["gen", "grid"]
    else:
        plan = json.load(open(a[a.index("--plan") + 1]))
        sc = [t for t in plan if t["mode"] == "score"]
        names = sorted(f.split("/")[-1][:-6] for t in sc for f in t["prompts"])
        want = sorted(f"{f}_{k}_{v}_{x}" for k in S[stage] for v in ("real", "fict") for f, x in [(f, "ex1") for f in "wlt"] + [(f, "ex2") for f in "wl"])
        if "a19" in S[stage]:
            want = sorted(want + ["w_a19_open_ex1", "l_a19_open_ex1", "t_a19_open_ex1", "w_a19_open_ex2", "l_a19_open_ex2"])
        checks["score_files"] = names == want
        pp = [(len(t["prompts"]), t["per_pass"]) for t in sc]
        checks["passes"] = all(p in ((6, 1), (3, 2), (4, 2), (2, 4)) for p in pp)
        gen = sorted(t["prompts"][0].split("/")[-1][:-6] for t in plan if t["mode"] == "gen")
        checks["gen"] = gen == (want if stage == "pilot" else ["l_a19_real_ex1", "t_a19_real_ex1", "w_a19_real_ex1"] if stage == "b1" else [])
        checks["grid_check"] = [t["prompts"][0].split("/")[-1] for t in plan if t["mode"] == "grid"] == (["s_a19_real.jsonl"] if stage == "pilot" else [])
        mc = [t for t in plan if t["mode"] == "memcheck"]   # review 3, minor 11: the pilot's memory check, first, over its score tasks
        checks["memcheck"] = (len(mc) == 1 and plan[0]["mode"] == "memcheck" and mc[0]["tasks"] == sc) if stage == "pilot" else not mc
    for k, v in checks.items():
        if not v:
            bad.append(f"{tag} {stage} {c['prog']}: {k}")
missing = [(t, s, p) for t in HUB for s in S for p in ("r19_audit", "rv37_forms") if (t, s, p) not in seen]
print(f"{len(calls)} calls; {len(seen)} model x stage x program combinations; missing {missing}; problems {bad[:20]}")
sys.exit(1 if bad or missing else 0)
EOF
cat $DR/calls_check.out
[ $rc = 0 ] && ok "every process: the right files, model, compute type, attention, GRID_BATCH, card, Hub offline, no token, limit" || no "stand-in call settings"

# 5. refusals -----------------------------------------------------------------------------------------------------------------
echo "== 5. refusals"
unset STUB_LOG
expect "refuses an existing output" 6 env STUB=1 TAG=q7b STAGE=b1 CARD=a5000 RESULTS_DIR=$DR/results bash code/rv37/rv37_job.sbatch
expect "RETRY=1 keeps finished files and runs only what is missing" 0 env STUB=1 RETRY=1 TAG=q7b STAGE=b1 CARD=a5000 RESULTS_DIR=$DR/results STUB_ANCHORS=$W/anchors_rv37 bash code/rv37/rv37_job.sbatch
grep -c '^exists' $DR/last.out | sed 's/^/   outputs skipped as existing: /'
T1=$DR/tampered1; rm -rf $T1; mkdir -p $T1; cp data/prompts_rv37/* $T1/; sed -i '1s/Norwich/Norwlch/' $T1/w_a19_real_ex1.jsonl
expect "refuses a question file with the wrong md5" 5 env STUB=1 TAG=q7b STAGE=pilot CARD=a5000 RESULTS_DIR=$DR/r_t1 PROMPTS_DIR=$T1 bash code/rv37/rv37_job.sbatch
T2=$DR/tampered2; rm -rf $T2; mkdir -p $T2; cp $T1/* $T2/; (cd $T2 && md5sum *.jsonl > MD5SUMS)
expect "refuses a changed file even with a matching MD5SUMS (the pinned sum)" 5 env STUB=1 TAG=q7b STAGE=pilot CARD=a5000 RESULTS_DIR=$DR/r_t2 PROMPTS_DIR=$T2 bash code/rv37/rv37_job.sbatch
mkdir -p $DR/empty_cache
expect "refuses a missing model" 4 env STUB=1 TAG=q7b STAGE=pilot CARD=a5000 RESULTS_DIR=$DR/r_m HUB_CACHE_OVERRIDE=$W/$DR/empty_cache bash code/rv37/rv37_job.sbatch
: > $DR/token
expect "refuses a token file" 3 env STUB=1 TAG=q7b STAGE=pilot CARD=a5000 RESULTS_DIR=$DR/r_tok TOKEN_CHECK_EXTRA=$W/$DR/token bash code/rv37/rv37_job.sbatch
rm -f $DR/token
expect "refuses a card the model may not use" 2 env STUB=1 TAG=mn STAGE=pilot CARD=pro6000 RESULTS_DIR=$DR/r_c bash code/rv37/rv37_job.sbatch
expect "refuses an unknown model" 2 env STUB=1 TAG=g2b STAGE=pilot CARD=a5000 RESULTS_DIR=$DR/r_u bash code/rv37/rv37_job.sbatch

# 6. the reader's planted faults ------------------------------------------------------------------------------------------------
echo "== 6. reader faults"
for fault in nan missing reorder dup; do
    expect "the reader catches a planted '$fault'" 7 env STUB=1 STUB_FAULT=$fault TAG=o7b STAGE=b1 CARD=a5000 RESULTS_DIR=$DR/fault_$fault bash code/rv37/rv37_job.sbatch
    grep '^PROBLEM' $DR/last.out | head -2
done
expect "the reader passes a clean stand-in batch" 0 $ANPY code/rv37/read_rv37.py check --stage b2 --tag ms --out-dir $DR/results/ms/b2 --prompts data/prompts_rv37

# 7. the real programs on a CPU with a tiny random model -------------------------------------------------------------------------
echo "== 7. the real r19_audit.py and rv37_forms.py on a tiny random model (CPU)"
CT=$DR/cpu_tiny bash code/rv37/cpu_tiny_rv37.sh > $DR/cpu_tiny.out 2>&1; rc=$?
cat $DR/cpu_tiny.out | grep -vE 'warnings.warn|^\s*$' | head -30
[ $rc = 0 ] && ok "tiny-model run: same scoring, complete outputs, planted change caught (Mistral-7B and OLMo-2-7B tokenizers)" || no "tiny-model run (exit $rc)"

echo "DRY RUN $([ $NFAIL = 0 ] && echo PASS || echo FAIL): $NPASS checks passed, $NFAIL failed$FAILED"
echo "END $(TZ=America/New_York date '+%F %T %Z')"
[ $NFAIL = 0 ]
