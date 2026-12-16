#!/bin/bash
#SBATCH -J pr-rv37stub-dryrun-a1
#SBATCH -p compsci
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv37/dry_run_rv37_a1_%j.out
# Round rv37, amendment 1 (notes/amendment_rv37_W_fallback_dec7.md): the free dry run of the changed parts (CPU only, no GPU, no
# model weights loaded). (1) the question files: the stamped builder rebuilds the stamped list and the fallback twins; the live W
# files equal the twins and follow the registered fallback wording (independent check, planted faults); the new list's md5 is the
# one rv37_job_a1.sbatch pins. (2) tokenizers on the live files. (3) the job with the stand-in: the W re-pilot (wpilot) and pilot,
# batch 1 and batch 2 of every model through rv37_job_a1.sbatch. (4) refusals, including the stamped job script refusing the swapped
# list. (5) the wording rule before batch 1 (submit_rv37_a1.sh, DRY=1): the real state is refused, planted cases are refused, a clean
# repeat passes; the W re-pilot's own dry submission; the stamped dry run's stage-gate tests repeated on the new script. (6) the real
# programs on a tiny random model, for batch 1 and for the wpilot plan. Every check prints PASS or FAIL; the last line says
# DRY RUN A1 PASS only if all passed.
#   EXPECT_TWINS=<md5>  the md5 of the laptop build's twin list ("<md5>  <name>" lines sorted by name; the cluster's must equal it)
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
ANPY=$W/anvenv/bin/python; VPY=$W/venv/bin/python
DR=dryrun_rv37_a1
if [ -d $DR ]; then mv $DR ${DR}_old_$(date +%Y%m%d_%H%M%S); fi   # an earlier dry run's folder is kept, never deleted
mkdir -p $DR logs/rv37
NPASS=0; NFAIL=0; FAILED=""
ok() { NPASS=$((NPASS + 1)); echo "PASS $*"; }
no() { NFAIL=$((NFAIL + 1)); FAILED="$FAILED | $*"; echo "FAIL $*"; }
refused() {  # name: the last command was refused by the stage gate, with its reason, and no sbatch line was printed
    if grep -q "^REFUSED by the stage gate" $DR/last.out && grep -q "^GATE: " $DR/last.out && ! grep -q "^DRY:" $DR/last.out; then
        ok "$1: refused by the gate ($(grep '^GATE: ' $DR/last.out | tail -1 | cut -c7-150))"
    else no "$1: not refused by the stage gate"; tail -4 $DR/last.out; fi
}
wrefused() {  # name [text]: the last command was refused by the wording rule (with the text, if given), and no sbatch line was printed
    if grep -q "^REFUSED by the wording rule" $DR/last.out && grep -q "^WORDING RULE: REFUSED" $DR/last.out && ! grep -q "^DRY:" $DR/last.out \
        && { [ -z "${2:-}" ] || grep -q -- "$2" $DR/last.out; }; then
        ok "$1: refused by the wording rule ($(grep -E '^(W|L|T) ' $DR/last.out | grep -vE 'no pilot file' | tail -1 | cut -c1-170))"
    else no "$1: not refused by the wording rule${2:+ with '$2'}"; tail -6 $DR/last.out; fi
}
expect() {  # name wanted-exit command...  (runs the command, compares its exit code)
    local name=$1 want=$2; shift 2
    "$@" > $DR/last.out 2>&1; local rc=$?
    if [ $rc = $want ]; then ok "$name (exit $rc)"; else no "$name (exit $rc, wanted $want)"; tail -5 $DR/last.out; fi
}
echo "DRY RUN A1 START $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_JOB_ID:-none} on $(hostname)"
echo "== code md5"; md5sum code/rv37/*.py code/rv37/*.sh code/rv37/*.sbatch code/budget_dec7.py code/r19_audit.py code/r7_probe.py

# 1. the question files ---------------------------------------------------------------------------------------------------------
echo "== 1. question files"
PIN=$(sed -n 's/^QMD5SUMS=\([0-9a-f]\{32\}\).*/\1/p' code/rv37/rv37_job_a1.sbatch)
LIVE=$(md5sum < data/prompts_rv37/MD5SUMS | cut -c1-32)
[ "$LIVE" = "$PIN" ] && [ "$PIN" = f02a29d39ba6a829b882ab4d541ecfe7 ] && ok "the live MD5SUMS md5 equals rv37_job_a1.sbatch's pin ($PIN)" || no "MD5SUMS $LIVE vs pin $PIN"
(cd data/prompts_rv37 && md5sum -c --quiet MD5SUMS) && [ "$(grep -c jsonl data/prompts_rv37/MD5SUMS)" = 41 ] && ok "41 live question files match MD5SUMS" || no "live files vs MD5SUMS"
OLDPIN=$(sed -n 's/^QMD5SUMS=\([0-9a-f]\{32\}\).*/\1/p' code/rv37/rv37_job.sbatch)
[ "$(md5sum < data/prompts_rv37_superseded_wording_W_dec7/MD5SUMS | cut -c1-32)" = "$OLDPIN" ] && [ "$OLDPIN" = 3197b903c4c1045966e3c03c0e794e0e ] \
    && ok "the superseded MD5SUMS is the stamped list ($OLDPIN)" || no "superseded MD5SUMS"
$ANPY code/rv37/make_rv37_prompts.py --root $W --out $DR/rebuild --fallback $W/$DR/fallback > $DR/builder.out 2>&1; rc=$?
grep -E '^(FAIL|BUILDER|wrote|fallback)' $DR/builder.out; echo "builder checks passed: $(grep -c '^PASS' $DR/builder.out)"
[ $rc = 0 ] && [ "$(md5sum < $DR/rebuild/MD5SUMS | cut -c1-32)" = 3197b903c4c1045966e3c03c0e794e0e ] \
    && ok "the stamped builder rebuilds the stamped list (MD5SUMS 3197b903c4c1045966e3c03c0e794e0e) and 35 fallback twins" || no "builder rebuild (exit $rc)"
TW=$($ANPY -c "
import glob, hashlib, os
fs = sorted(glob.glob('$DR/fallback/*.jsonl'))
print(len(fs), hashlib.md5(''.join(hashlib.md5(open(f, 'rb').read()).hexdigest() + '  ' + os.path.basename(f) + '\n' for f in fs).encode()).hexdigest())")
[ "$TW" = "35 ${EXPECT_TWINS:-x}" ] && ok "the cluster's 35 twins equal the laptop build's (list md5 ${EXPECT_TWINS:-})" || no "twins: cluster '$TW' vs laptop '${EXPECT_TWINS:-unset}'"
if [ -d dryrun_rv37_old_20261207_090933/fallback ]; then
    n=$(cd $DR/fallback && for f in *.jsonl; do cmp -s $f ../../dryrun_rv37_old_20261207_090933/fallback/$f && echo same; done | grep -c same)
    [ "$n" = 35 ] && ok "the 35 twins equal the stamped dry run's (job 14130465 folder)" || no "twins vs the stamped dry run's: $n of 35"
fi
expect "independent check of the 14 fallback W files (registered wording, all else equal, equal to the twins, 7 planted faults caught)" 0 \
    $ANPY code/rv37/check_fallback_w_a1.py --old data/prompts_rv37_superseded_wording_W_dec7 --new data/prompts_rv37 --twins $DR/fallback --planted
grep -E '^(FAIL|one full|rows|FALLBACK)' $DR/last.out

# 2. tokenizers ------------------------------------------------------------------------------------------------------------------
echo "== 2. tokenizers (seven models, all 41 live files)"
$VPY code/rv37/tokcheck_rv37.py --prompts data/prompts_rv37 --out $DR/tokcheck.json > $DR/tokcheck.out 2>&1; rc=$?
grep -vE 'warnings.warn|^\s*$' $DR/tokcheck.out | tail -12
[ $rc = 0 ] && ok "tokenizers on the live files: 0 prefix mismatches, distinct answer spans, all seven models" || no "tokenizers (exit $rc)"

# 3. the job with the stand-in: wpilot, pilot, b1 and b2 of every model through rv37_job_a1.sbatch ---------------------------------
echo "== 3. the job with the stand-in model (rv37_job_a1.sbatch)"
rm -f $DR/stub_calls.jsonl; export STUB_LOG=$W/$DR/stub_calls.jsonl
export STUB_ANCHORS=$W/anchors_rv37
n=0
for TAG in l31b l3b mn ms mi q7b o7b; do
    case $TAG in l31b|l3b|mi) CARD=pro6000 ;; *) CARD=a5000 ;; esac
    for STAGE in wpilot pilot b1 b2; do
        n=$((n + 1))
        case $STAGE in wpilot) want=49 ;; pilot) want=83 ;; b1) want=22 ;; b2) want=28 ;; esac
        env STUB=1 TAG=$TAG STAGE=$STAGE CARD=$CARD RESULTS_DIR=$DR/results SLURM_JOB_ID=stubA$n bash code/rv37/rv37_job_a1.sbatch > $DR/job_${TAG}_$STAGE.out 2>&1; rc=$?
        if [ $rc = 0 ] && grep -q "RV37 DONE .* $TAG $STAGE: $want outputs" $DR/job_${TAG}_$STAGE.out && grep -q "job script rv37_job_a1.sbatch" $DR/job_${TAG}_$STAGE.out; then
            ok "stand-in job $TAG $STAGE ($CARD): $want outputs"
        else no "stand-in job $TAG $STAGE (exit $rc)"; tail -6 $DR/job_${TAG}_$STAGE.out; fi
    done
done
grep -q "^form S not run at stage wpilot" $DR/job_o7b_wpilot.out && grep -q "^READ CHECK o7b wpilot: PASS" $DR/job_o7b_wpilot.out \
    && ! grep -qE "^(SAME SCORING|REPRO)" $DR/job_o7b_wpilot.out && ok "wpilot: no form S, read check PASS, no grid or reproduction check" || no "wpilot log lines"
$ANPY - $STUB_LOG <<'EOF' > $DR/calls_check.out 2>&1; rc=$?
import json, sys
calls = [json.loads(l) for l in open(sys.argv[1])]
HUB = {"l31b": ("meta-llama/Llama-3.1-8B", "float16"), "l3b": ("meta-llama/Meta-Llama-3-8B", "float16"),
       "mn": ("mistralai/Mistral-Nemo-Base-2407", "bfloat16"), "ms": ("mistralai/Mistral-Small-24B-Base-2501", "bfloat16"),
       "mi": ("mistralai/Mistral-7B-v0.3", "float16"), "q7b": ("Qwen/Qwen2.5-7B", "float16"), "o7b": ("allenai/OLMo-2-1124-7B", "bfloat16")}
CARD = {"l31b": "pro6000", "l3b": "pro6000", "mi": "pro6000"}
S = {"pilot": ["a19", "b19", "b25"], "wpilot": ["a19", "b19", "b25"], "b1": ["a19"], "b2": ["b19", "b25"]}
bad, seen = [], set()
for c in calls:
    a = c["argv"]
    tag = a[a.index("--tag") + 1]
    stage = a[a.index("--out-dir") + 1].rstrip("/").split("/")[-1]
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
              "limit": lim == ("16" if stage in ("pilot", "wpilot") else None)}
    if c["prog"] == "r19_audit":
        files = a[a.index("--prompts") + 1:a.index("--out-dir")]
        want = [f"s_{k}_{v}.jsonl" for k in S[stage] for v in ("real", "fict")]
        checks["files"] = [f.split("/")[-1] for f in files] == want and stage != "wpilot"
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
        # W keeps the registered pass composition: each score task holds W with L (and T) of the same matches
        checks["w_with_l_t"] = all(any(x.split("/")[-1].startswith("l_") for x in t["prompts"]) for t in sc)
        gen = sorted(t["prompts"][0].split("/")[-1][:-6] for t in plan if t["mode"] == "gen")
        wantgen = {"pilot": want, "wpilot": [w for w in want if w.startswith("w_")], "b1": ["l_a19_real_ex1", "t_a19_real_ex1", "w_a19_real_ex1"], "b2": []}[stage]
        checks["gen"] = gen == wantgen
        checks["grid_check"] = [t["prompts"][0].split("/")[-1] for t in plan if t["mode"] == "grid"] == (["s_a19_real.jsonl"] if stage == "pilot" else [])
        mc = [t for t in plan if t["mode"] == "memcheck"]
        checks["memcheck"] = (len(mc) == 1 and plan[0]["mode"] == "memcheck" and mc[0]["tasks"] == sc) if stage in ("pilot", "wpilot") else not mc
        checks["live_prompts"] = all(f.startswith("data/prompts_rv37/") for t in plan for f in t.get("prompts", []))
    for k, v in checks.items():
        if not v:
            bad.append(f"{tag} {stage} {c['prog']}: {k}")
want_seen = {(t, s, p) for t in HUB for s in S for p in ("r19_audit", "rv37_forms") if not (s == "wpilot" and p == "r19_audit")}
missing = sorted(want_seen - seen)
extra = sorted(x for x in seen if x not in want_seen)
print(f"{len(calls)} calls; {len(seen)} model x stage x program combinations; missing {missing}; extra (form S at wpilot?) {extra}; problems {bad[:20]}")
sys.exit(1 if bad or missing or extra else 0)
EOF
cat $DR/calls_check.out
[ $rc = 0 ] && ok "every process: the right files, passes (W with L and T), greedy files, memory check, model, compute type, card, Hub offline, no token, limit; no form S at wpilot" || no "stand-in call settings"
unset STUB_LOG

# 4. refusals ----------------------------------------------------------------------------------------------------------------------
echo "== 4. refusals"
expect "the stamped job script refuses the swapped question list" 5 env STUB=1 TAG=q7b STAGE=b1 CARD=a5000 RESULTS_DIR=$DR/r_stamped bash code/rv37/rv37_job.sbatch
grep -q "MD5SUMS is not the fixed one" $DR/last.out && ok "its reason: MD5SUMS is not the fixed one" || no "stamped job's refusal reason"
expect "rv37_job_a1 refuses an existing wpilot output" 6 env STUB=1 TAG=q7b STAGE=wpilot CARD=a5000 RESULTS_DIR=$DR/results bash code/rv37/rv37_job_a1.sbatch
T1=$DR/tampered1; rm -rf $T1; mkdir -p $T1; cp data/prompts_rv37/* $T1/; sed -i '1s/Which club won/Who won/' $T1/w_a19_real_ex1.jsonl
expect "rv37_job_a1 refuses a W file put back in the main wording (wrong md5)" 5 env STUB=1 TAG=q7b STAGE=wpilot CARD=a5000 RESULTS_DIR=$DR/r_t1 PROMPTS_DIR=$T1 bash code/rv37/rv37_job_a1.sbatch
T2=$DR/tampered2; rm -rf $T2; mkdir -p $T2; cp $T1/* $T2/; (cd $T2 && md5sum *.jsonl > MD5SUMS)
expect "rv37_job_a1 refuses it even with a rewritten MD5SUMS (the pinned sum)" 5 env STUB=1 TAG=q7b STAGE=wpilot CARD=a5000 RESULTS_DIR=$DR/r_t2 PROMPTS_DIR=$T2 bash code/rv37/rv37_job_a1.sbatch
expect "rv37_job_a1 refuses an unknown stage" 2 env STUB=1 TAG=q7b STAGE=wpilot2 CARD=a5000 RESULTS_DIR=$DR/r_u bash code/rv37/rv37_job_a1.sbatch
expect "rv37_job_a1 refuses a card the model may not use at wpilot" 2 env STUB=1 TAG=mn STAGE=wpilot CARD=pro6000 RESULTS_DIR=$DR/r_c bash code/rv37/rv37_job_a1.sbatch
for fault in missing nan; do
    expect "the reader catches a planted '$fault' at wpilot" 7 env STUB=1 STUB_FAULT=$fault TAG=o7b STAGE=wpilot CARD=a5000 RESULTS_DIR=$DR/fault_$fault bash code/rv37/rv37_job_a1.sbatch
    grep '^PROBLEM' $DR/last.out | head -1
done

# 5. the wording rule before batch 1, the W re-pilot's submission, and the stage gates on the new script ------------------------------
echo "== 5. wording rule and stage gates (submit_rv37_a1.sh, DRY=1)"
echo "-- the real state: the pilot's results on the cluster, no W re-pilot yet"
expect "the real state: batch 1 is refused" 1 env DRY=1 bash code/rv37/submit_rv37_a1.sh b1 l31b l3b mn ms mi q7b o7b
grep -E '^(W|L|T) |^WORDING|^REFUSED' $DR/last.out | cut -c1-200
wrefused "the real state (W fired in OLMo-2-7B's 12 W files; no W re-pilot)" "fired at the pilot: 12 files below 0.5 in \['o7b'\]"
# fake result roots: the real pilot distributions, and a W re-pilot from the stand-in (masses 0.8)
mk_root() {  # name: copy the real pilot distributions into $DR/wr_<name>/<tag>/ and add the stand-in's wpilot distribution
    local r=$DR/wr_$1; rm -rf $r
    for t in l31b l3b mn ms mi q7b o7b; do mkdir -p $r/$t; cp results_rv37/$t/pilot.dist.json $r/$t/; cp $DR/results/$t/wpilot.dist.json $r/$t/; done
}
set_mass() {  # dist.json file mass: set the mean candidate mass of every table line of FILE (a regex) to mass, and keep the
              # wording-rule flags consistent as the job's reader writes them (a flag exactly when the mass is below 0.5)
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
EOF
}
mk_root ok
NOW=$(date +%s); END=$((NOW - 3600)); WEND=$((NOW - 1800))   # the pilot ended an hour ago, the W re-pilot half an hour ago
{ printf 'loaded X\nwrote results_rv37/ms/pilot/ms__grid_s_a19_real.json: 16 items in 40s\nwrote results_rv37/ms/pilot/ms__gen_s_a19_real.json: 16 items in 12s\n'
  printf 'TASK SECONDS memcheck largest_pass 3\nTASK SECONDS score w_a19_real_ex1,l_a19_real_ex1 100\nTASK SECONDS gen w_a19_real_ex1 30\nTASK SECONDS grid s_a19_real 8\n'
  for t in ms o7b q7b; do printf 'SAME SCORING %s: largest difference 0.00e+00: PASS\nREPRO %s a5000: terminal checks PASS; cross-card flags none\n' $t $t; done; } > $DR/fake_pilot.log
{ printf 'TASK SECONDS score w_a19_real_ex1 3\nTASK SECONDS gen w_a19_real_ex1 1\nwrote x: 16 items in 2s\n'
  printf 'SAME SCORING q7b: largest difference 0.00e+00: PASS\nREPRO q7b a5000: terminal checks PASS; cross-card flags none\n'; } > $DR/fake_pilot_fast.log
sed 's/^REPRO q7b a5000: terminal checks PASS/REPRO q7b a5000: terminal checks FAIL/' $DR/fake_pilot.log > $DR/fake_pilot_reprofail.log
grep -v '^SAME SCORING q7b' $DR/fake_pilot_reprofail.log > $DR/fake_pilot_samefail.log; echo 'SAME SCORING q7b: largest difference 3.00e-03: FAIL' >> $DR/fake_pilot_samefail.log
printf 'BATCH-1 STORED VALUES ms a5000: terminal checks PASS; flags none\n' > $DR/fake_b1.log
printf 'BATCH-1 STORED VALUES ms a5000: terminal checks FAIL; flags none\n' > $DR/fake_b1_fail.log
P='results_rv37 logs/rv37 code/rv37 data/prompts_rv37'
printf '%s\tpilot\tx.tar.gz\tmd5\t%s\n%s\twpilot\tx.tar.gz\tmd5\t%s\n%s\tb1\tx.tar.gz\tmd5\t%s\n' $((END + 60)) "$P" $((WEND + 60)) "$P" $((END + 60)) "$P" > $DR/backups_ok.tsv
printf '%s\tpilot\tx.tar.gz\tmd5\t%s\n' $((END + 60)) "$P" > $DR/backups_nowpilot.tsv
printf '%s\tpilot\tx.tar.gz\tmd5\t%s\n%s\twpilot\tx.tar.gz\tmd5\t%s\n' $((END + 60)) "$P" $((WEND - 60)) "$P" > $DR/backups_wpilot_early.tsv
printf '%s\tpilot\tx.tar.gz\tmd5\tresults_rv37 logs/rv37\n%s\tb1\tx.tar.gz\tmd5\tresults_rv37 logs/rv37\n' $((END - 60)) $((END - 60)) > $DR/backups_early.tsv
: > $DR/backups_none.tsv; : > $DR/override_none.txt
printf 'q7b repro the driver differs from the anchor job (recorded in the run log)\n' > $DR/override_q7b.txt
printf 'q7b b1check not an allowed exception\n' > $DR/override_wrong.txt
# G: a model whose pilot passed and was backed up; WG: and whose W re-pilot completed and was backed up after it ended
G=(DRY=1 DRY_CARD=a5000 PREV_END=$END BACKUPS_FILE=$DR/backups_ok.tsv OVERRIDE_FILE=$DR/override_none.txt PILOT_SECONDS=400 PILOT_LOG=$DR/fake_pilot.log PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0")
WG=(WPILOT_STATE="COMPLETED 0:0" WPILOT_END=$WEND WPILOT_SECONDS=200)
echo "-- a clean W re-pilot lets batch 1 through"
expect "W fired, its re-pilot clean in all seven, re-pilot completed and backed up: batch 1 reaches sbatch" 0 env "${G[@]}" "${WG[@]}" WORDING_RESULTS=$DR/wr_ok bash code/rv37/submit_rv37_a1.sh b1 ms o7b
grep -E '^(W|L|T|INFO|WORDING|re-priced|GATE|DRY)' $DR/last.out | cut -c1-220
grep -q "^WORDING RULE: PASS" $DR/last.out && grep -q "W stays in the round in the fallback wording" $DR/last.out && [ "$(grep -c '^DRY: sbatch.*code/rv37/rv37_job_a1.sbatch' $DR/last.out)" = 2 ] \
    && ok "the wording rule passes and both jobs reach sbatch with rv37_job_a1.sbatch" || no "clean re-pilot pass path"
R1=$(grep '^re-priced' $DR/last.out | awk '{print $7}')
env "${G[@]}" WORDING_RESULTS=$DR/wr_ok bash code/rv37/submit_rv37_a1.sh b1 ms > $DR/last2.out 2>&1
R0=$(grep '^re-priced' $DR/last2.out | awk '{print $7}')
$ANPY -c "import sys; sys.exit(0 if abs(($R1) - ($R0) - 7 * 200 / 3600) < 0.002 else 1)" && ok "the re-priced total adds the W re-pilot's measured hours ($R0 -> $R1 with 7 x 200 s)" || no "re-price with wpilot: $R0 -> $R1"
echo "-- planted cases: each must be refused"
mk_root low; set_mass $DR/wr_low/o7b/wpilot.dist.json w_b19_real_ex1 0.490
expect "the fallback also below 0.5 in one W file of one model" 1 env "${G[@]}" "${WG[@]}" WORDING_RESULTS=$DR/wr_low bash code/rv37/submit_rv37_a1.sh b1 ms
wrefused "fallback below 0.5 (OLMo-2-7B w_b19_real_ex1 0.49)" "W is dropped"
mk_root nan; set_mass $DR/wr_nan/l31b/wpilot.dist.json w_a19_open_ex2 nan
expect "a W file with no mass (nan) in the re-pilot" 1 env "${G[@]}" "${WG[@]}" WORDING_RESULTS=$DR/wr_nan bash code/rv37/submit_rv37_a1.sh b1 ms
wrefused "a missing mass counts as below 0.5" "also below 0.5"
mk_root round; set_mass $DR/wr_round/ms/wpilot.dist.json w_a19_fict_ex1 0.500
$ANPY -c "
import json; p='$DR/wr_round/ms/wpilot.dist.json'; d=json.load(open(p)); d['flags'].append('candidate mass 0.500 < 0.5 in w_a19_fict_ex1 (wording rule)'); json.dump(d, open(p,'w'))"
expect "a W file that prints 0.500 but is flagged below 0.5 (the unrounded mean)" 1 env "${G[@]}" "${WG[@]}" WORDING_RESULTS=$DR/wr_round bash code/rv37/submit_rv37_a1.sh b1 ms
wrefused "a printed 0.500 that the flag puts below 0.5" "also below 0.5"
mk_root edge; set_mass $DR/wr_edge/ms/wpilot.dist.json w_a19_fict_ex1 0.500
expect "a W file at exactly 0.500 with no flag passes (the rule is 'at least 0.5')" 0 env "${G[@]}" "${WG[@]}" WORDING_RESULTS=$DR/wr_edge bash code/rv37/submit_rv37_a1.sh b1 ms
grep -q "^WORDING RULE: PASS" $DR/last.out && grep -q "lowest 0.500, ms w_a19_fict_ex1" $DR/last.out && ok "0.500 counts as at least 0.5 and is named the lowest" || no "edge 0.500"
mk_root miss; mv $DR/wr_miss/mn/wpilot.dist.json $DR/wr_miss/mn/wpilot.dist.json.moved
expect "one model's W re-pilot missing" 1 env "${G[@]}" "${WG[@]}" WORDING_RESULTS=$DR/wr_miss bash code/rv37/submit_rv37_a1.sh b1 ms
wrefused "Mistral-Nemo's re-pilot missing" "no readable repeated-pilot distribution file for mn"
mk_root part; $ANPY -c "
import json; p='$DR/wr_part/q7b/wpilot.dist.json'; d=json.load(open(p)); d['tables']=[t for t in d['tables'] if not t.startswith('w_b25_fict_ex2:')]; json.dump(d, open(p,'w'))"
expect "one W file absent from a model's re-pilot" 1 env "${G[@]}" "${WG[@]}" WORDING_RESULTS=$DR/wr_part bash code/rv37/submit_rv37_a1.sh b1 ms
wrefused "a W file absent from Qwen2.5-7B's re-pilot" "lacks 1 of the 14 W files"
grep -q "W stays in the round" $DR/last.out && no "an incomplete repeat still printed 'W stays in the round'" || ok "an incomplete repeat prints no 'W stays in the round' line"
mk_root lfired; set_mass $DR/wr_lfired/mi/pilot.dist.json l_a19_real_ex1 0.450
expect "L below 0.5 at the pilot (no L fallback repeat is built)" 1 env "${G[@]}" "${WG[@]}" WORDING_RESULTS=$DR/wr_lfired bash code/rv37/submit_rv37_a1.sh b1 ms
wrefused "L fired at the pilot" "needs its own dated, time-stamped amendment"
mk_root nopilot; rm $DR/wr_nopilot/ms/pilot.dist.json
expect "a model's pilot distribution file missing" 1 env "${G[@]}" "${WG[@]}" WORDING_RESULTS=$DR/wr_nopilot bash code/rv37/submit_rv37_a1.sh b1 ms
wrefused "no pilot distribution for Mistral-Small" "no readable pilot distribution file for ms"
PM=$DR/prompts_mainW; rm -rf $PM; mkdir -p $PM; cp data/prompts_rv37/*.jsonl $PM/; cp data/prompts_rv37_superseded_wording_W_dec7/w_*.jsonl $PM/
expect "W fired but the live W files are in the main wording (swap missing)" 1 env "${G[@]}" "${WG[@]}" WORDING_RESULTS=$DR/wr_ok WORDING_PROMPTS=$PM bash code/rv37/submit_rv37_a1.sh b1 ms
wrefused "swap missing" "not all in the fallback wording"
mk_root clean; set_mass $DR/wr_clean/o7b/pilot.dist.json 'w_[a-z0-9_]+' 0.600; for t in l31b l3b mn ms mi q7b o7b; do rm $DR/wr_clean/$t/wpilot.dist.json; done
expect "nothing fired but the live W files are in the fallback wording" 1 env "${G[@]}" WORDING_RESULTS=$DR/wr_clean bash code/rv37/submit_rv37_a1.sh b1 ms
wrefused "fallback wording without a fired rule" "not all in the main wording"
expect "nothing fired and every form in the main wording: the rule does not block" 0 env "${G[@]}" WORDING_RESULTS=$DR/wr_clean WORDING_PROMPTS=$PM bash code/rv37/submit_rv37_a1.sh b1 ms
grep -q "^WORDING RULE: PASS" $DR/last.out && grep -q '^DRY: sbatch' $DR/last.out && ok "no fired form: batch 1 reaches sbatch" || no "no-fire pass path"
echo "-- the per-model W re-pilot gate"
expect "a W re-pilot that did not complete blocks that model's batch 1" 1 env "${G[@]}" WPILOT_STATE="FAILED 7:0" WPILOT_END=$WEND WPILOT_SECONDS=100 WORDING_RESULTS=$DR/wr_ok bash code/rv37/submit_rv37_a1.sh b1 ms
refused "a W re-pilot that did not complete"
expect "no verified wpilot backup blocks batch 1" 1 env "${G[@]}" "${WG[@]}" BACKUPS_FILE=$DR/backups_nowpilot.tsv WORDING_RESULTS=$DR/wr_ok bash code/rv37/submit_rv37_a1.sh b1 ms
refused "no verified wpilot backup"
expect "a wpilot backup started before the W re-pilot ended does not count" 1 env "${G[@]}" "${WG[@]}" BACKUPS_FILE=$DR/backups_wpilot_early.tsv WORDING_RESULTS=$DR/wr_ok bash code/rv37/submit_rv37_a1.sh b1 ms
refused "a wpilot backup started before the W re-pilot ended"
echo "-- the W re-pilot's own submission"
expect "dry submission of the seven W re-pilots on the real state (cards from cards_rv37.txt, pilot limits, guard)" 0 env DRY=1 bash code/rv37/submit_rv37_a1.sh wpilot l31b l3b mn ms mi q7b o7b
grep -E '^(==|GATE|DRY|shared)' $DR/last.out | cut -c1-230
$ANPY - $DR/last.out <<'EOF' && ok "seven wpilot jobs: registered cards, fixed pilot limits, job names pr-rv37-<tag>-wpilot, rv37_job_a1.sbatch, STAGE=wpilot; every gate passed" || no "wpilot dry submission lines"
import re, sys
t = open(sys.argv[1]).read()
want = {"l31b": ("rtx_pro_6000", "00:12:00"), "l3b": ("rtx_pro_6000", "00:12:00"), "mn": ("a5000", "00:15:00"), "ms": ("a5000", "00:20:00"),
        "mi": ("rtx_pro_6000", "00:12:00"), "q7b": ("a5000", "00:12:00"), "o7b": ("a5000", "00:12:00")}
ok = True
for tag, (g, lim) in want.items():
    pat = rf"^DRY: sbatch --parsable -J pr-rv37-{tag}-wpilot -p compsci-gpu --gres=gpu:{g}:1 -c 4 --mem=48G -t {lim} --export=ALL,TAG={tag},STAGE=wpilot,CARD=\S+ code/rv37/rv37_job_a1.sbatch$"
    ok &= bool(re.search(pat, t, re.M)) and f"GATE: {tag} pilot passed its terminal gates and was backed up after it ended" in t
sys.exit(0 if ok and "REFUSED" not in t else 1)
EOF
expect "the guard accepts the seven wpilot limits together (1.583 GPU-hours held)" 0 $ANPY code/rv37/budget.py check --hours 1.583; cat $DR/last.out
expect "a planted reproduction failure (exit 10) blocks that model's W re-pilot" 1 env "${G[@]}" PREV_LOG=$DR/fake_pilot_reprofail.log PREV_STATE="FAILED 10:0" bash code/rv37/submit_rv37_a1.sh wpilot q7b
refused "planted reproduction failure blocks the W re-pilot"
echo "-- the stamped dry run's stage-gate tests, repeated on submit_rv37_a1.sh (wording rule satisfied by the clean re-pilot root)"
G1=(DRY=1 DRY_CARD=a5000 PREV_END=$END BACKUPS_FILE=$DR/backups_ok.tsv OVERRIDE_FILE=$DR/override_none.txt WORDING_RESULTS=$DR/wr_ok)
P1=(PILOT_SECONDS=400 PILOT_LOG=$DR/fake_pilot.log)
expect "dry submission of batch 1 (pilot 400 s; S 52 s, scoring 100 s, greedy 30 s, pilot-only checks 11 s)" 0 env "${G1[@]}" "${P1[@]}" PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37_a1.sh b1 ms o7b
grep -q "ms b1: card a5000, limit 00:22:00" $DR/last.out && ok "batch-1 limit from the measured components and fixed time (22 minutes)" || no "batch-1 limit arithmetic"
expect "a re-priced round past 8.5 GPU-hours pauses the batches" 1 env "${G1[@]}" PILOT_SECONDS=9999 PILOT_LOG=$DR/fake_pilot.log PREV_LOG=$DR/fake_b1.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37_a1.sh b2 ms
grep -q '^PAUSED' $DR/last.out && ok "the pause names itself" || no "no PAUSED line"
expect "the re-price pauses on a partial sum past 8.5 too" 1 env "${G1[@]}" DRY_MISSING="l31b l3b mn ms mi o7b" PILOT_SECONDS=99999 PILOT_LOG=$DR/fake_pilot.log PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37_a1.sh b1 q7b
grep -q '^PAUSED' $DR/last.out && grep -q 'a lower bound' $DR/last.out && ok "partial sum paused, called a lower bound" || no "partial-sum pause"
expect "batch 2 capped at 1.5 x price (CONTINUE=1, very slow pilot)" 0 env "${G1[@]}" CONTINUE=1 PILOT_SECONDS=9999 PILOT_LOG=$DR/fake_pilot.log PREV_LOG=$DR/fake_b1.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37_a1.sh b2 ms
grep -q "limit 01:25:00" $DR/last.out && ok "batch-2 limit of Mistral-Small capped at 1:25:00" || no "batch-2 cap"
expect "a fast batch is floored at 10 minutes" 0 env "${G1[@]}" PILOT_SECONDS=30 PILOT_LOG=$DR/fake_pilot_fast.log PREV_LOG=$DR/fake_pilot_fast.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37_a1.sh b1 q7b
grep -q "limit 00:10:00" $DR/last.out && ok "10-minute floor" || no "10-minute floor"
expect "gate: a planted reproduction failure (exit 10) blocks batch 1" 1 env "${G1[@]}" "${P1[@]}" PREV_LOG=$DR/fake_pilot_reprofail.log PREV_STATE="FAILED 10:0" bash code/rv37/submit_rv37_a1.sh b1 q7b
refused "planted reproduction failure"
expect "gate: a reproduction PASS line from another card does not count" 1 env "${G1[@]}" "${P1[@]}" DRY_CARD=pro6000 PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37_a1.sh b1 q7b
refused "a reproduction PASS line from another card does not count"
expect "gate: the registered override lets a reproduction failure through" 0 env "${G1[@]}" "${P1[@]}" OVERRIDE_FILE=$DR/override_q7b.txt PREV_LOG=$DR/fake_pilot_reprofail.log PREV_STATE="FAILED 10:0" bash code/rv37/submit_rv37_a1.sh b1 q7b
grep -q 'registered exception' $DR/last.out && grep -q '^DRY: sbatch' $DR/last.out && ok "the exception is printed with its reason, and the job reaches sbatch" || no "override not printed"
expect "gate: an override line of another kind is not the exception" 1 env "${G1[@]}" "${P1[@]}" OVERRIDE_FILE=$DR/override_wrong.txt PREV_LOG=$DR/fake_pilot_reprofail.log PREV_STATE="FAILED 10:0" bash code/rv37/submit_rv37_a1.sh b1 q7b
refused "an override line of another kind is not the exception"
expect "gate: the override never covers a same-scoring failure (exit 9)" 1 env "${G1[@]}" "${P1[@]}" OVERRIDE_FILE=$DR/override_q7b.txt PREV_LOG=$DR/fake_pilot_samefail.log PREV_STATE="FAILED 9:0" bash code/rv37/submit_rv37_a1.sh b1 q7b
refused "the override never covers a same-scoring failure (exit 9)"
expect "gate: no verified backup blocks batch 1" 1 env "${G1[@]}" "${P1[@]}" BACKUPS_FILE=$DR/backups_none.tsv PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37_a1.sh b1 q7b
refused "no verified backup blocks batch 1"
expect "gate: a backup started before the job ended does not count" 1 env "${G1[@]}" "${P1[@]}" BACKUPS_FILE=$DR/backups_early.tsv PREV_LOG=$DR/fake_pilot.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37_a1.sh b1 q7b
refused "a backup started before the job ended does not count"
expect "gate: a planted batch-1 stored-count failure (exit 11) blocks batch 2" 1 env "${G1[@]}" "${P1[@]}" PREV_LOG=$DR/fake_b1_fail.log PREV_STATE="FAILED 11:0" bash code/rv37/submit_rv37_a1.sh b2 ms
refused "a planted batch-1 stored-count failure (exit 11) blocks batch 2"
expect "gate: batch 1 still running (no end time) blocks batch 2" 1 env "${G1[@]}" "${P1[@]}" PREV_END=0 PREV_LOG=$DR/fake_b1.log PREV_STATE="RUNNING 0:0" bash code/rv37/submit_rv37_a1.sh b2 ms
refused "batch 1 still running (no end time) blocks batch 2"
expect "gate: batch 2 passes with batch 1's PASS line and a later b1 backup" 0 env "${G1[@]}" "${P1[@]}" PREV_LOG=$DR/fake_b1.log PREV_STATE="COMPLETED 0:0" bash code/rv37/submit_rv37_a1.sh b2 ms
grep -q '^DRY: sbatch.*STAGE=b2.*rv37_job_a1.sbatch' $DR/last.out && ok "batch 2 reaches sbatch with rv37_job_a1.sbatch" || no "batch 2 did not reach sbatch"

# 6. the real programs on a CPU with a tiny random model ----------------------------------------------------------------------------
echo "== 6. the real r19_audit.py and rv37_forms.py on a tiny random model (CPU)"
CT=$DR/cpu_tiny bash code/rv37/cpu_tiny_rv37.sh > $DR/cpu_tiny.out 2>&1; rc=$?
grep -vE 'warnings.warn|^\s*$' $DR/cpu_tiny.out | head -20
[ $rc = 0 ] && ok "tiny-model run of batch 1 on the live files (stamped cpu_tiny_rv37.sh): same scoring, complete outputs, planted change caught" || no "tiny-model batch-1 run (exit $rc)"
for pair in "mi mistralai/Mistral-7B-v0.3" "o7b allenai/OLMo-2-1124-7B"; do
    set -- $pair; tag=$1; tok=$2; out=$DR/cpu_tiny_wpilot/$tag; mkdir -p $out
    if [ $tag = o7b ]; then export GRID_BATCH=12; else unset GRID_BATCH; fi
    $ANPY code/rv37/read_rv37_a1.py plan --stage wpilot --prompts data/prompts_rv37 > $out.plan.json
    $VPY code/rv37/cpu_shim_rv37.py --tokenizer $tok code/rv37/rv37_forms.py --model $tok --plan $out.plan.json --out-dir $out --tag $tag --limit 4 > $out/f.log 2>&1; rc=$?
    grep -E "^MEMCHECK|prefix mismatches" $out/f.log | sed "s|^|   $tag: |" | head -4
    $ANPY - $tag $out <<'EOF'; r2=$?
import glob, json, os, re, sys
sys.path.insert(0, "code/rv37")
import read_rv37_a1 as rd
tag, out = sys.argv[1:3]
want = sorted(rd.expected_outputs("wpilot", tag, "data/prompts_rv37"))
have = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, f"{tag}__*.json")))
probs = []
for w in want:
    if w in have:
        kind, name = w.split("__", 1)[1].split("_", 1)
        probs += rd.check_file(os.path.join(out, w), rd.qrows("data/prompts_rv37", name[:-5], 4), kind)
log = open(os.path.join(out, "f.log")).read()
mm = [int(x) for x in re.findall(r"prefix mismatches: (\d+)", log)]
okk = have == want and len(want) == 49 and not probs and mm and not any(mm) and re.search(r"^MEMCHECK largest pass: .*: ok", log, re.M) \
    and not glob.glob(os.path.join(out, "*.part"))
print(f"{'PASS' if okk else 'FAIL'} the tiny model's wpilot outputs ({tag}): {len(have)} of {len(want)}, complete, in order, finite; prefix mismatches {sum(mm) if mm else 'none'}; memory check ran; no .part {probs[:2]}")
sys.exit(0 if okk else 1)
EOF
    [ $rc = 0 ] && [ $r2 = 0 ] && ok "the real rv37_forms.py runs the wpilot plan on the tiny model ($tag tokenizer)" || { no "tiny-model wpilot run ($tag, exit $rc/$r2)"; tail -5 $out/f.log; }
done

echo "DRY RUN A1 $([ $NFAIL = 0 ] && echo PASS || echo FAIL): $NPASS checks passed, $NFAIL failed$FAILED"
echo "END $(TZ=America/New_York date '+%F %T %Z')"
[ $NFAIL = 0 ]
