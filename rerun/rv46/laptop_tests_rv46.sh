#!/bin/bash
# Round rv46: every check that can run on the laptop (notes/run_rv46.md, "Laptop tests"). Light work only: nice -n 10, python3 -I -B,
# one step at a time, scratch files in a fresh temporary folder outside the repository (removed at the end). No cluster, no network.
#   bash rerun/rv46/laptop_tests_rv46.sh [step ...]      steps: guard (default: all steps the script knows)
# Each step prints "PASS <step>: ..." or "FAIL <step>: ..."; the script exits 1 if any step fails.
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R" || exit 2
PY=(nice -n 10 python3 -I -B)
SCR=${RV46_SCRATCH:-/tmp}; mkdir -p "$SCR"; export TMPDIR=$SCR
T=$(mktemp -d "$SCR/rv46_tests.XXXXXX"); trap 'rm -rf "$T"' EXIT
FAILS=0
pass() { echo "PASS $1: $2"; }
fail() { echo "FAIL $1: $2"; FAILS=$((FAILS + 1)); }
want_exit() {  # step label expected_exit command...
    local step=$1 lab=$2 want=$3; shift 3
    "$@" > "$T/out.txt" 2>&1; local rc=$?
    if [ "$rc" = "$want" ]; then pass "$step" "$lab (exit $rc): $(tail -1 "$T/out.txt" | cut -c1-150)"
    else fail "$step" "$lab: exit $rc, wanted $want: $(tail -3 "$T/out.txt" | tr '\n' ' ' | cut -c1-300)"; fi
}

step_guard() {  # the GPU-hour guard: its self-test, then the real command line against fake squeue and sacct on PATH
    want_exit guard "self-test" 0 "${PY[@]}" rerun/rv46/budget_rv46.py --self-test
    want_exit guard "self-test with asserts stripped (-O)" 0 nice -n 10 python3 -I -B -O rerun/rv46/budget_rv46.py --self-test
    mkdir -p "$T/bin"
    cat > "$T/bin/sacct" <<'EOF'
#!/bin/bash
cat <<'R'
1|pr-rv37-b2|COMPLETED|24772|billing=8,cpu=8,gres/gpu=1,mem=64G|2026-12-07T13:00:00
2|pr-rv38-b1|COMPLETED|104987|cpu=8,gres/gpu=1|2026-12-08T19:00:00
3|fin-rv47-pilot-l3b|COMPLETED|72000|cpu=4,gres/gpu=1|2026-12-14T01:00:00
4|pr-rv46-pilot-l3i|COMPLETED|7200|cpu=8,gres/gpu=1|2026-12-14T02:00:00
5|pr-rv46stub-dry|COMPLETED|99999|cpu=4,mem=16G|2026-12-14T01:00:00
R
EOF
    cat > "$T/bin/squeue" <<'EOF'
#!/bin/bash
[ -n "${FAKE_SQ:-}" ] && echo "9_0|pr-rv46-b1-mn|PENDING|1:38:00|gres/gpu:a5000:1|2026-12-14T03:00:00"
echo "8|fin-rv47-b1-ms|RUNNING|5:00:00|gres/gpu:a5000:1|2026-12-14T03:00:00"
exit 0
EOF
    chmod +x "$T/bin/sacct" "$T/bin/squeue"
    printf 'b2 l3i 1.05 1:32:00\nb2 q7i 1.03 1:30:00\nb2 o7i 1.06 1:33:00\nb2 mn 1.39 2:00:00\nb3 l3i 1.05 1:32:00\nb3 q7i 1.03 1:30:00\nb3 o7i 1.06 1:33:00\nb3 mn 1.39 2:00:00\n' > "$T/prices.tsv"
    local G=rerun/rv46/budget_rv46.py
    want_exit guard "status on fake sacct (rv46 used 2.0; the fin-rv47 rows not counted)" 0 env PATH="$T/bin:$PATH" "${PY[@]}" $G --status
    grep -q '"rv46": 2.0' "$T/out.txt" && ! grep -q '"other": 2[0-9]\.' "$T/out.txt" || fail guard "status printout: $(cat "$T/out.txt")"
    want_exit guard "a new 17.9 GPU-hours fits (2.0 used, cap 20)" 0 env PATH="$T/bin:$PATH" "${PY[@]}" $G --new-hours 17.9
    want_exit guard "a new 18.1 GPU-hours is refused (over cap 20)" 1 env PATH="$T/bin:$PATH" "${PY[@]}" $G --new-hours 18.1
    want_exit guard "release of b2 and b3 at fake prices" 0 env PATH="$T/bin:$PATH" "${PY[@]}" $G --release "$T/prices.tsv"
    want_exit guard "release refused while squeue lists a pr-rv46- job" 3 env FAKE_SQ=1 PATH="$T/bin:$PATH" "${PY[@]}" $G --release "$T/prices.tsv"
    want_exit guard "a new 16.5 refused while 1.633 is held by a pending job" 1 env FAKE_SQ=1 PATH="$T/bin:$PATH" "${PY[@]}" $G --new-hours 16.5
    cat > "$T/bin/sacct" <<'EOF'
#!/bin/bash
echo "1|pr-rv46-b1|COMPLETED|notanumber|gres/gpu=1|2026-12-14T02:00:00"
EOF
    want_exit guard "an unreadable sacct row is refused" 1 env PATH="$T/bin:$PATH" "${PY[@]}" $G --new-hours 0.1
    printf '#!/bin/bash\nexit 1\n' > "$T/bin/squeue"
    want_exit guard "a failing squeue is refused" 1 env PATH="$T/bin:$PATH" "${PY[@]}" $G --new-hours 0.1
}

A38=rerun/restore_dec7/rv38_analysis  # the laptop's verified copies of rv38's outputs and rv32's test files
FX=rerun/external/api_football_raw/fixtures

step_dc() {  # the Dixon-Coles fitter: planted leaks refused; identical to football-market's own code on the same records
    want_exit dc "self-test with real records and football-market's code" 0 "${PY[@]}" rerun/rv46/dc_rv46.py --self-test --fixtures $FX --fm "$HOME/IdeaProject/football-market"
    grep -q "identical to football-market's dc_forecast.forecast()" "$T/out.txt" || fail dc "no identity line"
    for x in "a refit after the kickoff (one week late)" "a later result planted in the training window" "real data: a refit one week late" \
             "real data: 2019-20's last result planted before the first refit" "a football-data.co.uk path"; do
        grep -q "refused as it should: .*$x" "$T/out.txt" && pass dc "refused: $x" || fail dc "not refused: $x"
    done
}

step_pilotbuild() {  # the pilot set with the paper's builder: byte-for-byte fidelity, held-out checks, planted overlap refused
    rm -rf "$T/root" && mkdir -p "$T/root/data"
    ln -s "$R/rerun/r7f2/prompts" "$T/root/data/prompts_r7f2"; ln -s "$R/rerun/r11s/prompts" "$T/root/data/prompts_r11s"
    ln -s "$R/rerun/restore_dec7/rerun/rv30/prompts" "$T/root/data/prompts_rv30"; ln -s "$R/$A38/data/prompts_rv32" "$T/root/data/prompts_rv32"
    ln -s "$R/rerun/r19/prompts" "$T/root/data/prompts_r19"; ln -s "$R/rerun/r8h1/prompts" "$T/root/data/prompts_r8h1"
    # draft 3: as on the cluster, rv43's saved tests are NOT in the root (the Nov 24 archive) but in an --extra folder of the same name
    mkdir -p "$T/later"; ln -s "$R/rerun/rv43/data/prompts_rv43" "$T/later/prompts_rv43"; ln -s "$R/rerun/rv38/data/prompts_rv38" "$T/later/prompts_rv38"
    ln -s "$R/rerun/rv44/data/prompts_rv44" "$T/later/prompts_rv44"; ln -s "$R/rerun/rv46/data/prompts_rv46" "$T/later/prompts_rv46"
    local args=(--root "$T/root" --fixtures $FX --extra "$T/later/prompts_rv38" "$T/later/prompts_rv43" "$T/later/prompts_rv44" --allow-missing-fidelity)
    want_exit pilotbuild "build (laptop: rv26's and rv27's saved tests absent, listed)" 0 "${PY[@]}" rerun/rv46/make_rv46_pilot_prompts.py "${args[@]}" --out "$T/p1"
    for f in pilot24.jsonl pilot26.jsonl; do
        cmp -s "$T/p1/$f" rerun/rv46/data/pilot_rv46/$f && pass pilotbuild "$f equals the stored build byte for byte" || fail pilotbuild "$f differs from the stored build"
    done
    grep -q '"prompts_rv32/test_all25": "3c95856d02526400cedc0cd0711eac96"' "$T/out.txt" 2>/dev/null || grep -q "3c95856d02526400cedc0cd0711eac96" "$T/p1/manifest.json" \
        && pass pilotbuild "rv32's test_all25 rebuilt byte for byte (md5 3c95856d...)" || fail pilotbuild "the byte-for-byte line"
    want_exit pilotbuild "a planted overlap of a 2026-27 match is refused" 3 "${PY[@]}" rerun/rv46/make_rv46_pilot_prompts.py "${args[@]}" --out "$T/p2" --break-overlap
    want_exit pilotbuild "the binding run refuses an absent saved test" 3 "${PY[@]}" rerun/rv46/make_rv46_pilot_prompts.py --root "$T/root" --fixtures $FX --out "$T/p3"
    grep -q '"prompts_rv43/test_known20": .*later/prompts_rv43/test_known20.jsonl' "$T/p1/manifest.json" \
        && pass pilotbuild "rv43's saved tests are found in the --extra folder of the same name (the cluster build's refusal fixed)" || fail pilotbuild "rv43's saved tests not read from --extra"
    want_exit pilotbuild "this round's own prompts_rv46 is refused as --extra" 3 "${PY[@]}" rerun/rv46/make_rv46_pilot_prompts.py --root "$T/root" --fixtures $FX \
        --extra "$T/later/prompts_rv43" "$T/later/prompts_rv46" --allow-missing-fidelity --out "$T/p4"
}

step_data() {  # the line inserted: broken inputs refused; the build again, byte-identical to the stored files
    local args=(--rv38-data rerun/rv38/data/prompts_rv38 --rv32 $A38/data/prompts_rv32 --pilot rerun/rv46/data/pilot_rv46 --fixtures $FX)
    want_exit data "self-test (10 broken inputs, each refused)" 0 "${PY[@]}" rerun/rv46/make_rv46_data.py --self-test "${args[@]}"
    [ "$(grep -c 'refused as it should' "$T/out.txt")" = 10 ] && pass data "10 of 10 broken inputs refused" || fail data "refusals: $(grep -c 'refused as it should' "$T/out.txt")"
    want_exit data "build again (Dec 7 reproduction gate, no-look-ahead, built twice)" 0 "${PY[@]}" rerun/rv46/make_rv46_data.py "${args[@]}" --fm "$HOME/IdeaProject/football-market" --out "$T/d1"
    (cd "$T/d1" && md5sum -c --quiet "$R/rerun/rv46/data/prompts_rv46/MD5SUMS") && pass data "every file equals the stored build (MD5SUMS, the side file included)" || fail data "the build differs from the stored files"
    want_exit data "the side files compared number by number" 0 "${PY[@]}" rerun/rv46/identity_rv46.py --dc-compare "$T/d1/dc_rv46.json" rerun/rv46/data/prompts_rv46/dc_rv46.json
}

step_identity() {  # the independent check: every prompt is rv38's or rv32's or the pilot builder's plus the one line, byte for byte
    want_exit identity "every row of every file" 0 "${PY[@]}" rerun/rv46/identity_rv46.py --pd46 rerun/rv46/data/prompts_rv46 --pd38 rerun/rv38/data/prompts_rv38 \
        --pd32 $A38/data/prompts_rv32 --pilot rerun/rv46/data/pilot_rv46
    mkdir -p "$T/id" && cp -p rerun/rv46/data/prompts_rv46/* "$T/id/"
    "${PY[@]}" -c "
import json
p = '$T/id/test_all25_mask_dc.jsonl'
L = open(p).read().splitlines(); r = json.loads(L[100])
r['messages'][1]['content'] = r['messages'][1]['content'].replace('Goals per game', 'Goals  per game', 1); L[100] = json.dumps(r)
open(p, 'w').write('\n'.join(L) + '\n')"
    want_exit identity "a changed character outside the line is caught" 1 "${PY[@]}" rerun/rv46/identity_rv46.py --pd46 "$T/id" --pd38 rerun/rv38/data/prompts_rv38 --pd32 $A38/data/prompts_rv32
}

step_reader() {
    want_exit reader "self-test (every pilot and batch gate broken once; the re-price by hand)" 0 "${PY[@]}" rerun/rv46/read_rv46.py --self-test
    want_exit reader "self-test with asserts stripped" 0 nice -n 10 python3 -I -B -O rerun/rv46/read_rv46.py --self-test
}

step_analysis() {  # known answers, scenarios, not-completed paths; then the registered mode and the soft check on rv38's rows renamed
    local base=(--rv38 $A38/results_rv38 --rv38-md5 $A38/MD5_FROM_CLUSTER_20261210.txt --prompts rerun/rv46/data/prompts_rv46 --prompts32 $A38/data/prompts_rv32)
    want_exit analysis "self-test (with the odds, for the reported betting line)" 0 "${PY[@]}" analysis/rv46_s.py --self-test "${base[@]}" --odds rerun/external/football_data_couk
    grep -q "reproduced to 1e-9" "$T/out.txt" && pass analysis "rv38's SM, NG(SRg), RPS and P(true score) levels reproduced to 1e-9" || fail analysis "known answers"
    [ "$(grep -c '> as written' "$T/out.txt")" = 11 ] && pass analysis "11 of 11 planted scenarios read as written before they ran" || fail analysis "scenarios: $(grep -c '> as written' "$T/out.txt")"
    for x in "B1 ten no-shift draws" "M1/M3/M6" "betting (reported only)"; do grep -q "^$x" "$T/out.txt" && pass analysis "$(grep "^$x" "$T/out.txt" | cut -c1-230)" || fail analysis "no line '$x'"; done
    grep -E "^rv38 twin" "$T/out.txt" | while read -r l; do pass analysis "recorded: $l"; done
    want_exit analysis "self-test with asserts stripped" 0 nice -n 10 python3 -I -B -O analysis/rv46_s.py --self-test "${base[@]}"
    mkdir -p "$T/an"
    for tag in l3i mn q7i o7i; do mkdir -p "$T/an/r/$tag/probs"; for s in 42 43 44; do for t in test_all19 test_all19_mask test_all25 test_all25_mask; do
        cp $A38/results_rv38/$tag/probs/SR_s${s}__$t.json "$T/an/r/$tag/probs/SR_s${s}__${t}_dc.json"; done; echo "$tag $s" >> "$T/an/runs.txt"; done; done
    : > "$T/an/drops.txt"
    (cd "$T/an/r" && find . -name '*.json' | sort | sed 's|^\./||' | while read -r f; do echo "$(md5 -q "$f")  results_rv46/$f"; done) > "$T/an/md5.txt"
    local run=("${base[@]}" --drops "$T/an/drops.txt" --training-anchor PASS --results "$T/an/r" --rv46-md5 "$T/an/md5.txt")
    want_exit analysis "the registered mode refuses without rv46's md5 list" 3 "${PY[@]}" analysis/rv46_s.py "${base[@]}" --drops "$T/an/drops.txt" \
        --training-anchor PASS --results "$T/an/r" --runs "$T/an/runs.txt" --out "$T/an/o0.json"
    want_exit analysis "soft check on a full tree (rv38's rows under rv46's names), outcomes masked" 0 "${PY[@]}" analysis/rv46_s.py --soft-check "${run[@]}" --runs "$T/an/runs.txt"
    want_exit analysis "the registered mode end to end on the same tree (every file md5-checked), with the betting line" 0 "${PY[@]}" analysis/rv46_s.py "${run[@]}" \
        --runs "$T/an/runs.txt" --out "$T/an/out.json" --odds rerun/external/football_data_couk
    grep -q '"betting"' "$T/an/out.json" && pass analysis "the betting line is in the registered output (reported)" || fail analysis "no betting line in the output"
    want_exit analysis "a knowing model not counted after the pilot" 0 "${PY[@]}" analysis/rv46_s.py "${run[@]}" --runs "$T/an/runs.txt" --out "$T/an/o5.json" \
        --not-counted mn --expect '{"regime": "forecaster without shown skill"}'
    "${PY[@]}" -c "import json, sys; d = json.load(open('$T/an/o5.json')); sys.exit(0 if d['counted_models'] == ['l3i'] and d['not_counted_after_pilot'] == ['mn'] else 1)" \
        && pass analysis "--not-counted mn leaves only l3i in the counted cells" || fail analysis "--not-counted"
    want_exit analysis "a wrong --expect exits 1" 1 "${PY[@]}" analysis/rv46_s.py "${run[@]}" --runs "$T/an/runs.txt" --out "$T/an/o2.json" --expect '{"regime": "not this"}'
    head -n 11 "$T/an/runs.txt" > "$T/an/runs_short.txt"
    want_exit analysis "a run list that differs from the files present is refused" 3 "${PY[@]}" analysis/rv46_s.py "${run[@]}" --runs "$T/an/runs_short.txt" --out "$T/an/o3.json"
    printf 'x' >> "$T/an/r/mn/probs/SR_s43__test_all25_dc.json"
    want_exit analysis "a damaged file is refused (its md5 differs from the list)" 3 "${PY[@]}" analysis/rv46_s.py "${run[@]}" --runs "$T/an/runs.txt" --out "$T/an/o4.json"
}

step_wrapper() {  # the CPU answer wrapper's redirect (the answer codes themselves need the cluster)
    want_exit wrapper "answers_cpu_rv46.py self-test" 0 "${PY[@]}" rerun/rv46/answers_cpu_rv46.py --self-test
}

step_limits() {  # the job's own limit parsing (copied from rv46_job.sbatch) on squeue's formats for the pilot's limits (cluster check 2)
    local secs_src; secs_src=$(grep -m1 '^secs()' rerun/rv46/rv46_job.sbatch)
    for pair in "50:00 3000" "1:00:00 3600" "45:00 2700" "25:00 1500" "30:00 1800" "1:09:00 4140"; do
        set -- $pair
        local got; got=$(bash -c "$secs_src"'; TL='$1'; [[ $TL =~ ^([0-9]+:)?[0-9]+:[0-9]+$ ]] && secs $TL')
        [ "$got" = "$2" ] && pass limits "squeue's '$1' reads as $2 s" || fail limits "'$1' read as '$got', not $2"
    done
}

step_dryrun() {  # the job and submit scripts with stand-in models through every stage, every refusal and broken output
    # the laptop is shared: run the stand-in dry run only when the 1-minute load is under 12 (coordinator, Dec 13)
    local l1; l1=$(uptime | sed -E 's/.*load averages?: *([0-9.]+).*/\1/' | cut -d. -f1)
    while [ "$l1" -ge 12 ]; do echo "load $l1 >= 12: waiting 60 s before the dry run"; sleep 60; l1=$(uptime | sed -E 's/.*load averages?: *([0-9.]+).*/\1/' | cut -d. -f1); done
    echo "load $l1 (< 12): the dry run starts"
    want_exit dryrun "dry run of the job and submit scripts (stand-ins)" 0 bash rerun/rv46/dry_run_rv46.sh
}

STEPS=("$@"); [ ${#STEPS[@]} = 0 ] && STEPS=(dc pilotbuild data identity guard reader analysis limits wrapper dryrun)
for s in "${STEPS[@]}"; do "step_$s"; done
echo "LAPTOP TESTS: $FAILS failure(s)"
[ $FAILS = 0 ]
