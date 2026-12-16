#!/bin/bash
# Round rv48: every check that can run on the laptop (notes/run_rv48.md, "Laptop tests"). A shortened copy of
# rerun/rv46/laptop_tests_rv46.sh (md5 05eaa983555ffc56a043e75adc686b04): only the steps that touch what rv48 changed, each with one
# thing broken on purpose. Light work only: nice -n 10, python3 -I -B, one step at a time, scratch under RV48_SCRATCH (removed at the end).
#   bash rerun/rv48/laptop_tests_rv48.sh [step ...]   steps: dc data identity swap guard reader analysis price pins dryrun (default: all)
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R" || exit 2
PY=(nice -n 10 python3 -I -B)
SCR=${RV48_SCRATCH:-/tmp}; mkdir -p "$SCR"; export TMPDIR=$SCR
T=$(mktemp -d "$SCR/rv48_tests.XXXXXX"); trap 'rm -rf "$T"' EXIT
FAILS=0
pass() { echo "PASS $1: $2"; }
fail() { echo "FAIL $1: $2"; FAILS=$((FAILS + 1)); }
want_exit() {  # step label expected_exit command...
    local step=$1 lab=$2 want=$3; shift 3
    "$@" > "$T/out.txt" 2>&1; local rc=$?
    if [ "$rc" = "$want" ]; then pass "$step" "$lab (exit $rc): $(tail -1 "$T/out.txt" | cut -c1-150)"
    else fail "$step" "$lab: exit $rc, wanted $want: $(tail -3 "$T/out.txt" | tr '\n' ' ' | cut -c1-300)"; fi
}
A38=rerun/restore_dec7/rv38_analysis
FX=rerun/external/api_football_raw/fixtures
IN=(--r13d rerun/r13d/prompts/train_big_known_real.jsonl --r7f2 rerun/r7f2/prompts/train_known_real.jsonl --rv38-data rerun/rv38/data/prompts_rv38
    --rv46-data rerun/rv46/data/prompts_rv46)

step_dc() {  # the no-look-ahead check on the new seasons (2012-13 to 2017-18): passes on the real fits, refuses two planted leaks
    cat > "$T/dc_leak.py" <<'PY'
import sys
sys.path.insert(0, "rerun/rv48")
import dc_rv46 as DC
import pandas as pd
fx = sys.argv[1]
df, raw = DC.load_records(fx), DC.raw_fixtures(fx)
DC.FITS.clear()
fc = DC.forecast_seasons(df, (2012, 2013, 2014, 2015, 2016, 2017))
v = DC.verify_no_lookahead(fc, raw)
print(f"real fits: {v}")
ok = v["forecasts_checked"] == len(fc) == 2280
bad = []
f1 = fc.copy()
i = f1.index[(f1.season == 2012)][100]
f1.loc[i, "fit_time"] = f1.loc[i, "kickoff"] + pd.Timedelta(days=7)  # a refit one week after the match
try:
    DC.verify_no_lookahead(f1, raw); bad.append("a refit after the kickoff (2012-13) was not refused")
except DC.Leak as e:
    print(f"refused as it should: a refit after the kickoff, 2012-13 ({e})")
key = ("EPL", fc.loc[fc.index[(fc.season == 2013)][50], "fit_time"])
later = int(fc.loc[fc.index[(fc.season == 2013)][-1], "fixture_id"])  # 2013-14's last match put into an early-season fit
DC.FITS[key] = DC.FITS[key] + [later]
try:
    DC.verify_no_lookahead(fc, raw); bad.append("a later result in a 2013-14 training window was not refused")
except DC.Leak as e:
    print(f"refused as it should: a later result in a 2013-14 training window ({e})")
print("DC NEW SEASONS PASS" if ok and not bad else f"DC NEW SEASONS FAIL {bad}")
sys.exit(0 if ok and not bad else 1)
PY
    want_exit dc "2,280 forecasts of 2012-18 pass the independent no-look-ahead check; two planted leaks refused" 0 "${PY[@]}" "$T/dc_leak.py" $FX
    grep -c "refused as it should" "$T/out.txt" | grep -qx 2 || fail dc "planted leaks: $(grep -c 'refused as it should' "$T/out.txt") of 2 refused"
}

step_data() {  # the builder: broken inputs refused; a rebuild in a second process gives the stored files byte for byte
    want_exit data "self-test (11 broken inputs, each refused)" 0 "${PY[@]}" rerun/rv48/make_rv48_data.py "${IN[@]}" --fixtures $FX --self-test
    [ "$(grep -c 'refused as it should' "$T/out.txt")" = 11 ] && pass data "11 of 11 broken inputs refused" || fail data "refusals: $(grep -c 'refused as it should' "$T/out.txt")"
    want_exit data "build again in a second process (built twice inside it)" 0 "${PY[@]}" rerun/rv48/make_rv48_data.py "${IN[@]}" --fixtures $FX --out "$T/p48"
    cmp -s "$T/p48/MD5SUMS" rerun/rv48/data/prompts_rv48/MD5SUMS && pass data "the rebuild equals the stored files (MD5SUMS identical)" || fail data "the rebuild differs"
    want_exit data "the builder refuses to write over an existing folder" 3 "${PY[@]}" rerun/rv48/make_rv48_data.py "${IN[@]}" --fixtures $FX --out "$T/p48"
}

step_identity() {  # the independent plain-Python check (the cluster's binding check): every row is its source plus one line
    want_exit identity "the stored files, then three planted faults (each must be caught)" 0 "${PY[@]}" rerun/rv48/identity_rv48.py --pd48 rerun/rv48/data/prompts_rv48 \
        --pd46 rerun/rv46/data/prompts_rv46 --rv38-data rerun/rv38/data/prompts_rv38 --r13d rerun/r13d/prompts/train_big_known_real.jsonl \
        --r7f2 rerun/r7f2/prompts/train_known_real.jsonl --self-test
    [ "$(grep -c "^planted .* caught" "$T/out.txt")" = 3 ] && pass identity "3 of 3 planted faults caught" || fail identity "planted: $(grep -c 'caught' "$T/out.txt")"
}

step_swap() {
    want_exit swap "self-test (the slope: a copier reads 1, an ignorer 0, a half-mix 0.5, a line-blind jitter 'barely'; two broken inputs refused)" 0 "${PY[@]}" rerun/rv48/swap_rv48.py --self-test
    grep -q "line-blind jitter .*slope .*(barely follows the line)" "$T/out.txt" && pass swap "$(grep 'line-blind jitter' "$T/out.txt" | cut -c1-200)" || fail swap "the jitter stand-in does not read 'barely'"
}

step_guard() {  # rv48's guard: its self-test (which runs rv46's unpatched), then the command line against fake squeue and sacct
    want_exit guard "self-test" 0 "${PY[@]}" rerun/rv48/budget_rv48.py --self-test
    want_exit guard "self-test with asserts stripped (-O)" 0 nice -n 10 python3 -I -B -O rerun/rv48/budget_rv48.py --self-test
    mkdir -p "$T/bin"
    cat > "$T/bin/sacct" <<'EOF'
#!/bin/bash
cat <<'R'
1|pr-rv46-pilot-mn|COMPLETED|1729|cpu=8,gres/gpu=1|2026-12-14T03:25:00
2|fin-rv47-pilot-l3b|COMPLETED|72000|cpu=4,gres/gpu=1|2026-12-14T01:00:00
3|pr-rv48-pilot-mn|COMPLETED|3600|cpu=8,gres/gpu=1|2026-12-15T02:00:00
4|pr-rv48stub-dry|COMPLETED|99999|cpu=4,mem=16G|2026-12-15T01:00:00
R
EOF
    cat > "$T/bin/squeue" <<'EOF'
#!/bin/bash
[ -n "${FAKE_SQ:-}" ] && echo "9|pr-rv48-b1-mn|PENDING|1:49:00|gres/gpu:a5000:1|2026-12-15T03:00:00"
exit 0
EOF
    chmod +x "$T/bin/sacct" "$T/bin/squeue"
    printf 'b2 mn 2.48 3:24:00\nb2 q7i 2.00 2:46:00\nb3 mn 2.48 3:24:00\nb3 q7i 2.00 2:46:00\n' > "$T/prices.tsv"
    local G=rerun/rv48/budget_rv48.py
    want_exit guard "status (rv48 used 1.0; rv46's 0.48 and fin-rv47's 20 not in the round)" 0 env PATH="$T/bin:$PATH" "${PY[@]}" $G --status
    grep -q '"rv48": 1.0' "$T/out.txt" || fail guard "status: $(cat "$T/out.txt")"
    want_exit guard "a new 17.3 GPU-hours fits (1.0 used, cap 18.3)" 0 env PATH="$T/bin:$PATH" "${PY[@]}" $G --new-hours 17.3
    want_exit guard "a new 17.4 GPU-hours is refused (over the cap 18.3)" 1 env PATH="$T/bin:$PATH" "${PY[@]}" $G --new-hours 17.4
    want_exit guard "release of b2 and b3" 0 env PATH="$T/bin:$PATH" "${PY[@]}" $G --release "$T/prices.tsv"
    want_exit guard "release refused while squeue lists a pr-rv48- job" 3 env FAKE_SQ=1 PATH="$T/bin:$PATH" "${PY[@]}" $G --release "$T/prices.tsv"
    printf '#!/bin/bash\necho "1|pr-rv48-b1|COMPLETED|notanumber|gres/gpu=1|2026-12-15T02:00:00"\n' > "$T/bin/sacct"
    want_exit guard "an unreadable sacct row is refused" 1 env PATH="$T/bin:$PATH" "${PY[@]}" $G --new-hours 0.1
}

step_reader() {
    want_exit reader "self-test (rv46's reader self-test unchanged; the gate on stand-in trees, copier and ignorer; the re-price; dropped versions stop; a missing swap file is a flag)" 0 "${PY[@]}" rerun/rv48/read_rv48.py --self-test
    [ "$(grep -c '^verdict STOP as it should' "$T/out.txt")" = 3 ] && grep -q "a missing swap file is a flag" "$T/out.txt" \
        && pass reader "3 of 3 dropped-version verdicts stop the round; a missing swap file is a flag (review B1)" || fail reader "review B1 cases"
}

step_analysis() {  # rv46's analysis self-test unchanged, rv48's scenarios; then the registered mode and the soft check on rv38's rows renamed
    local base=(--rv38 $A38/results_rv38 --rv38-md5 $A38/MD5_FROM_CLUSTER_20261210.txt --prompts rerun/rv46/data/prompts_rv46 --prompts32 $A38/data/prompts_rv32)
    want_exit analysis "self-test" 0 "${PY[@]}" analysis/rv48_s.py --self-test "${base[@]}"
    [ "$(grep -c '^rv48 scenario .*-> as written' "$T/out.txt")" = 10 ] && pass analysis "10 of 10 rv48 scenarios read as written before they ran" \
        || fail analysis "scenarios: $(grep -c '-> as written' "$T/out.txt")"
    grep -q "rv46_s's own self-test passes unchanged" "$T/out.txt" && pass analysis "$(grep "rv46_s's own" "$T/out.txt" | cut -c1-200)" || fail analysis "rv46's self-test line"
    mkdir -p "$T/an"
    for tag in mn q7i; do mkdir -p "$T/an/r/$tag/probs"; for s in 42 43 44; do for t in test_all19 test_all19_mask test_all25 test_all25_mask; do
        cp $A38/results_rv38/$tag/probs/SR_s${s}__$t.json "$T/an/r/$tag/probs/SR_s${s}__${t}_dc.json"; done; echo "$tag $s" >> "$T/an/runs.txt"; done; done
    : > "$T/an/drops.txt"
    (cd "$T/an/r" && find . -name '*.json' | sort | sed 's|^\./||' | while read -r f; do echo "$(md5 -q "$f")  results_rv48/$f"; done) > "$T/an/md5.txt"
    local run=("${base[@]}" --prompts48 rerun/rv48/data/prompts_rv48 --drops "$T/an/drops.txt" --results "$T/an/r" --runs "$T/an/runs.txt")
    want_exit analysis "the registered mode refuses without rv48's md5 list" 3 "${PY[@]}" analysis/rv48_s.py "${run[@]}" --out "$T/an/o0.json"
    want_exit analysis "soft check on a full tree (rv38's mn and q7i rows under rv48's names), outcomes masked" 0 "${PY[@]}" analysis/rv48_s.py --soft-check "${run[@]}" --rv48-md5 "$T/an/md5.txt"
    want_exit analysis "the registered mode end to end on the same tree (every file md5-checked)" 0 "${PY[@]}" analysis/rv48_s.py "${run[@]}" --rv48-md5 "$T/an/md5.txt" --out "$T/an/out.json"
    want_exit analysis "a wrong --expect exits 1" 1 "${PY[@]}" analysis/rv48_s.py "${run[@]}" --rv48-md5 "$T/an/md5.txt" --out "$T/an/o2.json" --expect '{"regime": "not this"}'
    head -n 5 "$T/an/runs.txt" > "$T/an/runs_short.txt"
    want_exit analysis "a run list that differs from the files present is refused" 3 "${PY[@]}" analysis/rv48_s.py "${base[@]}" --prompts48 rerun/rv48/data/prompts_rv48 \
        --drops "$T/an/drops.txt" --results "$T/an/r" --runs "$T/an/runs_short.txt" --rv48-md5 "$T/an/md5.txt" --out "$T/an/o3.json"
    printf 'x' >> "$T/an/r/mn/probs/SR_s43__test_all25_dc.json"
    want_exit analysis "a damaged file is refused (its md5 differs from the list)" 3 "${PY[@]}" analysis/rv48_s.py "${run[@]}" --rv48-md5 "$T/an/md5.txt" --out "$T/an/o4.json"
}

step_price() {
    want_exit price "the price from measured times fits the cap (best, ceiling, release before batch 1)" 0 "${PY[@]}" rerun/rv48/price_rv48.py --out "$T/price.json"
    cmp -s "$T/price.json" rerun/rv48/dry/price_rv48.json && pass price "equal to the stored rerun/rv48/dry/price_rv48.json" || fail price "differs from the stored price file"
}

step_pins() {
    for f in rerun/rv48/*.sh rerun/rv48/*.sbatch; do bash -n "$f" || fail pins "syntax: $f"; done
    want_exit pins "make_pins_rv48.sh (the registered copies and inputs checked)" 0 bash rerun/rv48/make_pins_rv48.sh
}

step_dryrun() {
    local l; l=$(uptime | awk -F'load averages?: ' '{print $2}' | cut -d' ' -f1 | tr -d ',')
    if awk -v x="$l" 'BEGIN{exit !(x < 12)}'; then
        want_exit dryrun "the stand-in dry run of the job and submit scripts (1-minute load $l)" 0 env RV48_SCRATCH="$SCR" bash rerun/rv48/dry_run_rv48.sh
        grep -E "^DRY RUN rv48" "$T/out.txt" | while read -r x; do pass dryrun "$x"; done
    else fail dryrun "the laptop's 1-minute load is $l (12 or more): not run now"; fi
}

STEPS=${*:-dc data identity swap guard reader analysis price pins dryrun}
for s in $STEPS; do echo "== $s"; step_$s; done
echo "LAPTOP TESTS rv48: $FAILS failure(s)"
[ $FAILS = 0 ]
