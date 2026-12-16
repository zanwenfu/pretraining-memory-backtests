#!/bin/bash
#SBATCH -J pr-rv38stub-prebatch1
#SBATCH -p compsci
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 01:30:00
#SBATCH --exclude=compsci-cluster-fitz-[01,20,31,32]
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/dryrun_rv38/prebatch1_20261208/record/job_%j.out
# Round rv38, two free CPU checks due before batch 1 (notes/amendment_rv38_scoring_dec8.md, section 6, minors 4 and 8 of the second
# fresh read; notes/run_rv38_pilot.md, "Still to do before batch 1"). CPU only: no GPU, no model, no real output read. Uses the a2 code
# as pinned (code/rv38/PINNED_MD5_a2.txt, checked first); changes no pinned file; deletes nothing.
#   Minor 4: the batch-stage branch of read_rv38_a2.py's scorer check, broken on purpose. On a copy of the dry run of record's stand-in
#     batch-1 tree (job 14159386, results_rv38_stub/d175144), the reader must read the clean copy with no run fault, and must report a
#     fault for each planted file: form W and form L records that name the first pilot's code/rv38/form_probs.py with no arithmetic line
#     (exactly what the pilot branch accepts), form T and form SR records marked "as registered", and a form-W scorer log without its
#     "SCORING ARITHMETIC as registered" line; and nothing else.
#   Minor 8: the stand-in scenario of rv38_s.py with exactly the pilot's W drop list (wdrop_rv38_a2.py), in four variants, each against
#     readings fixed before it runs, and three broken-on-purpose runs.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh   # cd $W, offline, no token
ANPY=$W/anvenv/bin/python
P=dryrun_rv38/prebatch1_20261208; REC=$P/record/run_${SLURM_JOB_ID:-none}; TREES=dryrun_rv38/prebatch1_20261208_trees  # each attempt its own folder
STAMP=$(date +%H%M%S)
NPASS=0; NFAIL=0; FAILED=""
ok() { NPASS=$((NPASS + 1)); echo "PASS $*"; }
no() { NFAIL=$((NFAIL + 1)); FAILED="$FAILED | $*"; echo "FAIL $*"; }
echo "PREBATCH1 START $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_JOB_ID:-none} on $(hostname)"
mkdir -p $REC $TREES
echo "== code md5"
md5sum code/rv38/read_rv38_a2.py code/rv38/stub_rv38_a2.py code/rv38/rv38_forms.py code/rv38/an/analysis/rv38_s.py code/rv38/PINNED_MD5_a2.txt \
    $P/prebatch1_rv38_a2.sh $P/wdrop_rv38_a2.py
md5sum -c --quiet code/rv38/PINNED_MD5_a2.txt && ok "every pinned file equals code/rv38/PINNED_MD5_a2.txt (a2 code unchanged)" || no "pinned files"
[ "$(md5sum < code/rv38/read_rv38_a2.py | cut -c1-32)" = 177eeb807e1e6751ebcf04417daca51d ] && ok "read_rv38_a2.py is the amendment's 177eeb80..." || no "read_rv38_a2.py md5"
[ "$(md5sum < code/rv38/an/analysis/rv38_s.py | cut -c1-32)" = aa0c799dc69bef749fa0f02ed3a7647b ] && ok "rv38_s.py is the registered aa0c799d..." || no "rv38_s.py md5"

# ---- minor 4 -----------------------------------------------------------------------------------------------------------------------
echo "== minor 4: the batch-stage reader branch, broken on purpose"
SRC=results_rv38_stub/d175144; RUNS=runs_rv38_stub/d175144
M4=results_rv38_stub/m4_$STAMP; M4B=results_rv38_stub/m4b_$STAMP
[ -d $SRC ] && [ -d $RUNS ] && [ ! -e $M4 ] && [ ! -e $M4B ] || { no "minor 4: source tree missing or target exists"; }
for tag in l3i q7i o7i mn; do  # seed 42 only (batch 1): answers and records, probability files and records, scorer logs
    mkdir -p $M4/$tag/probs
    cp -p $SRC/$tag/*_s42__test_all*.json $SRC/$tag/*_s42__test_all*.json.meta $M4/$tag/
    cp -p $SRC/$tag/probs/*_s42__test_all* $SRC/$tag/probs/*_s42.log $M4/$tag/probs/
done
(cd $SRC && md5sum {l3i,q7i,o7i,mn}/*_s42__test_all*.json {l3i,q7i,o7i,mn}/*_s42__test_all*.json.meta {l3i,q7i,o7i,mn}/probs/*_s42__test_all* \
    {l3i,q7i,o7i,mn}/probs/*_s42.log) > $REC/m4_source.md5
(cd $M4 && md5sum -c --quiet $W/$REC/m4_source.md5) && ok "minor 4: seed-42 copy of the stand-in batch tree ($(wc -l < $REC/m4_source.md5) files, md5 equal) in $M4" \
    || no "minor 4: copy differs"
: > $REC/cut_empty.txt
cp dryrun_rv38/run_20261208_175144/agree_refs_stub.json $REC/agree_refs_stub.json
rd() {  # root out-prefix
    $ANPY -B code/rv38/read_rv38_a2.py batch --w $W --stage b1 --root $1 --runs $RUNS --agree-refs $REC/agree_refs_stub.json \
        --cut $REC/cut_empty.txt --contingency $REC/no_contingency_file.txt --out $REC/$2.json > $REC/$2.out 2>&1
}
rd $M4 m4_clean; rc=$?
$ANPY - $REC/m4_clean.json <<'PYX' && ok "minor 4: the batch-1 reader on the clean copy: 14 runs read, no run fault (exit $rc)" || no "minor 4: clean copy (exit $rc)"
import json, sys
r = json.load(open(sys.argv[1]))
runs = {f"{t} {f}": x["faults"] for t, m in r["models"].items() for f, x in m["runs"].items()}
other = [f for m in r["models"].values() for f in m["faults"] if "agreement" not in f]
print("runs read:", len(runs), sorted(runs)); print("run faults:", {k: v for k, v in runs.items() if v}); print("model faults other than agreement:", other)
sys.exit(0 if len(runs) == 14 and not any(runs.values()) and not other and r["stage"] == "b1" and r["contingency"] == [] else 1)
PYX
cp -rp $M4 $M4B
pilotform() {  # the first pilot's form-L/W record and log: form_probs.py, its md5, no arithmetic line, no SCORING ARITHMETIC line
    local tag=$1 f=$2
    for t in test_all19 test_all19_mask test_all25 test_all25_mask; do
        sed -i "s|^code\t.*|code\tcode/rv38/form_probs.py|; s|^code_md5\t.*|code_md5\t41e449d528eff87352e858afeaf93a75|; /^arithmetic\t/d" $M4B/$tag/probs/${f}_s42__$t.json.meta
    done
    sed -i "/^SCORING ARITHMETIC/d" $M4B/$tag/probs/${f}_s42.log
}
pilotform l3i W                                                                                    # (a) form W, first pilot's scorer
pilotform o7i L                                                                                    # (b) form L, first pilot's scorer
sed -i "s/^arithmetic\t.*/arithmetic\tas registered/" $M4B/q7i/probs/T_s42__test_all25.json.meta  # (c) form T marked "as registered"
sed -i "s/^arithmetic\t.*/arithmetic\tas registered/" $M4B/mn/probs/SR_s42__test_all19_mask.json.meta  # (d) form SR marked "as registered"
sed -i "/^SCORING ARITHMETIC/d" $M4B/mn/probs/W_s42.log                                           # (e) form W's log without its line
(cd $M4 && find . -type f | sort | xargs md5sum) > $REC/m4_clean_tree.md5
(cd $M4B && md5sum -c $W/$REC/m4_clean_tree.md5 2>/dev/null | grep -v ': OK$') > $REC/m4_planted_files.txt
echo "  planted: $(wc -l < $REC/m4_planted_files.txt) files differ from the clean copy:"; sed 's/^/    /' $REC/m4_planted_files.txt
rd $M4B m4_broken; rc=$?
$ANPY - $REC/m4_broken.json $rc <<'PYX' > $REC/m4_broken_check.out 2>&1 && ok "minor 4: broken on purpose at b1, the reader faults every planted file and nothing else (exit $rc): $(tail -1 $REC/m4_broken_check.out)" || { no "minor 4: planted faults (exit $rc)"; cat $REC/m4_broken_check.out; }
import json, sys
r, rc = json.load(open(sys.argv[1])), int(sys.argv[2])
F = {f"{t} {f}": x["faults"] for t, m in r["models"].items() for f, x in m["runs"].items()}
T4 = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")
OLD = "scored by code/rv38/form_probs.py (41e449d528eff87352e858afeaf93a75), arithmetic None: forms L and W must be scored by code/rv38/form_probs_a1.py (c944aa0a83fd9476c94d46bc81dd0ba1) 'as registered' (amendment of Dec 8)"
REG = "scored by code/rv38/form_probs_a1.py (c944aa0a83fd9476c94d46bc81dd0ba1), arithmetic 'as registered': forms T and SR must be scored by code/rv38/form_probs_a1.py (c944aa0a83fd9476c94d46bc81dd0ba1) in 'float32 with TF32 products (version a1: forms T and SR)' (amendment of Dec 8)"
LOG = "its scorer log has no line 'SCORING ARITHMETIC as registered' (amendment of Dec 8)"
want = {"l3i W": [f"{t} probabilities: {OLD}" for t in T4], "o7i L": [f"{t} probabilities: {OLD}" for t in T4],
        "q7i T": [f"test_all25 probabilities: {REG}"], "mn SR": [f"test_all19_mask probabilities: {REG}"],
        "mn W": [f"{t} probabilities: {LOG}" for t in T4]}
bad = []
for k, v in F.items():
    if sorted(v) != sorted(want.get(k, [])):
        bad.append((k, v, want.get(k, [])))
other = [f for m in r["models"].values() for f in m["faults"] if "agreement" not in f]
for k in want:
    print(f"{k}: {len(F.get(k, []))} fault(s); first: {F.get(k, ['-'])[0][:150]}")
print("runs read:", len(F), "; unexpected:", bad[:3], "; model faults other than agreement:", other)
ok = rc == 1 and len(F) == 14 and not bad and not other
print(f"5 planted runs faulted as wanted (l3i W 4, o7i L 4, q7i T 1, mn SR 1, mn W 4), 9 other runs clean, reader exit {rc}" if ok else "NOT AS WANTED")
sys.exit(0 if ok else 1)
PYX
# the same planted records through the pilot branch: the first pilot's L/W record is accepted there and refused at a batch
$ANPY - $M4B <<'PYX' > $REC/m4_branches.out 2>&1 && ok "minor 4: the pilot branch accepts the first pilot's L and W records, the batch branch refuses them; T and SR 'as registered' refused in both ($(tail -1 $REC/m4_branches.out))" || { no "minor 4: branch contrast"; cat $REC/m4_branches.out; }
import sys
from pathlib import Path
sys.path.insert(0, "code/rv38")
import read_rv38_a2 as R
root = Path(sys.argv[1])
res = []
for tag, f, t in (("l3i", "W", "test_all19"), ("o7i", "L", "test_all25_mask"), ("q7i", "T", "test_all25"), ("mn", "SR", "test_all19_mask")):
    m = R.meta_of(root / tag / "probs" / f"{f}_s42__{t}.json")
    log = (root / tag / "probs" / f"{f}_s42.log").read_text()
    p, b = R.scorer_faults(m, f, True, log), R.scorer_faults(m, f, False, log)
    res.append((tag, f, bool(p), bool(b)))
    print(f"{tag} {f} {t}: pilot branch {'FAULT' if p else 'accepted'}; batch branch {'FAULT' if b else 'accepted'}")
want = [("l3i", "W", False, True), ("o7i", "L", False, True), ("q7i", "T", True, True), ("mn", "SR", True, True)]
print("as wanted" if res == want else f"NOT as wanted: {res}")
sys.exit(0 if res == want else 1)
PYX

# ---- minor 8 -----------------------------------------------------------------------------------------------------------------------
echo "== minor 8: rv38_s.py's stand-in scenario with exactly the pilot's W drop list"
OUT=$TREES/wdrop_$STAMP
$ANPY -B $P/wdrop_rv38_a2.py build --w $W --out $OUT > $REC/wdrop_build.out 2>&1; rc=$?
cat $REC/wdrop_build.out
[ $rc = 0 ] && grep -q "^MASSES AS INTENDED" $REC/wdrop_build.out && ok "minor 8: four stand-in trees built with the pilot's W masses (l3i 0.363 on names-hidden 2019-20 only; mn 0.255 and 0.295)" \
    || no "minor 8: build (exit $rc)"
cp $OUT/expect.json $OUT/masses.json $REC/
AN=code/rv38/an/analysis
run_an() {  # variant drops-file out-name expect-json
    local d=$OUT/$1
    $ANPY -B $AN/rv38_s.py --results $d/results --rv32 $d/rv32 --prompts data/prompts_rv32 --runs $d/runs.txt --drops $d/$2 --out $d/$3.json ${4:+--expect "$4"}
}
for v in wb wbj wc wcj; do
    want=$($ANPY -c "import json; print(json.dumps(json.load(open('$OUT/expect.json'))['$v']))")
    run_an $v drops.txt out "$want" > $OUT/$v/an.out 2>&1; rc=$?
    grep -E "^READINGS|pooled|EXPECTED" $OUT/$v/an.out | sed "s/^/  ($v) /" | cut -c1-300
    cp $OUT/$v/an.out $REC/wdrop_${v}_an.out; cp $OUT/$v/out.json $REC/wdrop_${v}_out.json 2>/dev/null; cp $OUT/$v/runs.txt $REC/wdrop_${v}_runs.txt; cp $OUT/$v/drops.txt $REC/wdrop_${v}_drops.txt
    [ $rc = 0 ] && ok "minor 8 ($v): readings as fixed beforehand ($want)" || no "minor 8 ($v) (exit $rc)"
done
$ANPY -B $P/wdrop_rv38_a2.py check --out $OUT > $REC/wdrop_check.out 2>&1; rc=$?
cat $REC/wdrop_check.out
[ $rc = 0 ] && ok "minor 8: words never 'yes'; D(W - L) read in both knowing models and pooled; no knowing W - L left at a plain 'reaches'" || no "minor 8: check (exit $rc)"
# broken on purpose
wantc='{"t1": "held", "t2": "held", "words": "yes"}'   # scenario c's own expectation (the dry run's, without the drops)
run_an wc drops.txt out_wrong "$wantc" > $REC/wdrop_broken_c_yes.out 2>&1; rc=$?
[ $rc = 1 ] && grep -q "EXPECTED READINGS DIFFER: .*'words': ('yes', 'mixed')" $REC/wdrop_broken_c_yes.out \
    && ok "minor 8, broken on purpose: scenario c's 'words yes' expectation fails on the wc tree (exit 1; words read 'mixed')" || { no "minor 8: wc against 'yes' (exit $rc)"; tail -3 $REC/wdrop_broken_c_yes.out; }
run_an wb drops_without_l3i.txt out_nol3i > $REC/wdrop_broken_no_l3i.out 2>&1; rc=$?
[ $rc = 3 ] && grep -q "REFUSED: l3i W test_all19_mask: candidate mass 0.363 < 0.5 but not in the drop list" $REC/wdrop_broken_no_l3i.out \
    && ok "minor 8, broken on purpose: a drop list without Llama-3-8B's W is refused, naming its names-hidden 2019-20 mass 0.363 (exit 3)" || { no "minor 8: no l3i drop (exit $rc)"; tail -3 $REC/wdrop_broken_no_l3i.out; }
run_an wb drops_without_mn.txt out_nomn > $REC/wdrop_broken_no_mn.out 2>&1; rc=$?
[ $rc = 3 ] && grep -qE "REFUSED: mn W test_all(19|25)_mask: candidate mass 0\.(255|295) < 0.5 but not in the drop list" $REC/wdrop_broken_no_mn.out \
    && ok "minor 8, broken on purpose: a drop list without Mistral-Nemo's W is refused (exit 3)" || { no "minor 8: no mn drop (exit $rc)"; tail -3 $REC/wdrop_broken_no_mn.out; }

echo "PREBATCH1 END $(TZ=America/New_York date '+%F %T %Z'): $NPASS passed, $NFAIL failed${FAILED:+ ($FAILED)}"
[ $NFAIL = 0 ] && echo "PREBATCH1 PASS" || { echo "PREBATCH1 FAIL"; exit 1; }
