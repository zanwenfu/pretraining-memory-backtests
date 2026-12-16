#!/bin/bash
#SBATCH -J pr-rv38stub-minor5
#SBATCH -p compsci
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH --exclude=compsci-cluster-fitz-[01,20,31,32]
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/dryrun_rv38/prelarith_20261208/record/job_%j.out
# Round rv38, the free check of minor 5 before the larith stage (notes/amendment_rv38_scoring_dec8.md, section 6: "the check (a refusal
# only) is added, dry-run tested and recorded in the run log before larith is submitted"). CPU only: no GPU, no model loaded, no real
# output read (the real adapters are only hashed). Uses the a2 code as pinned now (code/rv38/PINNED_MD5_a2.txt, checked first); the
# superseded larith files are in code/rv38/superseded_20261208_minor5/. Writes only under its own folders; deletes nothing.
#   0. the pins: only the two larith lines changed; larith_rv38_a2.py, the stand-in and the submit script unchanged.
#   1. the job's and the reader's md5 tables equal the real adapters, the registered manifest, the pilot log's values and the adapter
#      copy record.
#   2. the job with stand-ins: refused (exit 2, before any output or stand-in call) for a wrong stand-in md5, a wrong real adapter, a
#      changed byte, the built-in table against a stand-in, and STUB_ADMD5 without STUB; then 4 of 4 clean tasks.
#   3. the reader: self-test (with the minor 5 cases), the same self-test FAILS with the old pair_rows; refuses summaries without an md5,
#      with a stand-in md5 against the built-in table, with another model's md5, and a malformed stand-in file; reads the clean tree.
#   4. the real larith submission printed only (DRY=1, real logs, cap file in force): one array of 4 tasks at 0:20:00, the guard FITS.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh   # cd $W, offline, no token
ANPY=$W/anvenv/bin/python
P=dryrun_rv38/prelarith_20261208; REC=$P/record/run_${SLURM_JOB_ID:-none}
STAMP=$(date +%H%M%S); S=m5_$STAMP
OLD=code/rv38/superseded_20261208_minor5
NPASS=0; NFAIL=0; FAILED=""
ok() { NPASS=$((NPASS + 1)); echo "PASS $*"; }
no() { NFAIL=$((NFAIL + 1)); FAILED="$FAILED | $*"; echo "FAIL $*"; }
echo "MINOR5 START $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_JOB_ID:-none} on $(hostname); stand-in name $S"
mkdir -p $REC

echo "== 0. code and pins"
md5sum code/rv38/larith_rv38_a2.sbatch code/rv38/larith_read_rv38_a2.py code/rv38/larith_rv38_a2.py code/rv38/stub_rv38_a2.py \
    code/rv38/submit_rv38_a2.sh code/rv38/PINNED_MD5_a2.txt $OLD/larith_rv38_a2.sbatch $OLD/larith_read_rv38_a2.py $OLD/PINNED_MD5_a2.txt \
    $P/minor5_rv38_a2.sh
md5sum -c --quiet code/rv38/PINNED_MD5_a2.txt && ok "every pinned file equals code/rv38/PINNED_MD5_a2.txt" || no "pinned files"
m() { md5sum < $1 | cut -c1-32; }
[ "$(m code/rv38/larith_rv38_a2.sbatch)" = d69f0ce1577d847357d413efa6c9f973 ] && [ "$(m code/rv38/larith_read_rv38_a2.py)" = 0853ed3b930f106fadaad74b7a1ee9a1 ] \
    && ok "the new larith job d69f0ce1... and reader 0853ed3b..." || no "new larith file md5s"
[ "$(m $OLD/larith_rv38_a2.sbatch)" = f4b7930766dbd71774c7d5d5043a85ac ] && [ "$(m $OLD/larith_read_rv38_a2.py)" = 429d5df4a4ade991b6242e8414a5acc7 ] \
    && [ "$(m $OLD/PINNED_MD5_a2.txt)" = 250ecab8c0122f553e5c1ea9e4750032 ] && ok "the superseded files are the amendment's f4b79307..., 429d5df4..., pins 250ecab8..." \
    || no "superseded file md5s"
[ "$(m code/rv38/larith_rv38_a2.py)" = dbd78e39fbb28d1d09b3ea930526b7a4 ] && [ "$(m code/rv38/stub_rv38_a2.py)" = 36f2f10ccc8bb08261613e1e4156a45e ] \
    && [ "$(m code/rv38/submit_rv38_a2.sh)" = ed07062ef7f215b83d1d53a6fc58fd7a ] && [ "$(m code/rv38/form_probs_a1.py)" = c944aa0a83fd9476c94d46bc81dd0ba1 ] \
    && ok "larith_rv38_a2.py, the stand-in, the submit script and the scorer unchanged" || no "unchanged files"
X='larith_rv38_a2\.sbatch$|larith_read_rv38_a2\.py$'
[ -z "$(diff <(grep -Ev "$X" $OLD/PINNED_MD5_a2.txt) <(grep -Ev "$X" code/rv38/PINNED_MD5_a2.txt))" ] && [ "$(wc -l < code/rv38/PINNED_MD5_a2.txt)" = 34 ] \
    && [ "$(diff $OLD/PINNED_MD5_a2.txt code/rv38/PINNED_MD5_a2.txt | grep -c '^[<>]')" = 4 ] \
    && ok "the new pin list (34 lines) differs from the old only in the two larith lines" || no "pin list difference"

echo "== 1. the md5 tables against the real adapters, the manifest, the pilot log and the copy record"
$ANPY -B - <<'PYX' && ok "job table = reader table = real adapters = manifest (l3i, q7i) = pilot log (o7i, mn) = copy record (o7i, mn)" || no "md5 tables"
import hashlib, re, sys
sys.path.insert(0, "code/rv38")
import larith_read_rv38_a2 as L
job = dict(re.findall(r"^\s+(l3i|q7i|o7i|mn)\)\s.*ADMD5=([0-9a-f]{32}) ;;$", open("code/rv38/larith_rv38_a2.sbatch").read(), re.M))
paths = {"l3i": "runs_rv32/l3i/known_real_s42", "q7i": "runs_rv32/q7i/known_real_s42", "o7i": "runs_rv38_pilot/o7i/L_s42", "mn": "runs_rv38_pilot/mn/L_s42"}
real = {t: hashlib.md5(open(f"{p}/adapter_model.safetensors", "rb").read()).hexdigest() for t, p in paths.items()}
mf = "incoming_rv38/RESTORE_MANIFEST_rv38.tsv"
assert hashlib.md5(open(mf, "rb").read()).hexdigest() == "4820e3fb34d9062d8ff35007ae917ec7", "manifest md5"
man = {}
for ln in open(mf):
    p = ln.rstrip("\n").split("\t")
    mm = re.fullmatch(r"runs_rv32/(l3i|q7i)/known_real_s42/adapter_model.safetensors", p[1]) if len(p) > 3 else None
    if mm:
        man[mm.group(1)] = p[3]
pilot_log = {"o7i": "01c035e968ab23fad98c98bc64f41dbb", "mn": "9700eb7b5ffe56d2359fad08d26ccc9f"}  # notes/run_rv38_pilot.md, Adapter md5s
cp = {}
for ln in open("logs/rv38/pilot_adapters_copied_rv38.tsv"):
    p = ln.rstrip("\n").split("\t")
    mm = re.fullmatch(r"runs_rv38_pilot/(o7i|mn)/L_s42", p[1])
    if mm:
        cp[mm.group(1)] = p[3]
for k, v in (("job", job), ("reader", L.ADAPTER_MD5), ("real", real), ("manifest", man), ("pilot log", pilot_log), ("copy record", cp)):
    print(f"  {k:12s} {v}")
sys.exit(0 if (job == L.ADAPTER_MD5 == real and len(job) == 4 and all(man[t] == job[t] for t in ("l3i", "q7i"))
               and all(pilot_log[t] == cp[t] == job[t] for t in ("o7i", "mn"))) else 1)
PYX

echo "== 2. the larith job with stand-ins"
SRC16=results_rv38_stub/d175144_pilot; SRUN=runs_rv38_stub/d175144_pilot
LR=$REC/larith_runs; LRB=$REC/larith_runs_wrongreal; LRC=$REC/larith_runs_mnchanged
mkdir -p $LR/{l3i,q7i,o7i,mn} $LRB/{l3i,q7i,o7i,mn} $LRC/{l3i,q7i,o7i,mn}
for d in $LR $LRB $LRC; do
    ln -s $W/runs_rv32/q7i/known_real_s42 $d/q7i/known_real_s42; ln -s $W/$SRUN/o7i/L_s42 $d/o7i/L_s42
done
ln -s $W/runs_rv32/l3i/known_real_s42 $LR/l3i/known_real_s42; ln -s $W/runs_rv32/l3i/known_real_s42 $LRC/l3i/known_real_s42
ln -s $W/runs_rv32/q7i/known_real_s42 $LRB/l3i/known_real_s42   # broken on purpose: l3i's slot holds q7i's real adapter
ln -s $W/$SRUN/mn/L_s42 $LR/mn/L_s42; ln -s $W/$SRUN/mn/L_s42 $LRB/mn/L_s42
cp -rp $SRUN/mn/L_s42 $LRC/mn/L_s42                              # broken on purpose: one byte of the stand-in mn adapter changed
$ANPY -c "
p = '$LRC/mn/L_s42/adapter_model.safetensors'; b = bytearray(open(p, 'rb').read()); b[100] ^= 1; open(p, 'wb').write(bytes(b))"
SO=$(m $SRUN/o7i/L_s42/adapter_model.safetensors); SN=$(m $SRUN/mn/L_s42/adapter_model.safetensors)
printf 'o7i\t%s\nmn\t%s\n' $SO $SN > $REC/standin_md5.tsv
printf 'o7i\t%s\nmn\t%s\n' ${SO:0:31}$([ "${SO:31:1}" = 0 ] && echo 1 || echo 0) $SN > $REC/standin_md5_wrong_o7i.tsv
echo "stand-in adapters: o7i $SO, mn $SN; mn changed copy $(m $LRC/mn/L_s42/adapter_model.safetensors)"
LLOG=$W/$REC/stub_calls_larith.jsonl
lj() {  # out i runs [VAR=value ...]
    local out=$1 i=$2 runs=$3; shift 3
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 SLURM_JOB_ID=stub$RANDOM SLURM_ARRAY_TASK_ID=$i STUB=$S STUB_GPU="NVIDIA RTX A5000" \
        STUB_TL=0:20:00 STUB_S16_ROOT=$SRC16 STUB_RUNS=$runs STUB_LOG=$LLOG EXPECT_GPU=a5000 "$@" \
        bash code/rv38/larith_rv38_a2.sbatch > $out 2>&1
}
refused() {  # name out rc want-text
    if [ $3 = 2 ] && grep -q "^LARITH REFUSED: .*$4" $2; then ok "refuses: $1 ($(grep -m1 '^LARITH REFUSED' $2 | cut -c1-170))"
    else no "refuses: $1 (exit $3)"; tail -3 $2; fi
}
lj $REC/b1.out 2 $LR STUB_ADMD5=$W/$REC/standin_md5_wrong_o7i.tsv; refused "o7i, a stand-in table naming another md5" $REC/b1.out $? "has md5 $SO, not "
lj $REC/b2.out 0 $LRB STUB_ADMD5=$W/$REC/standin_md5.tsv; refused "l3i's slot holding q7i's real adapter (built-in table)" $REC/b2.out $? \
    "has md5 a50f662602f2e4d29de906707f29c67e, not 17265d44a574953ea8b189a35c9334c4"
lj $REC/b3.out 3 $LRC STUB_ADMD5=$W/$REC/standin_md5.tsv; refused "mn with one byte of its adapter changed" $REC/b3.out $? "not $SN"
lj $REC/b4.out 2 $LR; refused "o7i's stand-in adapter against the built-in table" $REC/b4.out $? "not 01c035e968ab23fad98c98bc64f41dbb"
env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 SLURM_JOB_ID=stub$RANDOM SLURM_ARRAY_TASK_ID=0 EXPECT_GPU=a5000 STUB_ADMD5=$W/$REC/standin_md5.tsv \
    bash code/rv38/larith_rv38_a2.sbatch > $REC/b5.out 2>&1; refused "STUB_ADMD5 given without STUB" $REC/b5.out $? "STUB_ADMD5 is for the dry run with STUB only"
[ ! -e larith_rv38_stub/$S ] && [ ! -s $LLOG ] && ok "the five refusals wrote no output and made no stand-in scorer call" || no "refusals left output"
nl=0
for i in 0 1 2 3; do
    o=$REC/clean_$i.out; lj $o $i $LR STUB_ADMD5=$W/$REC/standin_md5.tsv; rc=$?
    [ $rc = 0 ] && grep -q "^LARITH DONE" $o && grep -q "^ADAPTER MD5 CHECK .* equals the run log's table" $o && nl=$((nl + 1)) || { no "clean stand-in task $i (exit $rc)"; tail -4 $o; }
done
grep -h "^ADAPTER MD5 CHECK" $REC/clean_*.out
[ $nl = 4 ] && grep -q "^ADAPTER MD5 CHECK l3i: 17265d44a574953ea8b189a35c9334c4 " $REC/clean_0.out && grep -q "^ADAPTER MD5 CHECK q7i: a50f662602f2e4d29de906707f29c67e " $REC/clean_1.out \
    && [ "$(ls larith_rv38_stub/$S/*/L32__test_all*.json | wc -l)" = 16 ] \
    && ok "4 of 4 clean stand-in tasks pass the check and finish (l3i and q7i on the real adapters, built-in table); 16 float32 files" || no "clean stand-in tasks"

echo "== 3. the larith reader"
$ANPY -B code/rv38/larith_read_rv38_a2.py --self-test > $REC/r1.out 2>&1; rc=$?
[ $rc = 0 ] && grep -q "LARITH SELF-TEST PASSES" $REC/r1.out && [ "$(grep -c 'refused as it should: minor 5' $REC/r1.out)" = 3 ] \
    && ok "reader self-test passes, with 3 minor-5 refusals" || { no "reader self-test (exit $rc)"; tail -3 $REC/r1.out; }
$ANPY -B - $OLD/larith_read_rv38_a2.py > $REC/r2.out 2>&1 <<'PYX'
import importlib.util, sys
sys.path.insert(0, "code/rv38")
import larith_read_rv38_a2 as L
sp = importlib.util.spec_from_file_location("old_reader", sys.argv[1]); O = importlib.util.module_from_spec(sp); sp.loader.exec_module(O)
L.pair_rows = O.pair_rows  # the same self-test against the reader before minor 5
sys.exit(L.self_test())
PYX
rc=$?; [ $rc = 1 ] && grep -q "minor 5 not refused: another md5" $REC/r2.out && grep -q "minor 5 not refused: no md5" $REC/r2.out \
    && ok "broken on purpose: the same self-test FAILS with the reader before minor 5 (exit $rc)" || { no "old reader self-test (exit $rc)"; tail -3 $REC/r2.out; }
rd() { $ANPY -B code/rv38/larith_read_rv38_a2.py --w $W --root $1 --pilot-root $SRC16 --out $REC/$2.json "${@:3}" > $REC/$2.out 2>&1; }
rd larith_rv38_stub/$S r3 --stand-in-adapter-md5 $REC/standin_md5.tsv; rc=$?
[ $rc = 1 ] && grep -q "LARITH READ FAILED: l3i: the measured adapter's md5 None is not the run log's 17265d44" $REC/r3.out \
    && ok "refuses: summaries with no adapter md5 (the stand-in's own output)" || { no "reader on md5-less summaries (exit $rc)"; tail -3 $REC/r3.out; }
G=larith_rv38_stub/${S}_md5; B=larith_rv38_stub/${S}_badq7i
cp -rp larith_rv38_stub/$S $G; cp -rp larith_rv38_stub/$S $B
$ANPY - $G $B $SO $SN <<'PYX' && ok "stand-in summaries given the md5 of the adapter each task used ($G), and q7i's set to l3i's in $B" || no "summary md5 edit"
import json, sys
g, b, so, sn = sys.argv[1:5]
used = {"l3i": "17265d44a574953ea8b189a35c9334c4", "q7i": "a50f662602f2e4d29de906707f29c67e", "o7i": so, "mn": sn}
for root in (g, b):
    for t, v in used.items():
        p = f"{root}/{t}/summary.json"; s = json.load(open(p))
        s["adapter_md5"] = used["l3i"] if (root == b and t == "q7i") else v
        json.dump(s, open(p, "w"))
PYX
rd $G r4 --stand-in-adapter-md5 $REC/standin_md5.tsv; rc=$?
[ $rc = 0 ] && grep -q "^LARITH STAND-IN ADAPTER MD5S (dry run only)" $REC/r4.out \
    && grep -q "^LARITH ADAPTER MD5 (minor 5): l3i 17265d44a574953ea8b189a35c9334c4; mn $SN; q7i a50f662602f2e4d29de906707f29c67e; o7i $SO (each equals the run log's table)" $REC/r4.out \
    && grep -q "^LARITH DESCRIPTIVE ONLY" $REC/r4.out && [ "$(grep -c 'approximate envelope under the stated assumption' $REC/r4.out)" = 4 ] \
    && ok "the reader reads the clean stand-in tree, prints each adapter md5, descriptive only" || { no "reader on the clean tree (exit $rc)"; tail -4 $REC/r4.out; }
rd $G r5; rc=$?
[ $rc = 1 ] && grep -q "LARITH READ FAILED: mn: the measured adapter's md5 $SN is not the run log's 9700eb7b5ffe56d2359fad08d26ccc9f" $REC/r5.out \
    && ok "refuses: a stand-in mn md5 against the built-in table (the reader's order l3i, mn, q7i, o7i)" || { no "reader without the stand-in table (exit $rc)"; tail -3 $REC/r5.out; }
rd $B r6 --stand-in-adapter-md5 $REC/standin_md5.tsv; rc=$?
[ $rc = 1 ] && grep -q "LARITH READ FAILED: q7i: the measured adapter's md5 17265d44a574953ea8b189a35c9334c4 is not the run log's a50f662602f2e4d29de906707f29c67e" $REC/r6.out \
    && ok "refuses: q7i's summary naming l3i's adapter" || { no "reader with q7i's md5 changed (exit $rc)"; tail -3 $REC/r6.out; }
printf 'o7i %s\n' $SO > $REC/standin_md5_bad.tsv
rd $G r7 --stand-in-adapter-md5 $REC/standin_md5_bad.tsv; rc=$?
[ $rc = 1 ] && grep -q "LARITH READ FAILED: stand-in md5 line" $REC/r7.out && ok "refuses: a malformed stand-in md5 file" || { no "malformed stand-in file (exit $rc)"; tail -3 $REC/r7.out; }

echo "== 4. the real larith submission, printed only (DRY=1, the real logs and cap file)"
J0=$(m logs/rv38/jobs_rv38.tsv)
env DRY=1 bash code/rv38/submit_rv38_a2.sh larith > $REC/dry_larith.out 2>&1; rc=$?
grep -E "^DRY: sbatch|FITS|REFUSED|cap in force|^job script|^guards" $REC/dry_larith.out | cut -c1-220
[ $rc = 0 ] && [ "$(grep -c '^DRY: sbatch' $REC/dry_larith.out)" = 1 ] \
    && grep -q '^DRY: sbatch --parsable -J pr-rv38-larith -p compsci-gpu --gres=gpu:a5000:1 -t 0:20:00 --array=0-3 --export=NONE,EXPECT_GPU=a5000 code/rv38/larith_rv38_a2.sbatch$' $REC/dry_larith.out \
    && grep -q "^cap in force: 36 GPU-hours" $REC/dry_larith.out && grep -q "rv38 pilot: round sum .* FITS" $REC/dry_larith.out \
    && grep -q "^job script d69f0ce1577d847357d413efa6c9f973; pins $(m code/rv38/PINNED_MD5_a2.txt)" $REC/dry_larith.out \
    && [ "$(m logs/rv38/jobs_rv38.tsv)" = "$J0" ] && ! awk -F'\t' '$4 == "larith"' logs/rv38/jobs_rv38.tsv | grep -q . \
    && ok "DRY larith on the real logs: one array pr-rv38-larith, 4 tasks at 0:20:00, cap 36, the guard FITS; nothing submitted" \
    || { no "DRY larith (exit $rc)"; tail -5 $REC/dry_larith.out; }

echo "MINOR5 END $(TZ=America/New_York date '+%F %T %Z'): $NPASS passed, $NFAIL failed${FAILED:+ ($FAILED)}"
[ $NFAIL = 0 ] && echo "MINOR5 CHECK PASS" || echo "MINOR5 CHECK FAIL"
[ $NFAIL = 0 ]
