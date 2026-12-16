#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv43/%x-%j.out
# Round rv43, the free dry run items 3, 6 and 7 (notes/predictions_rv43_names_hidden_repeat.md; rv30's dryrun.sh with this round's plans,
# plus rv42's checks of the readers and the guard). CPU only; no GPU; no token; the Hub off.
#   3a. Every plan (4 pilots, 7 batch jobs) through rv43_queue.sbatch with the model call stubbed (stub.sh), under the exact submit form
#       (a clean environment holding only the documented values): every file and its .meta, each with the right number of answers.
#   3b. The three pilot plans that hold every model and both codes (pilot_one_start_a5000, pilot_one_start_pro, pilot_original_pro)
#       through the REAL answer code under the real Python with only the model call stubbed (stub_model.py), 2 answers per file: each
#       process's settings, the code it ran, the generation settings, the start tokens and the prompt length (STUBLOG).
#   3c. Refusals: the Qwen plan as one_start, Mistral-Nemo as original, a ROOT outside rv43, the wrong card, SLOTS over the cap,
#       Mistral-Nemo on the Pro, a plan from outside code/rv43/plans/, a setting in the environment, an existing output without its .meta.
#   6.  The readers on stand-in outputs: read_batch_rv43.py must FAIL on stub.sh's answers (nothing parses) and PASS (with flags) on
#       stub_model.py's; pilot_compare_rv43.py must PASS on an exact copy of a stored anchor and FAIL on one changed answer and on a
#       wrong card. The guard's self-test. submit_rv43.sh with DRY=1: every pilot's sbatch line, and a batch refused without its release.
#   7.  The md5 of every code and data file of the round (logs/rv43/PINNED_MD5_rv43.txt).
# Submit: sbatch --export=NONE -J pr-rv43stub-dry code/rv43/dry_run_rv43.sh
set -uo pipefail
export LC_ALL=C
W=/usr/project/xtmp/zf93/parser-rescue-dec7; cd $W || exit 2
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
D=$W/dryrun_rv43/stub_$(date +%Y%m%d_%H%M%S); mkdir -p $D
fail=0
bad() { echo "DRY FAIL: $*"; fail=1; }
P=code/rv43/plans
pro="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"; a5="NVIDIA RTX A5000"
kind_of() { case $1 in *_original_*) echo original ;; *) echo one_start ;; esac; }
card_of() { case $1 in *_pro*) echo pro ;; *) echo a5000 ;; esac; }
lim_of() { case $1 in pilot_original_a5000) echo 8 ;; pilot_*) echo 16 ;; *) echo - ;; esac; }
root_of() { case $1 in pilot_*) echo $2/results_rv43_pilot ;; *) echo $2/results_rv43 ;; esac; }
# ---- 3a. every plan, stubbed ----
nfiles=0
for p in $P/pilot_*.tsv $P/plan_*.tsv; do
    b=$(basename $p .tsv); c=$(card_of $b); g=$([ $c = pro ] && echo "$pro" || echo "$a5"); s=$([ $c = pro ] && echo 8 || echo 2)
    env -i PATH=/usr/bin:/bin HOME=$HOME PLAN=$p KIND=$(kind_of $b) ROOT=$(root_of $b $D/s1) SLOTS=$s EXPECT_GPU=$c LIMIT=$(lim_of $b) \
        STUB=1 STUB_GPU="$g" STUB_TL=01:00:00 STUB_MEM=131072 STUBLOG=$D/stub1.log SLURM_JOB_ID=dry bash code/rv43/rv43_queue.sbatch > $D/$b.out 2>&1
    rc=$?; last=$(tail -1 $D/$b.out); echo "3a $b: rc $rc, $last"; [ $rc = 0 ] && [ "$last" = "RV43 DONE" ] || bad "3a $b"
    nfiles=$((nfiles + $(wc -l < $p)))
done
n_out=$(find $D/s1 -name '*.json' | wc -l); n_meta=$(find $D/s1 -name '*.json.meta' | wc -l)
echo "3a outputs $n_out, metas $n_meta (expected $nfiles each)"; [ $n_out = $nfiles ] && [ $n_meta = $nfiles ] || bad "3a counts"
for f in $(find $D/s1 -name '*.json'); do
    n=$(anvenv/bin/python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' $f)
    case $f in */results_rv43_pilot/*/*__test_known19*) want=$(grep -q "/results_rv43_pilot/\(q7i\|q14i\|q3\|o7i\)/" <<< $f && echo 8 || echo 16) ;;
               */results_rv43_pilot/*) want=16 ;; *__test_rest*) want=180 ;; *) want=200 ;; esac
    [ "$n" = "$want" ] || bad "3a $f has $n answers, not $want"
done
grep -o 'BASE_MODEL=[^ ]*' $D/stub1.log | sort | uniq -c
grep -o 'MERGE_SYSTEM=[^ ]*\|ENABLE_THINKING=[^ ]*\|COMPUTE_DTYPE=[^ ]*' $D/stub1.log | sort | uniq -c
grep -o 'code/[a-z0-9_/]*\.py' $D/stub1.log | sort | uniq -c
# ---- 3b. the real answer code with the model call stubbed ----
for b in pilot_one_start_a5000 pilot_one_start_pro pilot_original_pro; do
    c=$(card_of $b); g=$([ $c = pro ] && echo "$pro" || echo "$a5")
    env -i PATH=/usr/bin:/bin HOME=$HOME PLAN=$P/$b.tsv KIND=$(kind_of $b) ROOT=$D/s2/results_rv43_pilot SLOTS=2 EXPECT_GPU=$c LIMIT=2 \
        STUB=py STUB_GPU="$g" STUBLOG=$D/stubpy.log SLURM_JOB_ID=$SLURM_JOB_ID ${SLURM_MEM_PER_NODE:+SLURM_MEM_PER_NODE=$SLURM_MEM_PER_NODE} \
        bash code/rv43/rv43_queue.sbatch > $D/py_$b.out 2>&1
    rc=$?; last=$(tail -1 $D/py_$b.out); echo "3b $b: rc $rc, $last"; [ $rc = 0 ] && [ "$last" = "RV43 DONE" ] || bad "3b $b"
done
anvenv/bin/python - $D/stubpy.log <<'PY' || fail=1
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
want = {"meta-llama/Meta-Llama-3-8B-Instruct": ("code/rv17/eval_one_start.py", {}), "mistralai/Mistral-Nemo-Instruct-2407": ("code/rv17/eval_one_start.py", {"COMPUTE_DTYPE": "bfloat16", "MERGE_SYSTEM": "1"}),
        "Qwen/Qwen2.5-7B-Instruct": ("code/eval_adapter.py", {}), "Qwen/Qwen2.5-14B-Instruct": ("code/eval_adapter.py", {}),
        "Qwen/Qwen3-8B": ("code/eval_adapter.py", {"ENABLE_THINKING": "0"}), "allenai/OLMo-2-1124-7B-Instruct": ("code/eval_adapter.py", {"COMPUTE_DTYPE": "bfloat16"})}
bad, seen = 0, {}
for r in recs:
    m = r["settings"].get("BASE_MODEL")
    code, extra = want[m]
    ok = (r["code"] == code and {k: v for k, v in r["settings"].items() if k != "BASE_MODEL"} == extra and r["hf"]["HF_HUB_OFFLINE"] == "1"
          and r["hf"]["HF_TOKEN"] is None and r["gen"].get("temperature") == 0.1 and r["gen"].get("top_p") == 0.9
          and r["gen"].get("repetition_penalty") == 1.1 and r["gen"].get("do_sample") is True and r["generate_calls"] == 2
          and (r["leading_bos"] == 1 if code.endswith("eval_one_start.py") else True))
    seen.setdefault(m, []).append((r["leading_bos"], r["prompt_tokens"], r["gen"].get("max_new_tokens")))
    bad += not ok
    if not ok:
        print("3b BAD", m, r["code"], r["settings"], r["gen"], r.get("leading_bos"))
for m, v in sorted(seen.items()):
    print(f"3b {m}: {len(v)} processes; leading start tokens {sorted({x[0] for x in v})}; prompt tokens {sorted({x[1] for x in v})}; max new {sorted({x[2] for x in v})}")
print(f"3b models seen {len(seen)} of 6; bad {bad}")
sys.exit(1 if bad or len(seen) != 6 else 0)
PY
# ---- 3c. refusals ----
refuse() { local want=$1; shift; local got; got=$(env -i PATH=/usr/bin:/bin HOME=$HOME STUB=1 STUB_TL=01:00:00 STUB_MEM=131072 STUBLOG=$D/stub3.log \
    SLURM_JOB_ID=dry "$@" bash code/rv43/rv43_queue.sbatch 2>&1 | tail -1); echo "3c refusal: $got"; [[ $got == "RV43 REFUSED: "*"$want"* ]] || bad "3c $want"; }
refuse "stored code" PLAN=$P/pilot_original_pro.tsv KIND=one_start ROOT=$D/s3/results_rv43_pilot SLOTS=8 EXPECT_GPU=pro STUB_GPU="$pro"
refuse "re-decoded models" PLAN=$P/plan_one_start_a5000_b3s42.tsv KIND=original ROOT=$D/s3/results_rv43 SLOTS=2 EXPECT_GPU=a5000 STUB_GPU="$a5"
refuse "writes only" PLAN=$P/pilot_one_start_pro.tsv KIND=one_start ROOT=$D/s3/results_rv42_pilot SLOTS=8 EXPECT_GPU=pro STUB_GPU="$pro"
refuse "is not a5000" PLAN=$P/pilot_original_a5000.tsv KIND=original ROOT=$D/s3/results_rv43_pilot SLOTS=2 EXPECT_GPU=a5000 STUB_GPU="$pro"
refuse "passes the cap" PLAN=$P/pilot_original_a5000.tsv KIND=original ROOT=$D/s3/results_rv43_pilot SLOTS=3 EXPECT_GPU=a5000 STUB_GPU="$a5"
refuse "passes the cap 0 for mn" PLAN=$P/plan_one_start_a5000_b3s42.tsv KIND=one_start ROOT=$D/s3/results_rv43 SLOTS=2 EXPECT_GPU=pro STUB_GPU="$pro"
cp $P/pilot_one_start_pro.tsv $D/pilot_x.tsv
refuse "not one of this round's plans" PLAN=$D/pilot_x.tsv KIND=one_start ROOT=$D/s3/results_rv43_pilot SLOTS=8 EXPECT_GPU=pro STUB_GPU="$pro"
refuse "is set in the job's environment" PLAN=$P/pilot_one_start_pro.tsv KIND=one_start ROOT=$D/s3/results_rv43_pilot SLOTS=8 EXPECT_GPU=pro STUB_GPU="$pro" REP_PENALTY=1.0
mkdir -p $D/s4/results_rv43_pilot/l3i; cp $D/s1/results_rv43_pilot/l3i/known_real_s42__test_known19_mask.json $D/s4/results_rv43_pilot/l3i/
refuse "has no matching .meta" LIMIT=16 PLAN=$P/pilot_one_start_pro.tsv KIND=one_start ROOT=$D/s4/results_rv43_pilot SLOTS=8 EXPECT_GPU=pro STUB_GPU="$pro"
# ---- 6. the readers, the guard and the submit script ----
mk() { mkdir -p $1; ln -s $W/data $1/data; ln -s $W/incoming_rv43 $1/incoming_rv43; }  # one scratch folder per reader test (nothing removed)
R=$D/readers1; mk $R; ln -s $D/s1/results_rv43 $R/results_rv43
out=$(cd $R && $W/anvenv/bin/python -I -B $W/code/rv43/read_batch_rv43.py $W/$P/plan_original_pro_b2a.tsv | tail -1); echo "6 read_batch on stub.sh answers: $out"
[[ $out == "READ FAIL"* ]] || bad "read_batch did not fail on answers that do not parse"
R=$D/readers2; mk $R; ln -s $D/s2/results_rv43_pilot $R/results_rv43_pilot
out=$(cd $R && $W/anvenv/bin/python -I -B $W/code/rv43/read_batch_rv43.py --limit 2 $W/$P/pilot_original_pro.tsv | tail -1); echo "6 read_batch on stub_model.py answers: $out"
[[ $out == "READ PASS"* ]] || bad "read_batch did not pass parsable stand-in answers"
R=$D/readers3; mk $R; mkdir -p $R/results_rv43_pilot/q7i $R/results_rv43_pilot/l3i
anvenv/bin/python - $R <<'PY'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
ref = json.load(open(r / "incoming_rv43/anchor_refs/q7i/known_real_s43__test_known19_mask.json"))[:8]
json.dump(ref, open(r / "results_rv43_pilot/q7i/known_real_s43__test_known19_mask.json", "w"))
(r / "results_rv43_pilot/q7i/known_real_s43__test_known19_mask.json.meta").write_text("card\ta5000\nhost\tdry\nadapter\tx\n")
bad = [dict(x) for x in ref]; bad[3]["raw_output"] += " "
json.dump(bad, open(r / "results_rv43_pilot/q7i/known_real_s44__test_known19_mask.json", "w"))
(r / "results_rv43_pilot/q7i/known_real_s44__test_known19_mask.json.meta").write_text("card\ta5000\nhost\tdry\nadapter\tx\n")
ref = json.load(open(r / "incoming_rv43/anchor_refs/l3i/known_real_s42__test_known19_mask.json"))[:16]
json.dump(ref, open(r / "results_rv43_pilot/l3i/known_real_s42__test_known19_mask.json", "w"))
(r / "results_rv43_pilot/l3i/known_real_s42__test_known19_mask.json.meta").write_text("card\ta5000\nhost\tdry\nadapter\tx\n")
PY
pc() { (cd $R && $W/anvenv/bin/python -I -B $W/code/rv43/pilot_compare_rv43.py $W/$P/anchor_compare.json "$@" | tail -1); }
o1=$(pc results_rv43_pilot/q7i/known_real_s43__test_known19_mask.json); o2=$(pc results_rv43_pilot/q7i/known_real_s44__test_known19_mask.json)
o3=$(pc results_rv43_pilot/l3i/known_real_s42__test_known19_mask.json)
echo "6 anchors: exact copy -> $o1; one answer changed -> $o2; Pro anchor written on an A5000 -> $o3"
[ "$o1" = "ANCHORS PASS" ] && [[ $o2 == "ANCHORS FAIL"* ]] && [[ $o3 == "ANCHORS FAIL"* ]] || bad "pilot_compare"
anvenv/bin/python -I -B code/rv43/budget_rv43.py --self-test | cut -c1-80 || bad "guard self-test"
DRY=1 bash code/rv43/submit_rv43.sh pilot_one_start_a5000 pilot_original_a5000 pilot_one_start_pro pilot_original_pro || bad "submit DRY"
out=$(DRY=1 bash code/rv43/submit_rv43.sh plan_original_pro_b2a 2>&1 | tail -1); echo "6 batch without release: $out"
[[ $out == "REFUSED: plan_original_pro_b2a is not in logs/rv43/released_rv43.txt" ]] || bad "a batch without its release line was not refused"
# ---- 7. pins ----
(md5sum code/rv43/*.py code/rv43/*.sh code/rv43/*.sbatch code/rv43/plans/* code/rv17/eval_one_start.py code/eval_adapter.py code/budget_dec7.py \
    data/prompts_rv43/*.jsonl data/prompts_rv43/cpu/cpu_rows.jsonl data/prompts_rv30/test_rest19.jsonl data/prompts_rv30/test_rest25.jsonl \
    data/prompts_r7f2/test_known19.jsonl data/prompts_r7f2/test_known19_mask.jsonl) > $D/PINNED_MD5_rv43.txt
cp $D/PINNED_MD5_rv43.txt logs/rv43/PINNED_MD5_rv43.txt
echo "pins: $(wc -l < $D/PINNED_MD5_rv43.txt) files, list md5 $(md5sum < $D/PINNED_MD5_rv43.txt | cut -c1-32)"
echo "DRY RUN $([ $fail = 0 ] && echo PASSES || echo FAILS) ($D) $(TZ=America/New_York date)"; exit $fail
