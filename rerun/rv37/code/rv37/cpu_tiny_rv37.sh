#!/bin/bash
# Round rv37 free dry run, part 7 (CPU, called by dry_run_rv37.sh or run alone from $W): the real, unchanged r19_audit.py and
# rv37_forms.py on a tiny random model (code/rv37/cpu_shim_rv37.py) with two real tokenizers (Mistral-7B; OLMo-2-7B with its anchor's
# GRID_BATCH=12), on the first 4 questions of every A19 file of batch 1. Checks: rv37_forms.py's grid equals r19_audit.py's within
# 1e-5 (same scoring); every output is complete, in order and finite; a grid perturbed by 1e-4 on purpose fails the same-scoring
# check. Prints PASS or FAIL lines; exit 1 on any failure.
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W
source $W/jobs_dec7/dec7_env.sh
VPY=$W/venv/bin/python; ANPY=$W/anvenv/bin/python
CT=${CT:-dryrun_rv37/cpu_tiny}; mkdir -p $CT
PR=data/prompts_rv37; bad=0
for pair in "mi mistralai/Mistral-7B-v0.3" "o7b allenai/OLMo-2-1124-7B"; do
    set -- $pair; tag=$1; tok=$2; out=$CT/$tag; mkdir -p $out
    if [ $tag = o7b ]; then export GRID_BATCH=12; else unset GRID_BATCH; fi
    $VPY code/rv37/cpu_shim_rv37.py --tokenizer $tok code/r19_audit.py --model $tok --style plain --modes gen grid \
        --prompts $PR/s_a19_real.jsonl $PR/s_a19_fict.jsonl --out-dir $out --tag $tag --limit 4 > $out/s.log 2>&1 || { echo "FAIL r19_audit on the tiny model ($tag)"; tail -5 $out/s.log; bad=1; }
    $ANPY code/rv37/read_rv37.py plan --stage b1 --prompts $PR > $out.plan.json
    $ANPY - $out.plan.json <<'EOF'
import json, sys
p = json.load(open(sys.argv[1]))
p.insert(0, {"mode": "memcheck", "prompts": [], "tasks": [t for t in p if t["mode"] == "score"]})   # review 3, minor 11
p.append({"mode": "grid", "prompts": ["data/prompts_rv37/s_a19_real.jsonl"]})
json.dump(p, open(sys.argv[1], "w"))
EOF
    $VPY code/rv37/cpu_shim_rv37.py --tokenizer $tok code/rv37/rv37_forms.py --model $tok --plan $out.plan.json --out-dir $out --tag $tag --limit 4 > $out/f.log 2>&1 \
        || { echo "FAIL rv37_forms on the tiny model ($tag)"; tail -5 $out/f.log; bad=1; }
    grep -E "prefix mismatches|loaded" $out/s.log $out/f.log | sed "s|^|   $tag: |" | head -6
    if grep -q "^MEMCHECK largest pass: .*: ok" $out/f.log; then echo "PASS memory check ran on the round's largest pass ($tag): $(grep '^MEMCHECK' $out/f.log | cut -c1-150)"; else echo "FAIL memory check ($tag)"; bad=1; fi
    if ls $out/*.part >/dev/null 2>&1; then echo "FAIL a .part file was left ($tag)"; bad=1; else echo "PASS outputs written through .part and renamed; none left ($tag)"; fi
    if $ANPY code/rv37/read_rv37.py same --tag $tag --out-dir $out; then echo "PASS same scoring on the tiny model ($tag): rv37_forms.py's grid equals r19_audit.py's"; else echo "FAIL same scoring ($tag)"; bad=1; fi
    $ANPY - $tag $out $PR <<'EOF' || bad=1
import glob, json, os, sys
sys.path.insert(0, "code/rv37")
import read_rv37 as rd
tag, out, pr = sys.argv[1:4]
probs, n = [], 0
for p in sorted(glob.glob(os.path.join(out, f"{tag}__*.json"))):
    kind, name = os.path.basename(p).split("__", 1)[1].split("_", 1)
    probs += rd.check_file(p, rd.qrows(pr, name[:-5], 4), kind)
    n += 1
print(f"{'PASS' if not probs and n == 23 else 'FAIL'} the tiny model's {n} outputs ({tag}): complete, in order, finite {probs[:3]}")
sys.exit(1 if probs or n != 23 else 0)
EOF
    # planted: a grid moved by 1e-4 must fail the same-scoring check
    mkdir -p $out/planted; cp $out/${tag}__grid_s_a19_real.json $out/planted/
    $ANPY -c "
import json; p='$out/${tag}__fgrid_s_a19_real.json'; r=json.load(open(p)); r[0]['grid'][5][2] += 1e-4; json.dump(r, open('$out/planted/${tag}__fgrid_s_a19_real.json','w'))"
    if $ANPY code/rv37/read_rv37.py same --tag $tag --out-dir $out/planted > /dev/null; then echo "FAIL a planted 1e-4 change was not caught ($tag)"; bad=1; else echo "PASS a planted 1e-4 change fails the same-scoring check ($tag)"; fi
done
exit $bad
