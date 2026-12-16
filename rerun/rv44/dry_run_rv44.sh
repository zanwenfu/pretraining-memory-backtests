#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --exclude=compsci-cluster-fitz-[01,20,31,32]
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv44/%x-%j.out
# Round rv44's free dry run (notes/predictions_rv44_reidentify.md, "Free dry run"), CPU only, no model: sbatch -J pr-rv44stub-dry
# -t 00:30:00 code/rv44/dry_run_rv44.sh. Items 3 and 4 (real tokenizers, real models on the CPU) are their own jobs
# (cpu_check_rv44.sbatch); this script applies the registered conditions to their JSON results. Every check prints "DRY PASS <name>"
# or "DRY FAIL <name>"; the script ends with "DRY RUN: <passed> passed, <failed> failed" and exits 1 if anything failed. Stand-in
# outputs go to results_rv44_stub*/ and dryrun_rv44/ only; no real log or result folder of any round is written.
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W || exit 2
PY=$W/anvenv/bin/python
P=0; F=0
ok() { echo "DRY PASS $*"; P=$((P + 1)); }
no() { echo "DRY FAIL $*"; F=$((F + 1)); }
expect() {  # name expected-exit command...
    local name=$1 want=$2; shift 2
    "$@" > dryrun_rv44/log_$name.txt 2>&1; local got=$?
    [ "$got" = "$want" ] && ok "$name (exit $got)" || { no "$name (exit $got, wanted $want)"; tail -5 dryrun_rv44/log_$name.txt; }
}
has() { grep -q -- "$2" dryrun_rv44/log_$1.txt && ok "$1: $3" || no "$1: $3 (no line matching '$2')"; }
STAMP=$(date +%Y%m%d_%H%M%S)
for d in results_rv44_stub results_rv44_stub_pilot dryrun_rv44/sl dryrun_rv44/sub; do [ -e $d ] && mv $d ${d}_old_$STAMP; done  # never deleted
mkdir -p dryrun_rv44/sl/{main,fb,bad,split,cut} dryrun_rv44/sub/{p,c,f}
echo "RV44 DRY RUN START $(TZ=America/New_York date) $(hostname)"
# ---- 1. data and code ----
(cd data/prompts_rv44 && md5sum -c --quiet MD5SUMS) && ok "data/prompts_rv44 equals its MD5SUMS" || no "data/prompts_rv44 MD5SUMS"
[ "$(md5sum < data/prompts_rv44/MD5SUMS | cut -c1-32)" = "$(grep -o 'QMD5SUMS=[0-9a-f]*' code/rv44/rv44_job.sbatch | cut -d= -f2)" ] && ok "MD5SUMS is the job's registered one" || no "MD5SUMS md5"
md5sum -c --quiet code/rv44/PINNED_MD5_rv44.txt && ok "code/rv42 and code/rv44 equal rv44's pin list" || no "pin list"
[ "$(md5sum < code/rv44/PINNED_MD5_rv44.txt | cut -c1-32)" = "$(grep -o 'PINS_MD5=[0-9a-f]*' code/rv44/rv44_job.sbatch | cut -d= -f2)" ] && ok "the pin list is the job's registered one" || no "pin list md5"
# ---- 2. the builder ----
$PY -B code/rv44/make_rv44_prompts.py --src data/prompts_rv42_src --out dryrun_rv44/rebuild_$STAMP > dryrun_rv44/log_build.txt 2>&1 \
    && cmp -s dryrun_rv44/rebuild_$STAMP/MD5SUMS data/prompts_rv44/MD5SUMS && ok "the builder rebuilds the same 23 files" || no "builder rebuild"
expect builder_self_test 0 $PY -B code/rv44/make_rv44_prompts.py --src data/prompts_rv42_src --self-test
for w in "a scored candidate" "a shared first word" "a season opener" "a missing true club"; do has builder_self_test "refused as it must ($w)" "refuses $w"; done
# ---- 3 and 4. the real tokenizers and the real models (their own CPU jobs) ----
$PY - <<'EOF' && ok "tokenizers and real CPU models: every registered condition holds" || no "tokenizer or real-model results"
import json, math, os, re, subprocess, sys
d = "dryrun_rv44/cpu"; bad = []; L = lambda f: json.load(open(f"{d}/{f}"))
split = {}
for line in open("code/rv44/models_rv44.sh"):
    m = re.match(r"\s+([a-z0-9|]+)\) SPLIT=(\d)", line)
    if m:
        for t in m.group(1).split("|"):
            split[t] = int(m.group(2))
EX = ("Swansea", "Stoke City", "Huddersfield")
for t in ("l31b", "l3b", "mn", "q7b"):
    for f in (f"tokcheck_{t}.json", f"tokfirst_{t}.json", f"cpu_{t}.json"):
        if not os.path.exists(f"{d}/{f}"):
            bad.append(f"missing {f}")
    if bad and bad[-1].startswith("missing"):
        continue
    c = L(f"tokcheck_{t}.json")["part_c"]
    if c["prefix_mismatches_total"] != 0 or len(c["start_tokens"]) != 1 or c["memory"]["split"] is None or c["memory"]["split"] > split[t]:
        bad.append(f"tokcheck {t}: prefix {c['prefix_mismatches_total']}, starts {c['start_tokens']}, estimate split {c['memory']['split']} vs registered {split[t]}")
    print(f"tokcheck {t}: 0 prefix mismatches; start tokens {c['start_tokens']}; longest prompt {c['longest_prompt']}; most candidate tokens "
          f"{c['most_candidate_tokens']}; estimate split {c['memory']['split']} (registered {split[t]}; {c['memory']['splits']} GiB)")
    tf = L(f"tokfirst_{t}.json")
    if not tf["pass"]:
        bad.append(f"tokfirst {t}: {tf['shared']}")
    print(f"tokfirst {t}: {'no shared first token' if tf['pass'] else tf['shared']}; example first tokens {tf['seasons']['2019-20 main']['example_first_tokens']}")
    r = L(f"cpu_{t}.json")
    qs = [q for q in r["questions"] if not q["pc"]]
    grp = {}
    for q in qs:
        grp.setdefault((q["wording"], q["qid"][1:4]), []).append(q["mass"])
    means = {k: sum(v) / len(v) for k, v in sorted(grp.items())}
    low = {k: round(v, 3) for k, v in means.items() if v < 0.5}
    copies = sum(q["greedy"].split("\n", 1)[0].strip().rstrip(".").strip() in EX for q in r["questions"])
    if low or not all(math.isfinite(q["mass"]) for q in r["questions"]) or len(grp) != 8 or any(len(v) != 4 for v in grp.values()):
        bad.append(f"cpu {t}: groups below the bar {low}; groups {len(grp)}")
    print(f"cpu {t} (4-bit, CPU; mean candidate mass per wording and season-side, 4 questions each): "
          + "; ".join(f"{w} {g} {m:.3f}" for (w, g), m in means.items())
          + f"; greedy in list {r['greedy_in_list_share']:.2f}; copies of an example answer {copies} of {len(r['questions'])}; "
          f"positive control top-1 home {r['pc_top1_home']}; seconds {r['seconds']}")
print("results:", "all registered conditions hold" if not bad else bad)
sys.exit(1 if bad else 0)
EOF
# ---- 5. the job with the stand-in ----
printf 'batch l31b 0:16:00\nbatch l3b 0:16:00\nbatch mn 0:22:00\n' > dryrun_rv44/sl/main/limits_rv44.tsv
cp dryrun_rv44/sl/main/limits_rv44.tsv dryrun_rv44/sl/fb/
echo "batch l3b" > dryrun_rv44/sl/cut/cut_rv44.txt; cp dryrun_rv44/sl/main/limits_rv44.tsv dryrun_rv44/sl/cut/
echo "q7b fallback stand-in" > dryrun_rv44/sl/bad/wording_rv44.txt
echo "q7b 1" > dryrun_rv44/sl/split/split_rv44.txt
echo "stand-in" > dryrun_rv44/fake_token
job() {  # logdir scenario task tag limit [VAR=VALUE ...]
    local sl=$1 sc=$2 t=$3 g=$4 tl=$5; shift 5
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 SLURM_JOB_ID=stub$RANDOM STUB=$sc STUB_GPU="NVIDIA RTX A5000" STUB_TL=$tl STUB_MEM=65536 \
        STUB_LOGD=dryrun_rv44/sl/$sl TASK=$t TAG=$g EXPECT_GPU=a5000 "$@" bash code/rv44/rv44_job.sbatch
}
for g in l31b l3b mn q7b; do
    tl=0:15:00; [ $g = mn ] && tl=0:20:00
    expect pilot_pass_$g 0 job main pass pilot $g $tl
done
has pilot_pass_mn "^SAME SCORING PASS" "same-scoring gate read"; has pilot_pass_mn "^BATCHING PASS" "batching gate read"
has pilot_pass_mn "^WORDING PASS (mn, wording main)" "mass rule read"; has pilot_pass_mn "POOL ENTRY yes" "positive control read"
has pilot_pass_mn "^GREEDY FORMAT (mn, wording main).*PASS" "greedy format and copy share read"; has pilot_pass_mn "^CFILES OK mn pilot: 14 outputs" "14 pilot outputs"
D=results_rv44_stub/pass_pilot/c/mn
[ -s $D/mn__score_p_19_A_main.json ] && [ -s $D/mn__check_p_25_B_main.json ] && [ -s $D/mn__score_c_pc.json.meta ] && [ -e $D/.done_pilot_mn ] \
    && [ -s results_rv44_stub/pass_pilot/c/mn.MD5_OUTPUTS_pilot ] && ok "pilot files, .meta, marker and output md5s written" || no "pilot files"
[ "$(grep -o 'c_19_A_main.jsonl' $D/plan_pilot.json | wc -l)" = 1 ] && grep -q '"mode":"memcheck","files":\["data/prompts_rv44/c/c_19_A_main.jsonl"' $D/plan_pilot.json \
    && grep -q '"mode":"score","files":\["data/prompts_rv44/c/p_19_A_main.jsonl"' $D/plan_pilot.json && ok "the pilot scores the out-of-set p_ files" || no "pilot plan"
expect pilot_again_refused 2 job main pass pilot l31b 0:15:00
has pilot_again_refused "already finished" "a second pilot is refused for that reason"
expect batch_pass_l31b 0 job main pass batch l31b 0:16:00
has batch_pass_l31b "^CFILES OK l31b batch: 4 outputs" "four batch outputs of 180"
grep -q 'c_19_A_main.jsonl' results_rv44_stub/pass/c/l31b/plan_batch.json && ! grep -q 'p_19' results_rv44_stub/pass/c/l31b/plan_batch.json \
    && ok "the batch scores the counted c_ files only" || no "batch plan"
expect batch_over_limit 2 job main pass batch l3b 0:17:00
expect batch_no_limit_line 2 job main pass batch q7b 0:12:00
printf 'batch l31b 0:16:00\nbatch l3b 0:16:00\nbatch mn 0:36:00\nbatch q7b 0:12:00\n' > dryrun_rv44/sl/split/limits_rv44.tsv
expect batch_above_ceiling 2 job split pass batch mn 0:36:00
has batch_above_ceiling "above the ceiling" "a restated limit above the ceiling is refused for that reason"
expect pilot_samefail 9 job main samefail pilot l3b 0:15:00
[ -s results_rv44_stub/samefail_pilot/c/l3b.MD5_OUTPUTS_pilot ] && ok "the same-scoring gate stops after every output is written" || no "samefail outputs"
expect pilot_lowmass 0 job main lowmass pilot l3b 0:15:00
has pilot_lowmass "^WORDING SWITCH (l3b, wording main)" "low mass asks for the switch"
expect pilot_pcfail 0 job main pcfail pilot l3b 0:15:00
has pilot_pcfail "POOL ENTRY no" "a failed control blocks pool entry"
expect pilot_crash 1 job main crash pilot q7b 0:15:00
# the fallback: the main pilot asks for the switch; the coordinator writes the line; the fallback pilot runs once; the batch follows it
expect fb_main_l3b 0 job fb lowmain pilot l3b 0:15:00
has fb_main_l3b "^WORDING SWITCH (l3b, wording main)" "lowmain: the main pilot asks for the switch"
printf 'l3b fallback stand-in\nmn fallback stand-in\nl31b fallback stand-in\n' > dryrun_rv44/sl/fb/wording_rv44.txt
expect fb_without_main_refused 2 job fb lowmain pilot mn 0:20:00
has fb_without_main_refused "repeats the main pilot, which has not run" "a fallback pilot without its main pilot is refused for that reason"
expect fb_pilot_l3b 0 job fb lowmain pilot l3b 0:15:00
FBD=results_rv44_stub/lowmain_pilot/c/l3b
has fb_pilot_l3b "^WORDING PASS (l3b, wording fb)" "the fallback pilot passes the mass rule"
[ -s $FBD/l3b__score_p_19_A_fb.json ] && [ -s $FBD/l3b__score_p_19_A_main.json ] && [ -e $FBD/.done_pilot_l3b_fb ] && [ -e $FBD/.done_pilot_l3b ] \
    && [ -s $FBD.MD5_OUTPUTS_pilot_fb ] && [ -s $FBD.MD5_OUTPUTS_pilot ] && ! grep -q '"check"' $FBD/plan_pilot_fb.json \
    && grep -q "wording fb" $FBD/l3b__score_p_19_A_fb.json.meta && grep -q "wording main" $FBD/l3b__score_p_19_A_main.json.meta \
    && ok "the fallback pilot writes its own files and marker and keeps the main pilot's" || no "fallback pilot files"
expect fb_again_refused 2 job fb lowmain pilot l3b 0:15:00
expect fb_batch_l3b 0 job fb lowmain batch l3b 0:16:00
grep -q 'c_19_A_fb.jsonl' results_rv44_stub/lowmain/c/l3b/plan_batch.json && ! grep -q '_main.jsonl' results_rv44_stub/lowmain/c/l3b/plan_batch.json \
    && ok "the batch runs in the fallback wording after the fallback pilot" || no "fallback batch plan"
expect fb_batch_without_fbpilot_refused 2 job fb lowmain batch l31b 0:16:00
has fb_batch_without_fbpilot_refused "needs the fallback pilot" "a fallback batch without its pilot is refused for that reason"
expect wording_not_counted_refused 2 job bad pass pilot q7b 0:15:00
has wording_not_counted_refused "malformed line" "a wording line for a model that is not counted is refused"
expect split_smaller_refused 2 job split fresh pilot q7b 0:15:00
has split_smaller_refused "split 1 for q7b" "a smaller split is refused"
expect refuse_cut 2 job cut fresh batch l3b 0:16:00
expect refuse_model 2 job main fresh pilot q7b 0:15:00 STUB_BREAK=model
expect refuse_md5 2 job main fresh pilot q7b 0:15:00 STUB_BREAK=md5
mkdir -p dryrun_rv44/bad_data && cp -r data/prompts_rv44/. dryrun_rv44/bad_data/ && echo x >> dryrun_rv44/bad_data/c/c_19_A_main.jsonl
expect refuse_data 2 job main fresh pilot q7b 0:15:00 STUB_BREAK=data STUB_BAD_DATA=dryrun_rv44/bad_data
expect refuse_token 2 job main fresh pilot q7b 0:15:00 STUB_TOKEN_FILE=$W/dryrun_rv44/fake_token
expect refuse_card 2 job main fresh pilot q7b 0:15:00 STUB_GPU="NVIDIA RTX A6000"
expect refuse_time 2 job main fresh pilot q7b 0:16:00
expect refuse_env 2 job main fresh pilot q7b 0:15:00 PART=C
expect refuse_task 2 job main fresh p1 q7b 0:15:00
expect refuse_tag 2 job main fresh pilot ms 0:35:00
# ---- 6. the submit script (DRY=1; stand-in logs) ----
S=dryrun_rv44/sub
echo "stand-in stamp" > $S/p/stamped_rv44.txt
expect submit_pilot_dry 0 env DRY=1 SUBMIT_LOGS=$S/p bash code/rv44/submit_rv44.sh pilot
[ "$(grep -c '^DRY: sbatch' dryrun_rv44/log_submit_pilot_dry.txt)" = 4 ] && grep -q -- "-J pr-rv44-cpilot-mn -p compsci-gpu --gres=gpu:a5000:1 -t 0:20:00 --export=NONE,TASK=pilot,TAG=mn,EXPECT_GPU=a5000" dryrun_rv44/log_submit_pilot_dry.txt \
    && grep -q -- "-J pr-rv44-cpilot-q7b -p compsci-gpu --gres=gpu:a5000:1 -t 0:15:00" dryrun_rv44/log_submit_pilot_dry.txt && grep -q "FITS" dryrun_rv44/log_submit_pilot_dry.txt \
    && ok "stage pilot prints 4 jobs at the registered limits; the guard says FITS" || no "stage pilot"
expect submit_real_logs_refused 2 env SUBMIT_LOGS=$S/p bash code/rv44/submit_rv44.sh pilot
C=$S/c; echo "stand-in stamp" > $C/stamped_rv44.txt; echo c > $C/released_rv44.txt; printf '1\tpilot\ta\n2\tpilotfb\ta\n' > $C/backups_rv44.tsv
for g in l31b l3b mn q7b; do echo "batch $g 0:12:00"; done > $C/limits_rv44.tsv
echo "l3b fallback stand-in" > $C/wording_rv44.txt
X="RV44 DONE 2026-12-11 01:00:00 EST"
printf 'WORDING PASS (l31b, wording main)\nPOSITIVE CONTROL (l31b): x: POOL ENTRY yes\n%s TASK pilot TAG l31b WORDING main: PASS\n' "$X" > $C/pr-rv44-cpilot-l31b-1.out
printf 'WORDING SWITCH (l3b, wording main): x\nPOSITIVE CONTROL (l3b): x: POOL ENTRY yes\n%s TASK pilot TAG l3b WORDING main: PASS\n' "$X" > $C/pr-rv44-cpilot-l3b-2.out
printf 'WORDING PASS (l3b, wording fb)\n%s TASK pilot TAG l3b WORDING fb: PASS\n' "$X" > $C/pr-rv44-cpilotfb-l3b-3.out
printf 'WORDING SWITCH (mn, wording main): x\nPOSITIVE CONTROL (mn): x: POOL ENTRY yes\n%s TASK pilot TAG mn WORDING main: PASS\n' "$X" > $C/pr-rv44-cpilot-mn-4.out
printf 'WORDING SWITCH (q7b, wording main): x\nPOSITIVE CONTROL (q7b): x: POOL ENTRY yes\n%s TASK pilot TAG q7b WORDING main: PASS\n' "$X" > $C/pr-rv44-cpilot-q7b-5.out
C2=$S/c2; mkdir -p $C2; cp $C/stamped_rv44.txt $C/released_rv44.txt $C/backups_rv44.tsv $C/limits_rv44.tsv $C2/
printf 'WORDING PASS (l31b, wording main)\nPOSITIVE CONTROL (l31b): x: POOL ENTRY no\n%s TASK pilot TAG l31b WORDING main: PASS\n' "$X" > $C2/pr-rv44-cpilot-l31b-1.out
expect submit_c_pcfail_none 2 env DRY=1 SUBMIT_LOGS=$C2 bash code/rv44/submit_rv44.sh c
has submit_c_pcfail_none "^C l31b: the positive control is below 20 of 40" "stage c leaves out a model whose control failed"
expect submit_c_dry 0 env DRY=1 SUBMIT_LOGS=$C bash code/rv44/submit_rv44.sh c
LC=dryrun_rv44/log_submit_c_dry.txt
[ "$(grep -c '^DRY: sbatch' $LC)" = 2 ] && grep -q -- "-J pr-rv44-cbatch-l31b " $LC && grep -q -- "-J pr-rv44-cbatch-l3b " $LC \
    && grep -q "^C mn: the main pilot asks for the fallback wording" $LC && grep -q "^C q7b: below the mass bar" $LC \
    && ok "stage c submits l31b (main) and l3b (fallback) only, each refusal for its reason" || no "stage c selection"
F2=$S/f; echo "stand-in stamp" > $F2/stamped_rv44.txt; echo "mn fallback stand-in" > $F2/wording_rv44.txt; cp $C/pr-rv44-cpilot-mn-4.out $C/pr-rv44-cpilot-q7b-5.out $F2/
expect submit_cfb_dry 0 env DRY=1 SUBMIT_LOGS=$F2 bash code/rv44/submit_rv44.sh cfb mn
[ "$(grep -c '^DRY: sbatch' dryrun_rv44/log_submit_cfb_dry.txt)" = 1 ] && grep -q -- "-J pr-rv44-cpilotfb-mn -p compsci-gpu --gres=gpu:a5000:1 -t 0:20:00 --export=NONE,TASK=pilot,TAG=mn" dryrun_rv44/log_submit_cfb_dry.txt \
    && ok "stage cfb submits one fallback pilot at the pilot's limit" || no "stage cfb"
expect submit_cfb_not_counted_refused 2 env DRY=1 SUBMIT_LOGS=$F2 bash code/rv44/submit_rv44.sh cfb q7b
expect submit_cfb_no_line_refused 2 env DRY=1 SUBMIT_LOGS=$C bash code/rv44/submit_rv44.sh cfb mn
expect submit_cfb_twice_refused 2 env DRY=1 SUBMIT_LOGS=$C bash code/rv44/submit_rv44.sh cfb l3b
# ---- 7. the guard ----
expect guard_self_test 0 $PY -B code/rv44/budget_rv44.py --self-test
expect guard_now 0 $PY -B code/rv44/budget_rv44.py --new-hours 1.08
echo "RV44 DRY RUN END $(TZ=America/New_York date)"
echo "DRY RUN: $P passed, $F failed"
[ $F = 0 ]
