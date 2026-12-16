#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv42/%x-%j.out
# Round rv42's free dry run (notes/predictions_rv42_names_hidden.md, "Free dry run"), CPU only, no model: sbatch -J pr-rv42stub-dry
# -t 00:40:00 code/rv42/dry_run_rv42.sh. Items 3 and 4 (real tokenizers, real models on the CPU) are their own jobs
# (cpu_check_rv42.sbatch); this script reads their JSON results. Every check prints "DRY PASS <name>" or "DRY FAIL <name>"; the
# script ends with "DRY RUN: <passed>/<failed>" and exits 1 if anything failed. Stand-in outputs go to results_rv42_stub/,
# runs_rv42_stub/ and dryrun_rv42/ only; no real log, result or run folder of any round is written.
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W || exit 2
PY=$W/anvenv/bin/python
P=0; F=0
ok() { echo "DRY PASS $*"; P=$((P + 1)); }
no() { echo "DRY FAIL $*"; F=$((F + 1)); }
expect() {  # name expected-exit command...
    local name=$1 want=$2; shift 2
    "$@" > dryrun_rv42/log_$name.txt 2>&1; local got=$?
    [ "$got" = "$want" ] && ok "$name (exit $got)" || { no "$name (exit $got, wanted $want)"; tail -5 dryrun_rv42/log_$name.txt; }
}
STAMP=$(date +%Y%m%d_%H%M%S)
for d in results_rv42_stub runs_rv42_stub dryrun_rv42/stub_logs dryrun_rv42/submit_logs dryrun_rv42/submit_logs_c dryrun_rv42/submit_logs_cfb \
         dryrun_rv42/submit_logs_b1; do [ -e $d ] && mv $d ${d}_old_$STAMP; done  # never deleted; every run starts from empty stand-in folders
mkdir -p dryrun_rv42/stub_logs
echo "RV42 DRY RUN START $(TZ=America/New_York date) $(hostname)"
# ---- 1. data and code ----
(cd data/prompts_rv42 && md5sum -c --quiet MD5SUMS) && ok "data/prompts_rv42 equals its MD5SUMS" || no "data/prompts_rv42 MD5SUMS"
[ "$(md5sum < data/prompts_rv42/MD5SUMS | cut -c1-32)" = 12c69026fe76cbcb226ad441ca978a99 ] && ok "MD5SUMS is the registered one" || no "MD5SUMS md5"
for x in "code/rv17/eval_one_start.py 96bc1635ae11cada547e53e9a9930f3b" "code/train_adapter.py a0df64506cc6f1cc324b0ad097b87cf4" \
         "code/budget_dec7.py d47a47cc5426f024797e85148a68f34f" "code/gridfix_fine.py 872d4922038912396a4d93609af4b001"; do
    set -- $x; [ "$(md5sum < $1 | cut -c1-32)" = $2 ] && ok "$1 $2" || no "$1 is not $2"
done
md5sum -c --quiet code/rv42/PINNED_MD5_rv42.txt && ok "code/rv42 equals its pin list" || no "code/rv42 pin list"
awk -F'\t' 'NR > 2 && $2 ~ /^runs_rv42_in\// {print $4"  "$2}' incoming_rv42/RESTORE_MANIFEST_rv42.tsv > dryrun_rv42/adapters.md5
[ "$(wc -l < dryrun_rv42/adapters.md5)" = 24 ] && md5sum -c --quiet dryrun_rv42/adapters.md5 && ok "24 restored adapter files equal the restore map" || no "restored adapters"
for s in 42 43 44; do
    f=results_rv42_in/rv28/mn/known_real_s${s}__test_known19_mask.json; m=$(awk -F'\t' -v f="$f" 'index($2, f) {print $4}' incoming_rv42/RESTORE_MANIFEST_rv42.tsv | head -1)
    [ -n "$m" ] && [ "$(md5sum < $f | cut -c1-32)" = "$m" ] && ok "rv28 reference s$s" || no "rv28 reference s$s"
    grep -q "^card	a5000" $f.meta && grep -q "^code_md5	96bc1635ae11cada547e53e9a9930f3b" $f.meta && ok "rv28 s$s .meta: A5000 and eval_one_start.py" || no "rv28 s$s .meta"
done
# ---- 2. the builder: a rebuild equals the data; its broken-on-purpose cases ----
$PY -B code/rv42/make_rv42_prompts.py --src data/prompts_rv42_src --out dryrun_rv42/rebuild_$STAMP > dryrun_rv42/log_build.txt 2>&1 \
    && cmp -s dryrun_rv42/rebuild_$STAMP/MD5SUMS data/prompts_rv42/MD5SUMS && ok "the builder rebuilds the same 23 files" || no "builder rebuild"
expect builder_self_test 0 $PY -B code/rv42/make_rv42_prompts.py --src data/prompts_rv42_src --self-test
grep -q "refused as it must (missing true club)" dryrun_rv42/log_builder_self_test.txt && grep -q "refused as it must (shared variant)" dryrun_rv42/log_builder_self_test.txt \
    && ok "builder refuses a missing true club and a shared variant" || no "builder broken-on-purpose cases"
# ---- 3 and 4. the real tokenizers and the real models (their own CPU jobs) ----
$PY - <<'EOF' && ok "tokenizers and real CPU models: every registered condition holds" || no "tokenizer or real-model results"
# the registered conditions, applied to the CPU jobs' measured values (not to their own pass fields)
import json, math, os, sys
d = "dryrun_rv42/cpu"; bad = []; L = lambda f: json.load(open(f"{d}/{f}"))
for t in ("l31b", "l3b", "mn", "ms", "mi", "q7b", "o7b", "mni"):
    f = f"tokcheck_{t}.json"
    if not os.path.exists(f"{d}/{f}"):
        bad.append(f"missing {f}"); continue
    r = L(f)
    if t == "mni":
        b = r["part_b"]
        if any(x["bad_start"] or x["at_or_over_768"] for x in b["files"].values()) or b["merge_system_for_training"] != "1":
            bad.append(f"{f}: Part B prompts or the training setting"); continue
        print(f"tokcheck mni: one start token, all prompts under 768; training tokens merged {b['rv22_training_tokens_3_epochs']['merged']} vs rv22's log 146300")
    else:
        c = r["part_c"]
        if c["prefix_mismatches_total"] != 0 or len(c["start_tokens"]) != 1 or c["memory"]["split"] is None:
            bad.append(f"{f}: prefix {c['prefix_mismatches_total']}, starts {c['start_tokens']}, split {c['memory']['split']}")
        print(f"tokcheck {t}: 0 prefix mismatches; start tokens {c['start_tokens']}; longest prompt {c['longest_prompt']}; split {c['memory']['split']} "
              f"(estimates {c['memory']['splits']} GiB)")
for t in ("l31b", "l3b", "mn", "ms", "mi", "q7b", "o7b"):
    f = f"cpu_{t}.json"
    if not os.path.exists(f"{d}/{f}"):
        bad.append(f"missing {f}"); continue
    r = L(f)
    qs = r["questions"]
    worst_lp = max([x.get("split_vs_one_group_max_abs", 0) for x in qs] + [max(c["cached_vs_plain_lp"], c["cached_vs_one_lp"]) for c in r["checks"]])
    worst_p = max(max(c["cached_vs_plain_prob"], c["cached_vs_one_prob"]) for c in r["checks"])
    finite = all(math.isfinite(x["mass"]) for x in qs)
    if not finite or r["mean_mass_main"] < 0.5 or len(r["checks"]) < 1:
        bad.append(f"{f}: finite {finite}, mass {r['mean_mass_main']:.3f}, checks {len(r['checks'])}")
    print(f"cpu {t} (4-bit, CPU): mean mass main {r['mean_mass_main']:.3f}, fallback {r['mean_mass_fb']:.3f}; path differences (reported, "
          f"not a gate) worst {worst_lp:.4f} lp, {worst_p:.4f} prob; greedy in list {r['greedy_in_list_share']:.2f}; positive control top-1 home {r['pc_top1_home']}")
for t in ("l31b", "l3b", "mn", "mi", "q7b", "o7b"):
    f = f"f32_{t}.json"
    if not os.path.exists(f"{d}/{f}"):
        bad.append(f"missing {f}"); continue
    r = L(f)
    w = max(v for c in r["checks"] for k, v in c.items() if k.startswith("split_vs_")) if r["checks"] else 1.0
    if w > 1e-3:
        bad.append(f"{f}: float32 paths differ by {w:.2e}")
    print(f"f32 {t}: the cached, one-group, one-at-a-time and plain paths agree within {w:.2e} (limit 1e-3)")
r = L("cpu_mni.json")
if not r["pass"] or not all(x["parses_result_and_score"] and x["start_tokens"] == 1 for x in r["rows"]):
    bad.append("cpu_mni.json")
print("results:", "all registered conditions hold" if not bad else bad)
sys.exit(1 if bad else 0)
EOF
# ---- 5. the job with the stand-in, through every task, and its refusals ----
SL=dryrun_rv42/stub_logs
printf 'B b1 mni 42 0:26:00\nB b1 mni 43 0:26:00\nB b1 mni 44 0:26:00\nB b2 mni 42 0:50:00\nB b2 mni 43 0:59:00\nC batch l31b - 0:40:00\nC batch ms - 1:39:00\nC batch mn - 1:10:00 raised-counted\nC batch mi - 0:50:00 raised-counted\nC batch q7b - 0:45:00\nC batch l3b - 0:40:00\n' > $SL/limits_rv42.tsv
job() {  # scenario part task tag seed limit [VAR=VALUE ...]
    local sc=$1 p=$2 t=$3 g=$4 s=$5 tl=$6; shift 6
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 SLURM_JOB_ID=stub$RANDOM STUB=$sc STUB_GPU="NVIDIA RTX A5000" STUB_TL=$tl STUB_MEM=65536 \
        STUB_LOGD=$SL PART=$p TASK=$t TAG=$g EXPECT_GPU=a5000 ${s:+SEED=$s} "$@" bash code/rv42/rv42_job.sbatch
}
expect b_p1_pass 0 job pass B p1 mni "" 0:30:00
grep -c "^REPRODUCE same raw output on 8 of 8" dryrun_rv42/log_b_p1_pass.txt | grep -qx 3 && ok "the anchor reads 8 of 8 for three adapters" || no "anchor lines"
expect b_p1_again_refused 2 job pass B p1 mni "" 0:30:00
expect b_p2_pass 0 job pass B p2 mni "" 0:40:00
grep -q "^LOSSES .*PASS" dryrun_rv42/log_b_p2_pass.txt && ok "losses gate read" || no "losses gate"
for g in l31b l3b mn ms mi q7b o7b; do
    case $g in mn) tl=0:25:00 ;; ms) tl=0:35:00 ;; *) tl=0:20:00 ;; esac
    expect c_pilot_pass_$g 0 job pass C pilot $g "" $tl
done
grep -q "^SAME SCORING PASS" dryrun_rv42/log_c_pilot_pass_mn.txt && grep -q "^BATCHING PASS" dryrun_rv42/log_c_pilot_pass_mn.txt \
    && grep -q "^WORDING PASS" dryrun_rv42/log_c_pilot_pass_mn.txt && grep -q "POOL ENTRY yes" dryrun_rv42/log_c_pilot_pass_mn.txt && ok "Part C pilot gates read" || no "Part C pilot gate lines"
for s in 42 43 44; do expect b_b1_pass_s$s 0 job pass B b1 mni $s 0:26:00; done
grep -q "^SAMEHEAD .* 16 of 16" dryrun_rv42/log_b_b1_pass_s42.txt && ok "batch 1 seed 42 matches the pilot's first 16" || no "samehead"
mkdir -p runs_rv42_stub/pass/mn && cp -r runs_rv42_stub/pass_pilot/mn/v2_s42 runs_rv42_stub/pass/mn/
expect b_b2_pass_s42 0 job pass B b2 mni 42 0:50:00
expect b_b2_pass_s43 0 job pass B b2 mni 43 0:59:00
expect c_batch_pass_l31b 0 job pass C batch l31b - 0:40:00
expect c_batch_raised_counted_mn 0 job pass C batch mn - 1:10:00
expect c_batch_raised_uncounted_mi 2 job pass C batch mi - 0:50:00
expect c_batch_over_limit 2 job pass C batch q7b - 0:46:00
expect c_batch_no_limit_line 2 job pass C batch o7b - 0:40:00
# terminal gates and technical failures
expect b_p1_repro_miss 10 job repro_miss B p1 mni "" 0:30:00
grep -q "^REPRODUCE same raw output on 7 of 8 (anchor_s43" dryrun_rv42/log_b_p1_repro_miss.txt && ok "the failed anchor is seed 43, 7 of 8" || no "repro_miss line"
expect b_p1_noparse 12 job noparse B p1 mni "" 0:30:00
expect b_p2_nanloss 11 job nanloss B p2 mni "" 0:40:00
expect b_p1_crash 1 job crash B p1 mni "" 0:30:00
expect c_pilot_samefail 9 job samefail C pilot l3b "" 0:20:00
expect c_pilot_lowmass 0 job lowmass C pilot l3b "" 0:20:00
grep -q "^WORDING SWITCH" dryrun_rv42/log_c_pilot_lowmass.txt && ok "low mass asks for the wording switch" || no "wording switch line"
expect c_pilot_pcfail 0 job pcfail C pilot l3b "" 0:20:00
grep -q "POOL ENTRY no" dryrun_rv42/log_c_pilot_pcfail.txt && ok "a failed positive control keeps the model out of the pool" || no "pool entry line"
expect c_pilot_crash 1 job crash C pilot q7b "" 0:20:00
# the fallback pilot (fresh read 3, B1): the main pilot asks for the switch, the coordinator writes the line, the fallback pilot runs once
expect c_pilot_lowmain_l3b 0 job lowmain C pilot l3b "" 0:20:00
grep -q "^WORDING SWITCH (l3b, wording main)" dryrun_rv42/log_c_pilot_lowmain_l3b.txt && ok "the main pilot asks for the switch (lowmain)" || no "lowmain switch line"
echo "o7b fallback stand-in: no main pilot" > $SL/wording_rv42.txt
expect c_pilot_fb_without_main_refused 2 job lowmain C pilot o7b "" 0:20:00
grep -q "^RV42 REFUSED: the fallback pilot of o7b repeats the main pilot, which has not run" dryrun_rv42/log_c_pilot_fb_without_main_refused.txt \
    && ok "a fallback pilot without its main pilot is refused for that reason" || no "fallback pilot without main: reason"
echo "l3b fallback stand-in low mass in the main wording" > $SL/wording_rv42.txt
expect c_pilot_fb_l3b 0 job lowmain C pilot l3b "" 0:20:00
FBD=results_rv42_stub/lowmain_pilot/c/l3b
grep -q "^WORDING PASS (l3b, wording fb)" dryrun_rv42/log_c_pilot_fb_l3b.txt && [ -e $FBD/.done_C_pilot_l3b_-_fb ] && [ -e $FBD/.done_C_pilot_l3b_- ] \
    && [ -s $FBD/probe_pilot.log ] && [ -s $FBD/probe_pilot_fb.log ] && [ -s $FBD/plan_pilot_fb.json ] && [ -s $FBD/l3b__score_c_19_A_fb.json ] \
    && [ -s $FBD/l3b__score_c_19_A_main.json ] && grep -q "wording main" $FBD/l3b__score_c_19_A_main.json.meta && grep -q "wording fb" $FBD/l3b__score_c_19_A_fb.json.meta \
    && [ -s $FBD.MD5_OUTPUTS_pilot_-_fb ] && [ -s $FBD.MD5_OUTPUTS_pilot_- ] && grep -q "^exists .*l3b__score_c_pc.json" dryrun_rv42/log_c_pilot_fb_l3b.txt \
    && ok "the fallback pilot passes the mass rule, writes its own files and marker, keeps the main pilot's files and .meta, reuses the control" \
    || no "fallback pilot files"
expect c_pilot_fb_again_refused 2 job lowmain C pilot l3b "" 0:20:00
grep -q "^RV42 REFUSED: this task already finished (.*_fb)" dryrun_rv42/log_c_pilot_fb_again_refused.txt && ok "a second fallback pilot is refused" || no "second fallback pilot: reason"
expect c_batch_fb_l3b 0 job lowmain C batch l3b - 0:40:00
grep -q '_fb.jsonl' results_rv42_stub/lowmain/c/l3b/plan_batch.json && ! grep -q '_main.jsonl' results_rv42_stub/lowmain/c/l3b/plan_batch.json \
    && ok "the batch runs in the fallback wording after the fallback pilot" || no "fallback batch plan"
echo "l31b fallback stand-in: no fallback pilot" > $SL/wording_rv42.txt
expect c_batch_fb_without_fbpilot_refused 2 job pass C batch l31b - 0:40:00
grep -q "^RV42 REFUSED: a batch in the fallback wording needs the fallback pilot of l31b first" dryrun_rv42/log_c_batch_fb_without_fbpilot_refused.txt \
    && ok "a fallback batch without the fallback pilot is refused for that reason" || no "fallback batch without pilot: reason"
: > $SL/wording_rv42.txt
# the registered switches: wording, split, plain path
echo "ms fallback stand-in low mass" > $SL/wording_rv42.txt; echo "ms 8" > $SL/split_rv42.txt; echo "ms plain stand-in same-scoring failure" > $SL/plain_rv42.txt
expect c_pilot_fb_ms 0 job pass C pilot ms "" 0:35:00
expect c_batch_switches_ms 0 job pass C batch ms - 1:39:00
grep -q "settings: .* wording fb split 8 path plain" dryrun_rv42/log_c_batch_switches_ms.txt && grep -q '_fb.jsonl' results_rv42_stub/pass/c/ms/plan_batch.json \
    && ok "fallback wording, larger split and plain path are applied" || no "switches"
: > $SL/wording_rv42.txt; : > $SL/plain_rv42.txt; echo "ms 1" > $SL/split_rv42.txt
expect c_split_smaller_refused 2 job fresh C pilot ms "" 0:35:00
grep -q "^RV42 REFUSED: .*split_rv42.txt: split 1 for ms" dryrun_rv42/log_c_split_smaller_refused.txt && ok "the smaller split is what is refused (fresh read 3)" || no "smaller split: reason"
: > $SL/split_rv42.txt; echo "ms fallback" > $SL/wording_rv42.txt
expect c_wording_malformed_refused 2 job fresh C pilot mi "" 0:20:00
grep -q "^RV42 REFUSED: .*wording_rv42.txt holds a malformed line" dryrun_rv42/log_c_wording_malformed_refused.txt && ok "the malformed wording line is what is refused (fresh read 3)" || no "malformed wording: reason"
rm -f $SL/wording_rv42.txt $SL/split_rv42.txt $SL/plain_rv42.txt 2>/dev/null || true
# refusals
expect refuse_existing_output 2 job pass C pilot l31b "" 0:20:00
expect refuse_md5 2 job pass B p1 mni "" 0:30:00 STUB_BREAK=md5
mkdir -p dryrun_rv42/baddata && cp -r data/prompts_rv42/. dryrun_rv42/baddata/ && echo '{}' >> dryrun_rv42/baddata/c/c_19_A_main.jsonl
expect refuse_data 2 job pass B p1 mni "" 0:30:00 STUB_BREAK=data STUB_BAD_DATA=dryrun_rv42/baddata
expect refuse_model 2 job pass C pilot q7b "" 0:20:00 STUB_BREAK=model
expect refuse_adapter 2 job fresh B p1 mni "" 0:30:00 STUB_BREAK=adapter
touch dryrun_rv42/fake_token
expect refuse_token 2 job fresh B p1 mni "" 0:30:00 STUB_TOKEN_FILE=$W/dryrun_rv42/fake_token
expect refuse_card 2 env -i PATH=/usr/bin:/bin HOME=$HOME STUB=fresh STUB_GPU="NVIDIA RTX A6000" STUB_TL=0:30:00 STUB_MEM=65536 STUB_LOGD=$SL \
    PART=B TASK=p1 TAG=mni EXPECT_GPU=a5000 bash code/rv42/rv42_job.sbatch
expect refuse_time 2 job fresh B p1 mni "" 0:31:00
expect refuse_env 2 job fresh B p1 mni "" 0:30:00 MERGE_SYSTEM=1
expect refuse_seed 2 job fresh B b1 mni 45 0:26:00
expect refuse_part 2 job fresh B batch mni "" 0:26:00
echo "C batch l3b -" > $SL/cut_rv42.txt
expect refuse_cut 2 job fresh C batch l3b - 0:40:00
rm -f $SL/cut_rv42.txt
# ---- 5b. the submit script, printing only (DRY=1), against a stand-in logs folder ----
SUB=dryrun_rv42/submit_logs; mkdir -p $SUB; echo "stand-in stamp" > $SUB/stamped_rv42.txt
expect submit_pilot_dry 0 env DRY=1 SUBMIT_LOGS=$SUB bash code/rv42/submit_rv42.sh pilot
[ "$(grep -c '^DRY: sbatch' dryrun_rv42/log_submit_pilot_dry.txt)" = 9 ] && grep -q -- "-t 0:35:00 --export=NONE,PART=C,TASK=pilot,TAG=ms" dryrun_rv42/log_submit_pilot_dry.txt \
    && ok "the pilot stage submits 9 jobs at the registered limits" || no "submit pilot"
expect submit_b1_refused 2 env DRY=1 SUBMIT_LOGS=$SUB bash code/rv42/submit_rv42.sh b1
expect submit_real_logs_refused 2 env SUBMIT_LOGS=$SUB bash code/rv42/submit_rv42.sh pilot
# stage c (fresh read 3, B1 and M3): which models enter, from stand-in pilot logs
SUBC=dryrun_rv42/submit_logs_c; mkdir -p $SUBC; echo "stand-in stamp" > $SUBC/stamped_rv42.txt; echo c > $SUBC/released_rv42.txt
printf '1\tpilot\ta\tb\tc\n2\tpilotfb\ta\tb\tc\n' > $SUBC/backups_rv42.tsv
for g in l31b l3b mn ms mi q7b o7b; do echo "C batch $g - 0:40:00"; done > $SUBC/limits_rv42.tsv
printf 'l3b fallback stand-in\nq7b fallback stand-in\n' > $SUBC/wording_rv42.txt; echo "mn plain stand-in" > $SUBC/plain_rv42.txt
D="RV42 DONE 2026-12-09 01:00:00 EST"; X="RV42 FAILED: terminal gate (same scoring or batching), exit 9; every output, the tables and the output md5s are written"
printf 'WORDING PASS (l31b, wording main)\n%s PART C TASK pilot TAG l31b SEED -: PASS\n' "$D" > $SUBC/pr-rv42-cpilot-l31b-1.out
printf 'WORDING SWITCH (l3b, wording main): x\n%s PART C TASK pilot TAG l3b SEED -: PASS\n' "$D" > $SUBC/pr-rv42-cpilot-l3b-2.out
printf 'WORDING PASS (l3b, wording fb)\n%s PART C TASK pilot TAG l3b SEED -: PASS\n' "$D" > $SUBC/pr-rv42-cpilotfb-l3b-3.out
printf 'WORDING PASS (mn, wording main)\n%s\n' "$X" > $SUBC/pr-rv42-cpilot-mn-4.out
printf 'WORDING SWITCH (ms, wording main): x\n%s PART C TASK pilot TAG ms SEED -: PASS\n' "$D" > $SUBC/pr-rv42-cpilot-ms-5.out
printf 'WORDING PASS (mi, wording main)\n%s\n' "$X" > $SUBC/pr-rv42-cpilot-mi-6.out
printf 'WORDING SWITCH (q7b, wording main): x\n%s PART C TASK pilot TAG q7b SEED -: PASS\n' "$D" > $SUBC/pr-rv42-cpilot-q7b-7.out
printf 'WORDING SWITCH (q7b, wording fb): x\n%s PART C TASK pilot TAG q7b SEED -: PASS\n' "$D" > $SUBC/pr-rv42-cpilotfb-q7b-8.out
expect submit_c_dry 0 env DRY=1 SUBMIT_LOGS=$SUBC bash code/rv42/submit_rv42.sh c
LC=dryrun_rv42/log_submit_c_dry.txt
[ "$(grep -c '^DRY: sbatch' $LC)" = 3 ] && grep -q -- "-J pr-rv42-cbatch-l31b " $LC && grep -q -- "-J pr-rv42-cbatch-l3b " $LC && grep -q -- "-J pr-rv42-cbatch-mn " $LC \
    && grep -q "^C mn: the registered plain fallback" $LC && grep -q "^C ms: the main pilot asks for the fallback wording" $LC \
    && grep -q "^C mi: no main pilot PASS line" $LC && grep -q "^C q7b: the fallback pilot is below the mass bar too" $LC && grep -q "^C o7b: no main pilot log" $LC \
    && ok "stage c submits l31b (main), l3b (fallback) and mn (plain fallback) only, each refusal for its reason" || no "stage c selection"
# stage cfb
SUBF=dryrun_rv42/submit_logs_cfb; mkdir -p $SUBF; echo "stand-in stamp" > $SUBF/stamped_rv42.txt
printf 'o7b fallback stand-in\nmi fallback stand-in\n' > $SUBF/wording_rv42.txt
printf 'WORDING SWITCH (o7b, wording main): x\n' > $SUBF/pr-rv42-cpilot-o7b-1.out; printf 'WORDING PASS (mi, wording main)\n' > $SUBF/pr-rv42-cpilot-mi-2.out
expect submit_cfb_dry 0 env DRY=1 SUBMIT_LOGS=$SUBF bash code/rv42/submit_rv42.sh cfb o7b
[ "$(grep -c '^DRY: sbatch' dryrun_rv42/log_submit_cfb_dry.txt)" = 1 ] && grep -q -- "-J pr-rv42-cpilotfb-o7b -p compsci-gpu --gres=gpu:a5000:1 -t 0:20:00 --export=NONE,PART=C,TASK=pilot,TAG=o7b,EXPECT_GPU=a5000" dryrun_rv42/log_submit_cfb_dry.txt \
    && ok "stage cfb submits one fallback pilot at the pilot's limit" || no "stage cfb"
expect submit_cfb_no_switch_refused 2 env DRY=1 SUBMIT_LOGS=$SUBF bash code/rv42/submit_rv42.sh cfb mi
expect submit_cfb_twice_refused 2 env DRY=1 SUBMIT_LOGS=$SUBC bash code/rv42/submit_rv42.sh cfb l3b
expect submit_cfb_no_line_refused 2 env DRY=1 SUBMIT_LOGS=$SUBC bash code/rv42/submit_rv42.sh cfb l31b
# stage b1 and the anchor rule (fresh read 3, M2)
SUBB=dryrun_rv42/submit_logs_b1; mkdir -p $SUBB; echo "stand-in stamp" > $SUBB/stamped_rv42.txt; echo b1 > $SUBB/released_rv42.txt
printf '1\tpilot\ta\tb\tc\n' > $SUBB/backups_rv42.tsv; for s in 42 43 44; do echo "B b1 mni $s 0:26:00"; done > $SUBB/limits_rv42.tsv
printf 'REPRODUCE same raw output on 8 of 8 (anchor_s42__test_known19_mask.json against r)\nREPRODUCE same raw output on 7 of 8 (anchor_s43__test_known19_mask.json against r)\nREPRODUCE same raw output on 8 of 8 (anchor_s44__test_known19_mask.json against r)\nRV42 FAILED: terminal gate (reproduction s43), exit 10; every output, the tables and the output md5s are written\n' > $SUBB/pr-rv42-bp1-1.out
expect submit_b1_anchor_failed_dry 0 env DRY=1 SUBMIT_LOGS=$SUBB bash code/rv42/submit_rv42.sh b1
[ "$(grep -c '^DRY: sbatch' dryrun_rv42/log_submit_b1_anchor_failed_dry.txt)" = 2 ] && ! grep -q -- "-J pr-rv42-bb1-s43 " dryrun_rv42/log_submit_b1_anchor_failed_dry.txt \
    && grep -q "^B b1 s43: its anchor failed and no pinned retry passed" dryrun_rv42/log_submit_b1_anchor_failed_dry.txt \
    && ok "stage b1 leaves out an adapter whose anchor failed with no passing retry" || no "b1 anchor rule"
printf '%s PART B TASK anchor TAG mni SEED 43: PASS\n' "$D" > $SUBB/pr-rv42-banchor-s43-2.out
expect submit_b1_anchor_retry_dry 0 env DRY=1 SUBMIT_LOGS=$SUBB bash code/rv42/submit_rv42.sh b1
[ "$(grep -c '^DRY: sbatch' dryrun_rv42/log_submit_b1_anchor_retry_dry.txt)" = 3 ] && ok "stage b1 takes the adapter back after a passing pinned retry" || no "b1 after retry"
# ---- 6. the guard ----
expect guard_self_test 0 $PY -B code/rv42/budget_rv42.py --self-test
# ---- summary ----
echo "RV42 DRY RUN: $P passed, $F failed ($(TZ=America/New_York date))"
[ $F = 0 ]
