#!/bin/bash
#SBATCH --partition=compsci
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv46/%x-%j.out
# Round rv46, free dry run steps 1-3 that need the cluster (notes/predictions_rv46_skill_forecaster.md, Free dry run): CPU only, no
# GPU, so the guard counts it zero (name pr-rv46stub-*). A copy of rerun/rv38/cpu_real_rv38.sbatch (md5 5c991626a47ceae553c19f3e55c16303)
# with rv46's scripts, folders and modes:
#   MODE=build  the pilot build again on the cluster (the Nov 24 archive's prompts as the root, every saved test checked, the held-out
#               check over every round's files), equal to the laptop's; the copied data against MD5SUMS; the identity check
#   MODE=answers the answer code of TAG on the CPU, 2 rows, rv38's SR seed-42 adapter (the answer path; recorded only)
#   MODE=tok    tokcheck_rv46.py: the real tokenizer and template of TAG, TRL's own training text through train_adapter.py
#   MODE=real   cpu_real_rv46.py: the real model of TAG on the CPU (float32), with rv38's SR seed-42 adapter
# Submit: sbatch --export=NONE,MODE=..,TAG=..[,ROOT=..][,PARTS=B] -J pr-rv46stub-<mode>-<tag> -c C --mem M -t hh:mm:ss cpu_rv46.sbatch
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
die() { echo "RV46 CPU REFUSED: $*"; exit 2; }
for v in MODE TAG; do eval "x=\${$v:-}"; [ -n "$x" ] || die "$v must be given"; done
for v in BASE_MODEL COMPUTE_DTYPE MERGE_SYSTEM ATTN GRID_LEAD HF_TOKEN; do eval "x=\${$v+set}"; [ -z "$x" ] || die "$v is set in the job's environment"; done
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || die "a GPU was given to a CPU-only check"
cd $W || die "no workspace"
case $TAG in
  l3i) HFID=meta-llama/Meta-Llama-3-8B-Instruct; SET="" ;;
  mn)  HFID=mistralai/Mistral-Nemo-Instruct-2407; SET="MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16" ;;
  q7i) HFID=Qwen/Qwen2.5-7B-Instruct; SET="" ;;
  o7i) HFID=allenai/OLMo-2-1124-7B-Instruct; SET="COMPUTE_DTYPE=bfloat16" ;;
  none) HFID=none; SET="" ;;
  *) die "TAG $TAG" ;;
esac
OUT=$W/dryrun_rv46/cpu; mkdir -p $OUT $W/dryrun_rv46/tmp
echo "$(hostname) MODE $MODE TAG $TAG $HFID $SET cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?} start $(date)"
run() { env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 TMPDIR=$W/dryrun_rv46/tmp HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=$W/dryrun_rv46/tmp/hfds SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8} \
        OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} BASE_MODEL=$HFID $SET "$@"; }
case $MODE in
  build)
    # Draft 2: no cluster Python has numpy, scipy and pandas together (coordinator's check, Dec 13: venv lacks scipy, anvenv lacks
    # pandas), so the Dixon-Coles build stays the laptop's (pinned; its environment in the run log). The cluster runs what binds: the
    # pilot builder with every saved test and every round's files (plain Python), the copied data checked against MD5SUMS, and the
    # independent identity check (plain Python).
    [ -n "${ROOT:-}" ] || die "MODE=build needs ROOT (the folder holding the Nov 24 archive's data/prompts_*)"
    B=$W/dryrun_rv46/build_$(date +%Y%m%d_%H%M%S); mkdir -p $B
    # draft 3: the binding inputs. ROOT holds the Nov 24 archive's data/prompts_* (every November round). The football rounds after it
    # live in $W/data: every football folder there is read, superseded copies included (a match written into any football file counts
    # as used; reading more can only refuse); November folders copied into $W/data are read too. Not read: the finance rounds (rv40 and
    # its two old copies, rv45, rv47: no football fixtures) and this round's own prompts_rv46 (the builder refuses it).
    EXTRA="data/prompts_rv37 data/prompts_rv37_superseded_20261207_090022 data/prompts_rv37_superseded_wording_W_dec7 data/prompts_rv38
           data/prompts_rv42 data/prompts_rv42_src data/prompts_rv43 data/prompts_rv44 data/prompts_r11s data/prompts_r19 data/prompts_r7f2
           data/prompts_r8h1 data/prompts_rv30 data/prompts_rv32"
    for d in $EXTRA; do [ -d $d ] || die "$d is not a folder"; done
    run anvenv/bin/python -B code/rv46/make_rv46_pilot_prompts.py --root $ROOT --fixtures incoming_rv46/fixtures --out $B/pilot_rv46 \
        --extra $EXTRA || die "the pilot builder refused"
    cat $B/pilot_rv46/manifest.json | head -c 4000; echo
    for f in pilot24.jsonl pilot26.jsonl; do
        [ "$(md5sum < $B/pilot_rv46/$f | cut -c1-32)" = "$(md5sum < data/pilot_rv46/$f | cut -c1-32)" ] || die "$f differs from the laptop's build"
    done
    (cd data/prompts_rv46 && md5sum -c --quiet MD5SUMS) || die "a copied data file differs from data/prompts_rv46/MD5SUMS"
    run anvenv/bin/python -B code/rv46/identity_rv46.py --pd46 data/prompts_rv46 --pd38 data/prompts_rv38 --pd32 data/prompts_rv32 \
        --pilot data/pilot_rv46 || die "the identity check failed"
    echo "BUILD ON THE CLUSTER: the pilot files equal the laptop's; the copied data check" ;;
  answers)
    # Draft 2 (second review, cluster check 3): the answer codes on the CPU with rv38's SR seed-42 adapter of TAG, 2 rows of
    # head40_test_all25_dc, MAX_NEW 24; no crash, and what they write is recorded (not counted, not gated)
    # draft 3: the pinned answer code has no CPU path (.to("cuda")); answers_cpu_rv46.py runs it unchanged with "cuda" mapped to the CPU
    case $TAG in l3i|mn) C=code/rv17/eval_one_start.py ;; *) C=code/eval_adapter.py ;; esac
    O=$OUT/answers_$TAG.json; P2=$OUT/two_rows_head40_test_all25_dc.jsonl; head -2 data/prompts_rv46/head40_test_all25_dc.jsonl > $P2; rm -f $O.part
    run MAX_NEW=24 venv/bin/python -B code/rv46/answers_cpu_rv46.py $C --mode qlora --adapter runs_rv38/$TAG/SR_s42 --prompts $P2 --out $O.part \
        || die "the answer code failed on the CPU"
    anvenv/bin/python -B code/rv46/read_rv46.py answers $O.part $P2 || die "the answers do not check"
    mv $O.part $O
    anvenv/bin/python -B -c "
import json, sys
sys.path.insert(0, 'code/rv46')
from rv38_forms import parse
a = json.load(open('$O'))
print('ANSWERS ON THE CPU:', len(a), 'answers;', sum(parse('SR', x['raw_output'], {'metadata': {}}) is not None for x in a), 'well formed (recorded, not gated)')
for x in a: print(repr(x['raw_output'][:120]))" ;;
  tok)  run venv/bin/python -B code/rv46/tokcheck_rv46.py --tag $TAG --pd46 data/prompts_rv46 --pd32 data/prompts_rv32 --code code \
            --out $OUT/tokcheck_$TAG.json ;;
  real) run venv/bin/python -B code/rv46/cpu_real_rv46.py --tag $TAG --pd46 data/prompts_rv46 --pd32 data/prompts_rv32 --w $W \
            --out $OUT/cpu_real_${TAG}${PARTS:+_$PARTS}.json --parts ${PARTS:-A,B} ;;
  *) die "MODE $MODE" ;;
esac
rc=$?
echo "RV46 CPU $MODE $TAG exit $rc end $(date)"
exit $rc
