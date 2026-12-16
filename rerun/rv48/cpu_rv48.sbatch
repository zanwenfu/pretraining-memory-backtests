#!/bin/bash
#SBATCH --partition=compsci
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv48/%x-%j.out
# Round rv48, the free checks that need the cluster (notes/predictions_rv48_skill_2000.md, Free dry run): CPU only, no GPU, so the
# guard counts it zero (name pr-rv48stub-*). A copy of rerun/rv46/cpu_rv46.sbatch (md5 53a26bc14f1260133eae099aa26878c9) with only
# rv48's two modes (rv46's test files, pilot set and models did not change and passed rv46's cluster checks on Dec 14):
#   MODE=build  the binding check: the copied rv48 data against MD5SUMS, and identity_rv48.py (plain Python) against the Nov 24
#               archive's own copy of round 13's pool (R13=its path), round 7's 192 rows and rv38's and rv46's files on the cluster
#   MODE=tok    tokcheck_rv48.py: the real tokenizer and template of TAG (mn or q7i) on the new training file and the swap files, and
#               TRL's own training text through train_adapter.py (the one CPU check of what changed)
# Submit: sbatch --export=NONE,MODE=..,TAG=..[,R13=..] -J pr-rv48stub-<mode>-<tag> -c C --mem M -t hh:mm:ss code/rv48/cpu_rv48.sbatch
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
die() { echo "RV48 CPU REFUSED: $*"; exit 2; }
for v in MODE TAG; do eval "x=\${$v:-}"; [ -n "$x" ] || die "$v must be given"; done
for v in BASE_MODEL COMPUTE_DTYPE MERGE_SYSTEM ATTN GRID_LEAD HF_TOKEN; do eval "x=\${$v+set}"; [ -z "$x" ] || die "$v is set in the job's environment"; done
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || die "a GPU was given to a CPU-only check"
cd $W || die "no workspace"
case $TAG in
  mn)  HFID=mistralai/Mistral-Nemo-Instruct-2407; SET="MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16" ;;
  q7i) HFID=Qwen/Qwen2.5-7B-Instruct; SET="" ;;
  none) HFID=none; SET="" ;;
  *) die "TAG $TAG" ;;
esac
OUT=$W/dryrun_rv48/cpu; mkdir -p $OUT $W/dryrun_rv48/tmp
echo "$(hostname) MODE $MODE TAG $TAG $HFID $SET cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?} start $(date)"
run() { env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 TMPDIR=$W/dryrun_rv48/tmp HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=$W/dryrun_rv48/tmp/hfds SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8} \
        OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} BASE_MODEL=$HFID $SET "$@"; }
case $MODE in
  build)
    [ -n "${R13:-}" ] && [ -f "$R13" ] || die "MODE=build needs R13 (the Nov 24 archive's copy of round 13's train_big_known_real.jsonl)"
    (cd data/prompts_rv48 && md5sum -c --quiet MD5SUMS) || die "a copied rv48 data file differs from data/prompts_rv48/MD5SUMS"
    run anvenv/bin/python -B code/rv48/identity_rv48.py --pd48 data/prompts_rv48 --pd46 data/prompts_rv46 --rv38-data data/prompts_rv38 \
        --r13d "$R13" --r7f2 data/prompts_r7f2/train_known_real.jsonl --self-test || die "the identity check failed"
    echo "BUILD ON THE CLUSTER: the rv48 data equal their sources plus the one line (the archive's round-13 pool)" ;;
  tok)  run venv/bin/python -B code/rv48/tokcheck_rv48.py --tag $TAG --pd48 data/prompts_rv48 --pd46 data/prompts_rv46 --code code \
            --out $OUT/tokcheck_$TAG.json ;;
  *) die "MODE $MODE" ;;
esac
rc=$?
echo "RV48 CPU $MODE $TAG exit $rc end $(date)"
exit $rc
