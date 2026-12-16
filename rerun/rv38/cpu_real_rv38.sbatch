#!/bin/bash
#SBATCH --partition=compsci
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv38/%x-%A_%a.out
# Round rv38, free dry run steps 2 and 3 (notes/predictions_rv38_answerform.md): CPU only, no GPU, so the guard counts it zero.
#   MODE=tok   tokcheck_rv38.py: the real tokenizer and template of TAG, TRL's own training text through train_adapter.py
#   MODE=real  cpu_real_rv38.py: the real model of TAG on the CPU (float32; NF4 tried for rv32's adapters), with trained adapters
# Submit: sbatch --export=NONE,MODE=..,TAG=.. -J pr-rv38stub-<mode>-<tag> -c C --mem M -t hh:mm:ss cpu_real_rv38.sbatch
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
die() { echo "RV38 CPU REFUSED: $*"; exit 2; }
for v in MODE TAG; do [ -n "${!v:-}" ] || die "$v must be given"; done
for v in BASE_MODEL COMPUTE_DTYPE MERGE_SYSTEM ATTN GRID_LEAD HF_TOKEN; do [ -z "${!v+x}" ] || die "$v is set in the job's environment"; done
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || die "a GPU was given to a CPU-only check"
cd $W || die "no workspace"
case $TAG in
  l3i) HFID=meta-llama/Meta-Llama-3-8B-Instruct; SET="" ;;
  mn)  HFID=mistralai/Mistral-Nemo-Instruct-2407; SET="MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16" ;;
  q7i) HFID=Qwen/Qwen2.5-7B-Instruct; SET="" ;;
  o7i) HFID=allenai/OLMo-2-1124-7B-Instruct; SET="COMPUTE_DTYPE=bfloat16" ;;
  *) die "TAG $TAG" ;;
esac
OUT=$W/dryrun_rv38/cpu; mkdir -p $OUT $W/dryrun_rv38/tmp
echo "$(hostname) MODE $MODE TAG $TAG $HFID $SET cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?} start $(date)"
run() { env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 TMPDIR=$W/dryrun_rv38/tmp HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=$W/dryrun_rv38/tmp/hfds SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8} \
        OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} BASE_MODEL=$HFID $SET "$@"; }
case $MODE in
  tok)  run venv/bin/python -B code/rv38/tokcheck_rv38.py --tag $TAG --pd32 data/prompts_rv32 --pd38 data/prompts_rv38 --code code \
            --out $OUT/tokcheck_$TAG.json ;;
  real) run venv/bin/python -B code/rv38/cpu_real_rv38.py --tag $TAG --pd32 data/prompts_rv32 --w $W --out $OUT/cpu_real_$TAG.json \
            --nf4-seconds ${NF4_SECONDS:-2400} ;;
  *) die "MODE $MODE" ;;
esac
rc=$?
echo "RV38 CPU $MODE $TAG exit $rc end $(date)"
exit $rc
