#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv43/%x-%j.out
# Round rv43, free dry run items 4 and 5 (notes/predictions_rv43_names_hidden_repeat.md): CPU only, no GPU, so the guard counts it zero.
# A copy of rerun/rv42/cpu_check_rv42.sbatch; changed: this round's six models, two modes and folders.
#   MODE=tok  TAG=<l3i|mn|q7i|q14i|q3|o7i>   cpu_check_rv43.py --mode tok: the real tokenizer on every prompt of the round (no weights)
#   MODE=real TAG=<l3i|mn|q7i|q14i|q3|o7i>   cpu_check_rv43.py --mode real: the real model + its seed-42 adapter on the CPU, out-of-set rows
# Resources, written in advance: tok -c 4 --mem 16G -t 00:30:00; real -c 16 --mem 64G -t 02:00:00 (l3i, q7i, q3, o7i), --mem 96G
# -t 03:00:00 (mn, q14i). A real job that times out is rerun once with the same limits (recorded before the stamp).
# Submit: sbatch --export=NONE,MODE=..,TAG=.. -J pr-rv43stub-<mode>-<tag> -c C --mem M -t hh:mm:ss code/rv43/cpu_check_rv43.sbatch
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
die() { echo "RV43 CPU REFUSED: $*"; exit 2; }
for v in MODE TAG; do [ -n "${!v:-}" ] || die "$v must be given"; done
for v in BASE_MODEL COMPUTE_DTYPE MERGE_SYSTEM ATTN ENABLE_THINKING HF_TOKEN HUGGING_FACE_HUB_TOKEN; do [ -z "${!v+x}" ] || die "$v is set in the job's environment"; done
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token" "$W/hf-cache/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || die "a GPU was given to a CPU-only check"
cd $W || die "no workspace"
case $TAG in
    l3i) M=meta-llama--Meta-Llama-3-8B-Instruct; A=runs_r8h1/l3i/known_real_s42 ;;
    mn)  M=mistralai--Mistral-Nemo-Instruct-2407; A=runs_rv42_in/mn/known_real_s42 ;;
    q7i) M=Qwen--Qwen2.5-7B-Instruct; A=runs_r8h1/q7i/known_real_s42 ;;
    q14i) M=Qwen--Qwen2.5-14B-Instruct; A=runs_r8h1/q14i/known_real_s42 ;;
    q3)  M=Qwen--Qwen3-8B; A=runs_r8h1/q3/known_real_s42 ;;
    o7i) M=allenai--OLMo-2-1124-7B-Instruct; A=runs_r22/o7i/known_real_s42 ;;
    *) die "TAG $TAG" ;;
esac
[ -d hf-cache/models--$M/snapshots ] || die "$M is not in hf-cache"
OUT=$W/dryrun_rv43/cpu; mkdir -p $OUT $W/dryrun_rv43/tmp
echo "$(hostname) MODE $MODE TAG $TAG $M $(ls hf-cache/models--$M/snapshots) cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?} start $(TZ=America/New_York date)"
run() { env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 TMPDIR=$W/dryrun_rv43/tmp HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} PYTHONPATH=$W/code/rv43 "$@"; }
case $MODE in
  tok)  run venv/bin/python -B code/rv43/cpu_check_rv43.py --tag $TAG --code code --mode tok --plans code/rv43/plans --out $OUT/tok_$TAG.json ;;
  real) run venv/bin/python -B code/rv43/cpu_check_rv43.py --tag $TAG --code code --mode real --adapter $A --rows data/prompts_rv43/cpu/cpu_rows.jsonl \
            --out $OUT/real_$TAG.json ;;
  *) die "MODE $MODE" ;;
esac
rc=$?
echo "RV43 CPU $MODE $TAG exit $rc end $(TZ=America/New_York date)"
exit $rc
