#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv42/%x-%j.out
# Round rv42, free dry run items 3 and 4 (notes/predictions_rv42_names_hidden.md): CPU only, no GPU, so the guard counts it zero.
#   MODE=tok  TAG=<l31b|l3b|mn|ms|mi|q7b|o7b|mni>  tokcheck_rv42.py: the real tokenizer (no weights)
#   MODE=real TAG=<l31b|l3b|mn|ms|mi|q7b|o7b>      cpu_check_rv42.py, Part C: the real base model on the CPU, out-of-set rows
#   MODE=real TAG=mni                               cpu_check_rv42.py, Part B: Mistral-Nemo-Instruct + the seed-42 version-1 adapter
#   MODE=f32  TAG=<l31b|l3b|mn|mi|q7b|o7b>          cpu_check_rv42.py --paths-f32: the scoring paths on an unquantized float32 load
#             (-c 16 --mem 64G -t 01:30:00; mn --mem 96G; Mistral-Small shares Mistral-Nemo's and Mistral-7B's code path)
# Resources, written in advance (review M3b): tok -c 4 --mem 16G -t 00:30:00; real -c 16 --mem 64G -t 02:00:00 for the 7-8B models
# and mni, 02:30:00 for mn, 03:30:00 for ms. A real job that times out is rerun once with PLAIN_N=1 (recorded before the stamp).
# Submit: sbatch --export=NONE,MODE=..,TAG=..[,PLAIN_N=1] -J pr-rv42stub-<mode>-<tag> -c C --mem M -t hh:mm:ss cpu_check_rv42.sbatch
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
die() { echo "RV42 CPU REFUSED: $*"; exit 2; }
for v in MODE TAG; do [ -n "${!v:-}" ] || die "$v must be given"; done
for v in BASE_MODEL COMPUTE_DTYPE MERGE_SYSTEM ATTN HF_TOKEN HUGGING_FACE_HUB_TOKEN; do [ -z "${!v+x}" ] || die "$v is set in the job's environment"; done
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token" "$W/hf-cache/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || die "a GPU was given to a CPU-only check"
cd $W || die "no workspace"
source code/rv42/models_rv42.sh
model_of $TAG || die "$TAG is not cached at its pinned revision"
OUT=$W/dryrun_rv42/cpu; mkdir -p $OUT $W/dryrun_rv42/tmp
echo "$(hostname) MODE $MODE TAG $TAG $HFID@$REV split $SPLIT cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?} start $(TZ=America/New_York date)"
run() { env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 TMPDIR=$W/dryrun_rv42/tmp HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} PYTHONPATH=$W/code/rv42 "$@"; }
case $MODE in
  tok)  run venv/bin/python -B code/rv42/tokcheck_rv42.py --tag $TAG --model $MDIR --data data/prompts_rv42 --code code --out $OUT/tokcheck_$TAG.json ;;
  real) if [ $TAG = mni ]; then
            run venv/bin/python -B code/rv42/cpu_check_rv42.py --tag mni --model $MDIR --adapter runs_rv42_in/mn/known_real_s42 \
                --data data/prompts_rv42 --code code --out $OUT/cpu_mni.json
        else
            run venv/bin/python -B code/rv42/cpu_check_rv42.py --tag $TAG --model $MDIR --data data/prompts_rv42 --split $SPLIT \
                --plain-n ${PLAIN_N:-2} --out $OUT/cpu_$TAG.json
        fi ;;
  f32)  run venv/bin/python -B code/rv42/cpu_check_rv42.py --tag $TAG --model $MDIR --data data/prompts_rv42 --split $SPLIT \
            --plain-n ${PLAIN_N:-2} --paths-f32 --out $OUT/f32_$TAG.json ;;
  *) die "MODE $MODE" ;;
esac
rc=$?
echo "RV42 CPU $MODE $TAG exit $rc end $(TZ=America/New_York date)"
exit $rc
