#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv44/%x-%j.out
# Round rv44, free dry run items 3 and 4 (notes/predictions_rv44_reidentify.md): CPU only, no GPU, so the guard counts it zero.
#   MODE=tok  TAG=<l31b|l3b|mn|q7b|o7b>  rv42's tokcheck_rv42.py (unchanged) on rv44's questions, and tokfirst_rv44.py: real tokenizers
#   MODE=real TAG=<l31b|l3b|mn|q7b|o7b>  rv42's cpu_check_rv42.py (unchanged), Part C path, on rv44's out-of-set x_ questions, the plain
#                                        check on 1 question (PLAIN_N)
# Resources, written in advance: tok -c 4 --mem 16G -t 00:30:00; real -c 16 --mem 64G -t 03:00:00 (7-8B), 04:00:00 (mn).
# Submit: sbatch --export=NONE,MODE=..,TAG=.. -J pr-rv44stub-<mode>-<tag> -c C --mem M -t hh:mm:ss code/rv44/cpu_check_rv44.sbatch
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7
die() { echo "RV44 CPU REFUSED: $*"; exit 2; }
for v in MODE TAG; do [ -n "${!v:-}" ] || die "$v must be given"; done
for v in BASE_MODEL COMPUTE_DTYPE ATTN HF_TOKEN HUGGING_FACE_HUB_TOKEN; do [ -z "${!v+x}" ] || die "$v is set in the job's environment"; done
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token" "$W/hf-cache/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || die "a GPU was given to a CPU-only check"
cd $W || die "no workspace"
source code/rv44/models_rv44.sh
model_of44 $TAG || die "$TAG is not cached at its pinned revision"
OUT=$W/dryrun_rv44/cpu; mkdir -p $OUT $W/dryrun_rv44/tmp
echo "$(hostname) MODE $MODE TAG $TAG $HFID@$REV split $SPLIT cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?} start $(TZ=America/New_York date)"
run() { env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 TMPDIR=$W/dryrun_rv44/tmp HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} PYTHONPATH=$W/code/rv42 "$@"; }
case $MODE in
  tok)  run venv/bin/python -B code/rv42/tokcheck_rv42.py --tag $TAG --model $MDIR --data data/prompts_rv44 --code code --out $OUT/tokcheck_$TAG.json; r1=$?
        run venv/bin/python -B code/rv44/tokfirst_rv44.py --model $MDIR --data data/prompts_rv44 --out $OUT/tokfirst_$TAG.json; r2=$?
        rc=$(( r1 > r2 ? r1 : r2 )) ;;
  real) run venv/bin/python -B code/rv42/cpu_check_rv42.py --tag $TAG --model $MDIR --data data/prompts_rv44 --split $SPLIT \
            --plain-n ${PLAIN_N:-1} --out $OUT/cpu_$TAG.json; rc=$? ;;
  *) die "MODE $MODE" ;;
esac
echo "RV44 CPU $MODE $TAG exit $rc end $(TZ=America/New_York date)"
exit $rc
