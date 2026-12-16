#!/bin/bash
#SBATCH -p compsci,compsci-gpu
#SBATCH --exclude=gpu-compute6
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv40/%x_%j.out
# Round rv40, feasibility check on CPU (no GPU is requested, so no GPU-hours). Name, CPUs, memory and time are set at submission:
# CODE (default code; code_v2, code_v3 for later versions), SUFFIX (added to the output name) and RV40_CPU_COMPUTE (v3: compute type
# of the 4-bit CPU load, a labelled departure) are optional.
#   sbatch -J fin-rv40-feas-<tag> -c 16 --mem=<GB>G -t hh:mm:ss --export=ALL,MODE=model,TAGS=<tag> feas_rv40.sbatch
# Runs code/rv40/feas_rv40.py (probe_rv40.py's own functions, first version) on the four dry-run questions of set D.
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7; cd $W || exit 2
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "REFUSED: a GPU was given to a CPU job"; exit 2; }
for f in ~/.cache/huggingface/token ~/.huggingface/token $W/hf-cache/token; do [ -e "$f" ] && { echo "REFUSED: token file $f"; exit 2; }; done
D=$W/rv40/feas/d_real.jsonl
[ "$(md5sum < $D | cut -c1-32)" = "$D_MD5" ] || { echo "REFUSED: $D is not the expected file"; exit 2; }
C=$W/rv40/feas/${CODE:-code}
for f in probe_rv40.py feas_rv40.py; do echo "$f $(md5sum < $C/$f | cut -c1-32)"; done
mkdir -p $W/rv40/feas/out
OUT=$W/rv40/feas/out/${MODE}_$(echo $TAGS | tr ' ' '_')${SUFFIX:-}.json
[ -e "$OUT" ] && { echo "REFUSED: $OUT exists"; exit 2; }
echo "$(hostname) cpus ${SLURM_CPUS_PER_TASK} mem ${SLURM_MEM_PER_NODE:-?}MB mode $MODE tags $TAGS; STARTED $(date +%s)"
env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK RV40_DEVICE=cpu RV40_D=$D RV40_CPU_COMPUTE=${RV40_CPU_COMPUTE:-} \
    HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
    $W/venv/bin/python $C/feas_rv40.py $MODE $OUT $TAGS
rc=$?; echo "ENDED $(date +%s) exit $rc"; exit $rc
