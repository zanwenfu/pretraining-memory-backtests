#!/bin/bash
#SBATCH -J pr-rv39-diag-a1
#SBATCH -p compsci,compsci-gpu
#SBATCH -c 16
#SBATCH --mem=56G
#SBATCH -t 05:00:00
#SBATCH -a 0-2
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv39/diag_a1_%A_%a.out
# Round rv39, amendment 1: G0's cause search and the real-vintage part of the free dry run (CPU only: no GPU is requested, so the job
# uses no GPU-hours). One array task per G0 model: 0 base18, 1 base24, 2 ft18. Each loads its real weights from the pinned cache on the
# CPU (float32, bfloat16 and the registered 4-bit NF4) and runs cpu_probe_rv39_a1.py diag on the first 4 questions of the League Two
# training pool's probe file (probe_train_unknown; never an analysis match). Writes rv39/diag_dec8/<tag>.json.
set -uo pipefail
W=/usr/project/xtmp/zf93/parser-rescue-dec7; cd $W || exit 2
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "REFUSED: a GPU was given to a CPU job"; exit 2; }
TAGS=(base18 base24 ft18); HF=(PIT-4B-201812 PIT-4B-202412 PIT-4B-FT-201812)
T=${TAGS[$SLURM_ARRAY_TASK_ID]}; R=$W/hf-cache/models--Diamegs--${HF[$SLURM_ARRAY_TASK_ID]}
M=$R/snapshots/$(cat $R/refs/main)
P=$W/rv39/data/probe_train_unknown.jsonl
[ "$(md5sum < $P | cut -c1-32)" = 74399744d5a09f6b99063955b66f3715 ] || { echo "REFUSED: $P is not the registered file"; exit 2; }
for f in probe_rv39_a1.py cpu_probe_rv39_a1.py; do echo "$f $(md5sum < $W/rv39/code_a1/$f | cut -c1-32)"; done
mkdir -p $W/rv39/diag_dec8
echo "$(hostname) cpus ${SLURM_CPUS_PER_TASK} task $SLURM_ARRAY_TASK_ID = $T ($M); STARTED $(date +%s)"
env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK PYTHONPATH=$W/code \
    HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
    $W/venv/bin/python $W/rv39/code_a1/cpu_probe_rv39_a1.py diag $T $M $W/rv39/code_a1/probe_rv39_a1.py $P $W/rv39/diag_dec8/$T.json 4
rc=$?; echo "ENDED $(date +%s) exit $rc"; exit $rc
