#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv45/%x_%j.out
# Round rv45 free dry run: the tokenizer checks for all nine tokenizers on every prompt and candidate (CPU only, no model weights read).
#   sbatch -J fin-rv45-tokcheck -t 01:00:00 code/rv45/tokcheck_rv45.sbatch
# Writes rv45/dry/tokcheck_rv45.json and, on its first run, freezes code/rv45/format_sets_rv45.json (the jobs pin its md5).
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "REFUSED: a GPU was given to a CPU job"; exit 2; }
for f in ~/.cache/huggingface/token ~/.huggingface/token $W/hf-cache/token; do [ -e "$f" ] && { echo "REFUSED: token file $f"; exit 3; }; done
mkdir -p rv45/dry
echo "$(hostname) STARTED $(TZ=America/New_York date '+%F %T %Z'); md5 tokcheck_rv45.py $(md5sum < code/rv45/tokcheck_rv45.py | cut -c1-32), probe_rv45.py $(md5sum < code/rv45/probe_rv45.py | cut -c1-32), MD5SUMS $(md5sum < data/prompts_rv45/MD5SUMS | cut -c1-32)"
(cd data/prompts_rv45 && md5sum -c --quiet MD5SUMS) || { echo "REFUSED: a question file differs from MD5SUMS"; exit 5; }
env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 RV45_DEVICE=cpu HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
    $W/venv/bin/python code/rv45/tokcheck_rv45.py data/prompts_rv45 rv45/dry/tokcheck_rv45.json code/rv45/format_sets_rv45.json
rc=$?; echo "ENDED $(TZ=America/New_York date '+%F %T %Z') exit $rc; format sets md5 $(md5sum < code/rv45/format_sets_rv45.json | cut -c1-32)"; exit $rc
