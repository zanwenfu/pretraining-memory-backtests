#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --exclude=linux[31-60],gpu-compute[4-6]
#SBATCH --cpus-per-task=16
# (rv45's CPU rows: no GPU requested on either partition; the older linux nodes were too slow for one 7B item in 20 minutes)
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv50/%x-%j.out
# Round rv50 free dry run with the real tokenizers and models on a CPU node (no GPU; 0 GPU-hours). One model per job:
#   sbatch -J fin-rv50-cpu-<tag> --mem=<M> -t <hh:mm:ss> --export=ALL,TAG=<tag> code/rv50/cpu_real_rv50.sbatch
#   memory and limits (hh:mm:ss): mi 64G 02:00:00; mn 96G 03:00:00; ms 160G 05:00:00; f24 48G 01:30:00 (rv47's; rv47's runs took
#   2,810 s, 5,027 s, 7,857 s and 2,514 s with peaks of 20.0, 30.8, 57.2 and 28.7 GB; rv50 drops the window span checks and captures
#   1,224 rows instead of 216 with the 2-layer stand-in)
# A copy of rv47's (rerun/rv47/code/rv47/cpu_real_rv47.sbatch, md5 2bf9c793b0aaaf16c838f2b12b30db28) with the four rv50 tags.
# (rv45's CPU rows needed 16.4-27.5 GB for the 7-12B models and 55.2 GB for Mistral-Small in float32 inference; two 4-bit training
# steps add the optimizer's states for LoRA only). The guard counts CPU jobs as zero.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh   # W, cd $W, HF_HUB_CACHE, Hub offline, no token variables
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 RV50_DEVICE=cpu OMP_NUM_THREADS=16
case ${TAG:-} in mi|mn|ms|f24) ;; *) echo "unknown TAG"; exit 2 ;; esac
REV=$($W/anvenv/bin/python -c "import sys; sys.path.insert(0, 'code/rv50'); import tok_rv50 as T; print(T.MODELS['$TAG']['rev'])")
HUB=$($W/anvenv/bin/python -c "import sys; sys.path.insert(0, 'code/rv50'); import tok_rv50 as T; print(T.MODELS['$TAG']['hub'])")
MD=$HF_HUB_CACHE/models--$(echo $HUB | sed 's#/#--#g')
[ "$(cat $MD/refs/main)" = "$REV" ] && [ -f $MD/snapshots/$REV/config.json ] || { echo "model $HUB not at $REV"; exit 4; }
echo "CPU REAL START $(TZ=America/New_York date '+%F %T %Z') $TAG on $(hostname); md5 $(md5sum < code/rv50/cpu_real_rv50.py | cut -c1-32)"
$W/venv/bin/python code/rv50/cpu_real_rv50.py --tag $TAG --model $MD/snapshots/$REV --prompts data/prompts_rv50 \
    --out rv50/dry/cpu_real --rv45-code code/rv45
rc=$?
echo "CPU REAL END $(TZ=America/New_York date '+%F %T %Z') exit $rc"
exit $rc
