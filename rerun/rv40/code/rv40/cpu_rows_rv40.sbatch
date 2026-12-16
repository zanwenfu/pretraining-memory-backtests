#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --exclude=linux[31-60],gpu-compute[4-6]
# (no GPU is requested on either partition; only the fitz nodes are used, where the feasibility check timed bfloat16 arithmetic fast;
#  on the older linux nodes one 7B item did not finish its scoring in 20 minutes (linux48, Dec 8 smoke test))
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv40/%x_%j.out
# Round rv40 free dry run: the real model on CPU for the dry-run set D (no GPU is requested, so no GPU-hours), through the final
# probe_rv40.py's own functions and job driver (code/rv40/cpu_shim_rv40.py), in the registered load and then the other load
# (LOADS="registered" runs the registered load only). Sixth revision: the registered load of l3b, l31b, mi, q7b and o7b is unquantised
# bfloat16, their other load 4-bit.
#   sbatch -J fin-rv40-dry-<tag> -c 16 --mem=<GB>G -t hh:mm:ss --export=ALL,TAG=<tag> code/rv40/cpu_rows_rv40.sbatch
# Mistral-Small reads the first D item only (registration). Precision change (Dec 8): every load computes in float32 (TF32 is a card
# setting, so the CPU's label is "float32"); the CPU-only departure of the sixth revision (the 4-bit load of l3b, l31b, mi and q7b with
# bfloat16 compute, because float16 arithmetic is about 4,000 times slower on these CPUs) is gone, and RV40_CPU_COMPUTE is no longer
# passed (the probe refuses it).
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "REFUSED: a GPU was given to a CPU job"; exit 2; }
for f in ~/.cache/huggingface/token ~/.huggingface/token $W/hf-cache/token; do [ -e "$f" ] && { echo "REFUSED: token file $f"; exit 3; }; done
QMD5SUMS=c17000cc7e3acf13e6d451df82de8708; FMD5=b353d549829e653a9288fe55af0fab1b  # QMD5SUMS refilled after the sixth revision's rebuild (D's files unchanged)
PR=data/prompts_rv40; FS=code/rv40/format_sets_rv40.json
[ "$(md5sum < $PR/MD5SUMS | cut -c1-32)" = "$QMD5SUMS" ] || { echo "REFUSED: MD5SUMS is not the fixed one"; exit 5; }
(cd $PR && md5sum -c --quiet MD5SUMS) || { echo "REFUSED: a question file differs"; exit 5; }
[ "$(md5sum < $FS | cut -c1-32)" = "$FMD5" ] || { echo "REFUSED: format sets differ"; exit 5; }
case ${TAG:-} in l3b|l31b|mi|q7b|mn|ms|o7b|f18|f24) ;; *) echo "unknown TAG"; exit 2 ;; esac
LIM=""; [ "$TAG" = ms ] && LIM="--limit 1"
echo "$(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?}MB TAG $TAG; STARTED $(TZ=America/New_York date '+%F %T %Z')"
for f in probe_rv40.py cpu_shim_rv40.py; do echo "md5 $f $(md5sum < code/rv40/$f | cut -c1-32)"; done
rc_all=0
for LOAD in ${LOADS:-registered other}; do
    OUT=rv40/dry/$TAG/$LOAD
    [ -e $OUT/checks.json ] && { echo "REFUSED: $OUT exists"; exit 6; }
    t0=$(date +%s)
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8} \
        HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
        $W/venv/bin/python code/rv40/cpu_shim_rv40.py run --tag $TAG --stage dry --sets D --prompts $PR --out $OUT $LIM --load $LOAD --format-sets $FS
    rc=$?; echo "LOAD $LOAD: exit $rc, $(( $(date +%s) - t0 )) s"
    [ $rc = 0 ] || rc_all=$rc
    [ $rc = 0 ] && $W/anvenv/bin/python code/rv40/read_rv40.py check --out $OUT --prompts $PR --sets D ${LIM} --stage dry && \
        $W/anvenv/bin/python code/rv40/read_rv40.py gate --tag $TAG --stage dry --out $OUT --json $OUT.gate.json
done
echo "ENDED $(TZ=America/New_York date '+%F %T %Z') exit $rc_all"; exit $rc_all
