#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH --exclude=linux[31-60],gpu-compute[4-6]
# (no GPU is requested on either partition; only the fitz nodes are used, where the feasibility check timed bfloat16 arithmetic fast;
#  on the older linux nodes one 7B item did not finish its scoring in 20 minutes (linux48, Dec 8 smoke test))
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv45/%x_%j.out
# Round rv45 feasibility check (registration, "The CPU feasibility check"): the real model on CPU for the dry-run set D (no GPU is
# requested, so no GPU-hours), through probe_rv45.py's own functions and job driver (code/rv45/cpu_shim_rv45.py), in the registered load
# only (rv45 runs no other load). Every load computes in float32 (rv40's precision change). Mistral-Small reads the first two D items.
#   sbatch -J fin-rv45-feas-<tag> -c 16 --mem=<GB>G -t hh:mm:ss --export=ALL,TAG=<tag> code/rv45/cpu_rows_rv45.sbatch
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "REFUSED: a GPU was given to a CPU job"; exit 2; }
for f in ~/.cache/huggingface/token ~/.huggingface/token $W/hf-cache/token; do [ -e "$f" ] && { echo "REFUSED: token file $f"; exit 3; }; done
QMD5SUMS=e74f52010f3ff4081d6a579a9992b97a; FMD5=b353d549829e653a9288fe55af0fab1b  # filled after the build and the tokenizer check
PR=data/prompts_rv45; FS=code/rv45/format_sets_rv45.json
[ "$(md5sum < $PR/MD5SUMS | cut -c1-32)" = "$QMD5SUMS" ] || { echo "REFUSED: MD5SUMS is not the fixed one"; exit 5; }
(cd $PR && md5sum -c --quiet MD5SUMS) || { echo "REFUSED: a question file differs"; exit 5; }
[ "$(md5sum < $FS | cut -c1-32)" = "$FMD5" ] || { echo "REFUSED: format sets differ"; exit 5; }
case ${TAG:-} in l3b|l31b|mi|q7b|mn|ms|o7b|f18|f24) ;; *) echo "unknown TAG"; exit 2 ;; esac
LIM=""; [ "$TAG" = ms ] && LIM="--limit 2"
echo "$(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?}MB TAG $TAG; STARTED $(TZ=America/New_York date '+%F %T %Z')"
for f in probe_rv45.py cpu_shim_rv45.py; do echo "md5 $f $(md5sum < code/rv45/$f | cut -c1-32)"; done
rc_all=0
for LOAD in ${LOADS:-registered}; do
    OUT=rv45/dry/$TAG/$LOAD
    [ -e $OUT/checks.json ] && { echo "REFUSED: $OUT exists"; exit 6; }
    t0=$(date +%s)
    env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8} \
        HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
        $W/venv/bin/python code/rv45/cpu_shim_rv45.py run --tag $TAG --stage dry --sets D --prompts $PR --out $OUT $LIM --load $LOAD --format-sets $FS
    rc=$?; echo "LOAD $LOAD: exit $rc, $(( $(date +%s) - t0 )) s"
    [ $rc = 0 ] || rc_all=$rc
    [ $rc = 0 ] && $W/anvenv/bin/python code/rv45/read_rv45.py check --out $OUT --prompts $PR --sets D ${LIM} --stage dry && \
        $W/anvenv/bin/python code/rv45/read_rv45.py gate --tag $TAG --stage dry --out $OUT --json $OUT.gate.json
done
echo "ENDED $(TZ=America/New_York date '+%F %T %Z') exit $rc_all"; exit $rc_all
