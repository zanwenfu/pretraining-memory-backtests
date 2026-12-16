#!/bin/bash
#SBATCH -J pr-rv39-fetch
#SBATCH -p compsci
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv39/fetch_rv39_%j.out
# Round rv39 weight fetch (CPU and network only; no GPU; no token; notes/predictions_rv39_pit_remedy.md, Design, Revisions): every row
# of rv39/plan_rv39.tsv (make_plans_rv39.py: the official file lists of the four PIT-4B repositories at the registered commits) into
# hf-cache with jobs_dec7/fetch_dec7.py (v4, unchanged): weight files by size + official sha256, every other file by size + git blob
# id, hashed while downloading and re-read from disk at the end; a repository with any bad file is moved whole out of hf-cache.
# Overrides for the planted-error sample only: PLAN, CACHE, MANIFEST, PLAN_MD5, FETCH_BREAK.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
echo "START $(TZ=America/New_York date '+%F %T %Z') job $SLURM_JOB_ID on $(hostname)"
P=${PLAN:-$W/rv39/plan_rv39.tsv}; CACHE=${CACHE:-$W/hf-cache}; MAN=${MANIFEST:-$W/logs/rv39/weights_manifest_rv39.tsv}
echo "plan $P; cache $CACHE; manifest $MAN; workers 4${FETCH_BREAK:+; FETCH_BREAK=$FETCH_BREAK (planted error, must be caught)}"
[ "$(md5sum < $P | cut -c1-32)" = "${PLAN_MD5:?give PLAN_MD5}" ] || { echo "plan md5 differs from the reviewed plan; stopping"; exit 2; }
[ "$(md5sum < $W/jobs_dec7/fetch_dec7.py | cut -c1-32)" = "${FETCH_MD5:?give FETCH_MD5}" ] || { echo "fetch_dec7.py is not the v4 script; stopping"; exit 2; }
mkdir -p $CACHE
df -h $W | tail -1
FETCH_BREAK=${FETCH_BREAK:-} /usr/bin/python3 -I $W/jobs_dec7/fetch_dec7.py $P $CACHE $MAN 4
rc=$?
echo "fetch_dec7.py md5 $(md5sum < $W/jobs_dec7/fetch_dec7.py | cut -c1-32)"
for m in $(cut -f1 $P | sort -u); do
    d=$CACHE/models--$m; [ -d $d ] && echo "$m: $(du -sb $d | cut -f1) bytes, $(find $d/snapshots -type f | wc -l) files, refs/main $(cat $d/refs/main 2>/dev/null || echo none)"
done
echo "END $(TZ=America/New_York date '+%F %T %Z') exit $rc"
exit $rc
