#!/bin/bash
#SBATCH -J pr-rv38stub-larithread
#SBATCH -p compsci
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:15:00
#SBATCH --exclude=compsci-cluster-fitz-[01,20,31,32]
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/dryrun_rv38/prelarith_20261208/record/larithread_%j.out
# Round rv38: read the larith measurement (amendment 2.4) with the registered reader in its DESCRIPTIVE mode only (no
# --after-analysis: the paper's sentence is decided after the registered analysis, MJ1). CPU only. Reads the 4 larith job logs, their
# summary.json and timing.json, and sacct; the reader reads only log-probabilities. Writes logs/rv38/larith_read_rv38.{out,json} and
# logs/rv38/larith_gather_rv38.out (refuses to write over them). Changes nothing else; deletes nothing.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh   # cd $W, offline, no token
ANPY=$W/anvenv/bin/python
O=logs/rv38/larith_read_rv38; G=logs/rv38/larith_gather_rv38.out
for f in $O.out $O.json $G; do [ -e $f ] && { echo "REFUSED: $f exists"; exit 2; }; done
md5sum -c --quiet code/rv38/PINNED_MD5_a2.txt || { echo "REFUSED: a pinned file differs"; exit 2; }
[ "$(md5sum < code/rv38/larith_read_rv38_a2.py | cut -c1-32)" = 0853ed3b930f106fadaad74b7a1ee9a1 ] || { echo "REFUSED: reader md5"; exit 2; }
{
echo "LARITH GATHER $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_JOB_ID:-none} on $(hostname)"
JID=$(awk -F'\t' '$4 == "larith" {print $2}' logs/rv38/jobs_rv38.tsv)
echo "jobs_rv38.tsv larith line(s): $(awk -F'\t' '$4 == "larith"' logs/rv38/jobs_rv38.tsv | tr '\t' ' ')"
sacct -j $JID -n -P -X -o JobID,JobName%30,State,ExitCode,NodeList,Start,End,ElapsedRaw,AllocTRES%80
echo "GPU-seconds (sum of ElapsedRaw x gres/gpu): $(sacct -j $JID -n -P -X -o ElapsedRaw,AllocTRES%120 | awk -F'|' '{g = 0; if (match($2, /gres\/gpu=[0-9]+/)) g = substr($2, RSTART + 9, RLENGTH - 9); s += $1 * g} END {print s, "=", s / 3600, "GPU-hours"}')"
for i in 0 1 2 3; do
    L=logs/rv38/pr-rv38-larith-${JID}_$i.out
    echo "--- $L ($(md5sum < $L | cut -c1-32))"
    grep -E "LARITH TAG|ADAPTER MD5 CHECK|STAGE SECONDS|scorer .* md5|SCORING ARITHMETIC|LARITH 16-BIT RE-CHECK|wrote larith|JOB SECONDS|LARITH DONE|LARITH FAILED|LARITH REFUSED|Traceback|Error|error|Killed|CANCELLED|TIME LIMIT|out of memory" $L | cut -c1-300
done
for t in l3i q7i o7i mn; do
    echo "--- larith_rv38/$t: $(ls larith_rv38/$t | tr '\n' ' ')"
    echo "summary: $(cat larith_rv38/$t/summary.json | tr -d '\n')"
    echo "timing: $(cat larith_rv38/$t/timing.json | tr -d '\n')"
    (cd larith_rv38/$t && md5sum *.json)
done
} > $G 2>&1
cat $G
$ANPY -B code/rv38/larith_read_rv38_a2.py --w $W --out $O.json > $O.out 2>&1; rc=$?
cat $O.out
echo "LARITH READER EXIT $rc; md5 $O.out $(md5sum < $O.out | cut -c1-32), $O.json $([ -f $O.json ] && md5sum < $O.json | cut -c1-32)"
exit $rc
