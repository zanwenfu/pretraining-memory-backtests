#!/bin/bash
#SBATCH --partition=compsci
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv46/%x-%j.out
# Round rv46, draft 2 (second review, cluster check 2): squeue's own limit format for the pilot's limits passes the job's regex and
# secs() (rv46_job.sbatch, copied here unchanged). CPU only, a few seconds; name pr-rv46stub-limit; submit three times:
#   for t in 0:50:00 1:00:00 0:45:00; do sbatch -J pr-rv46stub-limit -c 1 --mem 1G -t $t --export=NONE,WANT=$t code/rv46/limitcheck_rv46.sbatch; done
set -uo pipefail
TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u)
secs() { local IFS=:; local p=($1); [ ${#p[@]} = 2 ] && p=(0 ${p[@]}); echo $(( 10#${p[0]} * 3600 + 10#${p[1]} * 60 + 10#${p[2]} )); }
[[ $TL =~ ^([0-9]+:)?[0-9]+:[0-9]+$ ]] || { echo "LIMIT CHECK FAILS: squeue prints '$TL', which the job's regex refuses"; exit 1; }
[ $(secs $TL) = $(secs $WANT) ] || { echo "LIMIT CHECK FAILS: squeue '$TL' is $(secs $TL) s, asked $WANT"; exit 1; }
echo "LIMIT CHECK PASSES: asked $WANT, squeue prints '$TL' = $(secs $TL) s"
