# Round rv44's models (sourced by rv44_job.sbatch, cpu_check_rv44.sbatch and submit_rv44.sh): rv42's pinned base models and
# revisions (code/rv42/models_rv42.sh, md5 a462f545fbafd3ba5c5480cb27029048, unchanged), and rv44's own split of the candidate batch
# (1, 2 or 4 groups): the smallest whose card-memory estimate for the LONGEST rv44 prompt (the fallback wording; tokcheck_rv42.py at
# the dry run) is at or under 22,000 MiB. logs/rv44/split_rv44.txt may raise it after a memory flag (the registered fallback).
source $W/code/rv42/models_rv42.sh
model_of44() {
    model_of $1 || return 1
    case $1 in
        l31b|l3b|q7b) SPLIT=1 ;;
        mn) SPLIT=2 ;;
        *) return 1 ;;
    esac
}
C_TAGS="l31b l3b mn q7b"
COUNTED="l31b l3b mn"
