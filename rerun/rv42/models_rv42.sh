# Round rv42's models (sourced by rv42_job.sbatch and cpu_check_rv42.sbatch): TAG -> Hub id and the pinned revision of the cluster's
# cache (rv37's base models, notes/predictions_rv37_probes.md "Models"; Mistral-Nemo-Instruct as rv22, rv28 and rv38 ran it).
# Part C's registered split of the candidate batch (1, 2 or 4 groups): the smallest whose card-memory estimate (tokcheck_rv42.py,
# dry run of Dec 8-9) is at or under 22,000 MiB; logs/rv42/split_rv42.txt may raise it after a memory flag (the registered fallback).
model_of() {
    case $1 in
        l31b) HFID=meta-llama/Llama-3.1-8B;               REV=d04e592bb4f6aa9cfee91e2e20afa771667e1d4b; SPLIT=1 ;;
        l3b)  HFID=meta-llama/Meta-Llama-3-8B;            REV=8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920; SPLIT=1 ;;
        mn)   HFID=mistralai/Mistral-Nemo-Base-2407;      REV=a4477a2f977929a969745b69bbd62e03043551a5; SPLIT=1 ;;
        ms)   HFID=mistralai/Mistral-Small-24B-Base-2501; REV=b0a2e4ed093c26997495ae625528f81ea04b749f; SPLIT=2 ;;
        mi)   HFID=mistralai/Mistral-7B-v0.3;             REV=caa1feb0e54d415e2df31207e5f4e273e33509b1; SPLIT=1 ;;
        q7b)  HFID=Qwen/Qwen2.5-7B;                       REV=d149729398750b98c0af14eb82c78cfe92750796; SPLIT=1 ;;
        o7b)  HFID=allenai/OLMo-2-1124-7B;                REV=7df9a82518afdecae4e8c026b27adccc8c1f0032; SPLIT=2 ;;
        mni)  HFID=mistralai/Mistral-Nemo-Instruct-2407;  REV=04d8a90549d23fc6bd7f642064003592df51e9b3; SPLIT=0 ;;
        *) return 1 ;;
    esac
    MD=$W/hf-cache/models--${HFID/\//--}
    MDIR=$MD/snapshots/$REV
    [ "$(cat $MD/refs/main 2>/dev/null)" = "$REV" ] && [ -f $MDIR/config.json ]
}
C_TAGS="l31b l3b mn ms mi q7b o7b"
COUNTED="l31b l3b mn"
