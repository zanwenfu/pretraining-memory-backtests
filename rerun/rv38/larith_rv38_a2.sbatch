#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=65536
#SBATCH --exclude=compsci-cluster-fitz-[01,20,31,32]
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv38/%x-%A_%a.out
# Round rv38, amendment of Dec 8, 2026 (notes/amendment_rv38_scoring_dec8.md, item 4): form L scored in float32 on the pilot's 40
# prompts of each test, one array task per model (0 l3i, 1 q7i, 2 o7i, 3 mn), scoring only, on one A5000 each. Job name
# pr-rv38-larith, so the guard counts it in rv38. Submit only through code/rv38/submit_rv38_a2.sh larith
# (--export=NONE,EXPECT_GPU=a5000). STUB=<name> (dry run, no GPU): the driver is code/rv38/stub_rv38_a2.py, into larith_rv38_stub/<name>.
# The form-L adapters: rv32's seed-42 runs for l3i and q7i (the reused label runs), the pilot's L_s42 for o7i and mn. The saved 16-bit
# rows they are compared with: the pilot's check task (form_probs.py's form L on rv32's adapter) for l3i and q7i, the pilot's form-L
# probabilities for o7i and mn. Each task refuses to write over an existing output.
# MINOR 5 (Dec 8, 2026; the amendment's second fresh read, minor 5; recorded in notes/run_rv38_batch1.md): before staging or scoring,
# each task refuses unless its adapter's md5 equals the run log's table (ADMD5 below): rv32's adapters as in RESTORE_MANIFEST_rv38.tsv
# (md5 4820e3fb34d9062d8ff35007ae917ec7), the pilot's o7i and mn L_s42 as in notes/run_rv38_pilot.md, "Adapter md5s".
# STUB_ADMD5=<file> (dry run with STUB only; lines tag<TAB>md5) gives a stand-in adapter's md5; a tag it does not list keeps ADMD5.
set -uo pipefail
T_START=$(date +%s)
W=/usr/project/xtmp/zf93/parser-rescue-dec7
cd $W || exit 2
die() { echo "LARITH REFUSED: $*"; exit 2; }
[ -n "${EXPECT_GPU:-}" ] || die "EXPECT_GPU must be given (submit with --export=NONE,...)"
for v in BASE_MODEL COMPUTE_DTYPE ENABLE_THINKING MERGE_SYSTEM ATTN GRID_LEAD LIMIT HF_TOKEN HUGGING_FACE_HUB_TOKEN; do
    [ -z "${!v+x}" ] || die "$v is set in the job's environment; submit with --export=NONE"
done
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] || die "run as an array task"
HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do [ -e "$f" ] && die "a token file exists ($f)"; done
STUB=${STUB:-}
TAGS=(l3i q7i o7i mn); i=$SLURM_ARRAY_TASK_ID
[ "$i" -ge 0 ] && [ "$i" -lt 4 ] || die "array task $i (0-3 only)"
TAG=${TAGS[$i]}
case $TAG in
    l3i) HFID=meta-llama/Meta-Llama-3-8B-Instruct; SET=""; REV=8afb486c1db24fe5011ec46dfbe5b5dccdb575c2; AD=runs_rv32/l3i/known_real_s42; S16=results_rv38_pilot/l3i/check; N16=fp_L_s42; ADMD5=17265d44a574953ea8b189a35c9334c4 ;;
    q7i) HFID=Qwen/Qwen2.5-7B-Instruct; SET=""; REV=a09a35458c702b33eeacc393d103063234e8bc28; AD=runs_rv32/q7i/known_real_s42; S16=results_rv38_pilot/q7i/check; N16=fp_L_s42; ADMD5=a50f662602f2e4d29de906707f29c67e ;;
    o7i) HFID=allenai/OLMo-2-1124-7B-Instruct; SET="COMPUTE_DTYPE=bfloat16"; REV=470b1fba1ae01581f270116362ee4aa1b97f4c84; AD=runs_rv38_pilot/o7i/L_s42; S16=results_rv38_pilot/o7i/probs; N16=L_s42; ADMD5=01c035e968ab23fad98c98bc64f41dbb ;;
    mn)  HFID=mistralai/Mistral-Nemo-Instruct-2407; SET="MERGE_SYSTEM=1 COMPUTE_DTYPE=bfloat16"; REV=04d8a90549d23fc6bd7f642064003592df51e9b3; AD=runs_rv38_pilot/mn/L_s42; S16=results_rv38_pilot/mn/probs; N16=L_s42; ADMD5=9700eb7b5ffe56d2359fad08d26ccc9f ;;
esac
[ -z "${STUB_ADMD5:-}" ] || [ -n "${STUB:-}" ] || die "STUB_ADMD5 is for the dry run with STUB only"
[ "$EXPECT_GPU" = a5000 ] || die "registered on the A5000 only, not $EXPECT_GPU"
MD=$W/hf-cache/models--${HFID/\//--}
[ "$(cat $MD/refs/main 2>/dev/null)" = "$REV" ] && [ -f $MD/snapshots/$REV/config.json ] || die "$HFID is not cached at the registered revision $REV"
PINS=code/rv38/PINNED_MD5_a2.txt
[ -f $PINS ] || die "no $PINS"
md5sum -c --quiet $PINS || die "a pinned file differs from $PINS"
for f in code/rv38/larith_rv38_a2.py code/rv38/larith_rv38_a2.sbatch code/rv38/form_probs_a1.py; do grep -q " $f$" $PINS || die "$f is not pinned in $PINS"; done
[ "$(md5sum < code/result_probs.py | cut -c1-32)" = f4b5ba5df4c84e3969b9768145348a2a ] || die "code/result_probs.py is not the registered one"
[ "$(md5sum < code/r9g_grid.py | cut -c1-32)" = fb35af387104aac286e8b29a8ec6d383 ] || die "code/r9g_grid.py is not the registered one"
if [ -n "$STUB" ]; then
    [[ $STUB =~ ^[a-z0-9_]+$ ]] || die "STUB $STUB"
    RUN="$W/anvenv/bin/python code/rv38/stub_rv38_a2.py"; GPU_NAME=${STUB_GPU:?}; OUT=larith_rv38_stub/$STUB/$TAG
    TL=${STUB_TL:-$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u)}
    S16=${STUB_S16_ROOT:?}/$TAG/$(basename $S16); AD=${STUB_RUNS:?}/$TAG/$(basename $AD); LM=/var/tmp/stub_rv38_$TAG
else
    RUN=venv/bin/python; GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); OUT=larith_rv38/$TAG
    TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l | sort -u)
fi
case $GPU_NAME in *A5000*) ;; *) die "card $GPU_NAME is not an A5000" ;; esac
[[ $TL =~ ^([0-9]+:)?[0-9]+:[0-9]+$ ]] || die "time limit $TL: give -t hh:mm:ss"
secs() { local IFS=:; local p=($1); [ ${#p[@]} = 2 ] && p=(0 ${p[@]}); echo $(( 10#${p[0]} * 3600 + 10#${p[1]} * 60 + 10#${p[2]} )); }
[ $(secs $TL) -le 1200 ] || die "time limit $TL is above the amendment's 0:20:00"
[ -f $AD/adapter_model.safetensors ] || die "no adapter in $AD"
ADGOT=$(md5sum < $AD/adapter_model.safetensors | cut -c1-32); ADEXP=$ADMD5
if [ -n "$STUB" ] && [ -n "${STUB_ADMD5:-}" ]; then
    x=$(awk -F'\t' -v t=$TAG '$1 == t {print $2}' "$STUB_ADMD5"); [ -n "$x" ] && ADEXP=$x
fi
[[ $ADGOT =~ ^[0-9a-f]{32}$ ]] && [ "$ADGOT" = "$ADEXP" ] || die "the adapter $AD/adapter_model.safetensors has md5 $ADGOT, not $ADEXP (the run log's table; minor 5)"
echo "ADAPTER MD5 CHECK $TAG: $ADGOT equals the run log's table${STUB:+ (stand-in run; table ${STUB_ADMD5:-built in})}"
for t in test_all19 test_all19_mask test_all25 test_all25_mask; do [ -f $S16/${N16}__$t.json ] || die "no saved 16-bit rows $S16/${N16}__$t.json"; done
[ -e $OUT/summary.json ] && die "$OUT already holds a finished measurement; a second run is refused"
echo "$(hostname) $GPU_NAME; LARITH TAG $TAG; adapter $AD ($ADGOT); saved16 $S16/$N16; limit $TL; OUT $OUT${STUB:+; STUB $STUB}; JOB ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-none}}_$i"
if [ -z "$STUB" ]; then
    LM=/var/tmp/zf93_rv38larith_${SLURM_JOB_ID}_$i; trap 'rm -rf $LM' EXIT; trap 'rm -rf $LM; exit 143' TERM
    mkdir -p $LM; t0=$(date +%s); src=$MD/snapshots/$REV/
    (cd $src && ls | grep -v '^original$' | xargs -P 8 -I{} cp -L {} $LM/) & wait $! || die "staging failed"
    [ "$(cd $src && ls | grep -v '^original$' | xargs stat -L -c '%n %s' | sort)" = "$(cd $LM && stat -c '%n %s' * | sort)" ] || die "staged sizes differ"
    echo "STAGE SECONDS $(( $(date +%s) - t0 ))"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 & SMI=$!; disown $SMI
fi
STUBENV=(); [ -n "$STUB" ] && STUBENV=(STUB_W=$W "STUB_BREAK=${STUB_BREAK:-}" "STUB_LOG=${STUB_LOG:-}" STUB_TAG=$TAG STUB_FORM=L STUB_SEED=42)
mkdir -p $(dirname $OUT)
env -i PATH=/usr/bin:/bin HOME=$HOME LANG=C.UTF-8 ${LD_LIBRARY_PATH:+LD_LIBRARY_PATH=$LD_LIBRARY_PATH} \
    ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} ${TMPDIR:+TMPDIR=$TMPDIR} \
    HF_HUB_CACHE=$W/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 "${STUBENV[@]}" BASE_MODEL=$LM $SET \
    $RUN code/rv38/larith_rv38_a2.py --code-dir code/rv38 --tag $TAG --adapter $AD --saved16 $S16 --name16 $N16 --out $OUT
rc=$?
[ -n "${SMI:-}" ] && kill $SMI 2>/dev/null
echo "JOB SECONDS $(( $(date +%s) - T_START ))"
[ $rc = 0 ] && grep -q . $OUT/summary.json 2>/dev/null && { echo "LARITH DONE $TAG"; exit 0; }
echo "LARITH FAILED $TAG (exit $rc)"; exit 1
