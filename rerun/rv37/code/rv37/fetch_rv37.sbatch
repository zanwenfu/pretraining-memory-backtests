#!/bin/bash
#SBATCH -J pr-rv37stub-weights
#SBATCH -p compsci
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 01:00:00
#SBATCH -a 0-7
#SBATCH -o /usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv37/fetch_rv37_%A_%a.out
# Round rv37's weights (CPU only; no token anywhere). The seven base models were fetched into $W/hf-cache by the Dec 7 job
# (jobs_dec7/fetch_dec7.py, notes/cluster_dec7_env_weights.md), each file kept only if it matched the official listing at the pinned
# revision. This job re-checks them for this round, as the registration's free dry run asks:
#   tasks 0-6  one model each: every file of the pinned revision is in the cache and matches the official listing (plan_dec7.tsv
#              rows of that model), read again from the file server by the Dec 7 independent checker (jobs_dec7/verify_dec7.sbatch:
#              sha256 for weight files of official repos, the rebuilt pointer record's git id for the two Llama copies, git blob id
#              for the rest); no file in the snapshot that the listing lacks.
#   task 7     the listing status without a token, now: the five official repositories (HTTP 200 at the pinned revision, and their
#              file list's ids equal the plan's) and the two NousResearch copies (HTTP 200, and every copied file's id equals the
#              official one in the plan); a planted plan with three wrong hashes must be caught (3 of 3); no token file in the account.
set -uo pipefail
source /usr/project/xtmp/zf93/parser-rescue-dec7/jobs_dec7/dec7_env.sh
echo "START $(TZ=America/New_York date '+%F %T %Z') job ${SLURM_ARRAY_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-x} on $(hostname)"
MODELS=(mistralai--Mistral-7B-v0.3 mistralai--Mistral-Nemo-Base-2407 mistralai--Mistral-Small-24B-Base-2501 Qwen--Qwen2.5-7B
        allenai--OLMo-2-1124-7B meta-llama--Meta-Llama-3-8B meta-llama--Llama-3.1-8B)
REVS=(caa1feb0e54d415e2df31207e5f4e273e33509b1 a4477a2f977929a969745b69bbd62e03043551a5 b0a2e4ed093c26997495ae625528f81ea04b749f
      d149729398750b98c0af14eb82c78cfe92750796 7df9a82518afdecae4e8c026b27adccc8c1f0032 8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920
      d04e592bb4f6aa9cfee91e2e20afa771667e1d4b)
D=$W/logs/rv37/weights; mkdir -p $D
PLAN=$W/jobs_dec7/plan_dec7.tsv
echo "plan $PLAN md5 $(md5sum < $PLAN | cut -c1-32) (Dec 7 note: 40e01e8b3702b70c97add7b0c96eab35)"
i=${SLURM_ARRAY_TASK_ID:-0}
if [ $i -lt 7 ]; then
    m=${MODELS[$i]}; rev=${REVS[$i]}
    awk -F'\t' -v m=$m -v r=$rev '$1 == m && $2 == r' $PLAN > $D/plan_$m.tsv
    n=$(wc -l < $D/plan_$m.tsv); echo "$m @ $rev: $n files in the official listing (plan)"
    [ $n -gt 0 ] || { echo "WEIGHTS FAIL: no plan rows"; exit 1; }
    [ "$(cat $W/hf-cache/models--$m/refs/main)" = $rev ] || { echo "WEIGHTS FAIL: refs/main is not $rev"; exit 1; }
    extra=$(comm -13 <(cut -f3 $D/plan_$m.tsv | sort) <(cd $W/hf-cache/models--$m/snapshots/$rev && find . -type f | sed 's|^\./||' | sort))
    [ -z "$extra" ] || { echo "WEIGHTS FAIL: files in the snapshot the listing lacks: $extra"; exit 1; }
    SLURM_ARRAY_TASK_COUNT=1 SLURM_ARRAY_TASK_ID=0 VPLAN=$D/plan_$m.tsv VTAG=_rv37_$m bash $W/jobs_dec7/verify_dec7.sbatch
    rc=$?
    echo "WEIGHTS $m: $([ $rc = 0 ] && echo 'ALL FILES MATCH' || echo FAIL) (rows in logs/verify_dec7_rv37_${m}_task0.tsv)"
    exit $rc
fi

# task 7 ------------------------------------------------------------------------------------------------------------------------
bad=0
for f in "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token" "$HOME/.cache/huggingface/stored_tokens" "$W/hf-cache/token"; do
    [ -e "$f" ] && { echo "TOKEN FILE FOUND: $f"; bad=1; }
done
[ -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}${HF_HUB_TOKEN:-}" ] || { echo "TOKEN VARIABLE SET"; bad=1; }
echo "token files in the account: $([ $bad = 0 ] && echo none || echo FOUND)"
$W/anvenv/bin/python - "$PLAN" <<'EOF' || bad=1
import json, sys, urllib.request, urllib.error
plan = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])]
REPOS = {  # official repo id -> (revision, listing source repo, source revision)
    "mistralai/Mistral-7B-v0.3": ("caa1feb0e54d415e2df31207e5f4e273e33509b1", None, None),
    "mistralai/Mistral-Nemo-Base-2407": ("a4477a2f977929a969745b69bbd62e03043551a5", None, None),
    "mistralai/Mistral-Small-24B-Base-2501": ("b0a2e4ed093c26997495ae625528f81ea04b749f", None, None),
    "Qwen/Qwen2.5-7B": ("d149729398750b98c0af14eb82c78cfe92750796", None, None),
    "allenai/OLMo-2-1124-7B": ("7df9a82518afdecae4e8c026b27adccc8c1f0032", None, None),
    "meta-llama/Meta-Llama-3-8B": ("8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920", "NousResearch/Meta-Llama-3-8B", "315b20096dc791d381d514deb5f8bd9c8d6d3061"),
    "meta-llama/Llama-3.1-8B": ("d04e592bb4f6aa9cfee91e2e20afa771667e1d4b", "NousResearch/Meta-Llama-3.1-8B", "1f47e50cdbe801ad8a5174156ec3a0655108fb9f"),
}
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-weights-check"})  # no Authorization header: no token
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, None
fail = 0
for repo, (rev, src, srev) in REPOS.items():
    rows = [r for r in plan if r[0] == repo.replace("/", "--") and r[1] == rev]
    lrepo, lrev = (src, srev) if src else (repo, rev)
    code, tree = get(f"https://huggingface.co/api/models/{lrepo}/tree/{lrev}?recursive=true")
    if src:
        ocode, _ = get(f"https://huggingface.co/{repo}/resolve/{rev}/config.json")  # a file of the official repo, no token
    ids = {}
    for t in tree or []:
        if t.get("type") == "file":
            ids[t["path"]] = (t.get("oid"), (t.get("lfs") or {}).get("oid"), t.get("size"))
    ok = code == 200
    miss = []
    for r in rows:
        f, size, sha, gid = r[2], int(r[3]), r[4], r[5]
        sfile = r[9] if src else f
        x = ids.get(sfile)
        if x is None or x[2] != size or x[0] != gid or (sha != "-" and x[1] != sha):
            miss.append(f)
    ok = ok and not miss
    fail += not ok
    extra = (f"; a file of the official repo without a token: HTTP {ocode}" + (" (gated: its identical public copy is used)" if ocode in (401, 403) else "")) if src else ""
    print(f"listing {lrepo}@{lrev[:8]}: HTTP {code}, {len(rows)} plan files, {len(rows) - len(miss)} equal the listing's ids"
          f"{' MISMATCH ' + str(miss[:3]) if miss else ''}{extra}")
print("LISTING", "PASS" if not fail else f"FAIL ({fail})")
sys.exit(1 if fail else 0)
EOF
# planted: three rows of a copy of the plan with a wrong hash each (an official LFS sha256, a blob id, a copy's pointer id)
P2=$D/plan_planted.tsv
awk -F'\t' 'BEGIN{OFS="\t"}
  $1=="mistralai--Mistral-7B-v0.3" && $3=="tokenizer.model" {$5="0000000000000000000000000000000000000000000000000000000000000000"; print; next}
  $1=="Qwen--Qwen2.5-7B" && $3=="config.json" {$6="0000000000000000000000000000000000000000"; print; next}
  $1=="meta-llama--Meta-Llama-3-8B" && $3=="model-00004-of-00004.safetensors" {$6="0000000000000000000000000000000000000000"; print; next}' $PLAN > $P2
echo "planted plan: $(wc -l < $P2) rows, each with one wrong hash"
SLURM_ARRAY_TASK_COUNT=1 SLURM_ARRAY_TASK_ID=0 VPLAN=$P2 VTAG=_rv37_planted bash $W/jobs_dec7/verify_dec7.sbatch > $D/planted.out 2>&1
prc=$?
nb=$(grep -c '^BAD ' $D/planted.out)
cat $D/planted.out | grep -E '^BAD|task 0'
if [ $prc = 1 ] && [ "$nb" = 3 ] && [ "$(wc -l < $P2)" = 3 ]; then echo "PLANTED: 3 of 3 wrong hashes caught"; else echo "PLANTED: NOT CAUGHT ($nb of 3, exit $prc)"; bad=1; fi
echo "TASK 7 $([ $bad = 0 ] && echo PASS || echo FAIL)"
exit $bad
