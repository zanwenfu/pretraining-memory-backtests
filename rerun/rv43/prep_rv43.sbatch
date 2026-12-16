#!/bin/bash
#SBATCH --partition=compsci,compsci-gpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH --output=/usr/project/xtmp/zf93/parser-rescue-dec7/logs/rv43/%x-%j.out
# Round rv43, free dry run item 1 and 2 (notes/predictions_rv43_names_hidden_repeat.md): CPU only, no GPU, no network, no token.
#   1. The Nov 24 archive (incoming_rv43/, md5 264533b020582e27f47a2c7eb2f88c79 = Drive's .md5 file): extract only what this round
#      needs into incoming_rv43/nov24/ with fresh dates (tar -xzmf): November's data/prompts_*/ (every training file and saved test), its
#      Premier League fixture tables, and the small files of the adapter folders the cluster lacks; copy those small files into the
#      adapter folders (never over a file); then check EVERY file of the 17 adapter folders against the restore map (tokenizer.json is
#      not restored: the answer codes load the tokenizer from the base model; restore_rv43.sh).
#   2. The fixture tables in data/api_football/fixtures/ equal November's; the builder (code/rv43/make_rv43_prompts.py) run twice, into
#      data/prompts_rv43/ and dryrun_rv43/prompts_rebuild/, with byte-identical outputs; and once with --break-overlap, which must refuse.
# Submit: sbatch --export=NONE -J pr-rv43stub-prep code/rv43/prep_rv43.sbatch
set -uo pipefail
export LC_ALL=C
W=/usr/project/xtmp/zf93/parser-rescue-dec7; cd $W || exit 2
I=$W/incoming_rv43; N=$I/nov24; D=$W/dryrun_rv43; mkdir -p $D
fail=0
bad() { echo "PREP FAIL: $*"; fail=1; }
echo "$(hostname) start $(TZ=America/New_York date)"
[ "$(md5sum < $I/parser-rescue_cluster_final_nov24.tar.gz | cut -c1-32)" = 264533b020582e27f47a2c7eb2f88c79 ] || { echo "archive md5 differs"; exit 1; }
MAP=$I/restore_map.tsv.gz
ADS="runs_r8h1/l3i/known_real_s42 runs_r8h1/l3i/known_real_s43 runs_r8h1/l3i/known_real_s44 runs_r10s/l3i/known_real_s45
runs_r10s/l3i/known_real_s46 runs_r8h1/q7i/known_real_s42 runs_r8h1/q7i/known_real_s43 runs_r8h1/q7i/known_real_s44
runs_r8h1/q14i/known_real_s42 runs_r8h1/q14i/known_real_s43 runs_r8h1/q14i/known_real_s44 runs_r8h1/q3/known_real_s42
runs_r8h1/q3/known_real_s43 runs_r8h1/q3/known_real_s44 runs_r22/o7i/known_real_s42 runs_r22/o7i/known_real_s43 runs_r22/o7i/known_real_s44"
if [ ! -e $N ]; then
    mkdir -p $N.part
    pats=("./data/prompts_*" "./data/api_football/fixtures/L39_*")  # the archive's members start with ./
    for a in $ADS; do for f in README.md adapter_config.json chat_template.jinja tokenizer_config.json trainer_log.json; do pats+=("./$a/$f"); done; done
    tar -xzmf $I/parser-rescue_cluster_final_nov24.tar.gz -C $N.part --wildcards "${pats[@]}" || { echo "extraction failed"; exit 1; }
    mv $N.part $N
fi
echo "extracted: $(find $N -type f | wc -l) files; training files $(ls $N/data/prompts_*/train_*.jsonl | wc -l)"
# every extracted file against the map
zcat $MAP | awk -F'\t' 'NR > 1 {print $3 "  " $1}' > $D/map_md5.txt
(cd $N && find . -type f | sed 's|^\./||' | sort) > $D/extracted.txt
miss=$(cd $N && md5sum $(cat $D/extracted.txt) | sort -k2 | join -1 2 -2 2 -o 1.1,2.1,0 - <(sort -k2 $D/map_md5.txt) | awk '$1 != $2' | wc -l)
nmap=$(cd $N && md5sum $(cat $D/extracted.txt) | sort -k2 | join -1 2 -2 2 -o 0 - <(sort -k2 $D/map_md5.txt) | wc -l)
echo "extracted files with the map's md5: $nmap of $(wc -l < $D/extracted.txt); different: $miss"
[ "$miss" = 0 ] && [ "$nmap" = "$(wc -l < $D/extracted.txt)" ] || bad "extracted files differ from the restore map"
# the adapter folders: copy the small files in (never over a file), then every file against the map
for a in $ADS; do
    mkdir -p $W/$a
    for f in README.md adapter_config.json chat_template.jinja tokenizer_config.json trainer_log.json; do
        [ -e $W/$a/$f ] || cp -p $N/$a/$f $W/$a/$f
    done
    for f in README.md adapter_config.json adapter_model.safetensors chat_template.jinja tokenizer_config.json trainer_log.json training_args.bin; do
        want=$(zcat $MAP | awk -F'\t' -v p="$a/$f" '$1 == p {print $3}')
        got=$(md5sum < $W/$a/$f 2>/dev/null | cut -c1-32)
        [ -n "$want" ] && [ "$got" = "$want" ] || bad "$a/$f: md5 $got, map $want"
    done
done
for s in 42 43 44; do  # Mistral-Nemo's version-1 adapters, restored by rv42 (runs_rv42_in = rv22's runs_rv22 in the map)
    for f in adapter_config.json adapter_model.safetensors; do
        want=$(zcat $MAP | awk -F'\t' -v p="runs_rv22/mn/known_real_s$s/$f" '$1 == p {print $3}')
        [ "$(md5sum < $W/runs_rv42_in/mn/known_real_s$s/$f | cut -c1-32)" = "$want" ] || bad "runs_rv42_in/mn/known_real_s$s/$f differs from the map"
    done
done
echo "adapter folders checked: $(echo $ADS | wc -w) + 3 Mistral-Nemo"
# the fixture tables
for f in $(cd $N/data/api_football/fixtures && ls L39_*.json); do
    cmp -s $N/data/api_football/fixtures/$f $W/data/api_football/fixtures/$f || bad "fixture table $f differs from November's"
done
echo "fixture tables: $(ls $N/data/api_football/fixtures | wc -l) compared"
# the anchors' names-hidden prompts (the Dec 7 folder lacks them; found by the dry run's tokenizer check): November's file, byte for byte
K=data/prompts_r7f2/test_known19_mask.jsonl
[ -e $W/$K ] || cp -p $N/$K $W/$K
[ "$(md5sum < $W/$K | cut -c1-32)" = 4317ce7564f3ad014c98313fe2b69aa2 ] || bad "$K is not November's file"
# the builder: twice, identical; once broken on purpose
PY=$W/anvenv/bin/python
if [ ! -e $W/data/prompts_rv43 ]; then
    $PY -I -B code/rv43/make_rv43_prompts.py --root $N --fixtures $W/data/api_football/fixtures --out $W/data/prompts_rv43 > $D/build1.txt 2>&1 || bad "build 1 failed"
fi
[ -e $D/prompts_rebuild ] && mv $D/prompts_rebuild $D/prompts_rebuild_old_$(date +%Y%m%d_%H%M%S)  # moved aside, never deleted
$PY -I -B code/rv43/make_rv43_prompts.py --root $N --fixtures $W/data/api_football/fixtures --out $D/prompts_rebuild > $D/build2.txt 2>&1 || bad "build 2 failed"
grep -v "^ *\"" $D/build2.txt | grep -v "^[{}]"
diff <(cd $W/data/prompts_rv43 && find . -type f | sort | xargs md5sum) <(cd $D/prompts_rebuild && find . -type f | sort | xargs md5sum) \
    && echo "build 1 and build 2 identical" || bad "the two builds differ"
out=$($PY -I -B code/rv43/make_rv43_prompts.py --root $N --fixtures $W/data/api_football/fixtures --out $D/prompts_broken --break-overlap 2>&1 | tail -1)
echo "broken on purpose: $out"; [[ $out == "REFUSED: test_known20: 1 matches in a training file"* ]] && [ ! -e $D/prompts_broken ] || bad "the planted overlap was not refused"
(cd $W/data/prompts_rv43 && md5sum *.jsonl cpu/cpu_rows.jsonl manifest.json) | tee $D/prompts_rv43_md5.txt
# every prompt file a plan names exists, and the saved ones are the registered files
for f in $(cut -f4 code/rv43/plans/*.tsv | sort -u); do [ -f $W/$f ] || bad "plan prompt file $f is missing"; done
md5sum -c --quiet <<'M' || bad "a saved prompt file differs from the registered md5"
4317ce7564f3ad014c98313fe2b69aa2  data/prompts_r7f2/test_known19_mask.jsonl
fd98aaef49405567d72b100cc66b5850  data/prompts_r7f2/test_known19.jsonl
78c57799baadb5593b4deed64ed3e60d  data/prompts_rv30/test_rest19.jsonl
c8f4c50717e6ee35ad8508eeacbcc140  data/prompts_rv30/test_rest25.jsonl
M
echo "plan prompt files: $(cut -f4 code/rv43/plans/*.tsv | sort -u | wc -l) present"
echo "PREP $([ $fail = 0 ] && echo PASSES || echo FAILS) $(TZ=America/New_York date)"; exit $fail
