#!/bin/bash
# Round rv47: write code/rv47/PINNED_MD5_rv47.txt, the md5 of every program a job runs (md5sum format "<md5> <path>", paths relative to
# the cluster folder W; the job refuses any file that differs, exit 5). Run from W (or a mirror of it) AFTER the second review's last
# change and BEFORE the stamp; the registration's "Code and data" lists the same md5s. rv45's probe is pinned separately (in the job
# and in answer_rv47.py: 9b88348f60b4a89fdad6b285fa00a1d4).
#   bash code/rv47/make_pins_rv47.sh [OUT]       (OUT defaults to code/rv47/PINNED_MD5_rv47.txt; refuses to overwrite)
set -euo pipefail
OUT=${1:-code/rv47/PINNED_MD5_rv47.txt}
[ -e "$OUT" ] && { echo "REFUSED: $OUT exists (move it aside first)"; exit 1; }
for f in answer_rv47.py train_rv47.py tok_rv47.py cpi_rv47.py read_rv47.py stub_rv47.py budget_rv47.py; do
    [ -f code/rv47/$f ] || { echo "REFUSED: code/rv47/$f missing"; exit 1; }
    echo "$(md5sum < code/rv47/$f | cut -c1-32) code/rv47/$f"
done > "$OUT"
cat "$OUT"
echo "pins written: $OUT ($(wc -l < "$OUT" | tr -d ' ') files), md5 $(md5sum < "$OUT" | cut -c1-32)"
