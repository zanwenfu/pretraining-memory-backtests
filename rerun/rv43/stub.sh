#!/bin/bash
# The free test of rv24_queue.sbatch: stands in for Python. Logs its whole environment and arguments, sleeps a little, writes a JSON list of
# as many answers as asked (one per prompt, or --limit), fails if told to (FAILME), or leaves a cut-off JSON while exiting well (STUBTRUNC).
args="$*"; out=${args##*--out }; out=${out%% *}; pr=${args##*--prompts }; pr=${pr%% *}
lim=""; [[ "$args" == *"--limit "* ]] && { lim=${args##*--limit }; lim=${lim%% *}; }
echo "START $(date +%s.%N) ENV[$(env | grep -v '^_=' | sort | tr '\n' ' ')] ARGS[$*]" >> "$STUBLOG"
sleep $((RANDOM % 3))
echo "END $(date +%s.%N) $out" >> "$STUBLOG"
if [ -n "${FAILME:-}" ] && [[ "$out" == *"$FAILME"* ]]; then exit 1; fi
/usr/bin/python3 - "$pr" "$out" "$lim" <<'PY'
import json, sys
pr, out, lim = sys.argv[1], sys.argv[2], sys.argv[3]
meta = [json.loads(l)["metadata"] for l in open(pr)]
n = int(lim) if lim else len(meta)
json.dump([{"sample_idx": i, "is_anon": bool(meta[i].get("anonymized")), "fixture_id": meta[i].get("fixture_id"), "raw_output": "stub"} for i in range(n)], open(out, "w"))
PY
if [ -n "${STUBTRUNC:-}" ] && [[ "$out" == *"$STUBTRUNC"* ]]; then head -c 100 "$out" > "$out.cut"; mv "$out.cut" "$out"; fi
exit 0
