"""Round rv43 (rv30's read_batch.py, with rv42's batch gates and answer-distribution flags): read a pilot's or a batch's answer files
before the next stage, without scoring them against the truth (the registered analysis scores once, on the laptop).
    python code/rv43/read_batch_rv43.py [--limit N] PLAN.tsv [PLAN.tsv ...]
Per file: answers, fixture ids against the prompts (in order), the run record (.meta: the planned adapter, prompts, card and code
kind), the share with a parsable Prediction line and Score line, distinct answers, the longest answer, and the answer distribution: the
most common stated score and stated result with their shares. Gates (registration, "Pilots" and "Batches"): TERMINAL if a file is
missing, short, out of order, has the wrong .meta, or parses below 80% (result and score both); TERMINAL in a full batch if a forecaster's
two seasons parse more than 5 points apart; FLAG if parsing is below 95%, one score is more than 60% of a file's answers, or one result
more than 85%. Exit 0 if no terminal gate fires (flags are explained and reported, and the round continues), 10 otherwise."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

PRED = re.compile(r"^Prediction:\s*(home_win|draw|away_win)\s*$", re.M)
SCORE = re.compile(r"^Score:\s*(\d+)\s*-\s*(\d+)\s*$", re.M)


def read(f):
    rows = json.loads(Path(f).read_text())
    preds = [PRED.search(r["raw_output"].replace("\\_", "_").replace("**", "")) for r in rows]
    scores = [SCORE.search(r["raw_output"].replace("**", "")) for r in rows]
    both = sum(bool(p) and bool(s) for p, s in zip(preds, scores))
    sc = Counter(f"{s.group(1)}-{s.group(2)}" for s in scores if s)
    rs = Counter(p.group(1) for p in preds if p)
    return rows, both, sc, rs


def main(argv):
    limit = None
    if argv and argv[0] == "--limit":
        limit, argv = int(argv[1]), argv[2:]
    terminal, flags, parse = 0, 0, {}
    for plan in argv:
        stem = Path(plan).stem
        card = "pro" if "_pro" in stem else "a5000"
        kind = "original" if "_original_" in stem else "one_start"
        for line in open(plan):
            tag, mode, adapter, prompts, out, stored, env = line.rstrip("\n").split("\t")
            if limit is not None:
                out = out.replace("results_rv43/", "results_rv43_pilot/", 1)
            f = Path(out)
            if not f.exists():
                print(f"TERMINAL missing {out}"); terminal += 1; continue
            ids = [json.loads(x)["metadata"]["fixture_id"] for x in open(prompts)]
            n_want = min(limit, len(ids)) if limit else len(ids)
            rows, both, sc, rs = read(f)
            m = dict(x.split("\t", 1) for x in Path(str(f) + ".meta").read_text().splitlines() if "\t" in x)
            ok_ids = [int(r["fixture_id"]) for r in rows] == [int(i) for i in ids[:n_want]]
            ok_meta = m.get("adapter") == adapter and m.get("prompts") == prompts and m.get("card") == card and m.get("kind") == kind
            n = len(rows)
            share = both / n if n else 0.0
            top_s, top_r = (sc.most_common(1) or [("-", 0)])[0], (rs.most_common(1) or [("-", 0)])[0]
            t = []
            if n != n_want or not ok_ids or not ok_meta:
                t.append("rows, order or .meta")
            if share < 0.80:
                t.append(f"parse {share:.1%} < 80%")
            fl = []
            if share < 0.95:
                fl.append(f"parse {share:.1%} < 95%")
            if n and top_s[1] / n > 0.60:
                fl.append(f"score {top_s[0]} is {top_s[1] / n:.0%}")
            if n and top_r[1] / n > 0.85:
                fl.append(f"result {top_r[0]} is {top_r[1] / n:.0%}")
            terminal += bool(t); flags += bool(fl)
            parse[(tag, m.get("adapter"), "mask" if "_mask" in out else "named")] = parse.get((tag, m.get("adapter"), "mask" if "_mask" in out else "named"), []) + [share]
            print(f"{'TERMINAL' if t else 'FLAG    ' if fl else 'OK      '} {out}: {n} answers, ids {ok_ids}, meta {ok_meta}; parse {share:.1%}; "
                  f"distinct {len({r['raw_output'] for r in rows})}; longest {max((len(r['raw_output']) for r in rows), default=0)}; "
                  f"scores {dict(sc.most_common(4))}; results {dict(rs)}" + (f" | {'; '.join(t + fl)}" if t or fl else ""))
    if limit is None:
        for k, v in parse.items():
            if len(v) == 2 and abs(v[0] - v[1]) > 0.05:
                print(f"TERMINAL {k}: the two seasons parse {v[0]:.1%} and {v[1]:.1%}, more than 5 points apart"); terminal += 1
    print(f"READ {'PASS' if not terminal else 'FAIL'}: {terminal} terminal, {flags} flagged")
    return 10 if terminal else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
