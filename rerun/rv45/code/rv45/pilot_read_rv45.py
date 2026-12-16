"""Round rv45, laptop only: the pilot's (and each batch's) read with the item table. Written Dec 11, after the stamp, because
read_rv45.py's --items path (copied from rv40) expects rv40's items (a "window" key and values in cents); read_rv45.py itself stays
as registered and pinned. This adapter changes no registered rule:
  gate  - calls read_rv45.gate() with the items given the "window" key it expects (window = cands, as built), so T-d's terminal part
          (the lift at the truth, padded against one row at a time) is read exactly as registered;
  dist  - the answer distributions against the truth in rv45's units (tenths): mean P(true) per version, the likeliest candidate's
          position, greedy exact / within 0.1 / same sign, the commonest answers, and the flag "one value over 20% of answers".

    python -I pilot_read_rv45.py gate TAG STAGE OUT_DIR LOG ITEMS GATE_JSON
    python -I pilot_read_rv45.py dist OUT_DIR ITEMS SETS
"""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("RV45_DEVICE", "cpu")
import read_rv45 as RD  # noqa: E402


def items_of(path):
    its = [json.loads(l) for l in open(path, encoding="utf-8")]
    for it in its:
        it["window"] = list(it["cands"])
    return its


def gate(tag, stage, out, log, items, js):
    g = RD.gate(tag, stage, out, log, None, items_of(items))
    RD.show(g)
    json.dump(g, open(js, "w"), indent=1, default=str)
    return 0 if g["verdict"] == "PASS" else (9 if g["verdict"] == "TERMINAL" else 1)


def tenth(x):
    try:
        return round(float(x) * 10)
    except (TypeError, ValueError):
        return None


def dist(out, items, sets):
    by = {it["id"]: it for it in items_of(items)}
    res = {}
    for s in sets:
        sc = RD.load_jsonl(os.path.join(out, f"scores_{s}.jsonl")) or []
        gr = RD.load_jsonl(os.path.join(out, f"greedy_{s}.jsonl")) or []
        d = {"n": len(sc)}
        for v in RD.VERS:
            ps, pos = [], Counter()
            for r in sc:
                it = by[r["item"]]
                Pv = RD.norm(r[v]["lp"])
                ps.append(float(Pv[it["u"]]))
                pos[int(max(range(len(Pv)), key=lambda i: Pv[i]))] += 1
            d[f"mean_P_{v}"] = sum(ps) / len(ps) if ps else None
            d[f"likeliest_position_{v}"] = dict(sorted(pos.items()))
        for v in ("real", "fict"):
            ans = [x for x in gr if x["ver"] == v]
            ex = near = sign = 0
            com = Counter()
            for x in ans:
                it = by[x["item"]]
                com[x["line"]] += 1
                c, t = tenth(x["line"]), round(it["v"] * 10)
                if c is None:
                    continue
                ex += c == t
                near += abs(c - t) <= 1
                sign += (c < 0) == (t < 0)
            n = len(ans) or 1
            top = com.most_common(1)
            d[f"greedy_{v}"] = {"exact": ex / n, "within_0.1": near / n, "same_sign": sign / n, "commonest": com.most_common(5),
                                "flag_one_value_over_20pct": bool(top) and top[0][1] / n > 0.20}
        res[s] = d
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "gate":
        sys.exit(gate(a[1], a[2], a[3], a[4], a[5], a[6]))
    sys.exit(dist(a[1], a[2], a[3].split(",")))
