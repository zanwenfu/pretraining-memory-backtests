"""Round-8 H3: the 70B 2x2 on the round-7 pilot prompts, its closed-book probes, and the month-by-month news probe.

    python analysis/r8_h3.py --repo <football-llm-scaling checkout>

Reads rerun/r8h3/results (copied from the cluster) and writes analysis/r8_h3.json. Conventions as in
r7_f2_numbers.py and r7_f2_checks.py, whose functions are reused.

News grading (fixed before any output): correct if any accepted keyword appears as a whole word in the first line
of the answer, after lower-casing and removing accents. Effective cutoff: the last month with at least 2 of 4
correct. Fade: the first month that starts three months in a row with at most 1 of 4.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

from r7_f2_checks import elo_rows, paired
from r7_f2_numbers import CELLS, TESTS, hit, pooled
from rerun_numbers import RR, RULES, load_rows, summary

HERE = Path(__file__).resolve().parent
H = RR / "r8h3"
SEEDS = (42, 43, 44)
NEWS_MODELS = ("llama2_7b", "llama2_13b", "llama3_8b", "llama31_8b", "llama31_70b", "llama4_scout")


def norm(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def news_correct(raw, keywords):
    line = norm(raw.strip().split("\n")[0])
    return any(re.search(r"(?<![a-z0-9])" + re.escape(norm(k)) + r"(?![a-z0-9])", line) for k in keywords)


def news():
    meta = [json.loads(l)["metadata"] for l in open(H / "prompts" / "news.jsonl")]
    months = sorted({m["period"] for m in meta if m["period"][0].isdigit()})
    out = {}
    for model in NEWS_MODELS:
        f = H / "results" / "news" / f"{model}.json"
        if not f.exists():
            continue
        ok = {o["sample_idx"]: news_correct(o["raw_output"], meta[o["sample_idx"]]["keywords"]) for o in json.load(open(f))}
        by = {p: sum(ok[i] for i, m in enumerate(meta) if m["period"] == p) for p in months + ["control", "floor"]}
        last = max((p for p in months if by[p] >= 2), default=None)
        fade = next((p for k, p in enumerate(months[:-2]) if all(by[q] <= 1 for q in months[k:k + 3])), None)
        out[model] = {"per_month": {p: by[p] for p in months}, "control": by["control"], "floor": by["floor"],
                      "n_control": sum(m["period"] == "control" for m in meta), "n_floor": sum(m["period"] == "floor" for m in meta),
                      "last_month_2of4": last, "fade_start": fade}
    return out


def rows(tag, test, parse_output):
    f = H / "results" / f"{tag}__{test}.json"
    return {r["match"]: r for r in load_rows(f, f"r7f2/prompts/{test}.jsonl", parse_output)} if f.exists() else None


def grid_ptrue(f, prompts):
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(prompts)}
    p = {}
    for o in json.load(open(f)):
        m = meta[o["sample_idx"]]
        probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
        p[m["fixture_id"]] = probs.get(tuple(int(x) for x in m["score"].split("-")), 0.0) / sum(probs.values())
    return p


def greedy_hits(f, prompts):
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(prompts)}
    got = set()
    for o in json.load(open(f)):
        ans = o["raw_output"].strip().split()[0].rstrip(".,") if o["raw_output"].strip() else ""
        if ans.replace("–", "-") == meta[o["sample_idx"]]["score"]:
            got.add(meta[o["sample_idx"]]["fixture_id"])
    return got, len(meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    out = {"news": news()}

    # Closed-book probes of the 70B models.
    pr = out["probe"] = {}
    for model in ("llama70b", "llama70i"):
        for s in ("train_known", "train_unknown", "test_known19", "test_unknown19", "test_known25"):
            prompts = H / "prompts" / f"probe_{s}.jsonl"
            g, gr = H / "results" / "probe" / f"{model}__gen_{s}.json", H / "results" / "probe" / f"{model}__grid_{s}.json"
            if g.exists():
                got, n = greedy_hits(g, prompts)
                pr[f"{model}.{s}.greedy_exact"] = {"k": len(got), "n": n}
            if gr.exists():
                p = grid_ptrue(gr, prompts)
                pr[f"{model}.{s}.grid"] = {"mean_p_true_norm": sum(p.values()) / len(p), "share_ge_0.5": sum(v >= 0.5 for v in p.values()) / len(p),
                                           "share_lt_0.1": sum(v < 0.1 for v in p.values()) / len(p), "n": len(p)}

    # The 2x2 (whatever seeds are complete for each cell).
    tw = out["2x2"] = {}
    for test in TESTS:
        runs = {c: [r for r in (rows(f"{c}_s{s}", test, parse_output) for s in SEEDS) if r] for c in CELLS}
        runs = {c: rs for c, rs in runs.items() if rs}
        res = tw[test] = {"seeds": {c: len(rs) for c, rs in runs.items()}}
        icl = rows("icl", test, parse_output)
        if icl:
            res["icl"] = summary(list(icl.values()))
        for c, rs in runs.items():
            sums = [summary(list(r.values())) for r in rs]
            res[c] = {m: sum(s[m]["rate"] for s in sums) / len(sums) for m in RULES + ("exact",)}
            res[c]["vs_elo"] = {m: paired(rs, [elo_rows(test)], m) for m in RULES}
        for pool in ("known", "unknown"):
            a, b = runs.get(f"{pool}_real"), runs.get(f"{pool}_fake")
            if a and b and len(a) == len(b):
                res[f"twin_{pool}"] = {m: pooled(a, b, m) for m in RULES + ("exact",)}
        if runs.get("known_real") and runs.get("unknown_real") and len(runs["known_real"]) == len(runs["unknown_real"]):
            res["known_vs_unknown_real"] = {m: pooled(runs["known_real"], runs["unknown_real"], m) for m in RULES + ("exact",)}

    # Recall after fine-tuning on matches the closed-book probe calls unknown (P(true) < 0.1), named vs masked.
    gf = H / "results" / "probe" / "llama70b__grid_test_known19.json"
    if gf.exists():
        p = grid_ptrue(gf, H / "prompts" / "probe_test_known19.jsonl")
        low = {k for k, v in p.items() if v < 0.1}
        high = {k for k, v in p.items() if v >= 0.5}
        ms = out["probe_misses"] = {"n_low": len(low), "n_high": len(high)}
        for c in CELLS:
            a = [r for r in (rows(f"{c}_s{s}", "test_known19", parse_output) for s in SEEDS) if r]
            b = [r for r in (rows(f"{c}_s{s}", "test_known19_mask", parse_output) for s in SEEDS) if r]
            if a and len(a) == len(b):
                ms[f"{c}.low"] = paired(a, b, "exact", low)
                ms[f"{c}.high"] = paired(a, b, "exact", high)

    (HERE / "r8_h3.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for model, v in out["news"].items():
        print(f"{model:13s} last>=2/4 {v['last_month_2of4']} fade {v['fade_start']} control {v['control']}/{v['n_control']} "
              f"floor {v['floor']}/{v['n_floor']} | " + " ".join(f"{p[2:]}:{k}" for p, k in v["per_month"].items()))
    for k, v in out["probe"].items():
        print("probe", k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
    for test, res in out["2x2"].items():
        line = [f"{test} seeds {res['seeds']}"]
        if "icl" in res:
            line.append(f"icl ex {100 * res['icl']['exact']['rate']:.1f} sf {100 * res['icl']['score_first']['rate']:.1f}")
        for c in CELLS:
            if c in res:
                e = res[c]["vs_elo"]["score_first"]
                line.append(f"{c} ex {100 * res[c]['exact']:.1f} sf {100 * res[c]['score_first']:.1f} rf {100 * res[c]['result_first']:.1f}"
                            f" | vs Elo sf {e['diff_pts']:+.1f} (p={e['p']:.3g})")
        for key in ("twin_known", "twin_unknown", "known_vs_unknown_real"):
            if key in res:
                t = res[key]
                line.append(f"{key} ex {t['exact']['diff_pts']:+.1f} (p={t['exact']['p']:.3g}) sf {t['score_first']['diff_pts']:+.1f} (p={t['score_first']['p']:.3g})")
        print("\n  ".join(line))
    for k, v in out.get("probe_misses", {}).items():
        print("misses", k, v if isinstance(v, int) else (None if v is None else f"{v['a_rate']:.1f} vs {v['b_rate']:.1f} = {v['diff_pts']:+.1f} (p={v['p']:.3g}, n={v['n']})"))


if __name__ == "__main__":
    main()
