"""Round 9 fork X: the NFL 2x2 (known/unknown training games x real/fake targets).

    python analysis/r9_x_nfl.py

Reads rerun/r9x/nfl/prompts/*.jsonl and rerun/r9x/nfl/results/<model>/*.json (copied from the cluster), and the
closed-book probes in rerun/r9x/results. Writes analysis/r9_x_nfl.json.

NFL scores run past the football parser's 15-goal ceiling, so answers are parsed here: the label on the Prediction
line, and the score on the Score line (home first). Row format, twins (seeds pooled per match, exact sign-flip test)
and paired comparisons follow r7_f2_numbers.py and r7_f2_checks.py. Baselines per test: the closing-line favourite
(spread > 0 means the home team was favoured), the favourite by vig-free moneyline probability, Elo (home advantage
included), always-home, and 5-shot ICL.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from r7_f2_checks import paired
from r7_f2_numbers import pooled
from rerun_numbers import RULES, correct, exact_flip_p, boot_ci

HERE = Path(__file__).resolve().parent
D = HERE.parent / "rerun" / "r9x"
CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake")
SEEDS = (42, 43, 44)
TESTS = ("test_21", "test_21_mask", "test_25")
MODELS = {"l31i": "Llama-3.1-8B-Instruct", "l3i": "Meta-Llama-3-8B-Instruct"}
LABEL = re.compile(r"prediction\s*[:\-]\s*\**\s*(home_win|away_win|draw)", re.I)
SCORE = re.compile(r"score\s*[:\-]\s*\**\s*(\d{1,2})\s*[-–]\s*(\d{1,2})", re.I)


def res(h, a):
    return "home_win" if h > a else "away_win" if a > h else "draw"


def meta(test):
    return [json.loads(l)["metadata"] for l in open(D / "nfl" / "prompts" / f"{test}.jsonl")]


def rows(path, test):
    if not path.exists():
        return None
    m = meta(test)
    out = {}
    for o in json.load(open(path)):
        x = m[o["sample_idx"]]
        raw = o["raw_output"].replace("\\_", "_")
        t = LABEL.search(raw)
        s = SCORE.search(raw)
        gh, ga = (int(v) for v in x["score"].split("-"))
        g = (int(s[1]), int(s[2])) if s else None
        out[x["fixture_id"]] = {"match": x["fixture_id"], "y": x["result"], "gt": (gh, ga),
                                "t": t[1].lower() if t else None, "s": res(*g) if g else None, "g": g}
    return out


def base_rows(test, pick):
    out = {}
    for x in meta(test):
        p = pick(x)
        if p is not None:
            out[x["fixture_id"]] = {"match": x["fixture_id"], "y": x["result"], "gt": None, "t": p, "s": p, "g": None}
    return out


BASELINES = {
    "favourite": lambda x: None if not x["spread"] else ("home_win" if x["spread"] > 0 else "away_win"),
    "market_prob": lambda x: None if x["p_home_market"] is None else ("home_win" if x["p_home_market"] >= 0.5 else "away_win"),
    "elo": lambda x: "home_win" if x["elo_h"] + x["hfa"] >= x["elo_a"] else "away_win",
    "always_home": lambda x: "home_win",
}


def rate(rs, metric):
    v = list(rs.values())
    if metric == "exact":
        return 100 * sum(r["g"] == r["gt"] for r in v) / len(v)
    return 100 * sum(correct(r, metric) for r in v) / len(v)


def probes(name):
    """Closed-book greedy exact and ranked-first counts of both pretrained models on a probe set."""
    out = {}
    pm = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(D / "nfl" / "prompts" / f"probe_{name}.jsonl")}
    for tag in ("l31b", "l3b"):
        g = D / "results" / f"{tag}__gen_{name}.json"
        c = D / "results" / f"{tag}__cand_{name}.json"
        if not g.exists():
            continue
        ex = 0
        for o in json.load(open(g)):
            s = re.search(r"(\d+)\s*-\s*(\d+)", o["raw_output"])
            ex += bool(s) and f"{int(s[1])}-{int(s[2])}" == pm[o["sample_idx"]]["score"]
        top = sum(o["cand_logp"][0] == max(o["cand_logp"]) for o in json.load(open(c))) if c.exists() else None
        out[tag] = {"n": len(pm), "greedy_exact": ex, "ranked_first": top}
    return out


def main():
    out = {"probes": {n: probes(n) for n in ("nflpool_known", "nflpool_unknown", "nfltest21", "nfltest25")},
           "manifest": json.loads((D / "nfl" / "prompts" / "manifest.json").read_text())}
    for test in TESTS:
        m = meta(test)
        out.setdefault("baselines", {})[test] = {
            "n": len(m), "constant_exact": 100 * Counter(x["score"] for x in m).most_common(1)[0][1] / len(m),
            **{k: rate(base_rows(test, f), "result_first") for k, f in BASELINES.items()}}
    for tag, name in MODELS.items():
        res_dir = D / "nfl" / "results" / tag
        mo = out[tag] = {"label": name}
        for test in TESTS:
            t = mo[test] = {}
            icl = rows(res_dir / f"icl__{test}.json", test)
            if icl:
                t["icl"] = {m_: round(rate(icl, m_), 1) for m_ in RULES + ("exact",)}
            runs = {}
            for cell in CELLS:
                rs = [rows(res_dir / f"{cell}_s{s}__{test}.json", test) for s in SEEDS]
                if not all(rs):
                    continue
                runs[cell] = rs
                # Answers with neither a label nor a score, all seeds; they count as wrong. Kept at the top level, apart from the cells.
                out.setdefault("no_answer", {}).setdefault(tag, {}).setdefault(test, {})[cell] = [
                    sum(x["t"] is None and x["g"] is None for x in r.values()) for r in rs]
                t[cell] = {m_: round(sum(rate(r, m_) for r in rs) / len(rs), 1) for m_ in RULES + ("exact",)}
                t[cell]["per_seed_exact"] = [round(rate(r, "exact"), 1) for r in rs]
                t[cell]["disagree"] = round(100 * sum(sum(x["t"] is not None and x["s"] is not None and x["t"] != x["s"]
                                                          for x in r.values()) for r in rs) / (len(rs) * len(rs[0])), 1)
                for b in ("favourite", "elo"):
                    ref = [base_rows(test, BASELINES[b])]
                    t[cell][f"vs_{b}"] = {rule: paired(rs, ref, rule) for rule in ("score_first", "result_first")}
            for pool in ("known", "unknown"):
                if f"{pool}_real" in runs and f"{pool}_fake" in runs:
                    t[f"twin_{pool}"] = {m_: pooled(runs[f"{pool}_real"], runs[f"{pool}_fake"], m_) for m_ in RULES + ("exact",)}
            if all(c in runs for c in CELLS):
                keys = sorted(set.intersection(*(set(r) for c in CELLS for r in runs[c])))
                d = [sum(int(r[k]["g"] == r[k]["gt"]) for r in runs["known_real"]) - sum(int(r[k]["g"] == r[k]["gt"]) for r in runs["known_fake"])
                     - sum(int(r[k]["g"] == r[k]["gt"]) for r in runs["unknown_real"]) + sum(int(r[k]["g"] == r[k]["gt"]) for r in runs["unknown_fake"])
                     for k in keys]
                t["interaction_exact"] = {"diff_pts": 100 * sum(d) / (len(SEEDS) * len(keys)), "p": exact_flip_p(d),
                                          "ci": boot_ci(d, len(SEEDS) * len(keys)), "n": len(keys)}
            if "known_real" in runs and "unknown_real" in runs:
                t["known_vs_unknown_real"] = {m_: pooled(runs["known_real"], runs["unknown_real"], m_) for m_ in RULES + ("exact",)}
    (HERE / "r9_x_nfl.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=str))

    print("probes:", json.dumps(out["probes"]))
    print("era:", json.dumps(out["manifest"].get("era"), default=str))
    for test, b in out["baselines"].items():
        print(f"{test}: n={b['n']} const {b['constant_exact']:.1f} fav {b['favourite']:.1f} market {b['market_prob']:.1f} "
              f"elo {b['elo']:.1f} home {b['always_home']:.1f}")
    for tag in MODELS:
        print("==", tag)
        for test in TESTS:
            t = out[tag][test]
            print(f" {test}")
            if "icl" in t:
                print(f"   icl          ex {t['icl']['exact']:5.1f} sf {t['icl']['score_first']:5.1f} rf {t['icl']['result_first']:5.1f}")
            for cell in CELLS:
                if cell in t:
                    c = t[cell]
                    vf = c["vs_favourite"]
                    print(f"   {cell:12s} ex {c['exact']:5.1f} {c['per_seed_exact']} sf {c['score_first']:5.1f} rf {c['result_first']:5.1f} "
                          f"dis {c['disagree']:4.1f} | vs fav sf {vf['score_first']['diff_pts']:+.1f} (p={vf['score_first']['p']:.3g}) "
                          f"rf {vf['result_first']['diff_pts']:+.1f} | vs elo sf {c['vs_elo']['score_first']['diff_pts']:+.1f}")
            for k in ("twin_known", "twin_unknown", "known_vs_unknown_real"):
                if k in t:
                    print(f"   {k:22s} ex {t[k]['exact']['diff_pts']:+.1f} (p={t[k]['exact']['p']:.3g}) "
                          f"sf {t[k]['score_first']['diff_pts']:+.1f} (p={t[k]['score_first']['p']:.3g})")
            if "interaction_exact" in t:
                i = t["interaction_exact"]
                print(f"   interaction ex {i['diff_pts']:+.1f} (p={i['p']:.3g}, CI {i['ci'][0]:.1f} to {i['ci'][1]:.1f})")


if __name__ == "__main__":
    main()
