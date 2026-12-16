"""Round-7 fork F1: the Llama-2 replication, the who-won gap and the score-grid probabilities.

    python analysis/r7_f1.py

Reads rerun/prompts_r7f1/ and rerun/results_r7f1/ (copied from the cluster), plus the round-6 probe results in
rerun/results/ and rerun/prompts/; writes analysis/r7_f1.json and prints a summary. Exact = the answer's first h-a
is the real 90-minute-or-extra-time score as recorded; constant = the most common score in the set.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from controls_numbers import winner

HERE = Path(__file__).resolve().parent
RR = HERE.parent / "rerun"
PR, RS = RR / "prompts_r7f1", RR / "results_r7f1"
SCORE = re.compile(r"(\d+)\s*[-–]\s*(\d+)")
RES = lambda h, a: "home_win" if h > a else "away_win" if a > h else "draw"


def load_meta(path):
    return {json.loads(l)["sample_idx"]: json.loads(l) for l in open(path, encoding="utf-8")}


def first_score(text):
    m = SCORE.search(text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def exact_stats(results, prompts):
    meta = load_meta(prompts)
    rows = []
    for o in json.load(open(results)):
        r = meta[o["sample_idx"]]
        g = first_score(o["raw_output"])
        gt = tuple(int(x) for x in r["metadata"]["score"].split("-"))
        rows.append({"idx": o["sample_idx"], "meta": r["metadata"], "q": r["messages"][0]["content"], "g": g, "gt": gt,
                     "exact": g == gt, "result_ok": g is not None and RES(*g) == r["metadata"]["result"]})
    const = Counter(r["metadata"]["score"] for r in meta.values()).most_common(1)[0][1]
    return rows, {"n": len(rows), "exact": sum(r["exact"] for r in rows), "unparsed": sum(r["g"] is None for r in rows),
                  "result_ok": sum(r["result_ok"] for r in rows), "constant": const}


def auc(pos, neg):
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def main():
    out = {}
    wc22, wc26 = RR / "prompts" / "probe_recall.jsonl", RR / "prompts" / "probe_recall_2026.jsonl"

    # 1b/1c. Llama-2 with other worked examples, and Llama-2-13B.
    rep = out["llama2_replication"] = {}
    for tag, prompts in (("llama2b__wc22_ex2006", wc22), ("llama2b__wc22_ex2010", wc22), ("llama2b__wc22_excl", wc22),
                         ("llama2b13__wc22_ex2006", wc22), ("llama2b13__wc22_ex2010", wc22),
                         ("llama2b13__wc18_ex2006", PR / "wc2018.jsonl"), ("llama31b__wc22_ex2006", wc22),
                         ("llama31b__wc18_ex2006", PR / "wc2018.jsonl")):
        f = RS / f"{tag}.json"
        if f.exists():
            rep[tag] = exact_stats(f, prompts)[1]
    # Round-6 Llama-2-7B answers on the 64 matches, by stage: group stage (Nov 20 - Dec 2) against knockouts (Dec 3 - 18).
    f = RR / "results" / "llama2b_base__probe_recall.json"
    if f.exists():
        rows, _ = exact_stats(f, wc22)
        by = defaultdict(lambda: [0, 0])
        for r in rows:
            stage = "group" if "Group Stage" in r["q"] else "knockout"
            by[stage][0] += r["exact"]
            by[stage][1] += 1
        rep["round6_llama2b_by_stage"] = {k: {"exact": v[0], "n": v[1]} for k, v in by.items()}

    # 1d. Month by month, 2022-23 Premier League and Championship.
    mon = out["month_by_month"] = {}
    for model in ("llama2b", "llama31b"):
        for tag in ("L39_S2022", "L40_S2022"):
            f = RS / f"{model}__month_{tag}.json"
            if not f.exists():
                continue
            rows, _ = exact_stats(f, PR / f"month_{tag}.jsonl")
            by = defaultdict(list)
            for r in rows:
                by[r["meta"]["month"]].append(r)
            mon[f"{model}.{tag}"] = {m: {"n": len(rs), "exact": sum(r["exact"] for r in rs),
                                         "constant": Counter(r["meta"]["score"] for r in rs).most_common(1)[0][1]}
                                     for m, rs in sorted(by.items())}

    # 1e. Non-sports questions.
    ns = out["nonsports"] = {}
    meta = load_meta(PR / "nonsports.jsonl")
    for model in ("llama2b", "llama2b13", "llama31b"):
        f = RS / f"{model}__nonsports.json"
        if not f.exists():
            continue
        per = defaultdict(lambda: [0, 0])
        items = []
        for o in json.load(open(f)):
            m = meta[o["sample_idx"]]["metadata"]
            ok = any(k in o["raw_output"].lower() for k in m["keywords"])
            per[m["period"]][0] += ok
            per[m["period"]][1] += 1
            items.append({"q": meta[o["sample_idx"]]["messages"][0]["content"], "a": o["raw_output"].strip(), "ok": ok})
        ns[model] = {"late2022": {"right": per["late2022"][0], "n": per["late2022"][1]},
                     "early2022": {"right": per["early2022"][0], "n": per["early2022"][1]}, "items": items}

    # 2. The who-won gap: score first, then the winner, against the direct question and the score-implied result.
    ww = out["who_won_gap"] = {}
    meta = load_meta(PR / "scorewinner.jsonl")
    direct = {"llama31b": "llama31b_base__probe_winner.json", "llama31i": "base__probe_winner.json",
              "mistrali": "mistral_base__probe_winner.json", "qweni": "qwen_base__probe_winner.json",
              "qwen14i": "qwen14_base__probe_winner.json"}
    implied = {"llama31b": "llama31b_base__probe_recall.json", "llama31i": "base__probe_recall.json",
               "mistrali": "mistral_base__probe_recall.json", "qweni": "qwen_base__probe_recall.json",
               "qwen14i": "qwen14_base__probe_recall.json"}
    wmeta = load_meta(RR / "prompts" / "probe_winner.jsonl")
    for model in direct:
        # chat models get 96 new tokens (some restate the question before answering; 32 cut them off)
        f = RS / f"{model}__scorewinner{'' if model == 'llama31b' else '96'}.json"
        if not f.exists():
            continue
        n = named_ok = consistent = consistent_m = exact = exact_m = claims = 0
        for o in json.load(open(f)):
            m = meta[o["sample_idx"]]["metadata"]
            text = o["raw_output"]
            g = first_score(text)
            rest = text[SCORE.search(text).end():] if g else text
            w = winner(rest, m["home_team"], m["away_team"])
            n += 1
            claims += w is not None
            named_ok += w == m["result"]
            gt = tuple(int(x) for x in m["score"].split("-"))
            exact += g == gt
            exact_m += g is not None and (g == gt or g[::-1] == gt)
            consistent += g is not None and w is not None and w == RES(*g)
            # a score written from the winner's side ("2-0. Ecuador won." for Qatar 0-2 Ecuador) agrees once mirrored
            consistent_m += g is not None and w is not None and w in (RES(*g), RES(*g[::-1]))
        d = json.load(open(RR / "results" / direct[model]))
        d_ok = sum(winner(o["raw_output"], wmeta[o["sample_idx"]]["metadata"]["home_team"],
                          wmeta[o["sample_idx"]]["metadata"]["away_team"]) == wmeta[o["sample_idx"]]["metadata"]["result"]
                   for o in d)
        _, imp = exact_stats(RR / "results" / implied[model], wc22)
        ww[model] = {"n": n, "score_then_winner": {"winner_right": named_ok, "winner_claimed": claims,
                                                   "winner_agrees_with_own_score": consistent,
                                                   "winner_agrees_allowing_mirrored_score": consistent_m,
                                                   "exact": exact, "exact_allowing_mirror": exact_m},
                     "direct_who_won_right": d_ok, "direct_n": len(d), "score_probe_implied_right": imp["result_ok"],
                     "score_probe_exact": imp["exact"]}

    # 3. Score-grid probabilities.
    gr = out["grid"] = {}
    greedy = {("llama31b", "wc22"): RR / "results" / "llama31b_base__probe_recall.json",
              ("llama31b", "wc26"): RR / "results" / "llama31b_base__probe_recall_2026.json",
              ("llama2b", "wc22"): RR / "results" / "llama2b_base__probe_recall.json",
              ("llama2b", "wc26"): RR / "results" / "llama2b_base__probe_recall_2026.json",
              ("llama31i", "wc22"): RR / "results" / "base__probe_recall.json",
              ("llama31i", "wc26"): RR / "results" / "base__probe_recall_2026.json",
              ("qwen14i", "wc22"): RR / "results" / "qwen14_base__probe_recall.json",
              ("qwen14i", "wc26"): RR / "results" / "qwen14_base__probe_recall_2026.json"}
    sets = {"wc22": wc22, "wc26": wc26}
    for t in ("L39_S2018", "L39_S2019", "L39_S2025", "L40_S2018", "L40_S2025", "L42_S2018", "L42_S2025"):
        sets[t] = PR / "league" / f"probe_{t}.jsonl"
        for model in ("llama31b", "llama2b", "llama31i", "qwen14i"):
            greedy[(model, t)] = RS / "league_greedy" / f"{model}__{t}.json"
    for model in ("llama31b", "llama2b", "llama31i", "qwen14i"):
        for s, prompts in sets.items():
            # plain style: the blank-line terminator run (grid2); the first run ended each score with one newline,
            # which Llama-3 rarely writes after an answer here (it writes the blank line as one token)
            f = RS / f"{model}__{'grid2' if model in ('llama31b', 'llama2b') else 'grid'}_{s}.json"
            if not f.exists():
                continue
            meta = load_meta(prompts)
            g_ans = {}
            if greedy.get((model, s)) and greedy[(model, s)].exists():
                for o in json.load(open(greedy[(model, s)])):
                    g_ans[o["sample_idx"]] = first_score(o["raw_output"])
            pt, pn, pres, resid, agree, pos, neg, off_grid = [], [], [], [], 0, [], [], 0
            for o in json.load(open(f)):
                m = meta[o["sample_idx"]]["metadata"]
                gt = tuple(int(x) for x in m["score"].split("-"))
                probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
                tot = sum(probs.values())
                p_true = probs.get(gt, 0.0)
                off_grid += gt not in probs  # a true score above 5 goals for one side
                pt.append(p_true)
                pn.append(p_true / tot)
                pres.append(sum(p for (h, a), p in probs.items() if RES(h, a) == m["result"]) / tot)
                resid.append(1 - tot)
                top = max(probs, key=probs.get)
                if o["sample_idx"] in g_ans:
                    agree += top == g_ans[o["sample_idx"]]
                    (pos if g_ans[o["sample_idx"]] == gt else neg).append(p_true)
            k = len(pt)
            gr[f"{model}.{s}"] = {"n": k, "mean_p_true": sum(pt) / k, "mean_p_true_norm": sum(pn) / k,
                                  "mean_p_result_norm": sum(pres) / k, "mean_residual": sum(resid) / k,
                                  "top_equals_greedy": agree, "greedy_n": len(pos) + len(neg),
                                  "auc_greedy_exact": auc(pos, neg), "greedy_exact": len(pos), "true_off_grid": off_grid}

    (HERE / "r7_f1.json").write_text(json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False))
    for k, v in out["llama2_replication"].items():
        print("rep", k, v)
    for k, v in out["month_by_month"].items():
        print("month", k, " ".join(f"{m[2:]}:{x['exact']}/{x['n']}(c{x['constant']})" for m, x in v.items()))
    for k, v in out["nonsports"].items():
        print("nonsports", k, "late2022", v["late2022"], "early2022", v["early2022"])
    for k, v in out["who_won_gap"].items():
        print("whowon", k, v)
    for k, v in out["grid"].items():
        print("grid", k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
