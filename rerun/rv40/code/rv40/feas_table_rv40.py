"""Round rv40 feasibility: summarise the CPU job records (rv40/feas/out/model_<tag>.json) into one table per load. Technical numbers only.

    python3 -I feas_table_rv40.py OUT_DIR
"""
import glob
import json
import os
import sys

ORDER = ["l3b", "l31b", "mi", "mn", "ms", "q7b", "o7b", "p18", "p24", "f18", "f24"]
KEYS = [("T-a exact-format share", "T-a"), ("T-h format mass median", "T-h"), ("T-f window mass median", "T-f"),
        ("T-b' in-prompt end median", "T-b'"), ("T-b own-answer end median", "T-b"), ("T-c ids equal share", "T-c ids"),
        ("T-c median |lp diff|", "T-c lp"), ("finite", "finite"), ("diag: in-prompt end after example 2, median", "ex2 end (diag)")]


def fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return str(v)
    if abs(v) < 1e-3 and v != 0:
        return f"{v:.1e}"
    return f"{v:.3f}"


def main(d):
    recs = {}
    for f in sorted(glob.glob(os.path.join(d, "model_*.json"))):  # a _v2 file sorts after its v1 file and replaces it
        R = json.load(open(f))
        for t, M in R["models"].items():
            recs[t] = (R, M)
    for load in ("load_4bit", "load_bf16"):
        print(f"\n## {load}")
        print("| tag | " + " | ".join(k for _, k in KEYS) + " | terminal | seconds (load/score/greedy) | max RSS GB | node |")
        print("|" + "---|" * (len(KEYS) + 5))
        for t in ORDER:
            if t not in recs:
                continue
            R, M = recs[t]
            L = M.get(load)
            if not L or "gates" not in L:
                print(f"| {t} | error: {(L or {}).get('error', 'missing')[:120]} |")
                continue
            g = L["gates"]
            cells = []
            for k, _ in KEYS:
                if k not in g:
                    cells.append("n/a (v1)")
                    continue
                v = g[k]["value"]
                cells.append(f"{fmt(v)} ({g[k]['verdict']})")
            term = [s for k, s in KEYS if k in g and g[k]["verdict"] == "terminal"]
            dep = " CPU-DEPARTURE" if L.get("cpu_departure") else ""
            print(f"| {t} | " + " | ".join(cells) + f" | {', '.join(term) or 'none'}{dep} | {L['load_seconds']}/{L['score_seconds']}/"
                  f"{L['greedy_seconds']} | {L['max_rss_gb']} | {R['host']} |")
    print("\n## greedy answer shapes (digits as #), 4-bit")
    for t in ORDER:
        if t in recs and recs[t][1].get("load_4bit", {}).get("greedy"):
            print(t, [g["line_shape"] for g in recs[t][1]["load_4bit"]["greedy"]])
    print("\n## per item, 4-bit: window mass, number-only mass, median end prob, format mass, in-prompt end prob")
    for t in ORDER:
        if t in recs and recs[t][1].get("load_4bit", {}).get("items"):
            it = recs[t][1]["load_4bit"]["items"]
            print(t, {k: [fmt(v["window_mass"]), fmt(v["window_mass_number_only"]), fmt(v["end_prob_median"]), fmt(v["format_mass"]),
                          fmt(v["inprompt_end_prob"])] for k, v in it.items()})
    print("\n## 4-bit vs bfloat16 rank agreement (median Spearman of the window scores)")
    for t in ORDER:
        if t in recs:
            print(t, fmt(recs[t][1].get("spearman_4bit_bf16_median")))


if __name__ == "__main__":
    main(sys.argv[1])
