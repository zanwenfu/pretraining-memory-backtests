"""Round-8 H2: the 2x2 on a second league pair, plus the masked-training arm, for each model run.

    python analysis/r8_h2.py --repo <football-llm-scaling checkout>

Reads rerun/r8h2/prompts (copied from the cluster's data/prompts_r8h2/pair), rerun/r8h2/results/<model>/ and the
closed-book probes in rerun/r8h2/probe/. Writes analysis/r8_h2.json. Conventions as in r7_f2_numbers.py and
r7_f2_checks.py (imported, unchanged): exact = the written score is the real score; seeds pooled per match;
exact sign-flip tests.

- Probes: per model and league-season, greedy exact against the constant guess, and the mean score-grid
  probability of the true score normalised over the 0-5 grid (chance about 1/36 to 1/15).
- Per model and test: each cell's rates; real-minus-fake twins for known, unknown and knownmask training;
  the interaction (known twin minus unknown twin, per match, sign-flip); every cell against Elo; known-real
  against knownmask-real (same matches, same targets, names shown or hidden in training).
- Criteria from notes/scaleup_round8.md: S1 (interaction >= 10 points, p < 0.01, known test, exact),
  S3 (knownmask twin within 5 points), S4 (after the cutoff, known-real vs knownmask-real winner within 6 points).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from r7_f2_checks import paired
from r7_f2_numbers import hit, pooled
from rerun_numbers import RR, RULES, exact_flip_p, load_rows, summary, wilson

HERE = Path(__file__).resolve().parent
D = RR / "r8h2"
CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake", "knownmask_real", "knownmask_fake")
SEEDS = (42, 43, 44)
TESTS = ("test_known19", "test_known19_mask", "test_unknown19", "test_unknown19_mask", "test_known25", "test_known25_mask")


def rows_for(model, tag, test, parse_output):
    f = D / "results" / model / f"{tag}__{test}.json"
    return {r["match"]: r for r in load_rows(f, f"r8h2/prompts/{test}.jsonl", parse_output)} if f.exists() else None


def elo_rows(test):
    out = {}
    for line in open(D / "prompts" / f"{test}.jsonl"):
        m = json.loads(line)["metadata"]
        pick = "home_win" if m["elo_h"] + 60 >= m["elo_a"] else "away_win"
        out[m["fixture_id"]] = {"y": m["result"], "t": pick, "s": pick, "g": None, "gt": None}
    return out


def interaction(kr, kf, ur, uf):
    """Per match: (known real - known fake) - (unknown real - unknown fake), exact, seeds pooled."""
    keys = sorted(set.intersection(*(set(x) for x in kr + kf + ur + uf)))
    d = [sum(hit(a[k], "exact") for a in kr) - sum(hit(a[k], "exact") for a in kf)
         - sum(hit(a[k], "exact") for a in ur) + sum(hit(a[k], "exact") for a in uf) for k in keys]
    return {"diff_pts": 100 * sum(d) / (len(kr) * len(keys)), "p": exact_flip_p(d), "n": len(keys)}


def probes():
    out = {}
    for f in sorted((D / "probe").glob("*__gen_*.json")):
        model, s = f.stem.split("__gen_")
        meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(D / "prompts_probe" / f"probe_{s}.jsonl")}
        ans = {o["sample_idx"]: (o["raw_output"].strip().split() or [""])[0].rstrip(".,").replace("–", "-")
               for o in json.load(open(f))}
        n = len(ans)
        const = Counter(m["score"] for m in meta.values()).most_common(1)[0][1]
        res = {"n": n, "greedy_exact": sum(ans[i] == meta[i]["score"] for i in ans), "constant": const}
        g = D / "probe" / f"{model}__grid_{s}.json"
        if g.exists():
            pn = []
            for o in json.load(open(g)):
                probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
                gt = tuple(int(x) for x in meta[o["sample_idx"]]["score"].split("-"))
                pn.append(probs.get(gt, 0.0) / sum(probs.values()))
            res["mean_p_true_norm"] = sum(pn) / len(pn)
        out[f"{model}.{s}"] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    out = {"probes": probes()} if (D / "probe").exists() else {}
    for mdir in sorted(p for p in (D / "results").iterdir() if p.is_dir()) if (D / "results").exists() else []:
        model = mdir.name
        res_m = out[model] = {}
        for test in TESTS:
            if not (D / "prompts" / f"{test}.jsonl").exists():
                continue
            meta = [json.loads(line)["metadata"] for line in open(D / "prompts" / f"{test}.jsonl")]
            n = len(meta)
            elo = elo_rows(test)
            res = res_m[test] = {"n": n, "constant_exact": Counter(m["score"] for m in meta).most_common(1)[0][1] / n,
                                 "always_home": sum(m["result"] == "home_win" for m in meta) / n,
                                 "elo": sum(e["t"] == e["y"] for e in elo.values()) / n}
            icl = rows_for(model, "icl", test, parse_output)
            if icl:
                res["icl"] = summary(list(icl.values()))
            runs = {}
            for cell in CELLS:
                rs = [rows_for(model, f"{cell}_s{s}", test, parse_output) for s in SEEDS]
                rs = [r for r in rs if r]
                if not rs:
                    continue
                runs[cell] = rs
                sums = [summary(list(r.values())) for r in rs]
                res[cell] = {"seeds": len(rs), "per_seed_exact": [s["exact"]["k"] for s in sums],
                             "mean": {m: sum(s[m]["rate"] for s in sums) / len(sums) for m in RULES + ("exact",)},
                             "vs_elo": {rule: paired(rs, [elo], rule) for rule in RULES}}
            for pool in ("known", "unknown", "knownmask"):
                a, b = runs.get(f"{pool}_real"), runs.get(f"{pool}_fake")
                if a and b and len(a) == len(b):
                    res[f"twin_{pool}"] = {m: pooled(a, b, m) for m in RULES + ("exact",)}
            if all(c in runs for c in CELLS[:4]) and len({len(runs[c]) for c in CELLS[:4]}) == 1:
                res["interaction"] = interaction(*(runs[c] for c in CELLS[:4]))
            for other in ("knownmask_real", "unknown_real"):
                if "known_real" in runs and other in runs and len(runs["known_real"]) == len(runs[other]):
                    res[f"known_real_vs_{other}"] = {m: pooled(runs["known_real"], runs[other], m) for m in RULES + ("exact",)}
        k19, k25, k25m = res_m.get("test_known19", {}), res_m.get("test_known25", {}), res_m.get("test_known25_mask", {})
        crit = res_m["criteria"] = {}
        if "interaction" in k19:
            i = k19["interaction"]
            crit["S1"] = {"interaction_pts": i["diff_pts"], "p": i["p"], "met": i["diff_pts"] >= 10 and i["p"] < 0.01}
        if "twin_knownmask" in k19:
            t = k19["twin_knownmask"]["exact"]
            crit["S3"] = {"knownmask_twin_pts": t["diff_pts"], "p": t["p"], "met": abs(t["diff_pts"]) <= 5}
        s4 = {}
        for name, r in (("named", k25), ("masked", k25m)):
            v = r.get("known_real_vs_knownmask_real")
            if v:
                s4[name] = {rule: (v[rule]["diff_pts"], v[rule]["p"]) for rule in ("score_first", "result_first")}
        if s4:
            crit["S4"] = {**s4, "within_6": all(abs(x[0]) <= 6 for d in s4.values() for x in d.values())}

    (HERE / "r8_h2.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for k, v in out.get("probes", {}).items():
        print(f"probe {k:28s} greedy {v['greedy_exact']}/{v['n']} (const {v['constant']})"
              f" P(true) {v.get('mean_p_true_norm', float('nan')):.3f}")
    for model, res_m in out.items():
        if model == "probes":
            continue
        print(f"== {model}")
        for test, res in res_m.items():
            if test == "criteria":
                continue
            line = [f"{test:20s} n={res['n']} const {100 * res['constant_exact']:.0f}% home {100 * res['always_home']:.0f}% elo {100 * res['elo']:.0f}%"]
            if "icl" in res:
                line.append(f"icl ex {100 * res['icl']['exact']['rate']:.1f} sf {100 * res['icl']['score_first']['rate']:.1f}")
            for cell in CELLS:
                if cell in res:
                    m = res[cell]["mean"]
                    line.append(f"{cell:15s} ({res[cell]['seeds']}s) ex {100 * m['exact']:.1f} sf {100 * m['score_first']:.1f} "
                                f"rf {100 * m['result_first']:.1f} | vs Elo sf {res[cell]['vs_elo']['score_first']['diff_pts']:+.1f}")
            for key in ("twin_known", "twin_unknown", "twin_knownmask", "known_real_vs_knownmask_real", "known_real_vs_unknown_real"):
                if key in res:
                    t = res[key]
                    line.append(f"{key:30s} ex {t['exact']['diff_pts']:+.1f} (p={t['exact']['p']:.3g}) "
                                f"sf {t['score_first']['diff_pts']:+.1f} (p={t['score_first']['p']:.3g}) "
                                f"rf {t['result_first']['diff_pts']:+.1f} (p={t['result_first']['p']:.3g})")
            if "interaction" in res:
                line.append(f"interaction ex {res['interaction']['diff_pts']:+.1f} (p={res['interaction']['p']:.3g})")
            print("\n  ".join(line))
        print("  criteria:", json.dumps(res_m["criteria"]))


if __name__ == "__main__":
    main()
