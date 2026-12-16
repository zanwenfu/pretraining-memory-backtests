"""Numbers from the cluster reruns: retrained adapters (three seeds), the score-first-order
ablation, full masking, the 2026 World Cup and the closed-book probe.

    python analysis/rerun_numbers.py --repo <football-llm-scaling checkout>

Reads rerun/results/*.json (copied from the cluster) and rerun/prompts*/; writes
analysis/rerun_numbers.json. Conventions match compute_numbers.py: score-first reads the
result from the score when it parses, result-first from the stated result, coherent needs
both to agree with the truth; exact recall is the share of answers whose score is the real one.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RR = HERE.parent / "rerun"
SETS = {  # result-file suffix -> (prompt file the sample_idx refers to, label)
    "eval": ("prompts/eval.jsonl", "2022"),
    "fullmask": ("prompts/eval.jsonl", "2022 identity-masked"),
    "eval2026": ("prompts2026/eval.jsonl", "2026"),
    "fullmask2026": ("prompts2026/eval.jsonl", "2026 identity-masked"),
}
SEEDS = (42, 43, 44)
MODELS = ("", "qwen_", "qwen14_", "mistral_", "olmo_")  # result-tag prefix per base model; Llama-3.1-8B has none


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def exact_flip_p(d):
    dist = {0: 1}
    for v in (abs(x) for x in d if x):
        nxt = Counter()
        for s, w in dist.items():
            nxt[s + v] += w
            nxt[s - v] += w
        dist = nxt
    obs = abs(sum(d))
    return sum(w for s, w in dist.items() if abs(s) >= obs - 1e-9) / sum(dist.values())


def fisher_p(a, b, c, d):
    """Two-sided Fisher exact test on the 2x2 table [[a, b], [c, d]]."""
    r1, c1, n = a + b, a + c, a + b + c + d
    pr = lambda x: math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)
    obs = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, r1 + c1 - n), min(r1, c1) + 1) if pr(x) <= obs * (1 + 1e-9)))


def boot_ci(d, denom, b=10_000, seed=0):
    """95% percentile interval, in points, for 100 * sum(d) / denom, resampling matches."""
    rng = random.Random(seed)
    k = len(d)
    means = sorted(100 * sum(d[rng.randrange(k)] for _ in range(k)) / denom for _ in range(b))
    return [means[int(0.025 * b)], means[int(0.975 * b) - 1]]


def load_rows(path, prompts, parse_output):
    meta = [json.loads(line)["metadata"] for line in open(RR / prompts, encoding="utf-8")]
    rows = []
    for r in json.load(open(path)):
        m = meta[r["sample_idx"]]
        # Mistral sometimes escapes the underscore (home\_win) as in Markdown; no other model does.
        p = parse_output(r["raw_output"].replace("\\_", "_"))
        gh, ga = (int(x) for x in m["score"].split("-"))
        rows.append({"match": m["fixture_id"], "anon": bool(m["anonymized"]) or "fullmask" in path.name,
                     "y": m["result"], "gt": (gh, ga),
                     "t": p.text_label.value if p.text_label else None,
                     "s": p.score_label.value if p.score_label else None,
                     "g": (p.home_goals, p.away_goals) if p.home_goals is not None else None})
    return rows


def correct(r, rule):
    if rule == "score_first":
        return (r["s"] if r["s"] is not None else r["t"]) == r["y"]
    if rule == "result_first":
        return (r["t"] if r["t"] is not None else r["s"]) == r["y"]
    if rule == "stated":  # the Prediction line only; a missing one counts as wrong, with no fall back to the score
        return r["t"] is not None and r["t"] == r["y"]
    return r["t"] is not None and r["t"] == r["s"] == r["y"]


RULES = ("score_first", "result_first", "coherent")


def summary(rows):
    n = len(rows)
    out = {"n": n}
    for rule in RULES:
        k = sum(correct(r, rule) for r in rows)
        out[rule] = {"k": k, "rate": k / n, "wilson": wilson(k, n)}
    ex = sum(r["g"] == r["gt"] for r in rows)
    out["exact"] = {"k": ex, "rate": ex / n, "wilson": wilson(ex, n)}
    out["home_share"] = sum((r["s"] if r["s"] else r["t"]) == "home_win" for r in rows) / n
    out["home_share_stated"] = sum(r["t"] == "home_win" for r in rows) / n
    dis = [r for r in rows if r["t"] and r["s"] and r["t"] != r["s"]]
    out["disagree"] = {"n": len(dis), "score_right": sum(r["s"] == r["y"] for r in dis),
                       "text_right": sum(r["t"] == r["y"] for r in dis)}
    rec = [r for r in rows if r["g"] == r["gt"]]
    out["exact_contradicted"] = sum(1 for r in rec if r["t"] and r["t"] != r["s"])
    out["always_home"] = sum(r["y"] == "home_win" for r in rows) / n
    return out


def paired(rows_a, rows_b):
    """Per-match gap tests between two conditions on the same prompts."""
    a = {(r["match"], r["anon"]): r for r in rows_a}
    b = {(r["match"], r["anon"]): r for r in rows_b}
    keys = sorted(set(a) & set(b))
    out = {"n": len(keys)}
    per = {rule: Counter() for rule in RULES}
    for k in keys:
        for rule in RULES:
            per[rule][k[0]] += int(correct(a[k], rule)) - int(correct(b[k], rule))
    for rule in RULES:
        d = list(per[rule].values())
        out[rule] = {"diff_pts": 100 * sum(d) / len(keys), "p": exact_flip_p(d)}
    swing = [per["score_first"][m] - per["result_first"][m] for m in per["score_first"]]
    out["swing"] = {"pts": 100 * sum(swing) / len(keys), "p": exact_flip_p(swing)}
    per["swing"] = Counter(dict(zip(per["score_first"], swing)))
    return out, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    res = RR / "results"
    PER = {}  # per-match gaps behind each comparison, for the pooled seed tests
    N = {}
    data = {}
    for f in sorted(res.glob("*__*.json")):
        tag, suffix = f.stem.split("__", 1)
        if suffix not in SETS:
            continue
        rows = load_rows(f, SETS[suffix][0], parse_output)
        data[(tag, suffix)] = rows
        for half in ("named", "anon"):
            rs = [r for r in rows if r["anon"] == (half == "anon")]
            if rs:
                N[f"{tag}.{suffix}.{half}"] = summary(rs)

    # Comparisons with ICL on the same prompts, per half, per seed.
    # References: the same base model's ICL with the original demonstrations ("icl") and with two more
    # draws ("icl_d43", "icl_d44"), and always predicting a home win ("home").
    for (tag, suffix), rows in data.items():
        pfx = next(m for m in MODELS[::-1] if tag.startswith(m))
        for ref in ("icl", "icl_d43", "icl_d44", "home"):
            if ref == "home":
                ref_rows = [dict(r, t="home_win", s="home_win") for r in rows]
            elif tag.startswith(pfx + "icl") or (pfx + ref, suffix) not in data:
                continue
            else:
                ref_rows = data[(pfx + ref, suffix)]
            for half in ("named", "anon"):
                a = [r for r in rows if r["anon"] == (half == "anon")]
                b = [r for r in ref_rows if r["anon"] == (half == "anon")]
                if a and b:
                    N[f"{tag}_vs_{ref}.{suffix}.{half}"], PER[(tag, suffix, half, ref)] = paired(a, b)

    # Seed means for the retrained adapters.
    for model, variant, n in ((m, v, n) for m in MODELS
                              for v, n in (("std", 48), ("std", 96), ("std", 192), ("scorefirst", 192),
                                           ("idmask", 192))):
        variant = model + variant
        for suffix in SETS:
            for half in ("named", "anon"):
                keys = [f"{variant}_n{n}_s{s}.{suffix}.{half}" for s in SEEDS]
                if not all(k in N for k in keys):
                    continue
                agg = {}
                for metric in RULES + ("exact",):
                    vals = [100 * N[k][metric]["rate"] for k in keys]
                    agg[metric] = {"mean": statistics.mean(vals), "sd": statistics.stdev(vals), "per_seed": vals}
                swings = [N.get(f"{variant}_n{n}_s{s}_vs_icl.{suffix}.{half}", {}).get("swing") for s in SEEDS]
                if all(swings):
                    agg["swing"] = {"per_seed": [w["pts"] for w in swings], "p": [w["p"] for w in swings],
                                    "mean": statistics.mean(w["pts"] for w in swings)}
                # Pooled over seeds: sum each match's gap over the three seeds, then the exact
                # sign-flip test over matches, so each match still counts once. The interval is a
                # bootstrap over matches (10,000 resamples) of the mean gap.
                for ref in ("icl", "icl_d43", "icl_d44", "home"):
                    pers = [PER.get((f"{variant}_n{n}_s{s}", suffix, half, ref)) for s in SEEDS]
                    if not all(pers):
                        continue
                    n_items = N[f"{variant}_n{n}_s{SEEDS[0]}_vs_{ref}.{suffix}.{half}"]["n"]
                    pooled = agg[f"pooled_vs_{ref}"] = {}
                    for rule in RULES + ("swing",):
                        tot = Counter()
                        for per in pers:
                            tot.update(per[rule])
                        d = [tot[m] for m in pers[0][rule]]
                        pooled[rule] = {"diff_pts": 100 * sum(d) / (len(SEEDS) * n_items), "p": exact_flip_p(d),
                                        "ci": boot_ci(d, len(SEEDS) * n_items)}
                N[f"{variant}_n{n}.mean.{suffix}.{half}"] = agg

    # Closed-book probe of each base model.
    for model in MODELS:
        pr = res / f"{model}base__probe_recall.json"
        if not pr.exists():
            continue
        q = {json.loads(line)["sample_idx"]: json.loads(line)["metadata"] for line in open(RR / "prompts/probe_recall.jsonl")}
        ex = mirror = 0
        known = set()
        for o in json.load(open(pr)):
            m = q[o["sample_idx"]]
            s = re.search(r"(\d+)\s*[-–]\s*(\d+)", o["raw_output"])
            gh, ga = (int(x) for x in m["score"].split("-"))
            if s:
                h, a = int(s.group(1)), int(s.group(2))
                if (h, a) == (gh, ga):
                    ex += 1
                    known.add(m["fixture_id"])
                mirror += (a, h) == (gh, ga) and gh != ga
        N[f"{model}probe_recall"] = {"exact": ex, "n": len(q), "mirror": mirror, "wilson": wilson(ex, len(q))}
        for tag in ([f"{model}std_n192_s{s}" for s in SEEDS] + [f"{model}std_n96_s42"]
                    + (["n384"] if not model else [])):
            if (tag, "eval") in data:
                rec = {r["match"] for r in data[(tag, "eval")] if not r["anon"] and r["g"] == r["gt"]}
                both, n_all = len(rec & known), len(q)
                N[f"probe_overlap.{tag}"] = {"recalled": len(rec), "of_which_base_knows": both,
                                             "base_knows": len(known),
                                             "fisher_p": fisher_p(both, len(known) - both, len(rec) - both,
                                                                  n_all - len(known) - len(rec) + both)}
        # Which named matches each seed recalls: how far the seeds agree.
        sets = [{r["match"] for r in data[(f"{model}std_n192_s{s}", "eval")] if not r["anon"] and r["g"] == r["gt"]}
                for s in SEEDS if (f"{model}std_n192_s{s}", "eval") in data]
        if len(sets) == len(SEEDS):
            N[f"{model}recall_sets.std_n192"] = {"all": len(set.intersection(*sets)), "any": len(set.union(*sets))}
        # The same probe, asked about the 192 training matches.
        pt, qt = res / f"{model}base__probe_recall_train.json", RR / "prompts/probe_recall_train.jsonl"
        if pt.exists() and qt.exists():
            meta = {json.loads(line)["sample_idx"]: json.loads(line)["metadata"] for line in open(qt)}
            ex = 0
            for o in json.load(open(pt)):
                s = re.search(r"(\d+)\s*[-–]\s*(\d+)", o["raw_output"])
                ex += bool(s) and (int(s.group(1)), int(s.group(2))) == tuple(int(x) for x in meta[o["sample_idx"]]["score"].split("-"))
            N[f"{model}probe_recall_train"] = {"exact": ex, "n": len(meta), "best_constant_exact":
                                               Counter(m["score"] for m in meta.values()).most_common(1)[0][1]}
    # Reruns against the original outputs on the same named prompts: how often the stated result,
    # and the result implied by the score, are the same.
    for tag, fname in (("icl", "icl_predictions.json"), ("std_n192_s42", "scaling_predictions_n192.json")):
        f = res / f"{tag}__eval.json"
        if not f.exists():
            continue
        orig = {r["sample_idx"]: parse_output(r.get("raw_output", ""))
                for r in json.loads((args.repo / "results" / "raw" / fname).read_text()) if not r["is_anon"]}
        new = {r["sample_idx"]: parse_output(r["raw_output"].replace("\\_", "_")) for r in json.load(open(f))}
        idx = sorted(set(orig) & set(new))
        lab = lambda x: x.value if x else None
        N[f"rerun_vs_original.{tag}"] = {
            "n": len(idx),
            "same_stated": sum(lab(orig[i].text_label) == lab(new[i].text_label) for i in idx),
            "same_score_result": sum(lab(orig[i].score_label) == lab(new[i].score_label) for i in idx)}

    # Baselines that ignore the prompt, per test year (named rows; each match once).
    for year, f in (("2022", "prompts/eval.jsonl"), ("2026", "prompts2026/eval.jsonl")):
        ms = [m for m in (json.loads(line)["metadata"] for line in open(RR / f)) if not m["anonymized"]]
        N[f"baseline.{year}"] = {"n": len(ms),
                                 "best_constant_exact": Counter(m["score"] for m in ms).most_common(1)[0][1],
                                 "always_home": sum(m["result"] == "home_win" for m in ms) / len(ms)}

    # Re-identification: given only the venue, stage and both coaches, name the two teams
    # (the assistant turn is prefilled with "Best guess:", since the model otherwise declines).
    rp = res / "base__probe_reid_prefill.json"
    if rp.exists():
        alias = {"united states": "usa", "korea republic": "south korea", "ir iran": "iran"}
        norm = lambda t: alias.get(t.strip().lower(), t.strip().lower())
        q = {json.loads(line)["sample_idx"]: json.loads(line)["metadata"]
             for line in open(RR / "prompts/probe_reid_prefill.jsonl")}
        both = one = 0
        for o in json.load(open(rp)):
            m = q[o["sample_idx"]]
            named = {norm(t) for t in re.split(r"\s+vs\.?\s+", o["raw_output"].strip().splitlines()[0])}
            hits = len(named & {norm(m["home_team"]), norm(m["away_team"])})
            both += hits == 2
            one += hits >= 1
        k = len({norm(t) for m in q.values() for t in (m["home_team"], m["away_team"])})
        pairs = k * (k - 1) / 2  # a uniform guess of two distinct teams from the tournament
        N["probe_reid"] = {"both": both, "at_least_one": one, "n": len(q), "teams": k,
                           "chance_both": len(q) / pairs, "chance_one": len(q) * (1 - (k - 2) * (k - 3) / 2 / pairs)}
    (HERE / "rerun_numbers.json").write_text(json.dumps(N, indent=1, sort_keys=True))
    print(f"wrote rerun_numbers.json ({len(N)} keys) from {len(data)} result files")


if __name__ == "__main__":
    main()
