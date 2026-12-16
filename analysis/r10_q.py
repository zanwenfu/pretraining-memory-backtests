"""Round 10, fork Q: closed-book probe of resolved forecasting questions (Autocast 2016-2022, ForecastBench floor).

    python analysis/r10_q.py [--results rerun/r10q/results/probe] [--prompts rerun/r10q/prompts/probe]

For each model (file prefix) and stratum: AUC of the yes-minus-no margin, with a bootstrap 95% interval over
questions; the negation-pair share (Autocast true/false); multiple-choice top-1 accuracy; the crowd's AUC at mid-life
(Autocast) or the market price at freeze (ForecastBench) on the same questions, with the paired bootstrap of the
model-minus-crowd difference. Applies the qualification rule fixed in notes/predictions_r10_Q.md.

The 2x2 (amendment 1), when results exist under rerun/r10q/results/2x2/<model>/: per model and test, each cell's
accuracy on surprise questions, on expected questions and overall, and its AUC, seeds averaged; the base model's;
the crowd's AUC on the same questions. The interaction (known_real - known_fake) - (unknown_real - unknown_fake) on
surprise accuracy, per question with seeds summed: exact two-sided sign-flip test, bootstrap 95% interval, and Holm
over the models on the known test. The domain check: the known-test interaction plus the unknown-test interaction
(the second is negative under the account where training simply transfers better to its own pool), bootstrap interval.
Writes analysis/r10_q.json ({"probe": ..., "2x2": ...}).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from rerun_numbers import boot_ci, exact_flip_p

HERE = Path(__file__).resolve().parent
RR = HERE.parent / "rerun" / "r10q"
TF = ("ac_tf_famous", "ac_tf_obscure", "fb_market")
B = 2000


def pairs(score, y):
    """Comparison matrix of positives (rows) against negatives (columns): 1 if higher, 0.5 if tied, else 0."""
    sc, y = np.asarray(score, float), np.asarray(y, bool)
    return (sc[y][:, None] > sc[~y][None, :]) + 0.5 * (sc[y][:, None] == sc[~y][None, :]), y


def auc(score, y, w=None):
    """Mann-Whitney AUC, optionally with item weights (bootstrap counts). None if one class is empty."""
    c, y = pairs(score, y)
    if c.size == 0:
        return None
    w = np.ones(len(y)) if w is None else w
    wp, wn = w[y], w[~y]
    den = wp.sum() * wn.sum()
    return float(wp @ c @ wn / den) if den else None


def boot(n, stat, rng):
    """95% percentile interval of stat(weights) over B bootstrap resamples of n items (undefined resamples skipped)."""
    vals = [v for v in (stat(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(B))
            if v is not None]
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]] if vals else None


def logit_fit(X, y, iters=50):
    """Logistic regression by Newton's method; returns (coefficients, log-likelihood)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        h = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(h, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-X @ beta)), 1e-12, 1 - 1e-12)
    return beta, float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def beyond_crowd(margin, crowd, y):
    """Does the model's margin predict the outcome beyond the crowd's forecast? Outcome ~ crowd log-odds (clipped to
    [0.01, 0.99]) + standardised margin; the margin's coefficient and the likelihood-ratio test of adding it (1 df).
    Added after the first probe results (exploratory, not in the rule fixed beforehand)."""
    c = np.clip(np.asarray(crowd, float), 0.01, 0.99)
    m = np.asarray(margin, float)
    one = np.ones(len(m))
    _, ll0 = logit_fit(np.column_stack([one, np.log(c / (1 - c))]), y)
    beta, ll1 = logit_fit(np.column_stack([one, np.log(c / (1 - c)), (m - m.mean()) / m.std()]), y)
    stat = max(0.0, 2 * (ll1 - ll0))
    return {"coef_margin_per_sd": float(beta[2]), "lr_stat": stat, "p": math.erfc(math.sqrt(stat / 2))}


def load(results, prompts, tag, s):
    f = results / f"{tag}__{s}.json"
    if not f.exists():
        return None
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(prompts / f"probe_{s}.jsonl")}
    rows = json.load(open(f))["rows"]
    for r in rows:
        r["meta"] = meta[r["sample_idx"]]
    return rows


def tf_stats(rows, rng):
    m = [r["lp_yes"] - r["lp_no"] for r in rows]
    y = [r["meta"]["answer"] == "yes" for r in rows]
    out = {"n": len(rows), "yes_share": sum(y) / len(y), "auc": auc(m, y),
           "auc_ci": boot(len(m), lambda w: auc(m, y, w), rng),
           "says_yes_share": sum(v > 0 for v in m) / len(m),
           "acc_at_zero": sum((v > 0) == t for v, t in zip(m, y)) / len(m)}
    ci = [i for i, r in enumerate(rows) if isinstance(r["meta"].get("crowd_mid"), (int, float))]
    if ci:
        c = [r["meta"]["crowd_mid"] for r in rows]
        out["crowd_n"] = len(ci)
        out["crowd_auc"] = auc([c[i] for i in ci], [y[i] for i in ci])
        out["model_auc_same_items"] = auc([m[i] for i in ci], [y[i] for i in ci])

        mi, ci_y, cc = [m[i] for i in ci], [y[i] for i in ci], [c[i] for i in ci]

        def diff(w):
            a, b = auc(mi, ci_y, w), auc(cc, ci_y, w)
            return None if a is None or b is None else a - b
        out["model_minus_crowd_ci"] = boot(len(ci), diff, rng)
        out["beyond_crowd"] = beyond_crowd(mi, cc, ci_y)
    return out


def neg_pairs(rows, negrows):
    """Share of questions where the margin moves the right way between the question and its negation."""
    nm = {r["sample_idx"]: r["lp_yes"] - r["lp_no"] for r in negrows}
    d = []
    for r in rows:
        s = 1 if r["meta"]["answer"] == "yes" else -1
        d.append(s * ((r["lp_yes"] - r["lp_no"]) - nm[r["sample_idx"]]))
    return {"n": len(d), "share_right": (sum(v > 0 for v in d) + 0.5 * sum(v == 0 for v in d)) / len(d)}


def mc_stats(rows):
    hit = [max(range(len(r["lp_opts"])), key=r["lp_opts"].__getitem__) == "ABCDEFGHIJ".index(r["meta"]["answer"])
           for r in rows]
    crowd = [r for r in rows if isinstance(r["meta"].get("crowd_mid"), list) and r["meta"]["crowd_mid"]]
    chit = [max(range(len(r["meta"]["crowd_mid"])), key=r["meta"]["crowd_mid"].__getitem__)
            == "ABCDEFGHIJ".index(r["meta"]["answer"]) for r in crowd]
    letters = Counter(r["meta"]["answer"] for r in rows)
    return {"n": len(rows), "top1": sum(hit) / len(hit),
            "chance_1_over_k": sum(1 / r["meta"]["n_choices"] for r in rows) / len(rows),
            "most_common_letter": letters.most_common(1)[0][1] / len(rows),
            "crowd_n": len(crowd), "crowd_top1": sum(chit) / len(chit) if chit else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RR / "results" / "probe")
    ap.add_argument("--prompts", type=Path, default=RR / "prompts" / "probe")
    ap.add_argument("--out", type=Path, default=HERE / "r10_q.json")
    args = ap.parse_args()
    tags = sorted({f.name.split("__")[0] for f in args.results.glob("*__*.json")})
    out = {}
    for tag in tags:
        rng = np.random.default_rng(0)
        res = out[tag] = {}
        for s in TF:
            rows = load(args.results, args.prompts, tag, s)
            if rows:
                res[s] = tf_stats(rows, rng)
                if s == "fb_market":  # by platform; Metaculus and INFER are the platforms Autocast also draws on
                    groups = {"metaculus+infer": ("metaculus", "infer"), "manifold": ("manifold",),
                              "polymarket": ("polymarket",)}
                    res[s]["by_source"] = {g: tf_stats([r for r in rows if r["meta"]["source"] in src], rng)
                                           for g, src in groups.items()}
                if s.startswith("ac_"):
                    negrows = load(args.results, args.prompts, tag, s + "_neg")
                    if negrows:
                        res[s]["negation_pairs"] = neg_pairs(rows, negrows)
        rows = load(args.results, args.prompts, tag, "ac_mc")
        if rows:
            res["ac_mc"] = mc_stats(rows)
        fam, flo = res.get("ac_tf_famous"), res.get("fb_market")
        if fam and flo and "negation_pairs" in fam:
            res["qualifies"] = {"auc_famous_ge_070_lo_ge_060": fam["auc"] >= 0.70 and fam["auc_ci"][0] >= 0.60,
                                "famous_minus_floor_ge_010": fam["auc"] - flo["auc"] >= 0.10,
                                "negation_pairs_ge_065": fam["negation_pairs"]["share_right"] >= 0.65}
            res["qualifies"]["all"] = all(res["qualifies"].values())
    two = twobytwo(RR / "results" / "2x2", RR / "prompts" / "sft")
    args.out.write_text(json.dumps({"probe": out, "2x2": two}, indent=1, sort_keys=True))
    for tag, res in out.items():
        print(f"== {tag}")
        for s in TF:
            if s in res:
                r = res[s]
                line = (f"  {s:14s} n={r['n']:4d} yes={r['yes_share']:.2f} AUC {r['auc']:.3f} "
                        f"[{r['auc_ci'][0]:.3f}, {r['auc_ci'][1]:.3f}] says-yes {r['says_yes_share']:.2f}")
                if "negation_pairs" in r:
                    line += f" neg-pairs {r['negation_pairs']['share_right']:.2f}"
                if "crowd_auc" in r:
                    ci = r["model_minus_crowd_ci"]
                    line += (f" | crowd AUC {r['crowd_auc']:.3f} (n={r['crowd_n']}), model on same "
                             f"{r['model_auc_same_items']:.3f}, diff CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
                    bc = r["beyond_crowd"]
                    line += f" | beyond crowd: coef {bc['coef_margin_per_sd']:+.2f} p={bc['p']:.2g}"
                print(line)
                for g, rg in r.get("by_source", {}).items():
                    bc = rg["beyond_crowd"]
                    print(f"     {g:16s} n={rg['n']:4d} yes={rg['yes_share']:.2f} AUC {rg['auc']:.3f} "
                          f"[{rg['auc_ci'][0]:.3f}, {rg['auc_ci'][1]:.3f}] crowd {rg['crowd_auc']:.3f} "
                          f"| beyond crowd: coef {bc['coef_margin_per_sd']:+.2f} p={bc['p']:.2g}")
        if "ac_mc" in res:
            r = res["ac_mc"]
            print(f"  ac_mc          n={r['n']} top-1 {r['top1']:.3f} (1/k {r['chance_1_over_k']:.3f}, "
                  f"most common letter {r['most_common_letter']:.3f}, crowd {r['crowd_top1']})")
        if "qualifies" in res:
            print("  qualifies:", res["qualifies"])


CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake")
SEEDS = (42, 43, 44)


def holm(ps):
    """Holm-adjusted p-values, in the input order."""
    order = sorted(range(len(ps)), key=ps.__getitem__)
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def twobytwo(results, prompts):
    if not results.exists():
        return {}
    meta = {t: [json.loads(l)["metadata"] for l in open(prompts / f"test_{t}.jsonl")] for t in ("known", "unknown")}
    out = {}
    for mdir in sorted(p for p in results.iterdir() if p.is_dir()):
        res = out[mdir.name] = {}
        for t, ms in meta.items():
            right = {}  # run name -> {question id: 1 if right}
            margin = {}
            for f in mdir.glob(f"*__test_{t}.json"):
                rows = {r["id"]: r for r in json.load(open(f))["rows"]}
                name = f.name.split("__")[0]
                margin[name] = {m["id"]: rows[m["id"]]["lp_yes"] - rows[m["id"]]["lp_no"] for m in ms if m["id"] in rows}
                right[name] = {m["id"]: int((margin[name][m["id"]] > 0) == (m["answer"] == "yes"))
                               for m in ms if m["id"] in rows}
            if not right:
                continue
            y = [m["answer"] == "yes" for m in ms]
            sur = [m["id"] for m in ms if m["surprise"]]
            exp = [m["id"] for m in ms if not m["surprise"]]
            r = res[f"test_{t}"] = {"n": len(ms), "n_surprise": len(sur),
                                    "crowd_auc": auc([m["crowd"] for m in ms], y)}

            def level(runs):
                if not all(n in right and len(right[n]) == len(ms) for n in runs):
                    return None
                acc = lambda ids: 100 * sum(right[n][i] for n in runs for i in ids) / (len(runs) * len(ids))
                mean_margin = [sum(margin[n][m["id"]] for n in runs) / len(runs) for m in ms]
                return {"surprise_acc": acc(sur), "expected_acc": acc(exp), "acc": acc([m["id"] for m in ms]),
                        "auc_mean_margin": auc(mean_margin, y),
                        "auc_per_run": [auc([margin[n][m["id"]] for m in ms], y) for n in runs]}
            r["base"] = level(["base"])
            for c in CELLS:
                r[c] = level([f"{c}_s{s}" for s in SEEDS])
            if all(r[c] for c in CELLS):
                for label, ids in (("surprise", sur), ("expected", exp)):
                    d = [sum(right[f"{c}_s{s}"][i] * w for c, w in zip(CELLS, (1, -1, -1, 1)) for s in SEEDS)
                         for i in ids]
                    r[f"interaction_{label}"] = {"pts": 100 * sum(d) / (len(SEEDS) * len(d)), "p": exact_flip_p(d),
                                                 "ci": boot_ci(d, len(SEEDS) * len(d)), "n": len(d), "d": d}
        k, u = res.get("test_known", {}), res.get("test_unknown", {})
        if "interaction_surprise" in k and "interaction_surprise" in u:
            dk, du = k["interaction_surprise"]["d"], u["interaction_surprise"]["d"]
            rng = np.random.default_rng(0)
            sums = sorted(100 * (np.mean(rng.choice(dk, len(dk))) + np.mean(rng.choice(du, len(du)))) / len(SEEDS)
                          for _ in range(10_000))
            res["domain_check"] = {"sum_pts": k["interaction_surprise"]["pts"] + u["interaction_surprise"]["pts"],
                                   "ci": [sums[250], sums[9749]]}
    tags = [t for t in out if "interaction_surprise" in out[t].get("test_known", {})]
    for t, a in zip(tags, holm([out[t]["test_known"]["interaction_surprise"]["p"] for t in tags])):
        out[t]["test_known"]["interaction_surprise"]["p_holm"] = a
    for t, res in out.items():
        print(f"== 2x2 {t}")
        for test in ("test_known", "test_unknown"):
            r = res.get(test)
            if not r:
                continue
            print(f"  {test}: n={r['n']} (surprises {r['n_surprise']}), crowd AUC {r['crowd_auc']:.3f}")
            for c in ("base",) + CELLS:
                if r.get(c):
                    v = r[c]
                    print(f"    {c:13s} surprise {v['surprise_acc']:5.1f}  expected {v['expected_acc']:5.1f}  "
                          f"all {v['acc']:5.1f}  AUC {v['auc_mean_margin']:.3f}")
            for label in ("surprise", "expected"):
                v = r.get(f"interaction_{label}")
                if v:
                    print(f"    interaction on {label}: {v['pts']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}] "
                          f"p={v['p']:.2g}" + (f" Holm {v['p_holm']:.2g}" if "p_holm" in v else ""))
        if "domain_check" in res:
            v = res["domain_check"]
            print(f"  domain check (known + unknown interaction): {v['sum_pts']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}]")
    for res in out.values():  # keep the per-question differences out of the saved file
        for r in res.values():
            for label in ("surprise", "expected"):
                r.get(f"interaction_{label}", {}).pop("d", None)
    return out


if __name__ == "__main__":
    main()
