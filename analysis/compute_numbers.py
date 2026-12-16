"""Every number in the paper, computed from the saved predictions.

Usage:
    python analysis/compute_numbers.py --repo <football-llm-scaling checkout>

Writes analysis/numbers.json (all values) and macros.tex (the values the paper
prints, as LaTeX macros). Nothing in the paper is typed by hand.

The 128 test answers are 64 matches of the 2022 World Cup, each asked twice:
once with team names and once anonymized. Intervals and tests that treat the
128 answers as independent are reported for comparison only; the primary
uncertainty estimates resample matches (cluster bootstrap) or flip signs per
match (paired permutation), so both versions of a match move together.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

CONDITIONS = {  # paper name -> saved predictions
    "ICL": "icl_predictions.json",
    "CoT": "cot_predictions.json",
    "QLoRA48": "scaling_predictions_n48.json",
    "QLoRA96": "scaling_predictions_n96.json",
    "QLoRA192": "scaling_predictions_n192.json",
    "QLoRA384": "scaling_predictions_n384.json",
}
SPLITS = ("overall", "named", "anon")
B_BOOT = 10_000
N_PERM = 100_000
SEED = 20261023


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar (binomial) test on discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def load(repo: Path):
    sys.path.insert(0, str(repo / "src"))
    from parsing import parse_output  # noqa: E402

    evals = [json.loads(line) for line in (repo / "data" / "eval.jsonl").open()]
    out = {}
    for name, fname in CONDITIONS.items():
        recs = json.loads((repo / "results" / "raw" / fname).read_text())
        rows = []
        for r in sorted(recs, key=lambda x: x["sample_idx"]):
            meta = evals[r["sample_idx"]]["metadata"]
            assert bool(meta["anonymized"]) == bool(r["is_anon"])
            assert meta["result"] == r["gt"]["result"]
            p = parse_output(r.get("raw_output", ""))
            gh, ga = (int(x) for x in meta["score"].split("-"))
            rows.append({
                "match": meta["fixture_id"],
                "anon": bool(r["is_anon"]),
                "gt": meta["result"],
                "gt_score": (gh, ga),
                "text": p.text_label.value if p.text_label else None,
                "score": p.score_label.value if p.score_label else None,
                "goals": (p.home_goals, p.away_goals) if p.home_goals is not None else None,
                "raw": r.get("raw_output", ""),
            })
        out[name] = rows
    return out


# --- scoring conventions ----------------------------------------------------

def lenient(r):      # the paper's score-first rule: the score overrides the stated result when both parse
    return r["score"] if r["score"] is not None else r["text"]


def text_first(r):   # the stated result overrides the score
    return r["text"] if r["text"] is not None else r["score"]


def correct(r, conv: str) -> bool:
    gt = r["gt"]
    if conv == "lenient":
        return lenient(r) == gt
    if conv == "text_first":
        return text_first(r) == gt
    if conv == "stated":
        return r["text"] == gt
    if conv == "score_only":
        return r["score"] == gt
    if conv == "coherent":
        return r["text"] is not None and r["text"] == r["score"] == gt
    raise ValueError(conv)


CONVENTIONS = ("lenient", "text_first", "stated", "score_only", "coherent")


def split_rows(rows, split):
    if split == "overall":
        return rows
    return [r for r in rows if r["anon"] == (split == "anon")]


def regime(r):
    t, s, g = r["text"], r["score"], r["gt"]
    if t is None or s is None:
        return "U"
    if t == s:
        return "A" if t == g else "B"
    if s == g:
        return "C"
    if t == g:
        return "Cinv"
    return "D"


THREE_LINE = re.compile(r"^\s*Prediction:.*\n\s*Score:.*\n\s*Reasoning:.*$", re.S | re.I)


def three_line(raw: str) -> bool:
    lines = [ln for ln in raw.strip().splitlines() if ln.strip()]
    keys = [ln.split(":", 1)[0].strip().lower() for ln in lines]
    return keys[:3] == ["prediction", "score", "reasoning"] and len(lines) == 3


# --- resampling ---------------------------------------------------------------

def by_match(rows, conv):
    """match id -> number correct (0, 1 or 2) across its two versions."""
    c = Counter()
    for r in rows:
        c[r["match"]] += int(correct(r, conv))
    return c


def cluster_boot_rate(rows, conv, rng, b=B_BOOT):
    m = by_match(rows, conv)
    ids = sorted(m)
    vals = [m[i] for i in ids]
    k = len(ids)
    stats = []
    for _ in range(b):
        s = sum(vals[rng.randrange(k)] for _ in range(k))
        stats.append(s / (2 * k))
    stats.sort()
    return stats[int(0.025 * b)], stats[int(0.975 * b) - 1]


def cluster_boot_diff(rows_a, rows_b, conv, rng, b=B_BOOT):
    ma, mb = by_match(rows_a, conv), by_match(rows_b, conv)
    ids = sorted(ma)
    d = [ma[i] - mb[i] for i in ids]
    k = len(ids)
    stats = []
    for _ in range(b):
        s = sum(d[rng.randrange(k)] for _ in range(k))
        stats.append(s / (2 * k))
    stats.sort()
    return stats[int(0.025 * b)], stats[int(0.975 * b) - 1]


def paired_perm_p(rows_a, rows_b, conv, rng=None, n=None):
    """Two-sided sign-flip test on per-match differences, by exact enumeration of all sign flips
    (the null distribution of a sum of +/- |d_i| is a convolution). rng and n are unused; they
    remain from the earlier Monte Carlo version."""
    ma, mb = by_match(rows_a, conv), by_match(rows_b, conv)
    return flip_p([ma[i] - mb[i] for i in sorted(ma)])


def flip_p(d):
    """Exact two-sided sign-flip p-value for the sum of d."""
    dist = {0: 1}
    for v in (abs(x) for x in d if x):
        nxt = Counter()
        for s, w in dist.items():
            nxt[s + v] += w
            nxt[s - v] += w
        dist = nxt
    obs = abs(sum(d))
    return sum(w for s, w in dist.items() if abs(s) >= obs - 1e-9) / sum(dist.values())


def discordant(rows_a, rows_b, conv):
    b = sum(1 for x, y in zip(rows_a, rows_b, strict=True) if correct(x, conv) and not correct(y, conv))
    c = sum(1 for x, y in zip(rows_a, rows_b, strict=True) if not correct(x, conv) and correct(y, conv))
    return b, c


# --- main ---------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "numbers.json")
    args = ap.parse_args()
    data = load(args.repo)
    rng = random.Random(SEED)
    N = {}

    gt_rows = data["ICL"]
    # Chance rates for writing the exact real score, from the training scores.
    train = [json.loads(line) for line in (args.repo / "data" / "train.jsonl").open()]
    train_scores = Counter(e["metadata"]["score"] for e in train if not e["metadata"]["anonymized"])
    test_scores = Counter("%d-%d" % r["gt_score"] for r in gt_rows if not r["anon"])
    tot = sum(train_scores.values())
    N["chance_exact.sample_train_dist"] = sum(train_scores[s] / tot * test_scores[s] / 64 for s in test_scores)
    N["chance_exact.modal_train_score"] = test_scores[train_scores.most_common(1)[0][0]] / 64
    N["chance_exact.best_constant_oracle"] = max(test_scores.values()) / 64
    N["n_answers"] = len(gt_rows)
    N["n_matches"] = len({r["match"] for r in gt_rows})
    for split in SPLITS:
        rs = split_rows(gt_rows, split)
        N[f"always_home.{split}"] = sum(r["gt"] == "home_win" for r in rs) / len(rs)
        N[f"gt_counts.{split}"] = dict(Counter(r["gt"] for r in rs))

    for name, rows in data.items():
        for split in SPLITS:
            rs = split_rows(rows, split)
            n = len(rs)
            for conv in CONVENTIONS:
                k = sum(correct(r, conv) for r in rs)
                lo, hi = wilson(k, n)
                N[f"{name}.{split}.{conv}"] = {"k": k, "n": n, "rate": k / n, "wilson": [lo, hi]}
            reg = Counter(regime(r) for r in rs)
            N[f"{name}.{split}.regimes"] = {x: reg.get(x, 0) for x in ("A", "B", "C", "Cinv", "D", "U")}
            both = [r for r in rs if r["text"] is not None and r["score"] is not None]
            N[f"{name}.{split}.agreement"] = sum(r["text"] == r["score"] for r in both) / len(both) if both else float("nan")
            N[f"{name}.{split}.both_parsed"] = len(both)
            dis = [r for r in both if r["text"] != r["score"]]
            N[f"{name}.{split}.disagree"] = {
                "n": len(dis),
                "score_right": sum(r["score"] == r["gt"] for r in dis),
                "text_right": sum(r["text"] == r["gt"] for r in dis),
                "neither": sum(r["score"] != r["gt"] and r["text"] != r["gt"] for r in dis),
            }
            N[f"{name}.{split}.home_share_lenient"] = sum(lenient(r) == "home_win" for r in rs) / n
            N[f"{name}.{split}.home_share_stated"] = sum(r["text"] == "home_win" for r in rs) / n
            N[f"{name}.{split}.three_line"] = sum(three_line(r["raw"]) for r in rs)
            exact = sum(r["goals"] == r["gt_score"] for r in rs)
            mirror = sum(r["goals"] is not None and r["goals"] == r["gt_score"][::-1]
                         and r["gt_score"][0] != r["gt_score"][1] for r in rs)
            N[f"{name}.{split}.exact_score"] = exact
            N[f"{name}.{split}.mirror_score"] = mirror
            rescued = [r for r in rs if regime(r) == "C"]
            N[f"{name}.{split}.rescued_exact_score"] = sum(r["goals"] == r["gt_score"] for r in rescued)
            N[f"{name}.{split}.rescued"] = len(rescued)
            # Recall: answers whose Score line is the exact real 2022 score.
            recalled = [r for r in rs if r["goals"] == r["gt_score"]]
            not_recalled = [r for r in rs if r["goals"] != r["gt_score"]]
            N[f"{name}.{split}.recall"] = {
                "exact": len(recalled),
                "exact_wilson": list(wilson(len(recalled), n)),
                "exact_text_agrees": sum(r["text"] == r["score"] for r in recalled),
                "lenient_correct": sum(correct(r, "lenient") for r in rs),
                "lenient_correct_via_exact": sum(correct(r, "lenient") for r in recalled),
                "lenient_on_rest": [sum(correct(r, "lenient") for r in not_recalled), len(not_recalled)],
                "stated_on_rest": [sum(correct(r, "stated") for r in not_recalled), len(not_recalled)],
                "coherent_on_rest": [sum(correct(r, "coherent") for r in not_recalled), len(not_recalled)],
            }
        for conv in CONVENTIONS:
            lo, hi = cluster_boot_rate(rows, conv, rng)
            N[f"{name}.overall.{conv}"]["cluster95"] = [lo, hi]

    # Headline comparison and its robustness: every QLoRA budget against ICL.
    for name in ("QLoRA48", "QLoRA96", "QLoRA192", "QLoRA384", "CoT"):
        for split in SPLITS:
            a, b = split_rows(data[name], split), split_rows(data["ICL"], split)
            for conv in CONVENTIONS:
                bb, cc = discordant(a, b, conv)
                ent = {
                    "diff": (sum(correct(r, conv) for r in a) - sum(correct(r, conv) for r in b)) / len(a),
                    "discordant": [bb, cc],
                    "mcnemar_p": mcnemar_exact(bb, cc),
                }
                if split == "overall":
                    ent["cluster95"] = list(cluster_boot_diff(a, b, conv, rng))
                    ent["perm_p"] = paired_perm_p(a, b, conv, rng)
                N[f"{name}_vs_ICL.{split}.{conv}"] = ent

    # --- Analyses added after the first internal review --------------------
    q, icl = data["QLoRA192"], data["ICL"]
    evals = [json.loads(line) for line in (args.repo / "data" / "eval.jsonl").open()]

    # Training answers are always self-consistent.
    tr_bad = 0
    for e in train:
        a = e["messages"][2]["content"]
        lab = re.search(r"Prediction:\s*(\w+)", a).group(1).lower()
        h, w = (int(x) for x in re.search(r"Score:\s*(\d+)-(\d+)", a).groups())
        tr_bad += lab != ("home_win" if h > w else "away_win" if w > h else "draw")
    N["train.inconsistent"] = tr_bad
    N["train.n"] = len(train)

    # Does the scoring rule change the gap? Per match, the lenient gap minus the coherent gap.
    def rule_gap_test(rows_a, rows_b, split):
        ra, rb = split_rows(rows_a, split), split_rows(rows_b, split)
        per = Counter()
        for x, y in zip(ra, rb, strict=True):
            assert x["match"] == y["match"]
            per[x["match"]] += (int(correct(x, "lenient")) - int(correct(y, "lenient"))) - (
                int(correct(x, "coherent")) - int(correct(y, "coherent")))
        d = [per[k] for k in sorted(per)]
        return {"interaction_pts": 100 * sum(d) / len(ra), "perm_p": flip_p(d)}

    for name in ("QLoRA96", "QLoRA192", "QLoRA384"):
        for split in SPLITS:
            N[f"{name}_vs_ICL.{split}.rule_gap"] = rule_gap_test(data[name], icl, split)

    # Matches where neither QLoRA-192 nor ICL writes the exact real score.
    for split in SPLITS:
        qa, ia = split_rows(q, split), split_rows(icl, split)
        keep = [(x, y) for x, y in zip(qa, ia, strict=True)
                if x["goals"] != x["gt_score"] and y["goals"] != y["gt_score"]]
        ent = {"n": len(keep), "always_home": sum(x["gt"] == "home_win" for x, _ in keep) / len(keep)}
        for conv in CONVENTIONS:
            b = sum(correct(x, conv) and not correct(y, conv) for x, y in keep)
            c = sum(not correct(x, conv) and correct(y, conv) for x, y in keep)
            ent[conv] = {"qlora": sum(correct(x, conv) for x, _ in keep) / len(keep),
                         "icl": sum(correct(y, conv) for _, y in keep) / len(keep),
                         "mcnemar_p": mcnemar_exact(b, c)}
        N[f"recall_free.{split}"] = ent

    # On QLoRA-192's own answers without a recalled score: the same answers for ICL and always-home.
    for split in SPLITS:
        qa, ia = split_rows(q, split), split_rows(icl, split)
        rest = [(x, y) for x, y in zip(qa, ia, strict=True) if x["goals"] != x["gt_score"]]
        N[f"qlora_rest.{split}"] = {
            "n": len(rest),
            "always_home": sum(x["gt"] == "home_win" for x, _ in rest) / len(rest),
            "qlora_lenient": sum(correct(x, "lenient") for x, _ in rest) / len(rest),
            "qlora_stated": sum(correct(x, "stated") for x, _ in rest) / len(rest),
            "icl_lenient": sum(correct(y, "lenient") for _, y in rest) / len(rest),
            "icl_stated": sum(correct(y, "stated") for _, y in rest) / len(rest),
        }

    # How much of the coherent credit is recall?
    for name in ("QLoRA96", "QLoRA192", "ICL"):
        for split in SPLITS:
            rs = [r for r in split_rows(data[name], split) if correct(r, "coherent")]
            N[f"{name}.{split}.coherent_via_exact"] = [sum(r["goals"] == r["gt_score"] for r in rs), len(rs)]

    # Masked answers that name one of the real teams.
    for name in ("QLoRA192", "QLoRA96", "QLoRA384", "ICL", "CoT"):
        hits = 0
        for r in data[name]:
            if not r["anon"]:
                continue
            meta = next(e["metadata"] for e in evals if e["metadata"]["fixture_id"] == r["match"])
            hits += meta["home_team"] in r["raw"] or meta["away_team"] in r["raw"]
        N[f"{name}.anon.names_real_team"] = hits

    # Masked recall is a subset of named recall; and recall by stage.
    named_exact = {r["match"] for r in q if not r["anon"] and r["goals"] == r["gt_score"]}
    masked_exact = {r["match"] for r in q if r["anon"] and r["goals"] == r["gt_score"]}
    N["QLoRA192.masked_exact_in_named_exact"] = [len(masked_exact & named_exact), len(masked_exact)]
    stage = {e["metadata"]["fixture_id"]: ("group" if "Group" in e["messages"][1]["content"].split("\n")[0]
                                            else "knockout") for e in evals}
    for split in ("named", "anon"):
        for st in ("group", "knockout"):
            rs = [r for r in split_rows(q, split) if stage[r["match"]] == st]
            N[f"QLoRA192.{split}.recall_{st}"] = [sum(r["goals"] == r["gt_score"] for r in rs), len(rs)]

    # Answers whose label is a non-standard string the parser maps or drops.
    for name in CONDITIONS:
        raws = [r["raw"] for r in data[name]]
        N[f"{name}.label_home_draw"] = sum("Prediction: home_draw" in x for x in raws)
        N[f"{name}.label_away_draw"] = sum("Prediction: away_draw" in x for x in raws)
        N[f"{name}.label_titlecase"] = sum(bool(re.search(r"Prediction:\s*(Home Win|Away Win|Draw)\b", x)) for x in raws)

    # --- Analyses added after the second internal review --------------------

    # Exact two-sided sign-flip p-value: the null distribution of a sum of
    # +/- |d_i| is a convolution, so no Monte Carlo is needed.
    def exact_flip_p(d):
        dist = {0: 1}
        for v in (abs(x) for x in d if x):
            nxt = Counter()
            for s, w in dist.items():
                nxt[s + v] += w
                nxt[s - v] += w
            dist = nxt
        tot = sum(dist.values())
        obs = abs(sum(d))
        return sum(w for s, w in dist.items() if abs(s) >= obs - 1e-9) / tot

    def per_match(rows_a, rows_b, split, conv_a, conv_b):
        """Per match: (method gap under conv_a) - (method gap under conv_b)."""
        ra, rb = split_rows(rows_a, split), split_rows(rows_b, split)
        per = Counter()
        for x, y in zip(ra, rb, strict=True):
            per[x["match"]] += (int(correct(x, conv_a)) - int(correct(y, conv_a))) - (
                int(correct(x, conv_b)) - int(correct(y, conv_b)))
        return [per[k] for k in sorted(per)], len(ra)

    def per_match_gap(rows_a, rows_b, split, conv):
        ra, rb = split_rows(rows_a, split), split_rows(rows_b, split)
        per = Counter()
        for x, y in zip(ra, rb, strict=True):
            per[x["match"]] += int(correct(x, conv)) - int(correct(y, conv))
        return [per[k] for k in sorted(per)], len(ra)

    for name in ("QLoRA48", "QLoRA96", "QLoRA192", "QLoRA384", "CoT"):
        for split in SPLITS:
            for conv in CONVENTIONS:
                d, n = per_match_gap(data[name], icl, split, conv)
                N[f"{name}_vs_ICL.{split}.{conv}"]["exact_p"] = exact_flip_p(d)
            d, n = per_match(data[name], icl, split, "lenient", "coherent")
            N[f"{name}_vs_ICL.{split}.rule_gap"] = {"interaction_pts": 100 * sum(d) / n, "perm_p": exact_flip_p(d)}
            d, n = per_match(data[name], icl, split, "lenient", "text_first")
            N[f"{name}_vs_ICL.{split}.swing"] = {"pts": 100 * sum(d) / n, "perm_p": exact_flip_p(d)}

    # Holm correction across the named-half rule-effect tests of all five comparisons.
    fam = sorted(((N[f"{c}_vs_ICL.named.rule_gap"]["perm_p"], c)
                  for c in ("QLoRA48", "QLoRA96", "QLoRA192", "QLoRA384", "CoT")))
    adj, running = {}, 0.0
    for i, (p, c) in enumerate(fam):
        running = max(running, min(1.0, (len(fam) - i) * p))
        adj[c] = running
    for c, p in adj.items():
        N[f"{c}_vs_ICL.named.rule_gap"]["holm_p"] = p

    # Recall-free comparison with items chosen by a third model (QLoRA-96), so the
    # selection does not depend on the outputs being compared.
    q96 = data["QLoRA96"]
    for split in SPLITS:
        trip = [(x, y, z) for x, y, z in zip(split_rows(q, split), split_rows(icl, split),
                                              split_rows(q96, split), strict=True)
                if z["goals"] != z["gt_score"]]
        ent = {"n": len(trip), "always_home": sum(x["gt"] == "home_win" for x, _, _ in trip) / len(trip)}
        for conv in CONVENTIONS:
            kq = sum(correct(x, conv) for x, _, _ in trip)
            ki = sum(correct(y, conv) for _, y, _ in trip)
            b = sum(correct(x, conv) and not correct(y, conv) for x, y, _ in trip)
            c = sum(not correct(x, conv) and correct(y, conv) for x, y, _ in trip)
            ent[conv] = {"qlora": kq / len(trip), "icl": ki / len(trip), "kq": kq, "ki": ki,
                         "qlora_wilson": list(wilson(kq, len(trip))), "icl_wilson": list(wilson(ki, len(trip))),
                         "mcnemar_p": mcnemar_exact(b, c)}
        N[f"recall_free96.{split}"] = ent

    # QLoRA-48's label strings.
    raws48 = [r["raw"] for r in data["QLoRA48"]]
    N["QLoRA48.label_home_win_title"] = sum("Prediction: Home Win" in x for x in raws48)
    N["QLoRA48.label_away_win_title"] = sum("Prediction: Away Win" in x for x in raws48)

    # Training reasoning is a template that argues for the statistically stronger
    # team; count named training answers whose reasoning names the losing team first.
    favours_loser = decided = 0
    for e in train:
        m = e["metadata"]
        if m["anonymized"] or m["result"] == "draw":
            continue
        decided += 1
        reasoning = e["messages"][2]["content"].split("Reasoning:", 1)[1]
        loser = m["away_team"] if m["result"] == "home_win" else m["home_team"]
        winner = m["home_team"] if m["result"] == "home_win" else m["away_team"]
        pos_l, pos_w = reasoning.find(loser), reasoning.find(winner)
        if pos_l >= 0 and (pos_w < 0 or pos_l < pos_w):
            favours_loser += 1
    N["train.reasoning_names_loser_first"] = favours_loser
    N["train.decided_named"] = decided

    # How hard is the exact score? An independent Poisson model per side, fit on the
    # training matches' goals-per-90 figures, predicting the modal score.
    import numpy as np  # noqa: E402

    def feats(e):
        txt = e["messages"][1]["content"]
        g90 = [float(x) for x in re.findall(r"Attack: \d+ goals \(([\d.]+)/90\)", txt)]
        return g90 if len(g90) == 2 else None

    def fit_poisson(X, y, iters=50):
        beta = np.zeros(X.shape[1])
        for _ in range(iters):
            mu = np.exp(X @ beta)
            W = mu
            z = X @ beta + (y - mu) / mu
            beta = np.linalg.solve(X.T @ (W[:, None] * X) + 1e-6 * np.eye(X.shape[1]), X.T @ (W * z))
        return beta

    rows_tr = [(feats(e), e["metadata"]["score"]) for e in train if not e["metadata"]["anonymized"]]
    rows_tr = [(f, s) for f, s in rows_tr if f]
    X = np.array([[1.0, math.log(f[0] + 0.01), math.log(f[1] + 0.01)] for f, _ in rows_tr])
    yh = np.array([int(s.split("-")[0]) for _, s in rows_tr], dtype=float)
    ya = np.array([int(s.split("-")[1]) for _, s in rows_tr], dtype=float)
    Xa = X[:, [0, 2, 1]]
    bh, ba = fit_poisson(X, yh), fit_poisson(Xa, ya)
    hits = n_te = 0
    for e in evals:
        if e["metadata"]["anonymized"]:
            continue
        f = feats(e)
        n_te += 1
        if not f:
            continue
        xh = np.array([1.0, math.log(f[0] + 0.01), math.log(f[1] + 0.01)])
        lh, la = math.exp(xh @ bh), math.exp(xh[[0, 2, 1]] @ ba)
        best = max(((h, a) for h in range(8) for a in range(8)),
                   key=lambda s: (lh ** s[0] / math.factorial(s[0])) * (la ** s[1] / math.factorial(s[1])))
        hits += "%d-%d" % best == e["metadata"]["score"]
    # Which matches are recalled: overlap between models, and knockout vs group when masked.
    def recalled(rows, split):
        return {r["match"] for r in split_rows(rows, split) if r["goals"] == r["gt_score"]}

    r96, r192, ricl = recalled(q96, "named"), recalled(q, "named"), recalled(icl, "named")
    N["overlap.named.q96_q192"] = [len(r96 & r192), len(r192)]
    N["overlap.named.icl_in_q192"] = [len(ricl & r192), len(ricl)]

    def fisher_two_sided(a, b, c, d):
        """Exact two-sided Fisher test for the table [[a, b], [c, d]]."""
        n1, n2, k = a + b, c + d, a + c
        def prob(x):
            return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n1 + n2, k)
        p0 = prob(a)
        lo, hi = max(0, k - n2), min(k, n1)
        return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p0 + 1e-12))

    for split in ("named", "anon"):
        ko = N[f"QLoRA192.{split}.recall_knockout"]
        gr = N[f"QLoRA192.{split}.recall_group"]
        N[f"QLoRA192.{split}.recall_stage_fisher"] = fisher_two_sided(ko[0], ko[1] - ko[0], gr[0], gr[1] - gr[0])
    N["poisson_exact"] = [hits, n_te]
    N["poisson_train_n"] = len(rows_tr)

    args.out.write_text(json.dumps(N, indent=1, sort_keys=True))
    print(f"wrote {args.out} ({len(N)} keys)")


if __name__ == "__main__":
    main()
