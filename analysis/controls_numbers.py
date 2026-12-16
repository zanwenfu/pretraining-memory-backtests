"""Numbers for the round-6 controls (predictions in notes/predictions_round6.md), from rerun/results/.

    python analysis/controls_numbers.py --repo STUDY_REPO

- "Who won?" and 2026 score probes for each base model, and the Llama-2 cutoff contrast;
- whether ICL's stated result is right more often on matches the base model says it knows the winner of;
- ICL with the score line first, and ICL with the recall-allowed prompt, against the original ICL;
- adapters trained on fake scores against the standard adapters and ICL, pooled over seeds;
- Llama's standard 192-match adapter over ten seeds (42-51);
- the Elo baseline (analysis/elo_baseline.json) against always-home and each model's ICL.
Writes analysis/controls_numbers.json. Conditions whose result files are missing are skipped.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rerun_numbers import RR, RULES, SETS, boot_ci, exact_flip_p, fisher_p, load_rows, paired, summary, wilson  # noqa: E402

MODELS = {"": "Llama-3.1-8B", "mistral_": "Mistral-7B", "qwen_": "Qwen2.5-7B", "qwen14_": "Qwen2.5-14B",
          "llama2_": "Llama-2-7B-chat", "llama2b_": "Llama-2-7B (pretrained only, plain-text probe)",
          "llama31b_": "Llama-3.1-8B (pretrained only, plain-text probe)"}
RAW = ("llama2b_", "llama31b_")  # plain-text probes of pretrained models
KINDS = ("base", "base_guess")  # the probe as asked, and with the answer started by "Best guess:"
PROBES = {  # result suffix -> (prompt file, kind)
    "probe_recall": ("prompts/probe_recall.jsonl", "score"),
    "probe_recall_train": ("prompts/probe_recall_train.jsonl", "score"),
    "probe_recall_2026": ("prompts/probe_recall_2026.jsonl", "score"),
    "probe_winner": ("prompts/probe_winner.jsonl", "winner"),
    "probe_winner_train": ("prompts/probe_winner_train.jsonl", "winner"),
    "probe_winner_2026": ("prompts/probe_winner_2026.jsonl", "winner"),
}


WIN = r"(?:won|wins|win|beat|defeated|triumphed)"
ALIASES = {"USA": "United States", "South Korea": "Korea Republic", "Türkiye": "Turkey", "Czechia": "Czech Republic",
           "Congo DR": "DR Congo", "Bosnia & Herzegovina": "Bosnia and Herzegovina", "Cape Verde Islands": "Cape Verde",
           "Iran": "IR Iran", "Ivory Coast": "Côte d'Ivoire"}


def winner(raw: str, home: str, away: str):
    """The answer's claim: home_win, away_win or draw; None for a refusal or no claim.

    The earliest cue wins: "draw" (or drew, tied, a tie), or a team followed by won/beat/defeated. A bare answer that
    names one team and no other cue is that team's win.
    """
    t = raw.lower().replace("\n", " ")
    for ours, alias in ALIASES.items():  # write each team the way the prompt does
        if ours in (home, away):
            t = re.sub(r"\b" + re.escape(alias.lower()) + r"\b", ours.lower(), t)
    teams = {"home_win": home.lower(), "away_win": away.lower()}
    cues = []
    m = re.search(r"\b(?:draw|drew|tied|a tie)\b", t)
    if m:
        cues.append((m.start(), "draw"))
    other = {"home_win": "away_win", "away_win": "home_win"}
    for k, name in teams.items():
        # "X won" or "X lost"; the words in between must not name the other team ("USA vs Wales: Wales won").
        for verb, claim in ((WIN, k), (r"(?:lost|loses|lose)", other[k])):
            for m in re.finditer(re.escape(name) + r"([^.]{0,30}?)\b" + verb + r"\b", t):
                if teams[other[k]] not in m.group(1):
                    cues.append((m.start(), claim))
                    break
    if cues:
        return min(cues)[1]
    named = [k for k, name in teams.items() if name in t]
    return named[0] if len(named) == 1 else None


def score(raw: str):
    s = re.search(r"(\d+)\s*[-–]\s*(\d+)", raw)
    return (int(s.group(1)), int(s.group(2))) if s else None


def probe_rows(model, suffix, kind="base"):
    f = RR / "results" / f"{model}{kind}__{suffix}.json"
    if not f.exists():
        return None
    prompts, qkind = PROBES[suffix]
    meta = {(r := json.loads(line))["sample_idx"]: r["metadata"] for line in open(RR / prompts, encoding="utf-8")}
    rows = []
    for o in json.load(open(f)):
        m = meta[o["sample_idx"]]
        gh, ga = (int(x) for x in m["score"].split("-"))
        raw = o["raw_output"]
        if model in RAW:  # a pretrained model continues past its answer; read only the answer line
            raw = raw.split("\nQuestion")[0].split("\n\n")[0]
        if qkind == "winner":
            p = winner(raw, m["home_team"], m["away_team"])
            ok = p == m["result"]
        else:
            p = score(raw)
            ok = p == (gh, ga)
        rows.append({"match": m["fixture_id"], "y": m["result"], "pred": p, "ok": ok})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    res = RR / "results"
    N = {}
    data = {}
    for f in sorted(res.glob("*__*.json")):
        tag, suffix = f.stem.split("__", 1)
        if suffix in SETS:
            data[(tag, suffix)] = load_rows(f, SETS[suffix][0], parse_output)

    def half(rows, h):
        return [r for r in rows if r["anon"] == (h == "anon")]

    # 1. Probes.
    probes = {}
    for model in MODELS:
        for kind in KINDS:
            for suffix in PROBES:
                rows = probe_rows(model, suffix, kind)
                if rows is None:
                    continue
                k, n = sum(r["ok"] for r in rows), len(rows)
                name = "probe" if kind == "base" else "probe_guess"
                probes[(model, suffix) if kind == "base" else (model, suffix, "guess")] = rows
                N[f"{model}{name}.{suffix}"] = {"k": k, "n": n, "rate": k / n, "wilson": wilson(k, n),
                                                "unparsed": sum(r["pred"] is None for r in rows),
                                                "always_home": sum(r["y"] == "home_win" for r in rows) / n}
        # The result the score probe implies (the sign of the stated score), for comparison with "who won?".
        for suffix in ("probe_recall", "probe_recall_2026", "probe_recall_train"):
            rows = probes.get((model, suffix))
            if rows:
                ok = sum(r["pred"] is not None and
                         ("home_win" if r["pred"][0] > r["pred"][1] else "away_win" if r["pred"][0] < r["pred"][1]
                          else "draw") == r["y"] for r in rows)
                N[f"{model}probe_implied_result.{suffix}"] = {"k": ok, "n": len(rows), "rate": ok / len(rows)}

    # Does ICL's stated result follow what the base model says it knows? Named 2022 and 2026.
    for model in MODELS:
        for suffix, probe in (("eval", "probe_winner"), ("eval2026", "probe_winner_2026")):
            pr, icl = probes.get((model, probe)), data.get((model + "icl", suffix))
            if not pr or not icl:
                continue
            known = {r["match"] for r in pr if r["ok"]}
            rows = half(icl, "named")
            a = sum(r["t"] == r["y"] for r in rows if r["match"] in known)
            b = sum(1 for r in rows if r["match"] in known)
            c = sum(r["t"] == r["y"] for r in rows if r["match"] not in known)
            d = len(rows) - b
            N[f"{model}icl_by_probe.{suffix}"] = {"known": [a, b], "unknown": [c, d],
                                                  "p": fisher_p(a, b - a, c, d - c) if b and d else None}

    # The same split by the score probe (the model states the exact 2022 score), with Elo and always-home on the
    # same two groups as memory-free controls: if those are also more often right on the known matches, the known
    # matches are easier, not remembered.
    elo22 = {m["fixture_id"]: m["no_draw"] for m in json.load(open(HERE / "elo_baseline.json"))["2022"]["matches"]}
    for model in ("", "mistral_", "qwen_", "qwen14_"):
        pr, icl = probes.get((model, "probe_recall")), data.get((model + "icl", "eval"))
        if not pr or not icl:
            continue
        known = {r["match"] for r in pr if r["ok"]}
        rows = half(icl, "named")
        out = {}
        for name, right in (("icl", lambda r: r["t"] == r["y"]), ("elo", lambda r: elo22[r["match"]] == r["y"]),
                            ("home", lambda r: r["y"] == "home_win")):
            a = sum(right(r) for r in rows if r["match"] in known)
            b = sum(1 for r in rows if r["match"] in known)
            c = sum(right(r) for r in rows if r["match"] not in known)
            d = len(rows) - b
            out[name] = {"known": [a, b], "unknown": [c, d], "p": fisher_p(a, b - a, c, d - c)}
        N[f"{model}icl_by_scoreprobe.eval"] = out

    # 2-4. New conditions against their references, per test set and half.
    def compare(tag, ref, suffix, h):
        a, b = data.get((tag, suffix)), data.get((ref, suffix))
        if not a or not b or not half(a, h) or not half(b, h):
            return None
        out, per = paired(half(a, h), half(b, h))
        return out, per

    for model in MODELS:
        for tag in ("icl_sf", "icl_recall"):
            for suffix in SETS:
                for h in ("named", "anon"):
                    rows = data.get((model + tag, suffix))
                    if rows and half(rows, h):
                        N[f"{model}{tag}.{suffix}.{h}"] = summary(half(rows, h))
                        c = compare(model + tag, model + "icl", suffix, h)
                        if c:
                            N[f"{model}{tag}_vs_icl.{suffix}.{h}"] = c[0]

    def seeds_block(model, variant, seeds, refs):
        for suffix in SETS:
            for h in ("named", "anon"):
                tags = [f"{model}{variant}_n192_s{s}" for s in seeds]
                if not all((t, suffix) in data and half(data[(t, suffix)], h) for t in tags):
                    continue
                agg = {}
                sums = [summary(half(data[(t, suffix)], h)) for t in tags]
                for metric in RULES + ("exact",):
                    vals = [100 * s[metric]["rate"] for s in sums]
                    agg[metric] = {"mean": statistics.mean(vals), "sd": statistics.stdev(vals), "per_seed": vals}
                agg["disagree"] = [s["disagree"]["n"] for s in sums]
                agg["home_share"] = [round(100 * s["home_share"], 1) for s in sums]
                for ref in refs:
                    if ref == "home":
                        pers = []
                        for t in tags:
                            rows = half(data[(t, suffix)], h)
                            pers.append(paired(rows, [dict(r, t="home_win", s="home_win") for r in rows]))
                    else:
                        pers = [compare(t, ref, suffix, h) for t in tags]
                    if not all(pers):
                        continue
                    n_items = pers[0][0]["n"]
                    pooled = agg[f"pooled_vs_{ref}"] = {"per_seed": {}}
                    for rule in RULES + ("swing",):
                        tot = Counter()
                        for _, per in pers:
                            tot.update(per[rule])
                        d = [tot[m] for m in pers[0][1][rule]]
                        pooled[rule] = {"diff_pts": 100 * sum(d) / (len(tags) * n_items), "p": exact_flip_p(d),
                                        "ci": boot_ci(d, len(tags) * n_items)}
                        key = "pts" if rule == "swing" else "diff_pts"
                        pooled["per_seed"][rule] = [o[rule][key] for o, _ in pers]
                N[f"{model}{variant}_n192_s{seeds[0]}-{seeds[-1]}.{suffix}.{h}"] = agg

    for model in MODELS:
        seeds_block(model, "fakescore", (42, 43, 44), (model + "icl", "home"))
    seeds_block("", "std", tuple(range(42, 52)), ("icl", "home"))
    seeds_block("", "std", tuple(range(45, 52)), ("icl", "home"))

    # Fake scores against the standard adapters, seed by seed (same seed, same matches).
    for model in MODELS:
        for s in (42, 43, 44):
            for suffix in SETS:
                for h in ("named", "anon"):
                    c = compare(f"{model}fakescore_n192_s{s}", f"{model}std_n192_s{s}", suffix, h)
                    if c:
                        N[f"{model}fakescore_n192_s{s}_vs_std.{suffix}.{h}"] = c[0]

    # 5. Elo.
    elo = json.load(open(HERE / "elo_baseline.json"))
    for year, suffix in (("2022", "eval"), ("2026", "eval2026")):
        e = {m["fixture_id"]: m for m in elo[year]["matches"]}
        N[f"elo.{year}"] = {k: elo[year][k] for k in ("n", "no_draw", "band", "always_home", "favourite_won")}
        for model in MODELS:
            rows = data.get((model + "icl", suffix))
            if not rows:
                continue
            rows = half(rows, "named")
            elo_rows = [dict(r, t=e[r["match"]]["no_draw"], s=e[r["match"]]["no_draw"]) for r in rows]
            out, _ = paired(rows, elo_rows)
            N[f"{model}icl_vs_elo.{suffix}"] = {rule: out[rule] for rule in RULES}

    (HERE / "controls_numbers.json").write_text(json.dumps(N, indent=1))
    for k, v in N.items():
        if k.split(".")[0].endswith(("probe", "probe_guess", "probe_implied_result", "icl_by_probe")) or k.startswith("elo"):
            print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items() if x != "wilson"})
    print(len(N), "entries written")


if __name__ == "__main__":
    main()
