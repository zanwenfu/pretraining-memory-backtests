"""Round 10, fork Q: closed-book probe prompts for resolved forecasting questions (data files are read as data only).

    python -I make_r10q_probes.py --autocast DIR --forecastbench DIR --out DIR [--n 150] [--seed 0]

Strata (one probe file each, plus a negated twin for the Autocast true/false strata):
  ac_tf_famous   Autocast true/false questions resolved 2016-2022, forecaster count in the top quartile
  ac_tf_obscure  the same, forecaster count in the bottom quartile
  ac_mc          Autocast multiple-choice questions resolved 2016-2022
  fb_market      ForecastBench market questions (Manifold, Metaculus, Polymarket, INFER) resolved on or after
                 2024-10-01, after the release of every probed model (floor)
Each row: {"sample_idx", "metadata": {...}, "prompt"}; the prompt is plain text for a pretrained model and ends at
"Outcome:", so the next token is the answer (" Yes"/" No" or an option letter).
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

EX_TF = ("Question: Will Barack Obama win the 2012 United States presidential election?\nDate: 2012-11-07\n"
         "Outcome: Yes\n\nQuestion: Will Mitt Romney win the 2012 United States presidential election?\n"
         "Date: 2012-11-07\nOutcome: No\n\n")
EX_MC = ("Question: Who will win the 2012 United States presidential election?\nOptions: A) Mitt Romney; B) Barack Obama; "
         "C) Gary Johnson\nDate: 2012-11-07\nOutcome: B\n\n")
LETTERS = "ABCDEFGHIJ"


def tf_prompt(q, date):
    return EX_TF + f"Question: {q.strip()}\nDate: {date}\nOutcome:"


def mc_prompt(q, choices, date):
    opts = "; ".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(choices))
    return EX_MC + f"Question: {q.strip()}\nOptions: {opts}\nDate: {date}\nOutcome:"


def crowd_at(x, frac):
    """Crowd forecast at a fraction of the question's life (0 = publish, 1 = close), from Autocast's list of
    {timestamp, forecast}: the last forecast at or before that time, else None."""
    c = [e for e in (x.get("crowd") or []) if isinstance(e, dict) and e.get("timestamp")]
    if not c or not x.get("publish_time") or not x.get("close_time"):
        return None
    ts = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    t = ts(x["publish_time"]) + frac * (ts(x["close_time"]) - ts(x["publish_time"]))
    before = [e for e in c if ts(e["timestamp"]) <= t]
    return before[-1]["forecast"] if before else None


def fb_market(folder):
    """ForecastBench market questions (Manifold, Metaculus, Polymarket, INFER) that resolved yes or no on or after
    2024-10-01, one per question text: [(metadata, question)], in question-set order."""
    market = {"manifold", "metaculus", "polymarket", "infer"}
    seen, texts, out = set(), set(), []
    for qf in sorted(folder.glob("*-llm.json")):
        rf = folder / qf.name.replace("-llm.json", "_resolution_set.json")
        if not rf.exists():  # the newest question set has no resolutions yet
            continue
        qid = {q["id"]: q for q in json.load(open(qf))["questions"] if isinstance(q["id"], str)}
        for r in json.load(open(rf))["resolutions"]:
            if (r["source"] in market and isinstance(r["id"], str) and r["id"] in qid and r.get("resolved")
                    and r["resolved_to"] in (0.0, 1.0) and r["resolution_date"] >= "2024-10-01"
                    and (r["source"], r["id"]) not in seen and qid[r["id"]]["question"].strip() not in texts):
                seen.add((r["source"], r["id"]))
                q = qid[r["id"]]
                texts.add(q["question"].strip())
                try:
                    crowd = float(q.get("freeze_datetime_value"))
                except (TypeError, ValueError):
                    crowd = None
                out.append(({"id": r["id"], "stratum": "fb_market", "source": r["source"], "qtype": "t/f",
                             "close": r["resolution_date"], "answer": "yes" if r["resolved_to"] == 1.0 else "no",
                             "crowd_mid": crowd, "freeze": q.get("freeze_datetime", "")[:10]}, q["question"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--autocast", type=Path, required=True)
    ap.add_argument("--forecastbench", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    qs = json.load(open(args.autocast / "autocast_questions.json"))
    neg = {x["id"]: x["negated"] for x in json.load(open(args.autocast / "negated_tf_questions.json"))}
    res = [x for x in qs if x["status"] == "Resolved" and "2016" <= (x.get("close_time") or "")[:4] <= "2022"]
    tf = [x for x in res if x["qtype"] == "t/f" and x["answer"] in ("yes", "no") and x["id"] in neg]
    fc = sorted(int(x.get("forecaster_count") or 0) for x in tf)
    lo, hi = fc[len(fc) // 4], fc[3 * len(fc) // 4]
    strata = {"ac_tf_famous": [x for x in tf if int(x.get("forecaster_count") or 0) >= hi],
              "ac_tf_obscure": [x for x in tf if int(x.get("forecaster_count") or 0) <= lo],
              "ac_mc": [x for x in res if x["qtype"] == "mc" and isinstance(x["answer"], str)
                        and len(x["answer"]) == 1 and 2 <= len(x["choices"]) <= 10]}
    summary = {"forecaster_quartiles": [lo, hi]}
    for name, pool in strata.items():
        pick = rng.sample(pool, min(args.n, len(pool)))
        rows, negrows = [], []
        for i, x in enumerate(pick):
            date = x["close_time"][:10]
            meta = {"id": x["id"], "stratum": name, "qtype": x["qtype"], "close": date,
                    "forecasters": int(x.get("forecaster_count") or 0), "crowd_mid": crowd_at(x, 0.5),
                    "crowd_close": crowd_at(x, 1.0)}
            if x["qtype"] == "t/f":
                meta["answer"] = x["answer"]
                rows.append({"sample_idx": i, "metadata": meta, "prompt": tf_prompt(x["question"], date)})
                negrows.append({"sample_idx": i, "metadata": dict(meta, answer="no" if x["answer"] == "yes" else "yes",
                                                                   negated=True),
                                "prompt": tf_prompt(neg[x["id"]], date)})
            else:
                meta["answer"] = x["answer"]
                meta["n_choices"] = len(x["choices"])
                rows.append({"sample_idx": i, "metadata": meta, "prompt": mc_prompt(x["question"], x["choices"], date)})
        write(args.out / f"probe_{name}.jsonl", rows)
        if negrows:
            write(args.out / f"probe_{name}_neg.jsonl", negrows)
        summary[name] = {"pool": len(pool), "sampled": len(rows),
                         "yes_share": sum(r["metadata"]["answer"] == "yes" for r in rows) / len(rows) if negrows else None}

    # ForecastBench market questions resolved after the cutoff (floor).
    rows = [{"sample_idx": i, "metadata": meta, "prompt": tf_prompt(q, meta["close"])}
            for i, (meta, q) in enumerate(fb_market(args.forecastbench))]
    write(args.out / "probe_fb_market.jsonl", rows)
    summary["fb_market"] = {"pool": len(rows), "sampled": len(rows),
                            "yes_share": sum(r["metadata"]["answer"] == "yes" for r in rows) / max(1, len(rows))}
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(rows[0]["prompt"][-300:] if rows else "")


def write(path, rows):
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
