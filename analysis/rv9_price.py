"""Prices of the GPU runs blind review 9 suggests (notes/review_blind9_nov3.md, triage C), from the accounting of the same job
types on this cluster (rerun/compute/sacct_2026-10-22_to_nov02c.txt). Nothing is run on a GPU here.

    python analysis/rv9_price.py

Per-run GPU-hours are the mean ElapsedRaw x GPUs of completed jobs of the same type:
  main arm      r10s-<model> array tasks (one 192-match arm: three epochs and the four tests), and r8h1-<qwen>-<arm>-s<seed> jobs
                for the Qwen models, r22-run for OLMo-2; the two Qwen2.5-14B League Two jobs that ran twice as long are kept.
  control arm   r13d-ctl-<model> (the round-13 controls, one 192-match arm with its tests)
  2,000 alone   the one round-21 fake run trained alone (job 13230210, Llama-3.1-8B) and the round-13 2,000-match real runs
                (r13d-big-*), which give each model's time relative to Llama-3.1-8B
  probe         r19-6* direct-question audit jobs on base and instruction-tuned models (inference only), pilots left out
Wall clock assumes every run of a version starts at once (the GPUs were free enough for that in rounds 10, 13 and 21), plus a
first-seed check before the rest. Writes analysis/rv9_price.json.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SACCT = HERE.parent / "rerun" / "compute" / "sacct_2026-10-22_to_nov02c.txt"


def jobs():
    out = []
    for i, line in enumerate(open(SACCT)):
        f = line.rstrip("\n").split("|")
        if i == 0 or len(f) < 7 or not f[6].startswith("COMPLETED"):
            continue
        g = re.search(r"gres/gpu=(\d+)", f[5])
        t = re.search(r"gres/gpu:([a-z0-9_]+)=", f[5])
        if g:
            out.append({"id": f[0], "name": f[1], "h": int(f[4]) / 3600 * int(g.group(1)), "gpu": t.group(1) if t else None})
    return out


def mean(js, pat, min_h=0.0):
    v = [j["h"] for j in js if re.fullmatch(pat, j["name"]) and j["h"] >= min_h]
    return {"mean_h": float(np.mean(v)), "max_h": float(np.max(v)), "n": len(v), "gpu": sorted({j["gpu"] for j in js if re.fullmatch(pat, j["name"])})}


def main():
    J = jobs()
    m = {}
    for t in ("l31i", "l3i", "mi", "g2i", "g3i", "l70i"):
        m[f"main {t}"] = mean(J, rf"r10s-{t}")
    for t in ("q7i", "q14i", "q3"):
        m[f"main {t}"] = mean(J, rf"r8h1-{t}-(known|unknown)_(real|fake)-s4\d")
    m["main o7i"] = mean(J, r"r22-run")
    for t in ("l31i", "l3i", "mi", "g2i", "g3i"):
        m[f"control {t}"] = mean(J, rf"r13d-ctl-{t}")
    solo = [j for j in J if j["id"] == "13230210_0"][0]["h"]
    big = {t: mean(J, rf"r13d-big-{t}")["mean_h"] for t in ("l31i", "g3i")}
    big["mi"] = mean(J, r"r13d-big-mi-bf16")["mean_h"]
    m["2000 alone"] = {t: solo * big[t] / big["l31i"] for t in big}
    m["2000 alone"]["_measured_l31i"] = solo
    shared = {"13230528": 3, "13230529": 3, "13230530": 3, "13230531": 3, "13230532": 3, "13230533": 2}
    m["2000 shared per run"] = float(np.mean([j["h"] / shared[j["id"]] for j in J if j["id"] in shared]))
    m["probe audit"] = mean(J, r"r19-6[a-z]?-[a-z0-9]+", min_h=0.1)  # the audit jobs, not their 1-5 minute pilots
    h = lambda k: m[k]["mean_h"]
    small = ("l31i", "l3i", "mi", "g2i", "g3i")
    P = {}
    # (a) Fake scores as a within-result derangement that keeps each pool's exact score distribution.
    P["a_derangement"] = {
        "minimal": {"what": "the Premier League fake arm for the five small knowing models, seeds 42-44",
                    "runs": 15, "gpu_h": 3 * sum(h(f"main {t}") for t in small), "wall_h": max(m[f"main {t}"]["max_h"] for t in small) * 2},
        "full": {"what": "both fake arms (Premier League and League Two) for all ten models at their seed counts (five for the six "
                         "knowing models, three for the Qwen models and OLMo-2)",
                 "runs": 2 * (5 * 6 + 3 * 4),
                 "gpu_h": 2 * (5 * sum(h(f"main {t}") for t in small + ("l70i",)) + 3 * sum(h(f"main {t}") for t in ("q7i", "q14i", "q3", "o7i"))),
                 "wall_h": m["main l70i"]["max_h"] * 2 + 1}}
    # (b) The date-shuffled control at five seeds: seeds 45 and 46 for the five small knowing models.
    P["b_date_shuffled"] = {
        "minimal": {"what": "Llama-3.1-8B, seeds 45 and 46", "runs": 2, "gpu_h": 2 * h("control l31i"), "wall_h": m["control l31i"]["max_h"]},
        "full": {"what": "the five small knowing models, seeds 45 and 46", "runs": 10, "gpu_h": 2 * sum(h(f"control {t}") for t in small),
                 "wall_h": max(m[f"control {t}"]["max_h"] for t in small) + 0.5}}
    # (c) A second knowledge detector on the base models (Min-K% probability), inference only; priced as a share of an audit job.
    a = h("probe audit")
    P["c_min_k"] = {
        "minimal": {"what": "Min-K% on the six knowing base models and the three Qwen base models: the Premier League and League Two "
                            "pools, the 2019-20 test and the fictional fixtures (about 1,000 texts a model); a pilot first measures it",
                    "runs": 9, "gpu_h": 9 * 0.5 * a, "wall_h": 1.0, "note": "estimate: half a direct-question audit job a model"},
        "full": {"what": "also the 2024-25 pool and the 2025-26 test, two text forms, and the instruction-tuned models that were trained",
                 "runs": 18, "gpu_h": 18 * 0.75 * a, "wall_h": 2.0, "note": "estimate"}}
    # (d) Fake 2,000-match runs retrained alone (17 of round 21's 18 fake runs shared a GPU).
    al = m["2000 alone"]
    P["d_alone"] = {
        "minimal": {"what": "Gemma-3-12B and Mistral-7B big_known_fake seed 42 alone (Llama-3.1-8B's seed 42 already ran alone), "
                            "compared with their shared runs", "runs": 2, "gpu_h": al["g3i"] + al["mi"], "wall_h": max(al["g3i"], al["mi"]) + 0.3},
        "full": {"what": "all 17 shared fake runs again, each alone", "runs": 17,
                 "gpu_h": 5 * al["l31i"] + 6 * al["g3i"] + 6 * al["mi"], "wall_h": max(al.values()) + 0.5}}
    out = {"measured": m, "prices": P, "source": str(SACCT.relative_to(HERE.parent)), "definitions": __doc__}
    (HERE / "rv9_price.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for k, v in P.items():
        for ver, x in v.items():
            print(f"{k:16s} {ver:8s} runs {x['runs']:3d}  GPU-h {x['gpu_h']:6.1f}  wall {x['wall_h']:4.1f} h  {x['what'][:90]}")


if __name__ == "__main__":
    main()
