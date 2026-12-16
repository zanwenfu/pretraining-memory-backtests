"""Round rv46's price (notes/predictions_rv46_skill_forecaster.md, Budget): GPU-hours per task and stage, from rv38's MEASURED form-SR
runs on the same models, card, scorer and tests (batch 1: scoring only; batch 2: training and scoring), read from rv38's own job logs
(the scorer's per-file times, its load, the answers' times, training and staging), plus 10% for the longer prompts (the line adds about
27 tokens to prompts of about 205; review, price check: +13-15% of the prompt, scoring and training grow less). The release rule's sum
before batch 1 (rv38's rule, review M1) and the ceiling (rv38's worst-to-measured ratio 1.23). Arithmetic only; no GPU.

    python price_rv46.py --b1-logs DIR --b2-logs DIR [--out F.json]
DIR: rv38's job logs of batch 1 (jobs 14160730, -33, -34, -35) and batch 2 (14171296-99) (the laptop's verified copies in
rerun/restore_dec7/rv38_batch1/logs/rv38 and rv38_batch2/logs/rv38).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

B1 = {"l3i": "14160730_0", "q7i": "14160733_0", "o7i": "14160734_0", "mn": "14160735_0"}
B2 = {"l3i": "14171296_0", "q7i": "14171297_0", "o7i": "14171298_0", "mn": "14171299_0"}
SACCT_B1 = {"l3i": 2956, "q7i": 2956, "o7i": 3066, "mn": 4125}   # notes/run_rv38_batch1.md (sacct elapsed, s)
SACCT_B2 = {"l3i": 3438, "q7i": 3354, "o7i": 3475, "mn": 4568}   # notes/run_rv38_batch2.md
LINE = 1.10            # the Dixon-Coles line's share of extra time on prompt-dependent parts
STAGING_WORST = 649    # the slowest staging seen (rv39)
REPRO = {"l3i": 63, "q7i": 58, "o7i": 57, "mn": 120}  # rv38's pilot REPRODUCE SECONDS (mn: none logged at the pilot; 2 x the others)
FULL_PASS = 230        # one scorer load (about 200 s) and 24 full forward passes (assumed; rv38's pilot ran it with one-at-a-time rows)
FIXED = 60
PILOT_PROMPTS = {"l3i": 160 + 32 + 260, "mn": 160 + 32 + 260, "q7i": 160 + 32, "o7i": 160 + 32}
PILOT_LIMIT = {"l3i": 3000, "mn": 3600, "q7i": 2700, "o7i": 2700}  # 0:50:00, 1:00:00, 0:45:00, 0:45:00 (1.3 x estimate + 0:10:00, rounded up)


def parse(text):
    files = [(int(n), float(t)) for n, t in re.findall(r"^wrote \S+: (\d+) prompts in (\d+)s", text, re.M)]
    ans = [(int(n), float(t)) for n, t in re.findall(r"^wrote \S+: (\d+) answers in (\d+)s", text, re.M)]
    one = lambda pat: float((re.findall(pat, text, re.M) or [0])[-1])
    return {"files": files, "answers": ans, "probs_s": one(r"^PROBS SECONDS (\d+)"), "stage_s": one(r"^STAGE SECONDS (\d+)"),
            "train_s": one(r"^TRAIN SECONDS (\d+)"), "answer_s": [float(x) for x in re.findall(r"^ANSWER SECONDS (\d+)", text, re.M)]}


def limit_h(sec):
    s = max(1200, 1.3 * sec + 600)
    return math.ceil(s / 60) / 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-logs", type=Path, required=True)
    ap.add_argument("--b2-logs", type=Path, required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = {"models": {}}
    for tag in ("l3i", "mn", "q7i", "o7i"):
        x = parse((a.b1_logs / f"pr-rv38-b1-{B1[tag]}.out").read_text())
        y = parse((a.b2_logs / f"pr-rv38-b2-{B2[tag]}.out").read_text())
        rate = sum(t for _, t in x["files"]) / sum(n for n, _ in x["files"])
        load = x["probs_s"] - sum(t for _, t in x["files"])
        arate = max(t / n for n, t in x["answers"])
        aload = max(a_ - t for a_, (_, t) in zip(sorted(x["answer_s"]), sorted(x["answers"], key=lambda z: z[1])))
        train = y["train_s"]
        n = PILOT_PROMPTS[tag]
        pilot = 130 + REPRO[tag] + train + load + n * rate * LINE + aload + 40 * arate * LINE + FULL_PASS + FIXED
        pilot_worst = pilot - 130 + STAGING_WORST
        anchor = 130 + load + 160 * rate + 30 if tag in ("l3i", "mn") else 0.0
        b1 = SACCT_B1[tag] * LINE
        b2 = SACCT_B2[tag] * LINE
        noline = 130 + load + 760 * rate + FIXED if tag in ("l3i", "mn") else 0.0
        out["models"][tag] = {"rate_s_per_prompt": rate, "scorer_load_s": load, "answer_s_each": arate, "answer_load_s": aload, "train_s": train,
                              "pilot_s": pilot, "pilot_s_slow_staging": pilot_worst, "pilot_limit_s": PILOT_LIMIT[tag],
                              "pilot_limit_over_estimate": PILOT_LIMIT[tag] / pilot, "scoreanchor_s": anchor, "b1_s": b1, "b2_s": b2, "b3_s": b2,
                              "noline_s": noline, "b1_limit_h": limit_h(b1), "b2_limit_h": limit_h(b2)}
    m = out["models"]
    pilot = sum(v["pilot_s"] for v in m.values()) + sum(v["scoreanchor_s"] for v in m.values()) + (130 + m["l3i"]["train_s"] + 30)
    b1 = sum(v["b1_s"] for v in m.values())
    b2 = sum(v["b2_s"] for v in m.values())
    nl = sum(v["noline_s"] for v in m.values())
    h = lambda s: s / 3600
    b3_held = max(sum(v["b2_limit_h"] for v in m.values()), 1.3 * h(b2) + 4 / 6)
    out["stages_gpu_hours"] = {"pilot": h(pilot), "b1": h(b1), "b2": h(b2), "b3": h(b2), "noline_optional": h(nl),
                               "round_without_noline": h(pilot + b1 + 2 * b2), "round_with_noline": h(pilot + b1 + 2 * b2 + nl)}
    out["release_before_b1"] = {"used_pilot": h(pilot), "b1": h(b1), "b2": h(b2), "b3_held": b3_held,
                                "sum": h(pilot) + h(b1) + h(b2) + b3_held, "cap": 20.0,
                                "every_batch_at_full_limits_instead": h(pilot) + sum(v["b1_limit_h"] + 2 * v["b2_limit_h"] for v in m.values())}
    out["ceiling"] = {"worst_to_measured_1_23": 1.23 * h(pilot + b1 + 2 * b2), "plus_one_retry_of_mn_b2": 1.23 * h(pilot + b1 + 2 * b2) + m["mn"]["b2_limit_h"],
                      "with_noline": 1.23 * h(pilot + b1 + 2 * b2 + nl)}
    out["repilot_cost"] = h(pilot)
    js = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(js)
    print(js)


if __name__ == "__main__":
    main()
