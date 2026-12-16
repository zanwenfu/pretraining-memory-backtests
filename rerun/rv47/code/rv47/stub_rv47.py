"""Round rv47 free dry run only: a stand-in for train_rv47.py and answer_rv47.py (no model, no card, no torch). It writes files of the
same names and forms, and prints the same timing lines, so the job script, the readers, the guard's limits and the submit script can be
run end to end on stand-in outputs. It never sees a truth (the prompt files hold none). STUB_PLANT picks a planted fault:
  nanloss     a non-finite training loss              rising     the last logged loss above the first
  noadapter   training writes no adapter              badparse   a quarter of the answers in a wrong form
  copy        every answer repeats last month's value (the truth-free pilot stop)
  short       an answer file one line short           arith16    a record in another arithmetic
  scorerfail  the cached scorer's check fails (windows dropped)  oom   the memory check runs out of memory (exit 14)
  cacheerr    the window memory check raises a cache error after a passed scorer check (review 2, B1: windows dropped, answers kept)
  span        a span check fails (exit 12)

    python stub_rv47.py train --tag T --model DIR --train F --eval F --out DIR --seed S
    python stub_rv47.py run --tag T --stage S --model DIR --adapter DIR --prompts DIR --out DIR --rv45-code DIR [--windows yes|no]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpi_rv47 as C  # noqa: E402

PLANT = os.environ.get("STUB_PLANT", "")
ROW = re.compile(r"^[A-Z][a-z]+ \| (-?[0-9]+\.[0-9]|not published) \| ")


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def last_of(prompt):
    rows = [ln for ln in prompt.split("\n") if ROW.match(ln)]
    v = rows[-1].split(" | ")[1]
    return C.parse_answer(v)["value"]


def train(a):
    os.makedirs(a.out, exist_ok=True)
    if PLANT == "noadapter":
        print("stand-in: no adapter written", flush=True)
        return 0
    n = sum(1 for _ in open(a.train))
    losses = [2.0 / (1 + 0.3 * i) for i in range(12)]
    if PLANT == "nanloss":
        losses[5] = float("nan")
    if PLANT == "rising":
        losses = list(reversed(losses))
    log = [{"loss": x, "step": 5 * (i + 1), "epoch": (i + 1) / 4} for i, x in enumerate(losses)]
    log += [{"eval_loss": 1.0 - 0.1 * e, "epoch": e, "step": 12 * e} for e in (1, 2, 3)]
    json.dump(log, open(os.path.join(a.out, "trainer_log.json"), "w"), default=str)
    open(os.path.join(a.out, "adapter_model.safetensors"), "wb").write(f"stand-in {a.tag} {a.seed} {n}".encode())
    json.dump({"tag": a.tag, "seed": a.seed, "train_seconds": 1.0, "peak_gb": 0.0, "quantized": True, "compute": "torch.bfloat16",
               "mem_fallback": False, "max_steps": -1, "stub": True}, open(os.path.join(a.out, "train_meta.json"), "w"))
    print(f"LOAD SECONDS 0 tag {a.tag} quantized True compute torch.bfloat16 seed {a.seed} mem_fallback False", flush=True)
    print(f"TRAIN PEAK GB 0.0 seconds 1", flush=True)
    print("saved", a.out)
    return 0


def run(a):
    if os.path.exists(os.path.join(a.out, "checks.json")):
        raise SystemExit(f"REFUSED: {a.out} already holds outputs")
    os.makedirs(a.out, exist_ok=True)
    plan = json.load(open(os.path.join(a.prompts, "plan_rv47.json")))
    st = plan["stages"][a.stage] if a.stage != "dry" else plan["stages"]["pilot"]
    by = {}
    for name in sorted(set(st["answers"]) | set(st["windows"])):
        for line in open(os.path.join(a.prompts, f"{name}.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            by[r["id"]] = r
    meta = json.load(open(os.path.join(a.adapter, "train_meta.json")))
    print("ANSWER", json.dumps({"tag": a.tag, "stage": a.stage, "device": "stand-in", "arith": "float32, TF32 products"}), flush=True)
    if PLANT == "span":
        print("SPAN CHECK FAIL (planted)", flush=True)
        sys.exit(12)
    print(f"SPAN CHECKS {a.tag}: {sum(len(v) for v in st['windows'].values())} window prompts, 0 failures; longest prompt 300 tokens", flush=True)
    print("LOAD SECONDS 0 quantized True", flush=True)
    if PLANT == "oom":
        print(f"MEMCHECK {a.tag}: OUT OF MEMORY (planted)", flush=True)
        sys.exit(14)
    print(f"MEMCHECK {a.tag}: longest greedy batch and longest window, peak 1.0 GB: OK", flush=True)
    want = a.windows == "yes"
    sc = {"prompts": [], "max_abs_diff": 0.0, "verdict": "PASS"} if (st["scorer_check"] and want) else {"verdict": "not run"}
    if PLANT == "scorerfail" and st["scorer_check"] and want:
        sc = {"prompts": [], "max_abs_diff": 0.02, "verdict": "FAIL"}
    dropped = None
    if sc["verdict"] == "FAIL":
        want, dropped = False, "the scorer check did not pass (planted)"
    json.dump(sc, open(os.path.join(a.out, "scorer_check.json"), "w"))
    print(f"SCORER CHECK {a.tag}: {sc['verdict']}", flush=True)
    if PLANT == "cacheerr" and want:
        want, dropped = False, "the window memory check: TypeError: cache of type StandInCache cannot be repeated (planted)"
        print(f"WINDOWS DROPPED {a.tag}: {dropped}", flush=True)
    arith = "bfloat16" if PLANT == "arith16" else "float32, TF32 products"
    seed = meta["seed"]
    for name, ids in st["answers"].items():
        t1 = time.time()
        rows = []
        for k, i in enumerate(ids):
            last = last_of(by[i]["prompt"])
            r = h(f"{a.tag}{seed}{i}") % 9 - 4 if PLANT != "copy" else 0  # a change of -0.4 .. +0.4 (stand-in skill: none)
            v = last + r
            text = f" {C.fmt(v)}\n"
            if PLANT == "badparse" and k % 4 == 0:
                text = " about three\n"
            pr = C.parse_answer(text)
            rows.append({"id": i, "ids": [1, 2, 3], "lps": [-0.1, -0.1, -0.1], "text": text,
                         "value": None if pr["value"] is None else C.fmt(pr["value"]), "exact": pr["exact"], "arith": arith})
        if PLANT == "short":
            rows = rows[:-1]
        with open(os.path.join(a.out, f"answers_{name}.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"GREEDY SECONDS {name} {0.01 * len(ids) + time.time() - t1:.1f} answers {len(ids)}", flush=True)
    if want:
        for name, ids in st["windows"].items():
            with open(os.path.join(a.out, f"windows_{name}.jsonl"), "w") as fh:
                for i in ids:
                    lp = [-((j - 30 - (h(i) % 5 - 2)) ** 2) / 50.0 - 1.0 for j in range(61)]
                    fh.write(json.dumps({"id": i, "lp": lp, "arith": arith}) + "\n")
            print(f"WINDOW SECONDS {name} {0.02 * len(ids):.1f} prompts {len(ids)}", flush=True)
    checks = {"info": {"tag": a.tag, "stage": a.stage, "stub": True, "plant": PLANT}, "scorer_check": sc["verdict"],
              "windows_written": want, "seconds_total": 1.0, "peak_gb": 1.0, "train_meta": meta}
    if dropped:
        checks["windows_dropped"] = dropped
    json.dump(checks, open(os.path.join(a.out, "checks.json"), "w"))
    with open(os.path.join(a.out, "MD5SUMS"), "w") as fh:
        for f in sorted(os.listdir(a.out)):
            if f != "MD5SUMS":
                fh.write(f"{C.md5(os.path.join(a.out, f))}  {f}\n")
    print(f"ANSWERS DONE {a.tag} {a.stage} seconds 1.0 peak 1.0 GB windows {want}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "run"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stage")
    ap.add_argument("--model")
    ap.add_argument("--adapter")
    ap.add_argument("--prompts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rv45-code")
    ap.add_argument("--windows", default="yes")
    ap.add_argument("--train")
    ap.add_argument("--eval")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    return train(a) if a.cmd == "train" else run(a)


if __name__ == "__main__":
    sys.exit(main())
