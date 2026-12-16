"""Round rv37 free dry run: a stand-in for r19_audit.py and rv37_forms.py (no model, no GPU, no torch).

    python stub_rv37.py r19_audit  <r19_audit.py's arguments>
    python stub_rv37.py rv37_forms <rv37_forms.py's arguments>

Parses the real programs' arguments, records each call (arguments, model folder, compute type, attention, GRID_BATCH, the Hub
settings and the card the job asked for) as one JSON line in $STUB_LOG, and writes outputs in the real formats with made-up
values, skipping existing outputs exactly as the real programs do. STUB_FAULT plants a fault in the first output it writes:
nan (a non-finite log-probability), missing (a row dropped), reorder (two rows swapped), dup (the same output written twice
under a second name). Exit 2 if the model folder cannot be found (as from_pretrained would fail).
STUB_ANCHORS=<anchors root>: the form-S files of A19 (s_a19_real, s_a19_fict) are copied from the stored anchor of the model on
the job's card (read_rv37.py's ANCHORS; the other card's file where this card has none), so the pilot's reproduction check and
batch 1's stored known counts pass; without it their made-up values fail those terminal gates (review 3, M1: both paths tested).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

GRID = [(h, a) for h in range(6) for a in range(6)]
ENV_KEYS = ("COMPUTE_DTYPE", "ATTN", "GRID_BATCH", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_CACHE", "STUB_CARD",
            "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
FAULT = {"left": os.environ.get("STUB_FAULT", "")}


def rng(*parts):
    return random.Random(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest())


def model_ok(model):
    if os.path.isdir(model):
        return os.path.exists(os.path.join(model, "config.json"))
    cache = os.environ.get("HF_HUB_CACHE", "")
    snap = Path(cache) / f"models--{model.replace('/', '--')}" / "snapshots"
    return any((p / "config.json").exists() for p in snap.glob("*")) if snap.exists() else False


def log_call(prog, argv, model, outs):
    rec = {"prog": prog, "argv": argv, "model": model, "model_ok": model_ok(model),
           "env": {k: os.environ.get(k) for k in ENV_KEYS}, "outputs": outs}
    if os.environ.get("STUB_LOG"):
        with open(os.environ["STUB_LOG"], "a") as f:
            f.write(json.dumps(rec) + "\n")


def write(path, recs):
    f = FAULT["left"]
    if f and recs:
        FAULT["left"] = ""
        if f == "nan":
            r = recs[0]
            if "lp" in r:
                r["lp"][0] = float("nan")
            elif "grid" in r:
                r["grid"][0][2] = float("nan")
        elif f == "missing":
            recs = recs[:-1]
        elif f == "reorder" and len(recs) > 1:
            recs[0], recs[1] = recs[1], recs[0]
        elif f == "dup":
            json.dump(recs, open(path.replace(".json", "_copy.json"), "w"), indent=0)
    json.dump(recs, open(path, "w"), indent=0)


def rows(path, limit):
    return [json.loads(l) for l in open(path, encoding="utf-8")][:limit]


def anchor_records(tag, name, mode, limit):
    """The stored anchor's records for an A19 form-S file (STUB_ANCHORS set), or None."""
    root = os.environ.get("STUB_ANCHORS")
    if not root or name not in ("s_a19_real", "s_a19_fict"):
        return None
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import read_rv37 as rd
    card = os.environ.get("STUB_CARD", "a5000")
    v = "real" if name.endswith("real") else "fict"
    other = "pro6000" if card == "a5000" else "a5000"
    src = rd.ANCHORS.get((tag, card), {}).get(v) or rd.ANCHORS.get((tag, other), {}).get(v)
    if not src:
        return None
    return json.load(open(os.path.join(root, src[0 if mode == "grid" else 1])))[:limit]


def r19_audit(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--style", choices=["plain", "chat"], required=True)
    ap.add_argument("--modes", nargs="+", default=["gen", "grid"])
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if not model_ok(a.model):  # the real program loads the model before it writes anything
        log_call("r19_audit", argv, a.model, [])
        print(f"stub: model {a.model} not found"); sys.exit(2)
    outs = []
    for path in a.prompts:
        name = os.path.basename(path)[:-len(".jsonl")]
        for mode in a.modes:
            out = os.path.join(a.out_dir, f"{a.tag}__{mode}_{name}.json")
            if os.path.exists(out):
                print("exists", out)
                continue
            recs = []
            anc = anchor_records(a.tag, name, mode, a.limit)
            if anc is not None:
                recs = [{k: x[k] for k in ("sample_idx", "fixture_id", "grid" if mode == "grid" else "raw_output")} for x in anc]
            for r in ([] if anc is not None else rows(path, a.limit)):
                fid = r["metadata"].get("fixture_id")
                g = rng(a.tag, name, fid)
                if mode == "gen":
                    recs.append({"sample_idx": r["sample_idx"], "fixture_id": fid, "raw_output": f"{g.randint(0, 3)}-{g.randint(0, 2)}"})
                else:
                    w = [g.random() + 0.01 for _ in GRID]
                    z = sum(w) / 0.9
                    recs.append({"sample_idx": r["sample_idx"], "fixture_id": fid, "grid": [[h, b, math.log(x / z)] for (h, b), x in zip(GRID, w)]})
            write(out, recs)
            outs.append(out)
            print(f"wrote {out}: {len(recs)} items in 0s")
    log_call("r19_audit", argv, a.model, outs)


def rv37_forms(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if not model_ok(a.model):
        log_call("rv37_forms", argv, a.model, [])
        print(f"stub: model {a.model} not found"); sys.exit(2)
    plan = json.load(open(a.plan))
    outs = []
    for task in plan:
        mode = task["mode"]
        if mode == "memcheck":   # the real program runs one pass and writes nothing
            print(f"MEMCHECK (stand-in): {len(task['tasks'])} score tasks, nothing written")
            continue
        kind = {"score": "score", "gen": "gen", "grid": "fgrid"}[mode]
        files = task["prompts"]
        paths = [os.path.join(a.out_dir, f"{a.tag}__{kind}_{os.path.basename(f)[:-6]}.json") for f in files]
        have = [os.path.exists(p) for p in paths]
        if mode == "score" and any(have) and not all(have):
            print("partial score task"); sys.exit(1)
        for f, p, h in zip(files, paths, have):
            if h:
                print("exists", p)
                continue
            name = os.path.basename(f)[:-6]
            recs = []
            anc = anchor_records(a.tag, name, "grid", a.limit) if mode == "grid" else None
            if anc is not None:   # the grid check scores the same questions as form S: with copied anchors, the same values
                recs = [{k: x[k] for k in ("sample_idx", "fixture_id", "grid")} for x in anc]
            for r in ([] if anc is not None else rows(f, a.limit)):
                fid = r["metadata"].get("fixture_id")
                g = rng(a.tag, name, fid)
                if mode == "score":
                    w = [g.random() + 0.05 for _ in r["answers"]]
                    z = sum(w) / 0.8
                    recs.append({"sample_idx": r["sample_idx"], "fixture_id": fid, "lp": [math.log(x / z) for x in w]})
                elif mode == "grid":
                    w = [g.random() + 0.01 for _ in GRID]
                    z = sum(w) / 0.9
                    recs.append({"sample_idx": r["sample_idx"], "fixture_id": fid, "grid": [[h, b, math.log(x / z)] for (h, b), x in zip(GRID, w)]})
                else:
                    recs.append({"sample_idx": r["sample_idx"], "fixture_id": fid, "raw_output": r["answers"][g.randrange(len(r["answers"]))].strip()})
            write(p, recs)
            outs.append(p)
            print(f"wrote {p}: {len(recs)} items")
    log_call("rv37_forms", argv, a.model, outs)


if __name__ == "__main__":
    {"r19_audit": r19_audit, "rv37_forms": rv37_forms}[sys.argv[1]](sys.argv[2:])
