"""Round rv40 free dry run: the stand-in for `probe_rv40.py run` (no model, no torch; runs with the analysis environment).

    python stub_rv40.py run [the probe's arguments]

Reads the same question files through probe_rv40.read_set (alignment and no-truth checks included), writes the probe's files with the
same names, fields and log lines (scores_<set>.jsonl, greedy_<set>.jsonl, checks.json, MD5SUMS; PROBE, SPAN CHECKS, LOAD SECONDS,
MEMCHECK, TASK SECONDS, GREEDY SECONDS, PROBE DONE), with made-up values fixed by a hash of the item and candidate. Planted faults
for the reader's tests (STUB_PLANT): nonfinite (one log-probability is NaN), missing (the last item's line is dropped), reorder (two
items swapped), dup (one item twice), shortrow (one version loses a candidate), badformat (greedy answers like "$5.35"), lowmass
(format mass 0.3), weakend (blank-line probability 0.01), pathdiff (the model's ids differ from the scorer's), arith16 (the first
item's score record says bfloat16 arithmetic). Precision change (Dec 8): every record carries the probe's arithmetic label ("arith":
probe_rv40.ARITH, the card's label for every stage except dry).
"""
import argparse
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("RV40_DEVICE", "cpu")
import probe_rv40 as P  # noqa: E402  (pure-Python parts only; torch is imported inside functions)


def h(*x):
    return int(hashlib.md5("|".join(map(str, x)).encode()).hexdigest(), 16)


def lp_of(tag, item, ver, c):
    return -2.0 - (h(tag, item, ver, c) % 1000) / 200.0


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--load", default="registered")
    ap.add_argument("--format-sets", default=None)
    a = ap.parse_args(argv)
    plant = os.environ.get("STUB_PLANT", "")
    if os.path.exists(os.path.join(a.out, "checks.json")):
        raise SystemExit(f"REFUSED: {a.out} already holds outputs")
    os.makedirs(a.out, exist_ok=True)
    AR = P.ARITH["cpu" if a.stage == "dry" else "cuda"]
    print("PROBE", json.dumps({"tag": a.tag, "stage": a.stage, "load": a.load, "stub": True, "card": os.environ.get("STUB_CARD"), "arith": AR}), flush=True)
    sets = [s for s in a.sets.split(",") if s]
    items = []
    for s in sets:
        its = P.read_set(a.prompts, s)
        items += its[:a.limit] if a.limit else its
    print(f"SPAN CHECKS {a.tag}: {3 * len(items)} windows, 0 failures (stand-in)", flush=True)
    print("LOAD SECONDS 1 (stand-in)", flush=True)
    print(f"MEMCHECK {a.tag}: 60 rows, longest 170 tokens, peak 1.0 GB, passes 1: OK (stand-in)", flush=True)
    for s in sets:
        sits = [it for it in items if it["set"] == s]
        recs = []
        for it in sits:
            rec = {"item": it["item"], "set": s, "K": len(it["cands"]), "inprompt_end_lp": math.log(0.01 if plant == "weakend" else 0.9),
                   "arith": AR}
            for ver in P.VERSIONS:
                lps = [lp_of(a.tag, it["item"], ver, c) for c in it["cands"]]
                end = [math.log(0.01 if plant == "weakend" else 0.9)] * len(lps)
                rec[ver] = {"lp": lps, "number": [x - e for x, e in zip(lps, end)], "end": end, "ntok": [5] * len(lps),
                            "format_mass": 0.3 if plant == "lowmass" else 0.98, "top5": [[1, 0.5]]}
            recs.append(rec)
        if plant == "nonfinite" and recs:
            recs[0]["real"]["lp"][0] = float("nan")
        if plant == "arith16" and recs:
            recs[0]["arith"] = "bfloat16"
        if plant == "missing" and recs:
            recs = recs[:-1]
        if plant == "reorder" and len(recs) > 1:
            recs[0], recs[1] = recs[1], recs[0]
        if plant == "dup" and recs:
            recs.append(recs[0])
        if plant == "shortrow" and recs:
            for k in ("lp", "number", "end", "ntok"):
                recs[0]["fict"][k] = recs[0]["fict"][k][:-1]
        with open(os.path.join(a.out, f"scores_{s}.jsonl"), "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        print(f"TASK SECONDS score {s} {0.01 * 60 * len(sits):.1f} rows {sum(3 * len(it['cands']) for it in sits)} items {len(sits)}", flush=True)
    gen = {}
    if a.stage != "tg":
        for s in sets:
            sits = [it for it in items if it["set"] == s]
            with open(os.path.join(a.out, f"greedy_{s}.jsonl"), "w") as fh:
                for it in sits:
                    for ver in ("real", "fict"):
                        c = it["cands"][h(it["item"], ver) % len(it["cands"])]
                        line = ("$" + c) if plant == "badformat" else c
                        x = {"item": it["item"], "set": s, "ver": ver, "ids": [1, 2, 3], "lps": [-0.1, -0.2, -0.3], "text": " " + line + "\n\nQuestion",
                             "line": line, "arith": AR}
                        gen[(it["item"], ver)] = x
                        fh.write(json.dumps(x) + "\n")
            print(f"GREEDY SECONDS {s} {0.05 * len(sits):.1f} answers {2 * len(sits)}", flush=True)
    checks = {"info": {"tag": a.tag, "stage": a.stage, "load": a.load, "stub": True, "arith": AR, "arithmetic": {"label": AR, "stub": True}},
              "format_set_size": 2, "format_set_ctx_mismatch": 0,
              "memcheck": {"rows": 60, "max_len": 170, "peak_gb": 1.0, "passes": 1}}
    if a.stage in ("pilot", "dry"):
        own = []
        for it in items:
            x = gen.get((it["item"], "real"))
            pr = P.parse(x["line"])
            rec = {"item": it["item"], "set": it["set"], "exact": pr["exact"], "number": pr["number"], "arith": AR}
            if pr["exact"]:
                rec.update(number_ids_equal=plant != "pathdiff", whole_span_equal=plant != "pathdiff", after_number_is_eos=False,
                           own_end_prob=0.01 if plant == "weakend" else 0.9, lp_abs_diff_number=0.05)
            own.append(rec)
        checks["own_answers"] = own
        td = []
        for it in items[:8]:
            lps = [lp_of(a.tag, it["item"], v, c) for v in P.VERSIONS for c in it["cands"]]
            td.append({"item": it["item"], "padded": lps, "single": lps, "ver": [v for v in P.VERSIONS for _ in it["cands"]], "arith": AR})
        checks["padding"] = td
    checks["seconds_total"] = 1.0
    checks["peak_gb"] = 1.0
    json.dump(checks, open(os.path.join(a.out, "checks.json"), "w"))
    with open(os.path.join(a.out, "MD5SUMS"), "w") as fh:
        for f in sorted(os.listdir(a.out)):
            if f != "MD5SUMS":
                fh.write(f"{hashlib.md5(open(os.path.join(a.out, f), 'rb').read()).hexdigest()}  {f}\n")
    print(f"PROBE DONE {a.tag} {a.stage} items {len(items)} seconds 1.0 peak 1.0 GB (stand-in)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
