"""Raw mass on the 36 scores in every saved score grid. Run from the cluster's work folder.

    python grid_mass_scan.py > grid_mass_scan.txt

A grid is a list of records holding [h, a, log P] for each score, as r7_probe.py and r19_audit.py write them, or [result, h, a, log P], as
r9g_grid.py does for fine-tuned models (108 cells, ending at the score line). For each file: the mean raw mass,
and the share of matches where the top cell equals the greedy answer when a greedy file sits beside it. Writes grid_mass_scan.json.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

W = Path("/usr/project/xtmp/zf93/parser-rescue")
SC = re.compile(r"(\d+)\s*[-–]\s*(\d+)")


def read(f):
    try:
        d = json.load(open(f))
    except Exception:
        return None
    if isinstance(d, dict):
        return None
    if not d or not isinstance(d[0], dict) or not ("grid" in d[0] or "lp" in d[0]):
        return None
    return d


out = {}
for f in sorted(p for r in W.glob("results_*") for p in r.rglob("*grid*.json")):
    d = read(f)
    if d is None:
        continue
    mass, tops = [], {}
    for o in d:
        c = [(math.exp(x[2]), x[0], x[1]) for x in o["grid"]] if "grid" in o else [(math.exp(x[3]), x[1], x[2]) for x in o["lp"]]
        mass.append(sum(x[0] for x in c))
        t = max(c)
        tops[o.get("sample_idx")] = f"{t[1]}-{t[2]}"
    e = {"n": len(d), "cells": len(d[0].get("grid", d[0].get("lp"))), "mass": sum(mass) / len(mass), "min": min(mass), "max": max(mass)}
    g = Path(str(f).replace("grid", "gen"))
    if g.exists():
        try:
            a = {o["sample_idx"]: SC.search(o["raw_output"]) for o in json.load(open(g))}
            e["top_is_greedy"] = sum(bool(a.get(k)) and f"{a[k].group(1)}-{a[k].group(2)}" == v for k, v in tops.items()) / len(tops)
        except Exception:
            pass
    out[str(f.relative_to(W))] = e
(W / "paper_mirror" / "analysis" / "grid_mass_scan.json").write_text(json.dumps(out, indent=1))
groups = defaultdict(list)
for k, v in out.items():
    groups[re.sub(r"[^/]*$", "", k) + re.split(r"__|_grid|grid_", Path(k).name)[0][:18]].append(v)
for k, v in sorted(groups.items()):
    m = [x["mass"] for x in v]
    t = [x["top_is_greedy"] for x in v if "top_is_greedy" in x]
    print(f"{k}: files {len(v)}, mass {min(m):.3g} to {max(m):.3g}" + (f", top is greedy {100 * min(t):.0f}-{100 * max(t):.0f}%" if t else ""))
