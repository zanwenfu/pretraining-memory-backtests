#!/usr/bin/env python3
"""The grid correction: every number that differs between two trees, by name. notes/grid_fault_check.md.

    python analysis/gridfix_diff.py BEFORE AFTER [--text PAPER_DIR] > out.txt

BEFORE and AFTER each hold analysis/*.json and paper_v2/macros.tex. Numbers count as equal within 1e-9. With --text, a macro the
paper's text uses is marked "used".
"""
import argparse
import json
import re
from pathlib import Path

FILES = ("r8_h1", "r8_h2", "r11_s", "r12_s", "r13d_s", "r13_s", "r14_s", "r18_s", "r19_s")


def flat(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{pre}.{k}" if pre else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{pre}[{i}]")
    else:
        yield pre, x


def macros(path):
    return dict(re.findall(r"nv@([^\\]+)\\endcsname\{([^}]*)\}", path.read_text(errors="ignore")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--text", type=Path)
    a = ap.parse_args()
    for name in FILES:
        fa, fb = a.before / "analysis" / f"{name}.json", a.after / "analysis" / f"{name}.json"
        x, y = dict(flat(json.load(open(fa)))), dict(flat(json.load(open(fb))))
        diff = []
        for k in sorted(set(x) | set(y)):
            u, v = x.get(k), y.get(k)
            same = u == v or (isinstance(u, (int, float)) and isinstance(v, (int, float)) and abs(u - v) <= 1e-9)
            if not same:
                diff.append((k, u, v))
        print(f"## {name}: {len(diff)} of {len(x)} values differ")
        for k, u, v in diff:
            print(f"{k}\t{u}\t{v}")
    x, y = macros(a.before / "paper_v2" / "macros.tex"), macros(a.after / "paper_v2" / "macros.tex")
    used = set()
    if a.text:
        for f in list(a.text.glob("*.tex")) + list(a.text.glob("sections/*.tex")) + list(a.text.glob("acl/*.tex")):
            if f.name != "macros.tex":
                used |= set(re.findall(r"\\N\{([^}]+)\}", f.read_text(errors="ignore")))
    diff = [k for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)]
    print(f"## macros: {len(diff)} of {len(x)} differ, {sum(k in used for k in diff)} used in the text")
    for k in diff:
        print(f"{k}\t{x.get(k)}\t{y.get(k)}\t{'used' if k in used else ''}")


if __name__ == "__main__":
    main()
