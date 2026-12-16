"""Round rv48: an independent, plain-Python check of the rv48 data (notes/predictions_rv48_skill_2000.md, Free dry run; the cluster's
binding build). New file, written without make_rv48_data.py's or make_rv46_data.py's code (rv46's identity_rv46.py is the model: the
line is cut out with plain string search). Only rv38's form converter (make_rv38_data.to_form, byte copy, plain Python) is used, to
write round 13's pool score-first. Checks, each row of each file:
  - the inputs' md5 (round 13's pool, round 7's 192 rows, rv38's train_SR.jsonl, rv46's MD5SUMS and the files it lists) and rv48's MD5SUMS;
  - the converter rebuilds rv38's train_SR.jsonl from round 7's 192 rows byte for byte (its known answer);
  - train_SR2000_dc.jsonl: every row is the converted pool row plus exactly one line, nothing else; the rows with the line cut out are
    the converted file byte for byte; the line is the one dc_rv48.json stores for that match; 2,000 rows, 2,000 distinct matches;
  - swap_head40_test_all25[_mask]_dc.jsonl: every row is rv46's head40 row with only the line changed (and one metadata key,
    swap_line_from, naming the match the line belongs to); the line is that match's line in rv46's dc_rv46.json, never its own.
    python identity_rv48.py --pd48 DIR --pd46 DIR --rv38-data DIR --r13d FILE --r7f2 FILE [--self-test]
Exit 0 only if every check passes. --self-test also plants three faults in memory, each of which must be caught.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_rv38_data as C38  # noqa: E402

START = "\n\nStatistical forecast (Dixon-Coles, earlier results only): "
IN_MD5 = {"r13d": "f3c8e6b7c1efcb2dacb736f693005f40", "r7f2": "fc128c5138c6fd294da70f90d5248e24", "rv38_train_SR": "e28e545be90351aea5335a58f98f540d",
          "rv46_MD5SUMS": "bb852069cb37348b9146d4e68f5bf36e", "make_rv38_data.py": "2ef76cc4830b49520c12248bef12da0d"}


def md5b(b):
    return hashlib.md5(b).hexdigest()


def rows(b):
    return [json.loads(x) for x in b.decode("utf-8").splitlines() if x.strip()]


def cut(u):
    i = u.find(START)
    if i < 0 or u.find(START, i + 1) >= 0:
        return None, None
    j = u.find("\n\n", i + 2)
    if j < 0:
        return None, None
    return u[:i] + u[j:], u[i + 2:j]


def sums_of(d: Path):
    return {x.split("  ")[1]: x.split("  ")[0] for x in (d / "MD5SUMS").read_text().splitlines() if x.strip()}


def check(pd48: Path, pd46: Path, d38: Path, r13d: Path, r7f2: Path, plant: str = "") -> list:
    fails = []
    f = lambda c, m: fails.append(m) if not c else None
    f(md5b((HERE / "make_rv38_data.py").read_bytes()) == IN_MD5["make_rv38_data.py"], "make_rv38_data.py is not rv38's")
    b13, b7, b38 = r13d.read_bytes(), r7f2.read_bytes(), (d38 / "train_SR.jsonl").read_bytes()
    f(md5b(b13) == IN_MD5["r13d"], "round 13's pool md5"); f(md5b(b7) == IN_MD5["r7f2"], "round 7's 192 rows md5")
    f(md5b(b38) == IN_MD5["rv38_train_SR"], "rv38's train_SR md5"); f(md5b((pd46 / "MD5SUMS").read_bytes()) == IN_MD5["rv46_MD5SUMS"], "rv46's MD5SUMS md5")
    s46, s48 = sums_of(pd46), sums_of(pd48)
    for d, s in ((pd46, s46), (pd48, s48)):
        for n, m in s.items():
            f(md5b((d / n).read_bytes()) == m, f"{d.name}/{n} differs from its MD5SUMS")
    f(md5b(C38.dumps([C38.to_form("SR", r) for r in rows(b7)])) == IN_MD5["rv38_train_SR"], "the converter's known answer (round 7 -> rv38's train_SR)")
    src = C38.dumps([C38.to_form("SR", r) for r in rows(b13)])
    side48 = json.loads((pd48 / "dc_rv48.json").read_bytes())
    built = rows((pd48 / "train_SR2000_dc.jsonl").read_bytes())
    if plant == "elsewhere":
        built[11]["messages"][1]["content"] = built[11]["messages"][1]["content"].replace("Elo: ", "Elo:  ", 1)
    if plant == "answer":
        built[12]["messages"][2]["content"] += " "
    sr = rows(src)
    f(len(built) == len(sr) == 2000 and len({r["metadata"]["fixture_id"] for r in built}) == 2000, "train_SR2000_dc: 2,000 distinct rows")
    back = []
    for a, b in zip(sr, built):
        u, line = cut(b["messages"][1]["content"])
        fid = b["metadata"]["fixture_id"]
        if u is None:
            fails.append(f"train {fid}: not exactly one line")
            continue
        y = json.loads(json.dumps(b))
        y["messages"][1]["content"] = u
        f(y == a, f"train {fid}: differs from the converted pool row beyond the line")
        f(line == side48[str(fid)]["line"], f"train {fid}: the line is not dc_rv48.json's")
        back.append(y)
    f("".join(json.dumps(r) + "\n" for r in back).encode() == src, "train: the rows with the line cut out are not the converted file byte for byte")
    dc46 = json.loads((pd46 / "dc_rv46.json").read_bytes())
    n_swap = 0
    for s in ("head40_test_all25_dc", "head40_test_all25_mask_dc"):
        a_rows, b_rows = rows((pd46 / f"{s}.jsonl").read_bytes()), rows((pd48 / f"swap_{s}.jsonl").read_bytes())
        if plant == "own_line" and s.endswith("mask_dc"):
            x = b_rows[3]
            x["messages"][1]["content"] = cut(x["messages"][1]["content"])[0].replace("\n\nPredict result", "\n\n" + dc46[str(x["metadata"]["fixture_id"])]["line"] + "\n\nPredict result")
        f(len(a_rows) == len(b_rows) == 40, f"swap {s}: 40 rows")
        for a, b in zip(a_rows, b_rows):
            fid = a["metadata"]["fixture_id"]
            ua, la = cut(a["messages"][1]["content"])
            ub, lb = cut(b["messages"][1]["content"])
            src_fid = b["metadata"].get("swap_line_from")
            md = {k: v for k, v in b["metadata"].items() if k != "swap_line_from"}
            f(ua is not None and ub is not None and ua == ub, f"swap {s} {fid}: differs beyond the line")
            f(md == a["metadata"] and a["messages"][0] == b["messages"][0] and a["messages"][2] == b["messages"][2], f"swap {s} {fid}: metadata, system or answer changed")
            f(src_fid is not None and src_fid != fid and lb == dc46[str(src_fid)]["line"] and lb != dc46[str(fid)]["line"],
              f"swap {s} {fid}: its line is not another match's line from dc_rv46.json")
            n_swap += 1
    print(f"identity_rv48: 2,000 training rows (the converted pool plus one line), {n_swap} swap rows (another match's line), "
          f"{len(s48)} rv48 files and {len(s46)} rv46 files against their MD5SUMS; failures {len(fails)}")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("--pd48", "--pd46", "--rv38-data", "--r13d", "--r7f2"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    fails = check(a.pd48, a.pd46, a.rv38_data, a.r13d, a.r7f2)
    if a.self_test:
        for p in ("elsewhere", "answer", "own_line"):
            got = check(a.pd48, a.pd46, a.rv38_data, a.r13d, a.r7f2, p)
            if got:
                print(f"planted '{p}' caught: {got[0]}")
            else:
                fails.append(f"planted '{p}' NOT caught")
    print("IDENTITY rv48 PASSES" if not fails else f"IDENTITY rv48 FAILS ({len(fails)}): {fails[:6]}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
