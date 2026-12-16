"""Round rv38's data (notes/predictions_rv38_answerform.md, "The four answer forms", dry run step 1).

    python make_rv38_data.py --r7f2 DIR --r11s DIR --r19 DIR --out DIR [--rv32 DIR]    build forms W, T and SR, check them (and rv32's
                                                                                        form-L and test files if --rv32 is given)
    python make_rv38_data.py --self-test                                               broken inputs, each must be refused

Writes into --out: train_W.jsonl, eval_W.jsonl, train_T.jsonl, eval_T.jsonl, train_SR.jsonl, eval_SR.jsonl (the main design's 192
training and 32 evaluation rows, data/prompts_r7f2's train_known_real and eval_small, with the assistant answer's first line(s) in the
form and the reasoning line unchanged), MD5SUMS and manifest.json. Form SR's training file must equal round 11's
train_known_real_swap.jsonl byte for byte. Form L is rv32's (data/prompts_rv32: train_known_real, eval_small), not rebuilt here.
Every check raises explicitly (never assert).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rv38_forms import (FormError, GRID, RESULTS, answer_lines, clubs, need, other_form, parse, reasoning_line,  # noqa: E402
                        res_of, true_value)

RV32_MD5 = {"train_known_real": "76f55ef60bbdc12aebfcd1362c02bb81", "eval_small": "db7dbe4a6cd78947570d7a45baec7f4c",
            "test_all19": "f09079d5793a7f5f2773f8cfb1bf6655", "test_all19_mask": "475ad151d248dfb104f4dafd34bcdcbc",
            "test_all25": "3c95856d02526400cedc0cd0711eac96", "test_all25_mask": "a2bb39617607ef2afe3f84e7dddbbae2"}
IN_MD5 = {"r7f2/train_known_real": "fc128c5138c6fd294da70f90d5248e24", "r7f2/eval_small": "9e793e8c95bd96fc3eba245efb893cfb",
          "r11s/train_known_real_swap": "e28e545be90351aea5335a58f98f540d", "r19/test_x19": "30503476923e3f5812dc6e7cd9b489e6",
          "r19/test_x25": "e133cfc5d5afc29d1e6931640464efa7"}
FORMS_BUILT = ("W", "T", "SR")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def rows_of(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def dumps(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode()  # make_rv32_data.py's writer (json.dumps defaults, one row per line)


def to_form(form: str, row: dict) -> dict:
    """A main-design row with its answer written in the form; SR keeps the metadata as round 11 did, W and T add target_format."""
    r = json.loads(json.dumps(row))
    reasoning = reasoning_line(row)
    r["messages"][-1]["content"] = "\n".join(answer_lines(form, row) + [reasoning])
    if form in ("W", "T"):
        r["metadata"]["target_format"] = f"rv38_{form}"
    return r


def check_form_rows(form: str, main: list[dict], rows: list[dict]) -> dict:
    """Every rule of dry run step 1 for one built file; raises on the first broken one."""
    need(len(rows) == len(main) > 0, f"{form}: row count {len(rows)} against {len(main)}")
    n_lines = 2 if form == "SR" else 1
    for a, b in zip(main, rows):
        fid = a["metadata"]["fixture_id"]
        need(b["metadata"]["fixture_id"] == fid, f"{form}: rows out of order at {fid}")
        need(a["messages"][:-1] == b["messages"][:-1], f"{form}: the prompt of {fid} changed")
        need({k: v for k, v in b["metadata"].items() if k != "target_format"} == a["metadata"], f"{form}: metadata of {fid} changed")
        lines = b["messages"][-1]["content"].split("\n")
        need(len(lines) == n_lines + 1, f"{form}: {fid} has {len(lines)} answer lines")
        need(lines[-1] == reasoning_line(a), f"{form}: the reasoning line of {fid} changed")
        v = parse(form, b["messages"][-1]["content"], b)
        need(v is not None and v == true_value(form, b["metadata"]), f"{form}: {fid}'s first line {lines[0]!r} does not parse to the truth")
        need(not other_form(form, b["messages"][-1]["content"]), f"{form}: {fid}'s first line holds another form's value")
        if form == "W":
            home, away = clubs(b)
            need(home in b["messages"][1]["content"] and away in b["messages"][1]["content"], f"W: a club name of {fid} is not in its prompt")
            need(home in lines[0] and away in lines[0], f"W: {fid}'s line does not name both clubs as the prompt writes them")
            need(home == a["metadata"]["home_team"] or b["metadata"].get("anonymized"), f"W: {fid}'s prompt name differs from metadata")
    mix = Counter(true_value(form, r["metadata"]) if form != "SR" else r["metadata"]["result"] for r in rows)
    return {"n": len(rows), "mix": {str(k): v for k, v in sorted(mix.items(), key=lambda x: str(x[0]))}}


def check_tests(rv32: Path, r7f2: Path, r19: Path) -> dict:
    """rv32's four test files: md5 as registered; first 200 = r7f2's test_known, last 180 = r19's test_x (ids and order); hidden files
    list the same matches in the same order; the registered mix, grid and club figures."""
    out = {}
    for name, m in RV32_MD5.items():
        need(md5(rv32 / f"{name}.jsonl") == m, f"rv32's {name} md5 differs from the registered {m}")
    for yy in ("19", "25"):
        shown, hidden = rows_of(rv32 / f"test_all{yy}.jsonl"), rows_of(rv32 / f"test_all{yy}_mask.jsonl")
        ids = [r["metadata"]["fixture_id"] for r in shown]
        need(len(ids) == 380 == len(set(ids)), f"test_all{yy}: not 380 different matches")
        need([r["metadata"]["fixture_id"] for r in hidden] == ids, f"test_all{yy}_mask: matches or order differ from names shown")
        need(ids[:200] == [r["metadata"]["fixture_id"] for r in rows_of(r7f2 / f"test_known{yy}.jsonl")], f"first 200 of {yy} != r7f2")
        need(ids[200:] == [r["metadata"]["fixture_id"] for r in rows_of(r19 / f"test_x{yy}.jsonl")], f"last 180 of {yy} != r19 test_x")
        for r in hidden:
            u = r["messages"][1]["content"]
            need(clubs(r) == ("Team A", "Team B"), f"a hidden prompt of {yy} does not show Team A and Team B")
            need(r["metadata"]["home_team"] not in u and r["metadata"]["away_team"] not in u, f"a hidden prompt of {yy} names a club")
        for r in shown:
            need(clubs(r) == (r["metadata"]["home_team"], r["metadata"]["away_team"]), f"a shown prompt's names differ from metadata")
        sc = [tuple(int(x) for x in r["metadata"]["score"].split("-")) for r in shown]
        res = [r["metadata"]["result"] for r in shown]
        need(all(res_of(*s) == y for s, y in zip(sc, res)), "a score and its result disagree")
        off = [f"{h}-{a}" for h, a in sc if (h, a) not in GRID]
        out[yy] = {"draws_380": round(100 * res.count("draw") / 380, 1), "draws_200": round(100 * res[:200].count("draw") / 200, 1),
                   "off_grid": off, "off_grid_in_first_200": all(i < 200 for i, s in enumerate(sc) if s not in GRID),
                   "max_total": max(h + a for h, a in sc), "totals_above_9": sum(h + a > 9 for h, a in sc),
                   "clubs": sorted({c for r in shown for c in clubs(r)})}
    c19, c25 = set(out["19"]["clubs"]), set(out["25"]["clubs"])
    out["clubs"] = {"2019-20": len(c19), "2025-26": len(c25), "both": len(c19 & c25), "all": len(c19 | c25)}
    for yy in ("19", "25"):
        out[yy].pop("clubs")
    return out


def build(r7f2: Path, r11s: Path, r19: Path, out: Path, rv32: Path | None) -> dict:
    for k, m in IN_MD5.items():
        d, n = k.split("/")
        base = {"r7f2": r7f2, "r11s": r11s, "r19": r19}[d]
        need(md5(base / f"{n}.jsonl") == m, f"input {k} md5 differs from the registered {m}")
    main = {"train": rows_of(r7f2 / "train_known_real.jsonl"), "eval": rows_of(r7f2 / "eval_small.jsonl")}
    need(len(main["train"]) == 192 and len(main["eval"]) == 32, "the main design's files must hold 192 and 32 rows")
    man = {"inputs": IN_MD5, "files": {}, "checks": {}}
    blobs = {}
    for _ in range(2):  # built twice; the two builds must be identical
        b = {f"{split}_{form}": dumps([to_form(form, r) for r in main[split]]) for form in FORMS_BUILT for split in ("train", "eval")}
        blobs = b if not blobs else (blobs if all(blobs[k] == b[k] for k in b) else None)
        need(blobs is not None, "two builds differ")
    need(hashlib.md5(blobs["train_SR"]).hexdigest() == IN_MD5["r11s/train_known_real_swap"],
         "train_SR is not round 11's train_known_real_swap.jsonl byte for byte")
    man["checks"]["train_SR_equals_round11"] = True
    out.mkdir(parents=True, exist_ok=True)
    for name, blob in sorted(blobs.items()):
        p = out / f"{name}.jsonl"
        p.write_bytes(blob)
        form, split = name.split("_")[1], name.split("_")[0]
        man["checks"][name] = check_form_rows(form, main[split], rows_of(p))
        man["files"][f"{name}.jsonl"] = md5(p)
    if rv32 is not None:
        # form L: rv32's files are the main design's rows with the Score line removed (rv10's result_only)
        for split, name in (("train", "train_known_real"), ("eval", "eval_small")):
            got = rows_of(rv32 / f"{name}.jsonl")
            man["checks"][f"rv32_{name}_L"] = check_form_rows("L", main[split], got)
        man["checks"]["tests"] = check_tests(rv32, r7f2, r19)
        man["rv32"] = RV32_MD5
    (out / "MD5SUMS").write_text("".join(f"{m}  {n}\n" for n, m in sorted(man["files"].items())))
    (out / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    return man


def self_test(r7f2: Path) -> None:
    """Broken on purpose, in memory only: each must be refused."""
    main = rows_of(r7f2 / "train_known_real.jsonl")[:20]
    good = {f: [to_form(f, r) for r in main] for f in FORMS_BUILT}
    for f in FORMS_BUILT:
        check_form_rows(f, main, good[f])
    cases = {}
    b = json.loads(json.dumps(good["W"])); b[0]["messages"][1]["content"] += " "; cases["W: a changed prompt"] = ("W", b)
    b = json.loads(json.dumps(good["T"])); b[1]["messages"][-1]["content"] = b[1]["messages"][-1]["content"].replace("Reasoning: ", "Reasoning:  ")
    cases["T: a changed reasoning line"] = ("T", b)
    b = json.loads(json.dumps(good["W"]))
    home = b[2]["metadata"]["home_team"]
    b[2]["messages"][-1]["content"] = b[2]["messages"][-1]["content"].replace(home, "Arsenal" if home != "Arsenal" else "Chelsea", 1)
    cases["W: a wrong club name"] = ("W", b)
    b = json.loads(json.dumps(good["T"])); b[3]["messages"][-1]["content"] = "Prediction: home_win\n" + b[3]["messages"][-1]["content"].split("\n")[1]
    cases["T: a first line of another form"] = ("T", b)
    b = json.loads(json.dumps(good["SR"]))
    k = next(i for i, r in enumerate(b) if r["metadata"]["score"].split("-")[0] != r["metadata"]["score"].split("-")[1])
    h, a = b[k]["metadata"]["score"].split("-")
    b[k]["messages"][-1]["content"] = b[k]["messages"][-1]["content"].replace(f"Score: {h}-{a}", f"Score: {a}-{h}", 1)
    cases["SR: a swapped home and away score"] = ("SR", b)
    b = json.loads(json.dumps(good["SR"])); b[4], b[5] = b[5], b[4]; cases["SR: rows shuffled"] = ("SR", b)
    for name, (f, bad) in cases.items():
        try:
            check_form_rows(f, main, bad)
        except FormError as e:
            print(f"refused as it should: {name} ({e})")
            continue
        raise SystemExit(f"SELF-TEST FAILS: {name} was not refused")
    print("make_rv38_data SELF-TEST PASSES")


def self_test_tests(rv32: Path, r7f2: Path, r19: Path) -> None:
    """The test-file checks on broken copies (in a scratch folder given by --scratch), each must be refused."""
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        for name in RV32_MD5:
            shutil.copy(rv32 / f"{name}.jsonl", t / f"{name}.jsonl")
        rows = rows_of(t / "test_all19.jsonl")
        rows[0], rows[1] = rows[1], rows[0]
        (t / "test_all19.jsonl").write_bytes(dumps(rows))
        try:
            check_tests(t, r7f2, r19)
            raise SystemExit("SELF-TEST FAILS: a shuffled test file was not refused")
        except FormError as e:
            print(f"refused as it should: a shuffled test file ({e})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r7f2", type=Path, required=True)
    ap.add_argument("--r11s", type=Path)
    ap.add_argument("--r19", type=Path)
    ap.add_argument("--rv32", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test(a.r7f2)
        if a.rv32 and a.r19:
            self_test_tests(a.rv32, a.r7f2, a.r19)
        return 0
    man = build(a.r7f2, a.r11s, a.r19, a.out, a.rv32)
    print(json.dumps(man["checks"], indent=1, sort_keys=True, default=str)[:6000])
    print("BUILD PASSES")
    return 0


if __name__ == "__main__":
    sys.exit(main())
