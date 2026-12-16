"""Round rv48's data (notes/predictions_rv48_skill_2000.md, "Pool and line", "Swap check"). New file; it reuses, unchanged and imported:
rv46's line builder (make_rv46_data.py, byte copy, md5 20ea77be0445bdd2d54e752614613c68: insert, remove, with_lines, check_removal,
the writers), rv46's Dixon-Coles fitter (dc_rv46.py, byte copy, md5 12df902ad3f56c18ca3ba51bb430e8ed, one setting for every season), and
rv38's form converter (make_rv38_data.py, byte copy of rerun/rv38/make_rv38_data.py, md5 2ef76cc4830b49520c12248bef12da0d: to_form,
check_form_rows). What is new, and only this:
  1. the training pool: round 13's 2,000-match known pool (rerun/r13d/prompts/train_big_known_real.jsonl, md5 pinned below; 2,000 of
     the 2,280 Premier League matches of 2012-13 to 2017-18, the paper's Table 13), written score-first by rv38's converter, then the
     Dixon-Coles line inserted by rv46's builder -> train_SR2000_dc.jsonl. The evaluation file stays rv46's eval_SR_dc.jsonl (32 rows,
     none in the 2,000; it only logs the evaluation loss);
  2. the line for the pool's seasons 2012-13 to 2017-18 (rv46 fitted 2016-19 and 2024-26). The fetch starts at 2010-11, so 2012-13's
     refits see two seasons in the 4-year window and 2013-14's three; the setting is not changed (stated in the registration);
  3. the swap check's prompts: rv46's head40 files of 2025-26 (names shown and hidden) with each match's line replaced by the line of
     the match 20 rows later in the same file (a fixed rotation, chosen before any output) -> swap_head40_test_all25[_mask]_dc.jsonl.

    python make_rv48_data.py --r13d F --r7f2 F --rv38-data D38 --rv46-data D46 --fixtures FX --out OUT     build, check, write
    python make_rv48_data.py --self-test (same inputs, no --out)                                            broken inputs refused
    The cluster's binding check is identity_rv48.py (plain Python, written without this file's code; no cluster Python has numpy,
    scipy and pandas together, so the Dixon-Coles fit stays the laptop's, pinned by md5 through dc_rv48.json).
Checks (each raises; never assert): the converter rebuilds rv38's train_SR.jsonl (round 11's) from round 7's 192 rows byte for byte;
every pool row is a real-target main-design row (its first two answer lines are the true result and score); the SR file passes rv38's
check_form_rows; every forecast passes dc_rv46's independent no-look-ahead check; every row gets exactly one line and removing it gives
back the SR file byte for byte; the swap rows differ from rv46's rows only in the line, every swapped line is another match's, and no
match keeps its own line text; built twice, identical; no football-data or odds path is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_rv38_data as C38  # noqa: E402  (to_form, check_form_rows, rows_of, dumps)
import make_rv46_data as M  # noqa: E402  (insert, remove, with_lines, check_removal, WRITERS, writer_of, need, Refused, rps3)

PINNED = {"make_rv46_data.py": "20ea77be0445bdd2d54e752614613c68", "dc_rv46.py": "12df902ad3f56c18ca3ba51bb430e8ed",
          "make_rv38_data.py": "2ef76cc4830b49520c12248bef12da0d", "rv38_forms.py": "dd1d0a815e2a4426ad02d4803380c1e9",
          "fm_models.py": "15659889c0cb06c37c37859f09eccec0"}
IN_MD5 = {"r13d/train_big_known_real": "f3c8e6b7c1efcb2dacb736f693005f40", "r7f2/train_known_real": "fc128c5138c6fd294da70f90d5248e24",
          "rv38/train_SR": "e28e545be90351aea5335a58f98f540d", "rv46/MD5SUMS": "bb852069cb37348b9146d4e68f5bf36e"}
POOL_SEASONS = (2012, 2013, 2014, 2015, 2016, 2017)
SWAP_SHIFT = 20
SWAP_FILES = ("head40_test_all25_dc", "head40_test_all25_mask_dc")
need, Refused = M.need, M.Refused


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def check_pins():
    for n, m in PINNED.items():
        need(md5b((HERE / n).read_bytes()) == m, f"{n} is not the registered copy (md5 {m})")


def read_inputs(r13d: Path, r7f2: Path, d38: Path, d46: Path) -> dict:
    src = {"r13d/train_big_known_real": r13d, "r7f2/train_known_real": r7f2, "rv38/train_SR": d38 / "train_SR.jsonl", "rv46/MD5SUMS": d46 / "MD5SUMS"}
    out = {}
    for k, p in src.items():
        b = p.read_bytes()
        need(md5b(b) == IN_MD5[k], f"input {k} ({p}) md5 {md5b(b)} is not the registered {IN_MD5[k]}")
        out[k] = b
    sums = dict(reversed(x.split("  ")) for x in out["rv46/MD5SUMS"].decode().splitlines() if x.strip())
    for n in [f"{s}.jsonl" for s in SWAP_FILES] + ["dc_rv46.json"]:
        b = (d46 / n).read_bytes()
        need(md5b(b) == sums.get(n), f"rv46's {n} differs from its MD5SUMS")
        out[n] = b
    return out


def converted(inp: dict) -> tuple[bytes, list[dict], dict]:
    """rv38's converter: its known answer on round 7's 192 rows, then the 2,000-match pool written score-first and checked."""
    r7 = M.rows_of_bytes(inp["r7f2/train_known_real"])
    need(md5b(C38.dumps([C38.to_form("SR", r) for r in r7])) == IN_MD5["rv38/train_SR"],
         "the converter does not rebuild rv38's train_SR.jsonl (round 11's) from round 7's 192 rows byte for byte")
    big = M.rows_of_bytes(inp["r13d/train_big_known_real"])
    need(len(big) == 2000, f"the pool holds {len(big)} rows, not 2,000")
    need(len({r["metadata"]["fixture_id"] for r in big}) == 2000, "a fixture twice in the pool")
    seasons = Counter(r["metadata"]["season"] for r in big)
    need(set(seasons) == set(POOL_SEASONS) and {r["metadata"]["league"] for r in big} == {"Premier League"},
         f"the pool is not Premier League 2012-13 to 2017-18: {dict(seasons)}")
    for r in big:  # real targets in the main design's answer form
        lines = r["messages"][-1]["content"].split("\n")
        need(len(lines) == 3 and lines[:2] == C38.answer_lines("MD", r), f"pool row {r['metadata']['fixture_id']}: the answer is not its true result and score")
    sr = [C38.to_form("SR", r) for r in big]
    b = C38.dumps(sr)
    chk = C38.check_form_rows("SR", big, M.rows_of_bytes(b))
    # fidelity with round 7's pool on the matches both hold (the same builder; reported)
    by = {r["metadata"]["fixture_id"]: r for r in big}
    both = [r for r in r7 if r["metadata"]["fixture_id"] in by]
    same = sum(by[r["metadata"]["fixture_id"]] == r for r in both)
    return b, sr, {"sr_check": chk, "seasons": {str(k): v for k, v in sorted(seasons.items())},
                   "round7_rows_also_in_pool": len(both), "of_them_identical_rows": same}


def swap_files(inp: dict) -> tuple[dict, dict]:
    dc = json.loads(inp["dc_rv46.json"])
    out, chk = {}, {}
    for s in SWAP_FILES:
        rows = M.rows_of_bytes(inp[f"{s}.jsonl"])
        need(len(rows) == 40, f"{s}: {len(rows)} rows")
        fids = [r["metadata"]["fixture_id"] for r in rows]
        new, same_text = [], 0
        for i, r in enumerate(rows):
            j = (i + SWAP_SHIFT) % len(rows)
            own, other = dc[str(fids[i])]["line"], dc[str(fids[j])]["line"]
            u = r["messages"][1]["content"]
            need(u.count(own) == 1, f"{s} {fids[i]}: its own line is not in the prompt once")
            x = json.loads(json.dumps(r))
            x["messages"][1]["content"] = u.replace(own, other)
            x["metadata"]["swap_line_from"] = fids[j]
            same_text += own == other
            new.append(x)
        need(same_text == 0, f"{s}: {same_text} matches would keep their own line text")
        w = M.writer_of(inp[f"{s}.jsonl"], rows)
        out[f"swap_{s}"] = M.WRITERS[w](new)
        chk[f"swap_{s}"] = check_swap(inp[f"{s}.jsonl"], out[f"swap_{s}"], dc)
    return out, chk


def check_swap(src: bytes, built: bytes, dc: dict) -> dict:
    a, b = M.rows_of_bytes(src), M.rows_of_bytes(built)
    need(len(a) == len(b), "swap: row counts differ")
    for x, y in zip(a, b):
        fid = x["metadata"]["fixture_id"]
        need(y["metadata"]["fixture_id"] == fid, f"swap: rows out of order at {fid}")
        partner = y["metadata"].get("swap_line_from")
        need(partner is not None and partner != fid, f"swap: {fid} has no other match's line")
        ux, lx = M.remove(x["messages"][1]["content"])
        uy, ly = M.remove(y["messages"][1]["content"])
        need(ux == uy, f"swap: {fid}'s prompt differs elsewhere than the line")
        need(y["messages"][1]["content"].count(dc[str(partner)]["line"]) == 1, f"swap: {fid} does not carry {partner}'s line")
        need(ly != lx, f"swap: {fid} keeps its own line")
        need(x["messages"][0] == y["messages"][0] and x["messages"][2] == y["messages"][2], f"swap: {fid}'s system text or answer changed")
        md = dict(y["metadata"])
        md.pop("swap_line_from")
        need(md == x["metadata"], f"swap: {fid}'s metadata changed")
    return {"rows": len(b), "every_row_another_matchs_line": True}


def build(r13d: Path, r7f2: Path, d38: Path, d46: Path, fx: Path) -> tuple[dict, dict, dict]:
    check_pins()
    DC = M.DC
    inp = read_inputs(r13d, r7f2, d38, d46)
    srb, sr, cchk = converted(inp)
    fx_md5 = {p.name: md5b(p.read_bytes()) for p in DC.fixture_files(fx)}
    df = DC.load_records(fx)
    raw = DC.raw_fixtures(fx)
    raw_date = {r["id"]: r["date"] for r in raw}
    DC.FITS.clear()
    fc = DC.forecast_seasons(df, POOL_SEASONS)
    v = DC.verify_no_lookahead(fc, raw)
    need(v["forecasts_checked"] == len(fc), "not every forecast was checked")
    info = {}
    for r in fc.itertuples():
        line, x = DC.line_of(r.lam, r.mu, r.rho)
        x.update({"line": line, "fit_time": str(r.fit_time), "train_n": int(r.train_n), "season": int(r.season),
                  "promoted_prior": bool(r.promoted_prior), "unseen": bool(r.unseen_home or r.unseen_away)})
        info[int(r.fixture_id)] = x
    built, wchk = M.with_lines(sr, info, raw_date)
    out = {"train_SR2000_dc": M.WRITERS[M.writer_of(srb, sr)](built)}
    n = M.check_removal(srb, out["train_SR2000_dc"], info)
    sw, schk = swap_files(inp)
    out.update(sw)
    pool = {r["metadata"]["fixture_id"] for r in sr}
    per = {}
    for s in POOL_SEASONS:
        rs = [r for r in sr if r["metadata"]["season"] == s]
        res = [r["metadata"]["result"] for r in rs]
        own = [res.count(k) / len(res) for k in ("home_win", "draw", "away_win")]
        fs = [info[r["metadata"]["fixture_id"]] for r in rs]
        per[f"{s}-{(s + 1) % 100:02d}"] = {
            "n": len(rs), "dc_rps": 100 * sum(M.rps3(info[r["metadata"]["fixture_id"]]["p"], r["metadata"]["result"]) for r in rs) / len(rs),
            "const_own_shares_rps": 100 * sum(M.rps3(own, y) for y in res) / len(res),
            "smallest_training_count": min(x["train_n"] for x in fs), "promoted_prior_used": sum(x["promoted_prior"] for x in fs),
            "unseen_club": sum(x["unseen"] for x in fs)}
    man = {"inputs": IN_MD5, "fixture_files_md5": fx_md5, "builder_md5": md5b(Path(__file__).read_bytes()), "pinned_copies": PINNED,
           "settings": {"ridge": DC.RIDGE, "xi": DC.XI, "target": DC.TARGET, "years_back": DC.YEARS_BACK, "refit": "Monday 00:00 UTC",
                        "result_known_after_hours": DC.MARGIN_H, "first_season_in_the_fetch": "2010-11"},
           "no_lookahead": v, "conversion": cchk, "lines": {**wchk, "removal_gives_sr_bytes": n}, "swap": schk, "per_pool_season": per,
           "matches_with_a_line": len(pool), "forecasts_made": len(info), "swap_shift": SWAP_SHIFT,
           "eval_file": "rv46's data/prompts_rv46/eval_SR_dc.jsonl, unchanged (32 rows, none in the pool)"}
    side = {str(f): {k: info[f][k] for k in ("p", "pct", "lam", "mu", "rho", "fit_time", "train_n", "promoted_prior", "unseen", "line")}
            for f in sorted(pool)}
    return out, man, side


def write(out_dir: Path, out: dict, man: dict, side: dict) -> None:
    need(not out_dir.exists(), f"{out_dir} exists; not overwriting")
    out_dir.mkdir(parents=True)
    md5 = {}
    for name, b in sorted(out.items()):
        (out_dir / f"{name}.jsonl").write_bytes(b)
        md5[f"{name}.jsonl"] = md5b(b)
    sb = json.dumps(side, indent=0, sort_keys=True).encode()
    (out_dir / "dc_rv48.json").write_bytes(sb)
    md5["dc_rv48.json"] = md5b(sb)
    man["files"] = md5
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    (out_dir / "MD5SUMS").write_text("".join(f"{m}  {n}\n" for n, m in sorted(md5.items())))


def self_test(r13d, r7f2, d38, d46, fx) -> None:
    """Broken on purpose (in memory, never on disk): each must be refused."""
    out, man, side = build(r13d, r7f2, d38, d46, fx)
    info = {int(k): v for k, v in side.items()}
    inp = read_inputs(r13d, r7f2, d38, d46)
    srb, sr, _ = converted(inp)
    good = out["train_SR2000_dc"]
    M.check_removal(srb, good, info)
    dc = json.loads(inp["dc_rv46.json"])
    bad = []

    def refused(f, what):
        try:
            f()
            bad.append(f"NOT REFUSED: {what}")
        except (Refused, M.DC.Leak) as e:
            print(f"refused as it should: {what} ({str(e)[:100]})")
    rows = M.rows_of_bytes(good)

    def mutate(fn, rs0=rows):
        rs = json.loads(json.dumps(rs0))
        fn(rs)
        return M.WRITERS["default"](rs)
    refused(lambda: M.check_removal(srb, mutate(lambda rs: rs[3]["messages"][1].update(content=rs[3]["messages"][1]["content"].replace("Elo:", "Elo :", 1))), info),
            "a pool prompt changed elsewhere than the line")
    refused(lambda: M.check_removal(srb, mutate(lambda rs: rs[5]["messages"][2].update(content=rs[5]["messages"][2]["content"].replace("Score: ", "Score:  ", 1))), info),
            "a pool answer changed")
    refused(lambda: M.check_removal(srb, mutate(lambda rs: rs[7]["messages"][1].update(content=M.remove(rs[7]["messages"][1]["content"])[0])), info),
            "a pool row without its line")
    refused(lambda: M.check_removal(srb, mutate(lambda rs: rs[9]["messages"][1].update(content=re.sub(r"home win (\d+)%", lambda m: f"home win {int(m[1]) + 1}%",
                                                                                                  rs[9]["messages"][1]["content"]))), info),
            "a pool line whose percents are not the match's own forecast")
    r7b = bytearray(inp["r7f2/train_known_real"])
    r7b[100:101] = b"X" if r7b[100:101] != b"X" else b"Y"
    refused(lambda: converted({**inp, "r7f2/train_known_real": bytes(r7b)}), "the converter's known answer broken (round 7's file changed)")
    bigr = M.rows_of_bytes(inp["r13d/train_big_known_real"])
    bigr[0]["messages"][-1]["content"] = bigr[0]["messages"][-1]["content"].replace("Score: ", "Score: 9", 1)
    refused(lambda: converted({**inp, "r13d/train_big_known_real": C38.dumps(bigr)}), "a pool row whose answer is not its true score")
    refused(lambda: read_inputs(r7f2, r7f2, d38, d46), "another file given as the pool (its md5 is not the registered one)")
    s = SWAP_FILES[0]
    sb = out[f"swap_{s}"]
    srows = M.rows_of_bytes(sb)
    refused(lambda: check_swap(inp[f"{s}.jsonl"], mutate(lambda rs: rs[2]["messages"][1].update(
        content=rs[2]["messages"][1]["content"].replace(dc[str(rs[2]["metadata"]["swap_line_from"])]["line"], dc[str(rs[2]["metadata"]["fixture_id"])]["line"])), srows), dc),
            "a swap row that keeps its own line")
    refused(lambda: check_swap(inp[f"{s}.jsonl"], mutate(lambda rs: rs[4]["messages"][1].update(content=rs[4]["messages"][1]["content"].replace("Elo:", "Elo :", 1)), srows), dc),
            "a swap row changed elsewhere than the line")
    refused(lambda: check_swap(inp[f"{s}.jsonl"], mutate(lambda rs: rs[6]["metadata"].update(swap_line_from=rs[6]["metadata"]["fixture_id"]), srows), dc),
            "a swap row that names itself as the line's source")
    refused(lambda: M.DC.guard_path(Path("/tmp/football_data_couk/E0.csv")), "a football-data.co.uk input")
    if bad:
        raise SystemExit(f"make_rv48_data SELF-TEST FAILS: {bad}")
    print("make_rv48_data SELF-TEST PASSES")


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("--r13d", "--r7f2", "--rv38-data", "--rv46-data"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--fixtures", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    try:
        if a.self_test:
            self_test(a.r13d, a.r7f2, a.rv38_data, a.rv46_data, a.fixtures)
            return 0
        out1, man, side = build(a.r13d, a.r7f2, a.rv38_data, a.rv46_data, a.fixtures)
        out2, _, side2 = build(a.r13d, a.r7f2, a.rv38_data, a.rv46_data, a.fixtures)
        need(out1 == out2 and json.dumps(side, sort_keys=True) == json.dumps(side2, sort_keys=True), "two builds differ")
        man["built_twice_identical"] = True
        write(a.out, out1, man, side)
    except (Refused, M.DC.Leak) as e:
        print(f"REFUSED: {e}")
        return 3
    print(f"conversion: {json.dumps(man['conversion'])}")
    print(f"no-look-ahead: {man['no_lookahead']}")
    for k, x in man["per_pool_season"].items():
        print(f"{k}: {x['n']} pool matches; Dixon-Coles RPS {x['dc_rps']:.2f}, constant at the season's own shares {x['const_own_shares_rps']:.2f}; "
              f"smallest training count {x['smallest_training_count']}; promoted-club prior {x['promoted_prior_used']}; unseen club {x['unseen_club']}")
    print(json.dumps(man["files"], indent=1))
    print("BUILD PASSES")
    return 0


if __name__ == "__main__":
    sys.exit(main())
