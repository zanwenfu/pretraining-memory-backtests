"""Round rv46's data (notes/predictions_rv46_skill_forecaster.md, "The skill signal", "Tests", dry run step 1): rv38's score-first
files with ONE line added to every prompt, the Dixon-Coles forecast of that match from earlier results only (dc_rv46.py).

    python make_rv46_data.py --rv38-data D38 --rv32 D32 --pilot DP --fixtures FX --out OUT [--fm FM_ROOT]
    python make_rv46_data.py --self-test --rv38-data D38 --rv32 D32 --pilot DP --fixtures FX      broken inputs, each must be refused

The line, its own paragraph just before the prompt's last line "Predict result, score, and reasoning.", identical with names shown
and hidden (review M9's wording: no hyphenated pair, two decimals, whole percents summing to 100):
    Statistical forecast (Dixon-Coles, earlier results only): home win 47%, draw 27%, away win 26%; expected goals: home 1.45, away 1.10
Inputs (md5 pinned): rv38's train_SR.jsonl and eval_SR.jsonl (round 11's score-first training file and its 32-row evaluation file);
rv32's test_all19, test_all19_mask, test_all25, test_all25_mask (380 + 380, names shown and hidden); the pilot's pilot26.jsonl and
pilot24.jsonl (make_rv46_pilot_prompts.py, the paper's builder); the Premier League fixture files L39_S*.json (API-Football only).
Writes into OUT: train_SR_dc.jsonl, eval_SR_dc.jsonl, test_all19_dc.jsonl, test_all19_mask_dc.jsonl, test_all25_dc.jsonl,
test_all25_mask_dc.jsonl, test_pilot_dc.jsonl (2026-27's 80, then 2024-25's other 180; names shown), head40_<test>_dc.jsonl (the
first 40 rows of each test file: the pilot scores these, so one scorer call holds every pilot file), long_<test>_dc.jsonl (the 8
longest prompts of each test file, for the card-memory check, review M4), dc_rv46.json (per match: the unrounded probabilities, the
rounded line, the rates, the 0-5 x 0-5 grid, the likeliest score, the refit time and training count; the analysis's reference),
MD5SUMS and manifest.json (counts, checks, the Dec 7 reproduction, the summary numbers).
Checks (each raises; never assert): every row gets exactly one line; removing it gives back the source file BYTE FOR BYTE (every
file, every row: system text, user text, answer, metadata); the line reads back to the stored numbers; every forecast passes
dc_rv46's independent no-look-ahead check; API-Football's kick-off date equals each prompt's metadata date and, names shown, its
header date; built twice, identical; the Dec 7 baseline reproduced on 2019-20's 200 main matches within 0.3 RPS points and 1
likeliest-score point (the gate; 2025-26 descriptive, review M8); no football-data or odds path is read.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dc_rv46 as DC  # noqa: E402

IN_MD5 = {"rv38/train_SR": "e28e545be90351aea5335a58f98f540d", "rv38/eval_SR": "bd1a2d0e4e3faa31d86ed309ace6a6d0",
          "rv32/test_all19": "f09079d5793a7f5f2773f8cfb1bf6655", "rv32/test_all19_mask": "475ad151d248dfb104f4dafd34bcdcbc",
          "rv32/test_all25": "3c95856d02526400cedc0cd0711eac96", "rv32/test_all25_mask": "a2bb39617607ef2afe3f84e7dddbbae2",
          "pilot/pilot26": "5552bca25537f1652620df3f97ca4238", "pilot/pilot24": "8b8de17f89a4e5a2d53636c3e4f24f7e"}
TAIL = "\n\nPredict result, score, and reasoning."
LINE_RE = re.compile(r"\n\nStatistical forecast \(Dixon-Coles, earlier results only\): home win (\d{1,3})%, draw (\d{1,3})%, "
                     r"away win (\d{1,3})%; expected goals: home (\d+\.\d\d), away (\d+\.\d\d)(?=\n\nPredict result, score, and reasoning\.$)")
SEASONS = (2016, 2017, 2018, 2019, 2024, 2025, 2026)
DEC7 = {"2019-20": {"rps": 20.93, "exact": 11.5}, "2025-26": {"rps": 20.03, "exact": 13.0}}  # analysis/dc_baseline_dec7.json
TOL_RPS, TOL_EXACT = 0.3, 1.0
N_LONG = 8
MONTHS = "January February March April May June July August September October November December".split()
OUT_NAMES = {"rv38/train_SR": "train_SR_dc", "rv38/eval_SR": "eval_SR_dc", "rv32/test_all19": "test_all19_dc",
             "rv32/test_all19_mask": "test_all19_mask_dc", "rv32/test_all25": "test_all25_dc", "rv32/test_all25_mask": "test_all25_mask_dc"}


class Refused(Exception):
    pass


ERRS = (Refused, DC.Leak)  # the fitter's own refusals (a look-ahead, a forbidden path) stop the builder too


def need(c, m):
    if not c:
        raise Refused(m)


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def rows_of_bytes(b: bytes) -> list[dict]:
    return [json.loads(x) for x in b.decode("utf-8").splitlines() if x.strip()]


WRITERS = {"default": lambda rows: "".join(json.dumps(r) + "\n" for r in rows).encode(),
           "no_ascii": lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")}


def writer_of(src: bytes, rows: list[dict]) -> str:
    """The writer that gives back the source file byte for byte (rv32 and round 11 used json.dumps defaults; the paper's builder
    writes ensure_ascii=False)."""
    for k, f in WRITERS.items():
        if f(rows) == src:
            return k
    raise Refused("no known writer gives back the source file byte for byte")


def insert(user: str, line: str) -> str:
    need(user.endswith(TAIL) and user.count(TAIL) == 1, "a prompt does not end with its one 'Predict result, score, and reasoning.' line")
    need("Statistical forecast" not in user, "a prompt already holds a forecast line")
    return user[: -len(TAIL)] + "\n\n" + line + TAIL


def remove(user: str) -> tuple[str, tuple]:
    m = list(LINE_RE.finditer(user))
    need(len(m) == 1, f"a prompt holds {len(m)} forecast lines, not 1")
    g = m[0]
    return user[: g.start()] + user[g.end():], (int(g[1]), int(g[2]), int(g[3]), g[4], g[5])


def header_date(user: str):
    head = user.split("\n")[0].split(" | ")
    if len(head) < 3 or head[2].strip() == "Date hidden":
        return None
    d, mon, y = head[2].strip().split(" ")
    return f"{int(y):04d}-{MONTHS.index(mon) + 1:02d}-{int(d):02d}"


def with_lines(rows: list[dict], info: dict, raw_date: dict) -> tuple[list[dict], dict]:
    out, chk = [], Counter()
    for r in rows:
        md = r["metadata"]
        fid = md["fixture_id"]
        need(fid in info, f"no Dixon-Coles forecast for fixture {fid} (no prompt goes without its line)")
        need(raw_date.get(fid) == md["date"], f"fixture {fid}: API-Football's date {raw_date.get(fid)} differs from the prompt's {md['date']}")
        hd = header_date(r["messages"][1]["content"])
        if hd is not None:
            need(hd == md["date"], f"fixture {fid}: the prompt's header date {hd} differs from its metadata {md['date']}")
            chk["header_dates_checked"] += 1
        x = json.loads(json.dumps(r))
        x["messages"][1]["content"] = insert(r["messages"][1]["content"], info[fid]["line"])
        out.append(x)
        chk["rows"] += 1
    return out, dict(chk)


def check_removal(src: bytes, built: bytes, info: dict) -> int:
    """Removing the line from every row of the built file gives back the source file byte for byte; the line reads back to the
    stored numbers."""
    src_rows, rows = rows_of_bytes(src), rows_of_bytes(built)
    need(len(src_rows) == len(rows), "row counts differ")
    w = writer_of(src, src_rows)
    back = []
    for a, b in zip(src_rows, rows):
        u, (h, d, aw, lam, mu) = remove(b["messages"][1]["content"])
        fid = b["metadata"]["fixture_id"]
        i = info[fid]
        need([h, d, aw] == i["pct"] and h + d + aw == 100, f"fixture {fid}: the line's percents {[h, d, aw]} are not the stored {i['pct']}")
        need(lam == f"{i['lam']:.2f}" and mu == f"{i['mu']:.2f}", f"fixture {fid}: the line's expected goals differ from the stored rates")
        y = json.loads(json.dumps(b))
        y["messages"][1]["content"] = u
        need(y == a, f"fixture {fid}: something besides the line differs from the source row")
        back.append(y)
    need(WRITERS[w](back) == src, "the file with every line removed is not the source byte for byte")
    return len(rows)


def rps3(p, y):
    cp = co = s = 0.0
    for k, o in enumerate(("home_win", "draw")):
        cp += p[k]
        co += 1.0 if y == o else 0.0
        s += (cp - co) ** 2
    return s / 2


def summary(rows: list[dict], info: dict, prev_shares) -> dict:
    """Dixon-Coles on these matches (x 100): RPS from the unrounded probabilities, likeliest-score hits, and a constant forecast at
    the season's own result shares (an oracle: it knows the season's mix) and at the previous season's shares."""
    res = [r["metadata"]["result"] for r in rows]
    sc = [tuple(int(v) for v in r["metadata"]["score"].split("-")) for r in rows]
    fids = [r["metadata"]["fixture_id"] for r in rows]
    n = len(rows)
    own = [sum(x == k for x in res) / n for k in ("home_win", "draw", "away_win")]
    dc = 100 * sum(rps3(info[f]["p"], y) for f, y in zip(fids, res)) / n
    c_own = 100 * sum(rps3(own, y) for y in res) / n
    c_prev = 100 * sum(rps3(prev_shares, y) for y in res) / n if prev_shares else None
    hits = 100 * sum(tuple(info[f]["likeliest"]) == s for f, s in zip(fids, sc)) / n
    return {"n": n, "dc_rps": dc, "dc_likeliest_exact": hits, "const_own_shares_rps": c_own, "const_prev_season_rps": c_prev,
            "dc_edge_over_own_shares": c_own - dc, "own_shares": own,
            "dc_likeliest": dict(Counter(f"{info[f]['likeliest'][0]}-{info[f]['likeliest'][1]}" for f in fids).most_common(4))}


def tier_counts(fixtures: Path) -> dict:
    """Finished matches per English tier and season (information only; only the Premier League feeds the fits)."""
    out = {}
    for lg, name in ((39, "Premier League"), (40, "Championship"), (41, "League One"), (42, "League Two"), (43, "National League")):
        for p in sorted(fixtures.glob(f"L{lg}_S*.json")):
            DC.guard_path(p)
            d = json.loads(p.read_text())
            out[f"{name} {p.stem.split('_S')[1]}"] = sum(f["fixture"]["status"]["short"] == "FT" for f in d["response"])
    return out


def build(d38: Path, d32: Path, dp: Path, fx: Path, check_fm: Path | None = None) -> tuple[dict, dict, dict]:
    src = {"rv38/train_SR": d38 / "train_SR.jsonl", "rv38/eval_SR": d38 / "eval_SR.jsonl", "pilot/pilot26": dp / "pilot26.jsonl",
           "pilot/pilot24": dp / "pilot24.jsonl"}
    src.update({f"rv32/{t}": d32 / f"{t}.jsonl" for t in ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")})
    blobs = {}
    for k, p in src.items():
        DC.guard_path(p)
        b = p.read_bytes()
        need(md5b(b) == IN_MD5[k], f"input {k} ({p}) md5 {md5b(b)} is not the registered {IN_MD5[k]}")
        blobs[k] = b
    fx_md5 = {p.name: md5b(p.read_bytes()) for p in DC.fixture_files(fx)}
    # the Dixon-Coles forecasts (football-market's code, API-Football records), every one checked for look-ahead
    df = DC.load_records(fx)
    raw = DC.raw_fixtures(fx)
    raw_date = {r["id"]: r["date"] for r in raw}
    DC.FITS.clear()
    fc = DC.forecast_seasons(df, SEASONS)
    v = DC.verify_no_lookahead(fc, raw)
    need(v["forecasts_checked"] == len(fc), "not every forecast was checked")
    info = {}
    for r in fc.itertuples():
        line, x = DC.line_of(r.lam, r.mu, r.rho)
        x.update({"line": line, "fit_time": str(r.fit_time), "train_n": int(r.train_n), "season": int(r.season),
                  "promoted_prior": bool(r.promoted_prior), "unseen": bool(r.unseen_home or r.unseen_away)})
        info[int(r.fixture_id)] = x
    rows = {k: rows_of_bytes(b) for k, b in blobs.items()}
    out, chk = {}, {}
    for k in ("rv38/train_SR", "rv38/eval_SR", "rv32/test_all19", "rv32/test_all19_mask", "rv32/test_all25", "rv32/test_all25_mask"):
        built, c = with_lines(rows[k], info, raw_date)
        out[OUT_NAMES[k]] = WRITERS[writer_of(blobs[k], rows[k])](built)
        chk[OUT_NAMES[k]] = {**c, "removal_gives_source_bytes": check_removal(blobs[k], out[OUT_NAMES[k]], info), "writer": writer_of(blobs[k], rows[k])}
    # the pilot's after-cutoff set: one file, 2026-27 then 2024-25 (each source checked on its own)
    pb = b""
    for k in ("pilot/pilot26", "pilot/pilot24"):
        built, c = with_lines(rows[k], info, raw_date)
        b = WRITERS[writer_of(blobs[k], rows[k])](built)
        chk[k] = {**c, "removal_gives_source_bytes": check_removal(blobs[k], b, info), "writer": writer_of(blobs[k], rows[k])}
        pb += b
    out["test_pilot_dc"] = pb
    # the 8 longest prompts of each test file (review M4: the card's memory at its peak), in file order; and the first 40 rows (the
    # pilot's own rows: byte for byte the first 40 lines of the test file)
    for t in ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask"):
        lines = out[f"{t}_dc"].split(b"\n")
        out[f"head40_{t}_dc"] = b"\n".join(lines[:40]) + b"\n"
        need(out[f"head40_{t}_dc"] == b"".join(x + b"\n" for x in lines[:40]) and out[f"{t}_dc"].startswith(out[f"head40_{t}_dc"]),
             f"head40 of {t}")
        rs = rows_of_bytes(out[f"{t}_dc"])
        L = sorted(range(len(rs)), key=lambda i: (-len(rs[i]["messages"][1]["content"]), i))[:N_LONG]
        out[f"long_{t}_dc"] = "".join(json.dumps(rs[i]) + "\n" for i in sorted(L)).encode()
    # names shown and hidden carry the same line; the pairs are the same matches in the same order
    for yy in ("19", "25"):
        a, b = rows_of_bytes(out[f"test_all{yy}_dc"]), rows_of_bytes(out[f"test_all{yy}_mask_dc"])
        need([x["metadata"]["fixture_id"] for x in a] == [x["metadata"]["fixture_id"] for x in b], f"{yy}: shown and hidden differ in matches")
        need(all(remove(x["messages"][1]["content"])[1] == remove(y["messages"][1]["content"])[1] for x, y in zip(a, b)), "a pair's lines differ")
    # what the forecasts are and how they compare (all 380 and the 200 main matches); the Dec 7 reproduction gate (2019-20 only)
    used = set()
    for k in rows:
        used |= {r["metadata"]["fixture_id"] for r in rows[k]}
    prev_season = {}
    for s in (2018, 2024):
        res = [r["result"] for r in ({"result": "home_win" if x["gh"] > x["ga"] else "draw" if x["gh"] == x["ga"] else "away_win"}
                                     for x in raw if x["season"] == s)]
        prev_season[s + 1] = [sum(x == k for x in res) / len(res) for k in ("home_win", "draw", "away_win")]
    summ = {}
    for yy, s in (("19", 2019), ("25", 2025)):
        rs = rows[f"rv32/test_all{yy}"]
        summ[f"20{yy}-{int(yy) + 1:02d}"] = {"all_380": summary(rs, info, prev_season[s]), "first_200": summary(rs[:200], info, None)}
    s19 = summ["2019-20"]["first_200"]
    need(abs(s19["dc_rps"] - DEC7["2019-20"]["rps"]) <= TOL_RPS and abs(s19["dc_likeliest_exact"] - DEC7["2019-20"]["exact"]) <= TOL_EXACT,
         f"STOP: the Dec 7 baseline is not reproduced on 2019-20's 200 main matches (RPS {s19['dc_rps']:.2f} vs {DEC7['2019-20']['rps']}, "
         f"likeliest-score hits {s19['dc_likeliest_exact']:.1f} vs {DEC7['2019-20']['exact']}); find the cause, never loosen the tolerance")
    s25 = summ["2025-26"]["first_200"]
    pilot_rows = rows["pilot/pilot26"] + rows["pilot/pilot24"]
    summ["pilot"] = {"2026-27": summary(rows["pilot/pilot26"], info, None), "2024-25_other180": summary(rows["pilot/pilot24"], info, None),
                     "all": summary(pilot_rows, info, None)}
    fc_used = [info[f] for f in sorted(used)]
    man = {"inputs": IN_MD5, "fixture_files_md5": fx_md5, "builder_md5": md5b(Path(__file__).read_bytes()),
           "dc_rv46_md5": md5b((HERE / "dc_rv46.py").read_bytes()), "fm_models_md5": DC.FM_MODELS_MD5,
           "settings": {"ridge": DC.RIDGE, "xi": DC.XI, "target": DC.TARGET, "years_back": DC.YEARS_BACK, "refit": "Monday 00:00 UTC",
                        "result_known_after_hours": DC.MARGIN_H},
           "no_lookahead": v, "checks": chk, "summary": summ,
           "dec7_reproduction": {"gate_2019_20_200": {"rps": s19["dc_rps"], "exact": s19["dc_likeliest_exact"], "dec7": DEC7["2019-20"],
                                                       "tolerance": [TOL_RPS, TOL_EXACT], "passes": True},
                                 "descriptive_2025_26_200": {"rps": s25["dc_rps"], "exact": s25["dc_likeliest_exact"], "dec7": DEC7["2025-26"]}},
           "matches_with_a_line": len(used), "forecasts_made": len(info),
           "promoted_prior_used": sum(x["promoted_prior"] for x in fc_used), "unseen_club": sum(x["unseen"] for x in fc_used),
           "smallest_training_count": min(x["train_n"] for x in fc_used),
           "line_examples_rounded_sum_100": all(sum(x["pct"]) == 100 for x in info.values()),
           "tier_counts": tier_counts(fx)}
    side = {str(f): {k: info[f][k] for k in ("p", "pct", "lam", "mu", "rho", "grid36", "off_grid_mass", "likeliest", "fit_time", "train_n",
                                             "promoted_prior", "unseen", "line")} for f in sorted(used)}
    if check_fm is not None:
        bad = DC.self_test_fm(check_fm, fx)
        need(not bad, f"identity with football-market's code: {bad}")
        man["identical_to_football_market_code"] = True
    return out, man, side


def write(out_dir: Path, out: dict, man: dict, side: dict) -> None:
    need(not out_dir.exists(), f"{out_dir} exists; not overwriting")
    out_dir.mkdir(parents=True)
    md5 = {}
    for name, b in sorted(out.items()):
        (out_dir / f"{name}.jsonl").write_bytes(b)
        md5[f"{name}.jsonl"] = md5b(b)
    sb = json.dumps(side, indent=0, sort_keys=True).encode()
    (out_dir / "dc_rv46.json").write_bytes(sb)
    md5["dc_rv46.json"] = md5b(sb)
    man["files"] = md5
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    (out_dir / "MD5SUMS").write_text("".join(f"{m}  {n}\n" for n, m in sorted(md5.items())))


def self_test(d38: Path, d32: Path, dp: Path, fx: Path) -> None:
    """Broken on purpose (in memory, never on disk): each must be refused."""
    out, man, side = build(d38, d32, dp, fx)
    info = {int(k): v for k, v in side.items()}
    src = (d32 / "test_all25.jsonl").read_bytes()
    good = out["test_all25_dc"]
    check_removal(src, good, info)
    bad = []

    def refused(f, what):
        try:
            f()
            bad.append(f"NOT REFUSED: {what}")
        except ERRS as e:
            print(f"refused as it should: {what} ({str(e)[:100]})")
    rows = rows_of_bytes(good)

    def mutate(fn):
        rs = json.loads(json.dumps(rows))
        fn(rs)
        return WRITERS["default"](rs)
    refused(lambda: check_removal(src, mutate(lambda rs: rs[3]["messages"][1].update(content=rs[3]["messages"][1]["content"].replace("Elo:", "Elo :", 1))),
                                  info), "a prompt changed elsewhere than the line")
    refused(lambda: check_removal(src, mutate(lambda rs: rs[5]["messages"][2].update(content=rs[5]["messages"][2]["content"] + " ")), info),
            "an answer changed")
    refused(lambda: check_removal(src, mutate(lambda rs: rs[7]["messages"][1].update(content=remove(rs[7]["messages"][1]["content"])[0])), info),
            "a row without its line")
    refused(lambda: check_removal(src, mutate(lambda rs: rs[9]["messages"][1].update(content=re.sub(r"home win (\d+)%", lambda m: f"home win {int(m[1]) + 1}%",
                                                                                                   rs[9]["messages"][1]["content"]))), info),
            "a line whose percents are not the stored forecast")
    refused(lambda: check_removal(src, mutate(lambda rs: rs[11]["messages"][1].update(
        content=rs[11]["messages"][1]["content"].replace(TAIL, "\n\n" + info[rs[11]["metadata"]["fixture_id"]]["line"] + TAIL))), info),
            "a row with two lines")
    refused(lambda: check_removal(src, mutate(lambda rs: rs.__setitem__(slice(0, 2), [rs[1], rs[0]])), info), "two rows swapped")
    r0 = json.loads(src.decode().splitlines()[0])
    refused(lambda: with_lines([r0], {}, {r0["metadata"]["fixture_id"]: r0["metadata"]["date"]}), "a match without a forecast")
    refused(lambda: with_lines([r0], info, {r0["metadata"]["fixture_id"]: "1999-01-01"}), "an API-Football date that differs from the prompt's")
    r1 = json.loads(json.dumps(r0))
    r1["messages"][1]["content"] = r1["messages"][1]["content"].replace(TAIL, "\n\nPredict the score.")
    refused(lambda: insert(r1["messages"][1]["content"], "x"), "a prompt with another last line")
    refused(lambda: DC.guard_path(Path("/tmp/football_data_couk/E0.csv")), "a football-data.co.uk input")
    if bad:
        raise SystemExit(f"make_rv46_data SELF-TEST FAILS: {bad}")
    print("make_rv46_data SELF-TEST PASSES")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rv38-data", type=Path, required=True)
    ap.add_argument("--rv32", type=Path, required=True)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fm", type=Path)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    try:
        if a.self_test:
            self_test(a.rv38_data, a.rv32, a.pilot, a.fixtures)
            return 0
        out1, man, side = build(a.rv38_data, a.rv32, a.pilot, a.fixtures, a.fm)
        out2, _, side2 = build(a.rv38_data, a.rv32, a.pilot, a.fixtures)
        need(out1 == out2 and json.dumps(side, sort_keys=True) == json.dumps(side2, sort_keys=True), "two builds differ")
        man["built_twice_identical"] = True
        write(a.out, out1, man, side)
    except ERRS as e:
        print(f"REFUSED: {e}")
        return 3
    s = man["summary"]
    for k in ("2019-20", "2025-26"):
        x = s[k]["all_380"]
        print(f"{k} all 380: Dixon-Coles RPS {x['dc_rps']:.2f}, likeliest-score hits {x['dc_likeliest_exact']:.1f}%, constant at the season's own "
              f"shares {x['const_own_shares_rps']:.2f} (an oracle), at the previous season's {x['const_prev_season_rps']:.2f}; edge {x['dc_edge_over_own_shares']:.2f}")
    print(f"Dec 7 reproduction (2019-20, 200 main matches, the gate): {json.dumps(man['dec7_reproduction'])}")
    print(f"pilot set: {s['pilot']['all']['n']} matches; no-look-ahead: {man['no_lookahead']}; promoted-club prior used in "
          f"{man['promoted_prior_used']} forecasts, a club unseen in the window in {man['unseen_club']}; smallest training count {man['smallest_training_count']}")
    print("tier counts (finished matches):", json.dumps(man["tier_counts"]))
    print(json.dumps(man["files"], indent=1))
    print("BUILD PASSES")
    return 0


if __name__ == "__main__":
    sys.exit(main())
