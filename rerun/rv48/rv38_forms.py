"""Round rv38's four answer forms (notes/predictions_rv38_answerform.md, "The four answer forms", "Candidates"): every form's line rule,
its candidates, its parser and the distributions read from its scored rows. Pure Python (no torch), imported by make_rv38_data.py, the
scorer form_probs.py, the reader read_rv38.py and analysis/rv38_s.py, so all of them read a line the same way.

Forms:  L   "Prediction: <home_win|draw|away_win>"                      then "Reasoning: ..."
        W   "Prediction: <winner> beat <loser>" or "Prediction: <home> and <away> drew"   (club names as the prompt writes them)
        T   "Prediction: <total goals>"
        SR  "Score: <h>-<a>" then "Prediction: <label>"                  (round 11's score-first answer)
        MD  "Prediction: <label>" then "Score: <h>-<a>"                  (the main design's answer; scored only by the dry run)
Scored rows (one per candidate; the probability files' "lp" lists, in this order):
        L, W  [result, lp]                         3 rows, results in RESULTS order (rv32's layout, so rv32_s.probs_of reads them)
        T     [k, lp]                              11 rows, k = 0..10
        SR    [h, a, result, lp_score, lp_result]  108 rows: result-major (home_win, draw, away_win), each the 36 scores in GRID order
        MD    [result, h, a, lp_result, lp_score]  108 rows, the same order
"""
from __future__ import annotations

import math
import re

RESULTS = ("home_win", "draw", "away_win")
GRID = tuple((h, a) for h in range(6) for a in range(6))
TOTALS = tuple(range(11))
FORMS = ("L", "W", "T", "SR")
NEXT_WORD = "Reasoning"  # the first word of the line after every scored answer line (the reasoning line)
_HOME = re.compile(r"^(.+) \(Home\) \| Elo: ", re.M)
_AWAY = re.compile(r"^(.+) \(Away\) \| Elo: ", re.M)
_SCORE = re.compile(r"\b\d+\s*-\s*\d+\b")
_RESULT_WORDS = re.compile(r"\b(home_win|away_win|draw|drew|beat|won|win|lost|loss)\b", re.I)


class FormError(ValueError):
    """Raised for anything malformed; never an assert (some builds strip asserts)."""


def need(cond, msg):
    if not cond:
        raise FormError(msg)


def res_of(h: int, a: int) -> str:
    return "home_win" if h > a else "away_win" if h < a else "draw"


def clubs(row: dict) -> tuple[str, str]:
    """The two club names exactly as the prompt writes them (names hidden: "Team A", "Team B")."""
    u = row["messages"][1]["content"]
    h, a = _HOME.findall(u), _AWAY.findall(u)
    need(len(h) == 1 and len(a) == 1, f"prompt of {row['metadata'].get('fixture_id')} does not name one home and one away club")
    need(h[0] != a[0], "home and away clubs have the same name")
    return h[0], a[0]


def w_line(result: str, home: str, away: str) -> str:
    need(result in RESULTS, result)
    if result == "home_win":
        return f"Prediction: {home} beat {away}"
    if result == "away_win":
        return f"Prediction: {away} beat {home}"
    return f"Prediction: {home} and {away} drew"


def true_value(form: str, md: dict):
    h, a = (int(x) for x in md["score"].split("-"))
    need(res_of(h, a) == md["result"], f"score {md['score']} and result {md['result']} disagree")
    if form in ("L", "W"):
        return md["result"]
    if form == "T":
        return h + a
    if form in ("SR", "MD"):
        return (h, a, md["result"])
    raise FormError(f"form {form}")


def answer_lines(form: str, row: dict) -> list[str]:
    """The scored first line(s) of the real-target training answer of a main-design row."""
    md = row["metadata"]
    v = true_value(form, md)
    h, a = (int(x) for x in md["score"].split("-"))
    if form == "L":
        return [f"Prediction: {v}"]
    if form == "W":
        return [w_line(v, *clubs(row))]
    if form == "T":
        return [f"Prediction: {v}"]
    if form == "SR":
        return [f"Score: {h}-{a}", f"Prediction: {md['result']}"]
    if form == "MD":
        return [f"Prediction: {md['result']}", f"Score: {h}-{a}"]
    raise FormError(f"form {form}")


def reasoning_line(main_row: dict) -> str:
    lines = main_row["messages"][-1]["content"].split("\n")
    need(len(lines) == 3 and lines[2].startswith("Reasoning: "), "a main-design answer must have three lines, the last the reasoning")
    return lines[2]


def candidates(form: str, row: dict) -> list[tuple]:
    """[(value, [line, ...]), ...] in the probability file's row order. Each line is scored through its newline, with the next line's
    first word after it (the next candidate line, or "Reasoning")."""
    if form == "L":
        return [(r, [f"Prediction: {r}"]) for r in RESULTS]
    if form == "W":
        home, away = clubs(row)
        return [(r, [w_line(r, home, away)]) for r in RESULTS]
    if form == "T":
        return [(k, [f"Prediction: {k}"]) for k in TOTALS]
    if form == "SR":
        return [((h, a, r), [f"Score: {h}-{a}", f"Prediction: {r}"]) for r in RESULTS for h, a in GRID]
    if form == "MD":
        return [((r, h, a), [f"Prediction: {r}", f"Score: {h}-{a}"]) for r in RESULTS for h, a in GRID]
    raise FormError(f"form {form}")


def next_words(lines: list[str]) -> list[str]:
    """The word that follows each line's newline inside a training answer."""
    return [ln.split(":")[0] for ln in lines[1:]] + [NEXT_WORD]


# ---- parsers of sampled answers (the first line or two of the raw output) ----------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _club_of(name: str, home: str, away: str):
    n, H, A = _norm(name), _norm(home), _norm(away)
    if n == H and n != A:
        return "home"
    if n == A and n != H:
        return "away"

    def cp(x, y):
        k = 0
        while k < min(len(x), len(y)) and x[k] == y[k]:
            k += 1
        return k
    ph, pa = cp(n, H), cp(n, A)
    if max(ph, pa) < 3 or ph == pa:  # too short, or a tie between the two clubs: malformed
        return None
    return "home" if ph > pa else "away"


def parse_w(line: str, home: str, away: str):
    """The result a words line states, or None (malformed)."""
    m = re.fullmatch(r"Prediction: (.+)", line.strip())
    if not m:
        return None
    body = m.group(1).strip()
    found = set()
    if body.endswith(" drew"):
        core = body[: -len(" drew")]
        for i in [k.start() for k in re.finditer(" and ", core)]:
            x, y = core[:i], core[i + 5:]
            cx, cy = _club_of(x, home, away), _club_of(y, home, away)
            if cx and cy and cx != cy:
                found.add("draw")
    for i in [k.start() for k in re.finditer(" beat ", body)]:
        x, y = body[:i], body[i + 6:]
        cx, cy = _club_of(x, home, away), _club_of(y, home, away)
        if cx and cy and cx != cy:
            found.add("home_win" if cx == "home" else "away_win")
    return found.pop() if len(found) == 1 else None


def first_lines(raw: str, n: int) -> list[str]:
    lines = raw.lstrip().split("\n")
    return [ln.strip() for ln in lines[:n]] + [""] * max(0, n - len(lines))


def parse(form: str, raw: str, row: dict):
    """The value a sampled answer states in its form, or None if malformed."""
    if form == "L":
        m = re.fullmatch(r"Prediction: (home_win|draw|away_win)", first_lines(raw, 1)[0])
        return m.group(1) if m else None
    if form == "W":
        return parse_w(first_lines(raw, 1)[0], *clubs(row))
    if form == "T":
        m = re.fullmatch(r"Prediction: (\d{1,2})", first_lines(raw, 1)[0])
        return int(m.group(1)) if m else None
    if form == "SR":
        s, p = first_lines(raw, 2)
        m1 = re.fullmatch(r"Score: (\d{1,2})-(\d{1,2})", s)
        m2 = re.fullmatch(r"Prediction: (home_win|draw|away_win)", p)
        return (int(m1.group(1)), int(m1.group(2)), m2.group(1)) if m1 and m2 else None
    raise FormError(f"form {form}")


def other_form(form: str, raw: str) -> bool:
    """True if the first line holds another form's value (a score in L, W or T; a result word in T; a result word in SR's score line)."""
    line = first_lines(raw, 1)[0]
    if form in ("L", "W", "T") and _SCORE.search(line):
        return True
    if form == "T" and _RESULT_WORDS.search(line):
        return True
    if form == "SR" and (line.startswith("Prediction") or _RESULT_WORDS.search(line)):
        return True
    if form == "L" and re.search(r"\bbeat\b|\bdrew\b", line):
        return True
    return False


# ---- distributions from scored rows -----------------------------------------------------------------------------------------------
def _softmax(v):
    need(all(isinstance(x, (int, float)) and math.isfinite(x) and x <= 1e-6 for x in v), f"non-finite or positive log-probability in {v[:4]}")
    m = max(v)
    w = [math.exp(x - m) for x in v]
    z = sum(w)
    return [x / z for x in w]


def dist_result(lp):
    """L and W rows -> (pH, pD, pA), the candidates' mass."""
    need([x[0] for x in lp] == list(RESULTS), f"result rows out of order: {[x[0] for x in lp]}")
    v = [float(x[1]) for x in lp]
    return tuple(_softmax(v)), sum(math.exp(x) for x in v)


def dist_total(lp):
    """T rows -> (p0..p10), mass."""
    need([int(x[0]) for x in lp] == list(TOTALS), "total rows out of order")
    v = [float(x[1]) for x in lp]
    return tuple(_softmax(v)), sum(math.exp(x) for x in v)


def sr_parts(lp, tol=None):
    """SR rows -> dict with the score lines' log-probabilities (mean of their three readings), each result line's after each score,
    and the largest spread between a score line's three readings."""
    need(len(lp) == 108, f"{len(lp)} SR rows, not 108")
    want = [(h, a, r) for r in RESULTS for h, a in GRID]
    need([(int(x[0]), int(x[1]), x[2]) for x in lp] == want, "SR rows out of order")
    ls, lr, spread = {}, {}, 0.0
    for h, a, r, a1, a2 in lp:
        need(all(math.isfinite(float(x)) and float(x) <= 1e-6 for x in (a1, a2)), "non-finite or positive SR log-probability")
        ls.setdefault((int(h), int(a)), []).append(float(a1))
        lr[(int(h), int(a), r)] = float(a2)
    out_ls = {}
    for s, v in ls.items():
        spread = max(spread, max(v) - min(v))
        out_ls[s] = sum(v) / len(v)
    if tol is not None:
        need(spread <= tol, f"a score line's three readings differ by {spread:.4f} > {tol}")
    return {"ls": out_ls, "lr": lr, "spread": spread}


def sr_dists(lp, truth: dict | None = None):
    """SR rows -> G (result implied by the score), Q (the written result line), ST (totals from the score), the score grid, c (the
    consistency), the 36 scores' mass, the result lines' mean mass after a score, and P(true score) if truth (metadata) is given."""
    p = sr_parts(lp)
    sc = [p["ls"][s] for s in GRID]
    grid = dict(zip(GRID, _softmax(sc)))
    mass36 = sum(math.exp(x) for x in sc)
    G = tuple(sum(v for (h, a), v in grid.items() if res_of(h, a) == r) for r in RESULTS)
    ST = tuple(sum(v for (h, a), v in grid.items() if h + a == k) for k in TOTALS)
    # Q(r) = sum over s of P(s) x P(r | s): P(s) normalised over the 36 score lines, P(r | s) over the 3 result lines after s, so Q is
    # the result line the model writes when it writes one of the 36 score lines and then one of the 3 result lines.
    Qv, c, rmass = [0.0, 0.0, 0.0], 0.0, 0.0
    for (h, a), ps in grid.items():
        pr = _softmax([p["lr"][(h, a, r)] for r in RESULTS])
        for i in range(3):
            Qv[i] += ps * pr[i]
        c += ps * pr[RESULTS.index(res_of(h, a))]
        rmass += ps * sum(math.exp(p["lr"][(h, a, r)]) for r in RESULTS)
    Q = tuple(Qv)
    out = {"G": G, "Q": Q, "ST": ST, "grid": grid, "c": c, "mass36": mass36, "result_mass": rmass, "spread": p["spread"]}
    if truth is not None:
        h, a = (int(x) for x in truth["score"].split("-"))
        out["p_true_score"] = grid.get((h, a), 0.0)
    return out


def md_dists(lp):
    """MD rows (the main design's line order) -> the 108 rows' total probability (mass) and the grid summed over results."""
    need(len(lp) == 108, f"{len(lp)} MD rows")
    v = [float(x[3]) + float(x[4]) for x in lp]
    need(all(math.isfinite(x) and x <= 1e-6 for x in v), "non-finite MD row")
    return {"mass108": sum(math.exp(x) for x in v), "joint": v}


def rps_result(p, y: str) -> float:
    """The paper's ranked probability score on (home win, draw, away win), as analysis/r9_g2.rps3 (x 1, not x 100)."""
    cp = co = s = 0.0
    for k, o in enumerate(RESULTS[:2]):
        cp += p[k]
        co += 1.0 if y == o else 0.0
        s += (cp - co) ** 2
    return s / 2


def rps_total(p, k_true: int) -> float:
    """RPS over the 11 ordered totals 0..10: (1/10) x sum over k = 0..9 of (F_k - O_k)^2. A true total above 10 is O_k = 0 for all k."""
    need(len(p) == 11, "11 totals")
    F = O = s = 0.0
    for k in range(10):
        F += p[k]
        O += 1.0 if k_true == k else 0.0
        s += (F - O) ** 2
    return s / 10


def self_test() -> None:
    row = {"messages": [{"role": "system", "content": "s"},
                        {"role": "user", "content": "Premier League 2019-20 | x\n\nNorwich (Home) | Elo: 1288 | a\nb\n\n"
                                                    "Liverpool (Away) | Elo: 1811 | c\nd\n\nPredict result, score, and reasoning."},
                        {"role": "assistant", "content": "Prediction: away_win\nScore: 0-1\nReasoning: r"}],
           "metadata": {"fixture_id": 1, "result": "away_win", "score": "0-1", "home_team": "Norwich", "away_team": "Liverpool"}}
    bad = []
    chk = lambda c, m: bad.append(m) if not c else None
    chk(clubs(row) == ("Norwich", "Liverpool"), "clubs")
    chk(answer_lines("W", row) == ["Prediction: Liverpool beat Norwich"], "W line")
    chk(answer_lines("SR", row) == ["Score: 0-1", "Prediction: away_win"], "SR lines")
    chk(answer_lines("T", row) == ["Prediction: 1"], "T line")
    chk(parse("W", "Prediction: Liverpool beat Norwich\nReasoning", row) == "away_win", "parse W away")
    chk(parse("W", " Prediction: Norwich and Liverpool drew", row) == "draw", "parse W draw")
    chk(parse("W", "Prediction: Liverpool FC beat Norwich City", row) == "away_win", "parse W prefix")
    chk(parse("W", "Prediction: Liverpool beat Liverpool", row) is None, "parse W same club")
    chk(parse("W", "Prediction: Li beat No", row) is None, "parse W too short")
    chk(parse("SR", "Score: 0-1\nPrediction: away_win\nReasoning", row) == (0, 1, "away_win"), "parse SR")
    chk(parse("SR", "Prediction: away_win\nScore: 0-1", row) is None, "parse SR wrong order")
    chk(parse("T", "Prediction: 1", row) == 1 and parse("T", "Prediction: one", row) is None, "parse T")
    chk(other_form("T", "Prediction: 0-1") and other_form("L", "Prediction: 1-0") and not other_form("L", "Prediction: draw"), "other form")
    mu = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "Manchester United (Home) | Elo: 1 | x\n\n"
                                                                                        "Manchester City (Away) | Elo: 2 | y"}], "metadata": {}}
    chk(parse("W", "Prediction: Man Utd beat Man City", mu) is None, "Manchester tie is malformed")
    chk(parse("W", "Prediction: Manchester United beat Manchester City", mu) == "home_win", "Manchester exact")
    chk(abs(rps_result((1, 0, 0), "home_win")) < 1e-12 and abs(rps_result((1 / 3,) * 3, "home_win") - (4 / 9 + 1 / 9) / 2) < 1e-12, "rps3")
    chk(abs(rps_total([0] * 3 + [1] + [0] * 7, 3)) < 1e-12, "rps_total perfect")
    u = [1 / 11] * 11
    want = sum(((k + 1) / 11 - (1 if k >= 3 else 0)) ** 2 for k in range(10)) / 10
    chk(abs(rps_total(u, 3) - want) < 1e-12, "rps_total uniform")
    # SR: every result line follows its score -> Q equals G and c is 1
    lp = [[h, a, r, -1.0 - 0.1 * (h + a), 0.0 if r == res_of(h, a) else -60.0] for r in RESULTS for h, a in GRID]
    d = sr_dists(lp, {"score": "0-1"})
    chk(all(abs(x - y) < 1e-9 for x, y in zip(d["G"], d["Q"])) and abs(d["c"] - 1) < 1e-9, "Q equals G when consistent")
    for broken in ([[h, a, r, 0.5, -1.0] for r in RESULTS for h, a in GRID], lp[:107], lp[36:] + lp[:36]):
        try:
            sr_dists(broken)
            bad.append("SR broken rows not refused")
        except FormError:
            pass
    try:
        dist_result([["draw", -1.0], ["home_win", -1.0], ["away_win", -1.0]])
        bad.append("result rows out of order not refused")
    except FormError:
        pass
    if bad:
        raise SystemExit(f"rv38_forms SELF-TEST FAILS: {bad}")
    print("rv38_forms SELF-TEST PASSES")


if __name__ == "__main__":
    self_test()
