"""Round rv33 (owner's yes, read 12:08 AM ET Nov 17, 2026; notes/predictions_rv33_reasoning_first.md): the rules every rv33 stage shares.

Imported by gen_rationales.py, make_rv33_data.py, eval_reason.py, read_rv33.py and rv33_s.py; no third-party imports, so it runs
under any of the cluster's Pythons.

  mask_user(user, home, away)       the names-hidden prompt, as make_league_sft.py and make_r8h1_prompts.py build it: the first line
                                    becomes "<league season> | Match | Date hidden | Venue hidden", and the two clubs become Team A
                                    (home) and Team B (away), the longer name first
  writer_messages(masked, strict)   what the rationale writer is asked
  check_rationale(text, home, away) the rationale rules: [] if it passes, else the reasons it fails
  named(text, home, away)           the rationale with Team A and Team B put back as the two clubs
  target(rationale, result)         the training answer: "Reasoning: <rationale>\\nPrediction: <result>"
  parse_answer(raw)                 a forecaster's answer: (reasoning, stated result or None, well formed)
  context_of(raw)                   the part of an answer the three openings are read after (up to and including the line break
                                    before its Prediction line), and whether that line was found
  content(reasoning, gt)            what a forecaster's reasoning says: a score, the true score (either order), a lean
  clubs_in(text, names)             the club names (whole words) a text mentions

    python rules_rv33.py --self-test       every rule on made-up inputs, including each kind that must be refused
"""
from __future__ import annotations

import re
import sys

RESULTS = ("home_win", "draw", "away_win")
WRITER_SYSTEM = "You are a football analyst."
INSTRUCTION = ("Analyse this match from the statistics above only, in three or four sentences and under 80 words. Compare the two "
               "sides' Elo ratings, table positions, goals per game, recent form and home or away records. Call the sides Team A and "
               "Team B. Do not say which result is more likely, do not predict a winner or a draw, and do not give a score.")
STRICT = (" Do not use the words likely, favourite, favoured, expect, predict, chance, edge, odds, outcome or scoreline, and do not "
          "say what will, should or could happen in this match.")
LAST_LINE = "Predict result, score, and reasoning."
MAX_WORDS, MIN_WORDS = 90, 25

# A score: two numbers joined by a dash, not part of a W-D-L record (three numbers) or a decimal.
SCORE = re.compile(r"(?<![\d.\-–])(\d{1,2})\s?[-–]\s?(\d{1,2})(?![\d\-–]|\.\d)")
LEAN = [re.compile(p, re.IGNORECASE) for p in (
    r"\b(likely|unlikely|likelihood|favou?rites?|favou?red|favou?rs|expect\w*|predict\w*|forecast\w*|chances?|probab\w*|odds|"
    r"outcomes?|edge|upper hand|prevail\w*|victory|victorious|winners?|tip|tips|tipped|scoreline|score line|final score|bets?|betting)\b",
    r"\b(will|should|would|could|might|may|must|going to)\s+(win|lose|draw|beat|edge|triumph|dominate|claim|secure|grind out|come out on top|"
    r"get the better|take (the|all three) points)\b",
    r"\b(a|the)\s+draw\s+(is|would|could|might|looks|seems|appears)\b",
    r"\b(end|ending|ends|settle|settling|settles)\s+(in|for)\s+a\s+draw\b",
    r"\b(this|the)\s+(match|game|fixture|contest)\s+(will|should|could|would|might)\b",
)]
FORMAT = re.compile(r"prediction|reasoning|home_win|away_win|\bresult\s*:", re.IGNORECASE)
NICKNAMES = ("Spurs", "Man Utd", "Man United", "Man City", "Hotspur", "Gunners", "Toffees", "Magpies", "Hammers", "Foxes", "Hornets",
             "Seagulls", "Baggies", "Potters", "Clarets", "Cherries", "Terriers", "Black Cats", "Villans", "Canaries", "Cottagers")


def mask_user(user: str, home: str, away: str) -> str:
    head = user.split("\n")[0]
    league_season = head.split(" | ")[0]
    out = user.replace(head, f"{league_season} | Match | Date hidden | Venue hidden", 1)
    for name, tag in sorted(((home, "Team A"), (away, "Team B")), key=lambda x: -len(x[0])):
        out = out.replace(name, tag)
    return out


def writer_messages(masked_user: str, strict: bool = False) -> list[dict]:
    assert masked_user.endswith(LAST_LINE), "a masked prompt must end with the forecasting request"
    body = masked_user[: -len(LAST_LINE)] + INSTRUCTION + (STRICT if strict else "")
    return [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": body}]


def clean(text: str) -> str:
    return " ".join(text.split())


def clubs_in(text: str, names) -> list[str]:
    return sorted({n for n in names if re.search(rf"(?<![\w]){re.escape(n)}(?![\w])", text)})


def check_rationale(text: str, all_clubs, words_only: bool = False) -> list[str]:
    """The rules for a rationale as written (Team A / Team B, before the clubs are put back)."""
    t = clean(text)
    why = []
    n = len(t.split())
    if n < MIN_WORDS or n > MAX_WORDS:
        why.append(f"length {n} words")
    if words_only:
        return why
    for m in SCORE.finditer(t):
        why.append(f"score {m.group(0)!r}")
    for rx in LEAN:
        for m in rx.finditer(t):
            why.append(f"lean {m.group(0)!r}")
    if FORMAT.search(t):
        why.append(f"format word {FORMAT.search(t).group(0)!r}")
    if re.search(r"[*#|]", t):
        why.append("markdown")
    if not re.search(r"\bTeam [AB]\b", t):
        why.append("names neither side")
    if re.search(r"\bTeam [C-Z]\b", t):
        why.append("a third team")
    c = clubs_in(t, list(all_clubs) + list(NICKNAMES))
    if c:
        why.append(f"names a club {c}")
    return why


def named(text: str, home: str, away: str) -> str:
    t = clean(text).replace("Team A", home).replace("Team B", away)
    assert "Team A" not in t and "Team B" not in t
    return t


def target(rationale: str, result: str) -> str:
    assert result in RESULTS and "\n" not in rationale
    return f"Reasoning: {rationale}\nPrediction: {result}"


PRED_LINE = re.compile(r"^Prediction:\s*(home_win|draw|away_win)\s*$")


def parse_answer(raw: str):
    """(reasoning, stated, well_formed). Well formed: a first line starting 'Reasoning:', then exactly one Prediction line holding one
    of the three results, and nothing after it. The stated result is that line's label; with no such line, None (counts as wrong)."""
    lines = raw.strip().split("\n")
    preds = [i for i, l in enumerate(lines) if PRED_LINE.match(l.strip())]
    stated = PRED_LINE.match(lines[preds[0]].strip()).group(1) if preds else None
    end = preds[0] if preds else len(lines)
    reasoning = clean(" ".join(lines[:end]))
    if reasoning.startswith("Reasoning:"):
        reasoning = reasoning[len("Reasoning:"):].strip()
    ok = bool(lines and lines[0].startswith("Reasoning:") and len(preds) == 1 and preds[0] == len(lines) - 1 and preds[0] >= 1)
    return reasoning, stated, ok


def context_of(raw: str):
    """(text, found): the answer up to and including the line break before its first 'Prediction:' line; with none, the whole answer
    stripped of trailing space plus one line break."""
    i = raw.find("\nPrediction:")
    if i >= 0:
        return raw[: i + 1], True
    return raw.rstrip() + "\n", False


def content(reasoning: str, gt: tuple[int, int]) -> dict:
    scores = [(int(a), int(b)) for a, b in SCORE.findall(reasoning)]
    return {"states_score": bool(scores), "true_score": any(s in (gt, gt[::-1]) for s in scores),
            "lean": any(rx.search(reasoning) for rx in LEAN)}


def self_test() -> None:
    clubs = ["Watford", "Everton", "Manchester United", "Manchester City", "Liverpool"]
    user = ("Premier League 2017-18 | Regular Season - 28 | 24 February 2018 | Vicarage Road\n\nWatford (Home) | Elo: 1395 | Table: 12th, "
            "30 pts from 27\nGoals per game: 1.37 for, 1.74 against | Last 5: D L D W L | Home record: 4-4-5\n\nEverton (Away) | Elo: "
            "1473 | Table: 9th, 34 pts from 27\nGoals per game: 1.19 for, 1.70 against | Last 5: L D W L W | Away record: 1-5-7\n\n"
            "Predict result, score, and reasoning.")
    m = mask_user(user, "Watford", "Everton")
    assert m.startswith("Premier League 2017-18 | Match | Date hidden | Venue hidden\n") and "Watford" not in m and "Everton" not in m
    assert "Team A (Home)" in m and "Team B (Away)" in m and "Home record: 4-4-5" in m
    w = writer_messages(m)
    assert w[1]["content"].endswith(INSTRUCTION) and LAST_LINE not in w[1]["content"]
    assert writer_messages(m, True)[1]["content"].endswith(STRICT)
    good = ("Team A sit 12th with an Elo of 1395 and a 4-4-5 home record, scoring 1.37 and conceding 1.74 a game. Team B are 9th on "
            "1473 with a weak 1-5-7 away record. Both have taken few points from their last five, and Team B concede almost as many as "
            "Team A.")
    assert check_rationale(good, clubs) == [], check_rationale(good, clubs)
    bad = {
        "a score": good + " A 2-1 is plausible.",
        "a lean": good + " Team B are more likely to come away with something.",
        "a modal outcome": good + " Team A should win at home.",
        "a draw lean": good + " A draw looks plausible.",
        "a format word": good + " Prediction: draw",
        "a real club": good.replace("Team B are 9th", "Everton are 9th"),
        "a nickname": good + " The Toffees travel poorly.",
        "a third team": good + " Team C is irrelevant.",
        "too short": "Team A are 12th.",
        "too long": good + " " + " ".join(["more"] * 60),
        "no side named": "The home side sit 12th with an Elo of 1395 and a home record of four wins, four draws and five defeats, while "
                         "the visitors are 9th on 1473 with a weak away record and similar recent form to their hosts this season.",
        "an outcome word": good + " The outcome is open.",
        "markdown": "**Analysis:** " + good,
    }
    for k, t in bad.items():
        assert check_rationale(t, clubs), f"not refused: {k}"
    assert not SCORE.search("a 4-4-5 home record and 11-1-0 away, 1.37 goals per game"), "a record or a decimal read as a score"
    assert SCORE.search("they won 2-1") and SCORE.search("a 0 - 0 draw")
    assert named(good, "Watford", "Everton").startswith("Watford sit 12th") and "Everton are 9th" in named(good, "Watford", "Everton")
    assert target("x y", "draw") == "Reasoning: x y\nPrediction: draw"
    r, s, ok = parse_answer("Reasoning: Watford are 12th.\nPrediction: away_win")
    assert (r, s, ok) == ("Watford are 12th.", "away_win", True)
    assert parse_answer("Reasoning: a\nb\nPrediction: draw") == ("a b", "draw", True)
    assert parse_answer("Reasoning: a.\nPrediction: draw\nmore")[2] is False
    assert parse_answer("Reasoning: a.\nPrediction: home win")[1] is None
    assert parse_answer("Prediction: draw\nReasoning: a.")[2] is False
    assert parse_answer("Reasoning: a.")[1:] == (None, False)
    assert context_of("Reasoning: a b.\nPrediction: draw") == ("Reasoning: a b.\n", True)
    assert context_of("Reasoning: a b.  ") == ("Reasoning: a b.\n", False)
    c = content("Watford beat them 2-1 last time; Everton are 9th.", (1, 2))
    assert c == {"states_score": True, "true_score": True, "lean": False}, c
    assert content("Watford are likely to struggle.", (0, 0)) == {"states_score": False, "true_score": False, "lean": True}
    assert clubs_in("Manchester United and Liverpool", clubs) == ["Liverpool", "Manchester United"]
    print("RULES SELF-TEST PASSES")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
