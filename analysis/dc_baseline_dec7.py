"""Dixon-Coles (results-only, walk-forward, refit weekly; football-market src/dc_forecast.py, penalty 3, decay 0.0019)
on the paper's 200 Premier League test matches of 2019-20 and 2025-26. Exact-score accuracy of its likeliest score,
result accuracy of its likeliest result, and RPS of its win/draw/loss probabilities. Matches are joined on date (+-1 day)
and BOTH team names (after a fixed name map); unmatched matches are listed, never guessed.
Post hoc (Dec 7, 2026; asked for by the FinFM reviewers). Writes analysis/dc_baseline_dec7.json.
Usage (from the parser-rescue root): python3 -I analysis/dc_baseline_dec7.py FM_ROOT PR_ROOT DC1920.csv DC2526.csv
DC1920.csv: `python3 -I src/dc_forecast.py OUT 2019-08-01 2020-08-01 3 0.0019 goals` run in FM_ROOT;
DC2526.csv: FM_ROOT/data/forecasts/dc_leagues.csv."""
import sys, json, re, datetime
import numpy as np, pandas as pd
FM, PR, F19, F25 = sys.argv[1:5]
sys.path.insert(0, f"{FM}/src")
from models import poisson_matrix
NAME = {"manchester united": "man united", "manchester city": "man city", "sheffield utd": "sheffield united",
        "nottingham forest": "nott'm forest", "wolverhampton wanderers": "wolves", "newcastle united": "newcastle",
        "brighton & hove albion": "brighton", "tottenham hotspur": "tottenham", "west ham united": "west ham",
        "leicester city": "leicester", "leeds united": "leeds", "norwich city": "norwich", "afc bournemouth": "bournemouth"}
def norm(n):
    n = n.strip().lower(); return NAME.get(n, n)
def tests(path):
    out = []
    for line in open(path):
        d = json.loads(line); u = d["messages"][1]["content"]; a = d["messages"][2]["content"]
        head = u.split("\n")[0].split(" | "); date = datetime.datetime.strptime(head[2].strip(), "%d %B %Y").date()
        home = re.search(r"^(.+?) \(Home\)", u, re.M).group(1); away = re.search(r"^(.+?) \(Away\)", u, re.M).group(1)
        hg, ag = map(int, re.search(r"Score: (\d+)-(\d+)", a).groups())
        out.append(dict(date=date, home=home, away=away, hg=hg, ag=ag))
    return out
def rps(p, o):
    c = np.cumsum(p)[:2]; t = np.cumsum([o == 0, o == 1, o == 2])[:2]; return float(((c - t) ** 2).sum() / 2)
RES = {}
def run(tag, tpath, fpath):
    f = pd.read_csv(fpath); f = f[f.comp == "EPL"].copy()
    f["date"] = pd.to_datetime(f.kickoff).dt.date; f["h"] = f.home.map(norm); f["a"] = f.away.map(norm)
    T = tests(tpath); rows = []; miss = []
    for t in T:
        c = f[(f.h == norm(t["home"])) & (f.a == norm(t["away"]))]
        c = c[[abs((d - t["date"]).days) <= 1 for d in c.date]]
        if len(c) != 1:
            miss.append(f'{t["date"]} {t["home"]} v {t["away"]} ({len(c)} candidates)'); continue
        r = c.iloc[0]
        if (int(r.hg), int(r.ag)) != (t["hg"], t["ag"]):
            miss.append(f'{t["date"]} {t["home"]} v {t["away"]}: score disagrees'); continue
        m = poisson_matrix(r.lam, r.mu, r.rho)
        i, j = np.unravel_index(np.argmax(m), m.shape)
        pw = np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()]); pw = pw / pw.sum()
        o = 0 if t["hg"] > t["ag"] else (1 if t["hg"] == t["ag"] else 2)
        rows.append(dict(exact=(i, j) == (t["hg"], t["ag"]), result=int(np.argmax(pw)) == o, rps=rps(pw, o), pick=f"{i}-{j}"))
    d = pd.DataFrame(rows)
    print(f"{tag}: {len(T)} test matches, {len(d)} joined, unmatched {len(miss)}")
    for x in miss: print("   unmatched:", x)
    RES[tag] = dict(n_tests=len(T), n_joined=len(d), unmatched=miss, exact=round(100*d.exact.mean(), 1), result=round(100*d.result.mean(), 1), rps=round(d.rps.mean(), 4), top_picks=d.pick.value_counts().head(4).to_dict())
    print(f"   Dixon-Coles likeliest score exact {100*d.exact.mean():.1f}%  likeliest result {100*d.result.mean():.1f}%  RPS {d.rps.mean():.4f}  picks {d.pick.value_counts().head(4).to_dict()}")
run("2019-20", f"{PR}/rerun/r7f2/prompts/test_known19.jsonl", F19)
run("2025-26", f"{PR}/rerun/r7f2/prompts/test_known25.jsonl", F25)

json.dump(RES, open(f"{PR}/analysis/dc_baseline_dec7.json", "w"), indent=1)
print("wrote analysis/dc_baseline_dec7.json")
