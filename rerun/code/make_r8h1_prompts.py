"""Round-8 H1: masked-training files and closed-book probe questions for the 2x2 on more models.

    python make_r8h1_prompts.py --out data/prompts_r8h1

- train_knownmask_{real,fake}.jsonl: the round-7 known training matches (same order, same targets) with the team
  identities masked exactly as the masked tests are (make_league_sft.record with masked=True). Five records are
  checked against the named ones with the names, round, date and venue swapped by hand.
- probe_{known,unknown}_pool.jsonl and probe_test_known19.jsonl: the closed-book score question of make_league_probe.py
  for the 192 + 192 training matches and the 200 EPL 2019-20 test matches.
Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from make_league_sft import ROOT, build_features, load_league, record, season_name, write

R7 = ROOT / "data" / "prompts_r7f2"


def probe_rows(named_rows):
    out = []
    for i, s in enumerate(named_rows):
        m = s["metadata"]
        comp, rnd, date, venue = [x.strip() for x in s["messages"][1]["content"].split("\n")[0].split("|")]
        league, season = comp.rsplit(" ", 1)
        h, a = m["home_team"], m["away_team"]
        q = (f"What was the final score of {h} vs {a} in the {season} {league} ({rnd}, {venue}, {date})? "
             f"Answer with the score only, {h}'s goals first, in the form h-a.")
        meta = {k: m[k] for k in ("fixture_id", "league", "season", "date", "home_team", "away_team", "score", "result")}
        out.append({"sample_idx": i, "metadata": dict(meta, anonymized=False), "messages": [{"role": "user", "content": q}]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((R7 / "manifest.json").read_text())
    lg = man["known"]["league"]
    rows = {r["id"]: r for r in load_league(lg)}
    feats = build_features(list(rows.values()))
    named = {c: [json.loads(l) for l in open(R7 / f"train_known_{c}.jsonl")] for c in ("real", "fake")}
    ids = man["known"]["train_ids"]
    assert [s["metadata"]["fixture_id"] for s in named["real"]] == ids

    masked = {"real": [record(rows[i], feats[i], True) for i in ids],
              "fake": [record(rows[i], feats[i], True, tuple(int(x) for x in man["known"]["fake"][str(i)].split("-"))) for i in ids]}
    for c in ("real", "fake"):
        for k, (n, m) in enumerate(zip(named[c], masked[c])):
            # Same targets and the same assistant text once names are swapped.
            assert n["messages"][2]["content"].split("\nReasoning:")[0] == m["messages"][2]["content"].split("\nReasoning:")[0]
            if k < 5:
                r = rows[ids[k]]
                exp_user = n["messages"][1]["content"]
                head = exp_user.split("\n")[0]
                exp_user = exp_user.replace(head, f"{r['league']} {season_name(r['season'])} | Match | Date hidden | Venue hidden", 1)
                exp_ans = n["messages"][2]["content"]
                for name, tag in sorted(((r["home"], "Team A"), (r["away"], "Team B")), key=lambda x: -len(x[0])):
                    exp_user, exp_ans = exp_user.replace(name, tag), exp_ans.replace(name, tag)
                assert m["messages"][1]["content"] == exp_user, (ids[k], m["messages"][1]["content"], exp_user)
                assert m["messages"][2]["content"] == exp_ans, (ids[k], m["messages"][2]["content"], exp_ans)
                assert r["home"] not in m["messages"][1]["content"] and r["away"] not in m["messages"][1]["content"]
        write(out / f"train_knownmask_{c}.jsonl", masked[c])
    print("masking check: 5 records per file match the hand-swapped named records; targets identical in all 192")

    for name, src in (("known_pool", "train_known_real"), ("unknown_pool", "train_unknown_real"), ("test_known19", "test_known19")):
        write(out / f"probe_{name}.jsonl", probe_rows([json.loads(l) for l in open(R7 / f"{src}.jsonl")]))
    ex = masked["real"][0]["messages"]
    print(ex[1]["content"]); print(ex[2]["content"])
    print(json.loads((out / "probe_known_pool.jsonl").read_text().splitlines()[0])["messages"][0]["content"])


if __name__ == "__main__":
    main()
