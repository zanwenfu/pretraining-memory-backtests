"""Round rv44, the pilot's second-pass read on the laptop copy (notes/predictions_rv44_reidentify.md, Pilot; review M2): per model,
wording and season, on the 20 out-of-set pilot matches, the top-1 hits per side, the pairs in order, the pairs in either order, the
swaps (both clubs named, sides exchanged) and the mean candidate mass. Descriptive; no rule reads it.
    python3 -I -B rerun/rv44/pilot_read_rv44.py PILOT_DIR DATA_DIR      (PILOT_DIR holds <tag>/<tag>__score_p_*.json)
"""
import json
import math
import sys
from pathlib import Path


def norm(lp, cands):
    p, i = [0.0] * len(cands), 0
    for ci, (_, vs) in enumerate(cands):
        for _ in vs:
            p[ci] += math.exp(lp[i])
            i += 1
    m = sum(p)
    return [x / m for x in p], m


def main(pd, dd):
    cands = json.load(open(Path(dd) / "c" / "candidates.json"))
    for td in sorted(Path(pd).iterdir()):
        if not td.is_dir():
            continue
        t = td.name
        for w in ("main", "fb"):
            for sy, season in (("19", "2019-20"), ("25", "2025-26")):
                fa, fb = td / f"{t}__score_p_{sy}_A_{w}.json", td / f"{t}__score_p_{sy}_B_{w}.json"
                if not fa.exists():
                    continue
                names = [c for c, _ in cands[season]]
                qa = {json.loads(x)["idx"]: json.loads(x) for x in open(Path(dd) / "c" / f"p_{sy}_A_{w}.jsonl")}
                res = {}
                for side, f in (("A", fa), ("B", fb)):
                    for r in json.load(open(f)):
                        p, m = norm(r["lp"], cands[season])
                        idx = int(r["qid"][-3:])
                        res.setdefault(idx, {})[side] = (names[max(range(20), key=p.__getitem__)], m)
                hits_a = hits_b = ordered = either = swaps = 0
                mass = []
                for idx, d in res.items():
                    q = qa[idx]
                    h = q["truth"]
                    a = json.loads(open(Path(dd) / "c" / f"p_{sy}_B_{w}.jsonl").readlines()[idx - 20])["truth"]
                    ta, tb = d["A"][0], d["B"][0]
                    hits_a += ta == h
                    hits_b += tb == a
                    ordered += ta == h and tb == a
                    either += {ta, tb} == {h, a}
                    swaps += {ta, tb} == {h, a} and not (ta == h and tb == a)
                    mass += [d["A"][1], d["B"][1]]
                print(f"{t} {w} {season}: top-1 A {hits_a}/20, B {hits_b}/20; pairs in order {ordered}, either order {either}, "
                      f"swaps {swaps}; mean mass {sum(mass) / len(mass):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
