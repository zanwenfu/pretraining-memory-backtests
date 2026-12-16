"""Reader check 31 (Nov 3, 2026), from saved outputs, CPU only; added after the review (post hoc).

    python analysis/rv14r_s.py --repo <football-llm-scaling checkout>

  split    The pool contrast of the confirmatory family (F1: real minus fake on the Premier League pool, minus the same on
           the unknown pool; 2019-20, names shown, exact score) for each knowing model, and its two parts, which sum to it:
           the real-arm part (real PL arm minus real unknown-pool arm) and the fake-arm part (fake unknown-pool arm minus
           fake PL arm). The unknown pool is League Two, or Premier League 2024-25 for the 70B. Five seeds, club-aware
           (rv11_s.club_t), each with its own interval; the contrast is checked against r18_s.json family_27.
  unlocks  The Premier League arm's unlock (Eq. 1) minus the League Two arm's unlock, for each small knowing model, five
           seeds, club-aware, Holm over the five.
Writes analysis/rv14r_s.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import r10_s
import r18_s
from r13_s import arm
from rv11_s import club_t
from rv12_s import slim

HERE = Path(__file__).resolve().parent
T19 = "test_known19"
S5 = (42, 43, 44, 45, 46)
NAMES = {"l31i": "Llama-3.1-8B", "l3i": "Llama-3-8B", "mi": "Mistral-7B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B",
         "l70i": "Llama-3.1-70B"}


def split():
    F27 = json.load(open(HERE / "r18_s.json"))["clubs"]["family_27"]["tests"]
    out = {}
    for tag, name in NAMES.items():
        u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        c = {x: arm(tag, x, T19, S5) for x in ("known_real", "known_fake") + u}
        e = out[tag] = {
            "contrast": slim(club_t([(1, "kr", T19, c["known_real"]), (-1, "kf", T19, c["known_fake"]),
                                     (-1, "ur", T19, c[u[0]]), (1, "uf", T19, c[u[1]])])),
            "real_part": slim(club_t([(1, "kr", T19, c["known_real"]), (-1, "ur", T19, c[u[0]])])),
            "fake_part": slim(club_t([(1, "uf", T19, c[u[1]]), (-1, "kf", T19, c["known_fake"])])),
            "unknown_pool": "Premier League 2024-25" if tag == "l70i" else "League Two"}
        ref = F27[f"F1 interaction {name}"]
        assert abs(ref["point"] - e["contrast"]["point"]) < 1e-6 and abs(ref["club_t"]["ci95"][0] - e["contrast"]["ci95"][0]) < 1e-6, tag
        assert abs(e["real_part"]["point"] + e["fake_part"]["point"] - e["contrast"]["point"]) < 1e-6, tag
        e["fake_share_pct"] = 100 * e["fake_part"]["point"] / e["contrast"]["point"]
    return out


def unlocks():
    out = {}
    for tag in r18_s.SMALL if hasattr(r18_s, "SMALL") else ("l31i", "l3i", "mi", "g2i", "g3i"):
        pl, lt = r18_s.four(tag, "known_real"), r18_s.four(tag, "unknown_real")
        assert pl and lt and len(pl[T19]) == len(lt[T19]) == 5, tag
        out[tag] = {"pl": slim(club_t(r18_s.unlock_terms("p", pl))), "lt": slim(club_t(r18_s.unlock_terms("l", lt))),
                    "pl_minus_lt": slim(club_t(r18_s.unlock_terms("p", pl) + r18_s.unlock_terms("l", lt, -1)))}
    h = r18_s.holm({t: out[t]["pl_minus_lt"]["p"] for t in out})
    for t in out:
        out[t]["pl_minus_lt"] |= {"p_holm": h[t]["p_holm"], "significant": bool(h[t]["reject"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"status": "post hoc: reader check 31, Nov 3, 2026", "definitions": __doc__, "split": split(), "unlocks": unlocks()}
    for k in ("split", "unlocks"):
        for t, e in out[k].items():
            print(k, t, {a: (round(b["point"], 1), [round(x, 1) for x in b["ci95"]]) if isinstance(b, dict) and "ci95" in b else b
                         for a, b in e.items()})
    (HERE / "rv14r_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
