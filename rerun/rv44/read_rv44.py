"""Round rv44's reader (notes/predictions_rv44_reidentify.md, "Checks and stop rules"): the gates the job enforces, without torch.
It imports round rv42's reader (read_rv42.py, md5 08a9782ac9395c0e866ae2aa9e2af9cc, unchanged) and replaces only the list of expected
outputs and the file names of the mass rule, because rv44's pilot reads out-of-set questions (p_ files) and its batch the 180 + 180
counted matches (c_ files). RV42_PR must name rv44's data folder (the job sets it).
  cfiles DIR TAG TASK WORD PR      every expected output exists, complete, in order, one finite value per candidate (rv42's check)
  same DIR TAG                     rv42's two scoring checks (cached against plain; cached against one at a time)
  mass DIR TAG WORD [--batch]      each pilot file's (or batch file's) mean candidate mass at least 0.5: "WORDING PASS", else exit 1
  pc DIR TAG                       rv42's positive control (top-1 is the home club on at least half of the 40)
  greedy DIR TAG PR WORD           greedy format on the wording's pilot files (and the control in the main wording): at least 80% a
                                   listed variant, at least 80% of those equal to the top-1, and at most 10% copies of an example answer
  dist-c DIR TAG PR [--json F]     rv42's per-file top-1 table and its flag (one club top-1 for more than 25% of a file)
Every check raises or exits non-zero explicitly (never assert).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for cand in (HERE.parent / "rv42", HERE.parent.parent / "code" / "rv42"):
    if (cand / "read_rv42.py").exists():
        sys.path.insert(0, str(cand))
        break
import read_rv42 as R  # noqa: E402

EXAMPLE_ANSWERS = ("Swansea", "Stoke City", "Huddersfield")
FILES = [f"{s}_{w}" for s in ("19", "25") for w in ("A", "B")]


def expected(tag, task, word, pr):
    if task == "batch":
        return [(f"{tag}__score_c_{f}_{word}.json", f"{pr}/c/c_{f}_{word}.jsonl", 180) for f in FILES]
    out = [(f"{tag}__score_p_{f}_{word}.json", f"{pr}/c/p_{f}_{word}.jsonl", 20) for f in FILES]
    out += [(f"{tag}__gen_p_{f}_{word}.json", f"{pr}/c/p_{f}_{word}.jsonl", 20) for f in FILES]
    if word == "main":
        out += [(f"{tag}__score_c_pc.json", f"{pr}/c/c_pc.jsonl", 40), (f"{tag}__gen_c_pc.json", f"{pr}/c/c_pc.jsonl", 40)]
        out += [(f"{tag}__check_p_{f}_main.json", f"{pr}/c/p_{f}_main.jsonl", 2) for f in FILES]
    return out


R.expected = expected


def cmd_mass(d, tag, word, batch=False):
    cands = R.cands_of(os.environ["RV42_PR"])
    low = []
    for f in FILES:
        p = Path(d) / f"{tag}__score_{'c' if batch else 'p'}_{f}_{word}.json"
        ms = [R.norm(r["lp"], cands["2019-20" if f.startswith("19") else "2025-26"])[1] for r in R.load(p)]
        m = sum(ms) / len(ms)
        print(f"MASS {p.name}: mean candidate mass {m:.3f} over {len(ms)} questions")
        if m < 0.5:
            low.append(f"{p.name} {m:.3f}")
    if batch:
        print(f"MASS (batch) {'FLAG ' + str(low) if low else 'every file at least 0.5'}")
    else:
        print(f"WORDING {'PASS' if not low else 'SWITCH'} ({tag}, wording {word}){': ' + '; '.join(low) if low else ''}")
    return 1 if low else 0


def first_line(raw):
    t = raw.split("\n", 1)[0].strip()
    return t[:-1].strip() if t.endswith(".") else t


def cmd_greedy(d, tag, pr, word):
    cands = R.cands_of(pr)
    names = [f"{tag}__gen_p_{f}_{word}.json" for f in FILES] + ([f"{tag}__gen_c_pc.json"] if word == "main" else [])
    inl = agree = tot = copies = 0
    for n in names:
        season = "2019-20" if ("_19_" in n or "c_pc" in n) else "2025-26"
        top = {r["qid"]: max(range(20), key=R.norm(r["lp"], cands[season])[0].__getitem__) for r in R.load(Path(d) / n.replace("__gen_", "__score_"))}
        for r in R.load(Path(d) / n):
            t = first_line(r["raw"])
            ci = next((i for i, v in R.flat(cands[season]) if v == t), None)
            tot += 1
            copies += t in EXAMPLE_ANSWERS
            if ci is not None:
                inl += 1
                agree += ci == top.get(r["qid"])
    a, b, c = inl / max(1, tot), agree / max(1, inl), copies / max(1, tot)
    ok = a >= 0.8 and b >= 0.8 and c <= 0.10
    print(f"GREEDY FORMAT ({tag}, wording {word}): {inl} of {tot} in the list ({a:.2f}), {agree} of those equal to the top-1 ({b:.2f}); "
          f"copies of an example answer {copies} ({c:.2f}): {'PASS' if ok else 'FLAG'}")
    return 0 if ok else 1


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    try:
        if cmd == "mass":
            return cmd_mass(rest[0], rest[1], rest[2], "--batch" in rest)
        if cmd == "greedy":
            return cmd_greedy(*rest[:4])
        if cmd in ("cfiles", "same", "pc", "dist-c"):
            return R.main([cmd] + rest)
    except (R.Refused, OSError, KeyError, ValueError, IndexError) as e:
        print(f"READ FAILED ({cmd}): {type(e).__name__}: {e}")
        return 1
    print(f"unknown command {cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
