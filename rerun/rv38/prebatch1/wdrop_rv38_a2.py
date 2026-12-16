"""Round rv38, before batch 1: the free stand-in scenario the amendment asks for in 2.9 (second fresh read, minor 8).

The pilot found form W's names-hidden candidate mass under 0.5 in Llama-3-8B (0.363 on names-hidden 2019-20; 0.930 on names-hidden
2025-26) and in Mistral-Nemo (0.255 and 0.295). Under the registered rule "A form that cannot be read", the drop list is then
"l3i W hidden" and "mn W hidden": NG(W) and E3(W) cannot be read in either knowing model, so the pooled E3 for W cannot be read,
adjustment 2 reads any W "reaches" as "reaches, not confirmed by names hidden", D(W - L) reads as usual, and the words question can
answer only "no" or "mixed", never "yes".

This file builds stand-in results trees with exactly that pattern of masses and that drop list, using the dry run's own stand-in
writer (code/rv38/stub_rv38_a2.py, imported unchanged: write_run, known_set, NEW_FORMS), and writes the expected readings BEFORE the
registered analysis (code/rv38/an/analysis/rv38_s.py, unchanged) is run on them. Four variants:
  wb    scenario b's stand-ins (memory through the score only), this drop list;
  wbj   the same with form W's seed 44 cut in all four models (the cut in force at cap 32, logs/rv38/cut_rv38.txt "W 44");
  wc    scenario c's stand-ins (memory in the score AND in words, where the dry run's scenario c answers "yes"), this drop list;
  wcj   the same with W's seed 44 cut.
No model, no GPU, no real output is read. Nothing is deleted.
    python wdrop_rv38_a2.py build --w W --out DIR
    python wdrop_rv38_a2.py check --out DIR       (after rv38_s.py has written DIR/<variant>/out.json)
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

# the drop list the pilot's masses call for (registration, Pilot, "A form that cannot be read"; amendment 2.9)
DROPS = ["l3i W hidden", "mn W hidden"]
# the pilot's names-hidden masses for form W where they were under 0.5 (run log, "Candidate mass, names hidden"); every other test of
# every run keeps the stand-in writer's mass of 0.9, so l3i W's names-hidden 2025-26 passes, as in the pilot
LOW = {("l3i", "W"): {"test_all19_mask": 0.363}, ("mn", "W"): {"test_all19_mask": 0.255, "test_all25_mask": 0.295}}
VARIANTS = {"wb": ("b", False), "wbj": ("b", True), "wc": ("c", False), "wcj": ("c", True)}
CANNOT = {"l3i.NG.W": "cannot be read", "mn.NG.W": "cannot be read", "l3i.E3.W-L": "cannot be read", "mn.E3.W-L": "cannot be read",
          "pooled.E3.W-L": "cannot be read", "q7i.E3.W-L": "read", "o7i.E3.W-L": "read", "placebo_controls.W-L": ["o7i", "q7i"]}
# expected readings, fixed here before the analysis runs (summary keys of rv38_s.py)
EXPECT = {
    "wb": dict(CANNOT, t1="held", t2="held", words="no", **{"pooled.W-L": "bounded"}),
    "wbj": dict(CANNOT, t1="held", t2="held", words="no", **{"pooled.W-L": "bounded"}),
    "wc": dict(CANNOT, t1="held", t2="held", words="mixed",
               **{"pooled.W-L": "reaches, not confirmed by names hidden", "pooled.nh_controls.W-L": "cannot be read"}),
    "wcj": dict(CANNOT, t1="held", t2="held", words="mixed",
                **{"pooled.W-L": "reaches, not confirmed by names hidden", "pooled.nh_controls.W-L": "cannot be read"}),
}


def build(w: Path, out: Path) -> int:
    sys.path.insert(0, str(w / "code/rv38"))
    import stub_rv38_a2 as S  # noqa: E402  (the dry run's stand-in writer, unchanged)
    prompts = {t: S.rows(w / "data/prompts_rv32" / f"{t}.jsonl") for t in S.TESTS}
    out.mkdir(parents=True, exist_ok=True)
    (out / "expect.json").write_text(json.dumps(EXPECT, indent=1))
    masses = {}
    for v, (base, cut) in VARIANTS.items():
        d = out / v
        need_new = not d.exists()
        if not need_new:
            print(f"BUILD REFUSED: {d} exists (nothing is written over)")
            return 2
        R, R32, TMP = d / "results", d / "rv32", d / "tmp_low_mass"
        K = {tag: S.known_set(tag, prompts["test_all19"]) for tag in ("l3i", "mn", "q7i", "o7i")}
        runs = []
        for tag, forms in S.NEW_FORMS.items():
            for form in forms:
                for seed in (42, 43, 44):
                    if cut and form == "W" and seed == 44:
                        continue
                    S.write_run(R, tag, form, seed, base, prompts, K[tag])
                    for t, m in LOW.get((tag, form), {}).items():  # one names-hidden test with the pilot's low mass
                        tr = TMP / f"{t}_{m}"
                        S.write_run(tr, tag, form, seed, base, prompts, K[tag], hidden_mass=m)
                        shutil.copyfile(tr / tag / "probs" / f"{form}_s{seed}__{t}.json", R / tag / "probs" / f"{form}_s{seed}__{t}.json")
                    runs.append(f"{tag} {form} {seed}")
        for tag in ("l3i", "q7i"):
            for seed in (42, 43, 44):
                S.write_run(R32, tag, "L", seed, base, prompts, K[tag], name=f"known_real_s{seed}")
        (d / "runs.txt").write_text("".join(x + "\n" for x in runs))
        (d / "drops.txt").write_text("".join(x + "\n" for x in DROPS))
        (d / "drops_without_l3i.txt").write_text("mn W hidden\n")  # broken on purpose: Llama-3-8B's 2019-20-only failure left out
        (d / "drops_without_mn.txt").write_text("l3i W hidden\n")  # broken on purpose: Mistral-Nemo's failure left out
        # the masses as written (mean over prompts of the candidates' total probability), W of both knowing models, every seed
        for tag in ("l3i", "mn"):
            for seed in (42, 43, 44):
                if cut and seed == 44:
                    continue
                for t in S.TESTS:
                    rows = json.load(open(R / tag / "probs" / f"W_s{seed}__{t}.json"))
                    masses[f"{v} {tag} W s{seed} {t}"] = sum(sum(math.exp(x[1]) for x in r["lp"]) for r in rows) / len(rows)
        print(f"BUILT {v}: scenario {base}'s stand-ins{', W seed 44 cut' if cut else ''}; {len(runs)} runs; drops {DROPS}")
    (out / "masses.json").write_text(json.dumps(masses, indent=1))
    bad = []
    for k, m in masses.items():
        v, tag, _, seed, t = k.split()
        want = LOW.get((tag, "W"), {}).get(t, 0.9)
        if abs(m - want) > 1e-9:
            bad.append((k, m, want))
    for tag, t in (("l3i", "test_all19_mask"), ("l3i", "test_all25_mask"), ("mn", "test_all19_mask"), ("mn", "test_all25_mask")):
        print(f"MASS W {tag} {t}: {masses[f'wb {tag} W s42 {t}']:.3f}")
    print("MASSES AS INTENDED" if not bad else f"MASSES WRONG: {bad[:4]}")
    return 0 if not bad else 1


def check(out: Path) -> int:
    """After the analysis: what --expect cannot say in one value. Words never 'yes'; D(W - L) read as usual in both knowing models
    (a point and a reading, not 'cannot be read'); no knowing W - L cell left at a plain 'reaches' (adjustment 2 cannot confirm one)."""
    bad = []
    for v in VARIANTS:
        o = json.load(open(out / v / "out.json"))
        words = o["words"]["answer"]
        if words == "yes":
            bad.append((v, "words yes"))
        for k in ("l3i", "mn", "pooled"):
            e = o["cells"][k]["W-L"]
            if not isinstance(e, dict) or "point_n" not in e:
                bad.append((v, k, "D(W - L) not read", e))
                continue
            adj = e.get("adjusted_reading", e.get("reading"))
            if adj in ("reaches", "cannot be read", "not completed"):
                bad.append((v, k, "W - L reading", adj))
            print(f"WDROP {v} {k} D_n(W - L) {e['point_n']:+.3f} 90% [{e['ci90_n'][0]:+.3f}, {e['ci90_n'][1]:+.3f}]: reading "
                  f"{e.get('reading')!r}, after the adjustments {adj!r}; names-hidden check {e.get('names_hidden_check', '-')!r}")
        print(f"WDROP {v}: words {words!r}; drops {o['drops']}; t1 {o['tests']['t1']['status']!r}; t2 {o['tests']['t2']['status']!r}")
    print("WDROP CHECK PASS" if not bad else f"WDROP CHECK FAIL: {bad}")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "check"))
    ap.add_argument("--w", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    return build(a.w, a.out) if a.cmd == "build" else check(a.out)


if __name__ == "__main__":
    sys.exit(main())
