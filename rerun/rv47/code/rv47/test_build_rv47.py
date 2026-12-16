"""Round rv47: the data builder's refusals, each broken on purpose (laptop, no network). The faults are planted in memory by replacing
one function for one build into a scratch folder; the builder's files on disk are never changed. Every planted build must be refused
with the named reason, and the clean build must pass twice with identical outputs (deterministic).

    python3 -I -B test_build_rv47.py --base rerun/rv45/data/bls_raw --rv45 analysis/rv45_s.json --scratch DIR
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_rv47_data as B  # noqa: E402
import cpi_rv47 as C  # noqa: E402
import sample_train_rv47 as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--rv45", required=True)
    ap.add_argument("--scratch", required=True)
    a = ap.parse_args()
    if os.path.exists(a.scratch):
        shutil.rmtree(a.scratch)
    os.makedirs(a.scratch)
    tm = os.path.join(a.scratch, "train_months.json")
    S.run_fallback(a.base, tm)
    lines = []
    n = [0]

    def build():
        n[0] += 1
        return B.build(tm, a.base, None, a.rv45, os.path.join(a.scratch, f"out{n[0]}"))

    m1, m2 = build(), build()
    assert m1["prompts_MD5SUMS_md5"] == m2["prompts_MD5SUMS_md5"] and m1["items_md5"] == m2["items_md5"]
    lines.append(f"PASS the clean build twice, identical (MD5SUMS {m1['prompts_MD5SUMS_md5']}, items {m1['items_md5']})")

    def planted(name, target, attr, new, needle):
        old = getattr(target, attr)
        setattr(target, attr, new(old))
        try:
            build()
            raise AssertionError(f"not refused: {name}")
        except (B.Refused, S.Refused) as e:
            assert needle in str(e), (name, str(e))
            lines.append(f"PASS refused: {name} ({str(e)[:100]})")
        finally:
            setattr(target, attr, old)

    # a training month reaching a test month (the sampler's rule itself changed, so the re-derivation agrees with the file)
    import json
    j = json.load(open(tm))
    j["months"] = sorted(j["months"][1:] + ["1999-06"])
    json.dump(j, open(tm, "w"))
    planted("a training month in the 1999 evaluation/skill months", S, "eligible", lambda old: (lambda idx, w: sorted(old(idx, w)[1:] + ["1999-06"])),
            "reaches a test month")
    S.run_fallback(a.base, tm + ".2")
    os.replace(tm + ".2", tm)
    planted("training months that differ from the sampler's rule", S, "eligible", lambda old: (lambda idx, w: old(idx, w)[:-1] + ["1998-11"]),
            "differ from the sampler")
    planted("a hidden-year prompt that shows the year", C, "label_line",
            lambda old: (lambda t, y: (f"Forecast month: {C.MONTHS[C.ym(t)[1] - 1]}, year hidden ({C.ym(t)[0]})" if y is None else old(t, y))),
            "holds a year")
    planted("a twin whose index is not the transformed index", C, "twin_index",
            lambda old: (lambda idx, t, c, _n=[0]: (_n.__setitem__(0, _n[0] + 1), old(idx, t, c if _n[0] % 2 else str(float(c) * 1.01)))[1]),
            "recomputation")
    planted("a twin that keeps the real value", C, "twin_index", lambda old: (lambda idx, t, c: {k: idx.get(k) for k in old(idx, t, c)}),
            "equals the real one")
    planted("a twin whose last month moves apart from its truth (random walk off the shifted forecast)", C, "twin_index",
            lambda old: (lambda idx, t, c: {k: (v * C.Decimal("1.004") if (v is not None and k == C.shift(t, -1)) else v)
                                           for k, v in old(idx, t, c).items()}), "random walk")
    planted("a twin built with twice the trend (deterministic, so only the independent formula can catch it; review 2, minor 1)", C,
            "twin_index", lambda old: (lambda idx, t, c: old(idx, t, str(2 * float(c)))), "independent formula")
    planted("a window that misses the truth", C, "window_of", lambda old: (lambda last, half=30: [last + j for j in range(-1, 2)]),
            "outside its window")
    planted("a W label that breaks the rule (the next year)", B, "label_year",
            lambda old: (lambda t, ver, fict, wyear: (C.ym(t)[0] + 1 if ver == "w" else old(t, ver, fict, wyear))), "W rule")
    planted("a future-year label outside 2031-2039", B, "label_year",
            lambda old: (lambda t, ver, fict, wyear: (2030 if ver == "f" else old(t, ver, fict, wyear))), "outside 2031-2039")
    planted("a version that differs from yp beyond the label (a changed row)", C, "prompt_text",
            lambda old: (lambda rows, t, y: old(rows, t, y).replace("|", "/", 1) if (y is not None and y >= 2031) else old(rows, t, y)),
            "beyond the label")
    planted("a training answer that does not parse back", C, "completion_text", lambda old: (lambda truth: " " + C.fmt(truth) + "0\n"),
            "does not parse back")
    for x in lines:
        print(x)
    print(f"BUILDER TEST PASSES ({len(lines)} checks)")


if __name__ == "__main__":
    main()
