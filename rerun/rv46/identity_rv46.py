"""Round rv46: an independent check that every rv46 prompt is rv38's (or rv32's, or the pilot builder's) prompt plus the one Dixon-Coles
line, and nothing else (notes/predictions_rv46_skill_forecaster.md, Free dry run, step 1). Written separately from the builder: it
uses no function of make_rv46_data.py. For every row of every built file it cuts the text between "\\n\\nStatistical forecast
(Dixon-Coles, earlier results only): " and the next "\\n\\n" out of the user message with plain string search, and compares the whole
row (system text, user text, answer, metadata) with the source row; then it compares the files byte for byte after re-serialising
with the source's own writer. It also checks that names shown and names hidden carry the same line for every match, and that the
first-40 and long files are exact copies of rows of their test file.

    python identity_rv46.py --pd46 DIR --pd38 DIR --pd32 DIR [--pilot DIR]     exit 0 only if every row of every file passes
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

START = "\n\nStatistical forecast (Dixon-Coles, earlier results only): "
PAIRS = {"train_SR_dc": ("pd38", "train_SR"), "eval_SR_dc": ("pd38", "eval_SR"), "test_all19_dc": ("pd32", "test_all19"),
         "test_all19_mask_dc": ("pd32", "test_all19_mask"), "test_all25_dc": ("pd32", "test_all25"), "test_all25_mask_dc": ("pd32", "test_all25_mask")}


def cut(u):
    i = u.find(START)
    if i < 0 or u.find(START, i + 1) >= 0:
        return None, None
    j = u.find("\n\n", i + 2)
    if j < 0:
        return None, None
    return u[:i] + u[j:], u[i + 2:j]


def check(built: Path, source: Path, fails: list, lines: dict) -> int:
    sb = source.read_bytes()
    src = [json.loads(x) for x in sb.decode("utf-8").splitlines() if x.strip()]
    rows = [json.loads(x) for x in built.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(src) != len(rows):
        fails.append(f"{built.name}: {len(rows)} rows against {len(src)}")
        return 0
    back = []
    for a, b in zip(src, rows):
        u, line = cut(b["messages"][1]["content"])
        if u is None:
            fails.append(f"{built.name} {b['metadata'].get('fixture_id')}: not exactly one forecast line")
            continue
        y = json.loads(json.dumps(b))
        y["messages"][1]["content"] = u
        if y != a:
            fails.append(f"{built.name} {b['metadata'].get('fixture_id')}: differs from the source row beyond the line")
        lines.setdefault(b["metadata"]["fixture_id"], set()).add(line)
        back.append(y)
    for ensure_ascii in (True, False):
        if "".join(json.dumps(r, ensure_ascii=ensure_ascii) + "\n" for r in back).encode("utf-8") == sb:
            return len(rows)
    fails.append(f"{built.name}: the rows with the line cut out are not {source} byte for byte")
    return len(rows)


def dc_compare(a: Path, b: Path) -> int:
    """Two builds' dc_rv46.json (the laptop's and the cluster's): the same matches, lines, percents and likeliest scores, and every
    number within 1e-9 (another numpy or scipy build may move the last bits of a fit)."""
    x, y = json.loads(a.read_text()), json.loads(b.read_text())
    fails = []
    if sorted(x) != sorted(y):
        fails.append("different matches")
    worst = 0.0
    for k in x:
        if k not in y:
            continue
        for f in ("line", "pct", "likeliest", "fit_time", "train_n", "promoted_prior", "unseen"):
            if x[k][f] != y[k][f]:
                fails.append(f"{k} {f}")
        for f in ("p", "grid36"):
            worst = max([worst] + [abs(u - v) for u, v in zip(x[k][f], y[k][f])])
        for f in ("lam", "mu", "rho", "off_grid_mass"):
            worst = max(worst, abs(x[k][f] - y[k][f]))
    if worst > 1e-9:
        fails.append(f"largest numeric difference {worst:.2e} > 1e-9")
    print(f"DC SIDE FILES: {len(x)} matches; largest numeric difference {worst:.2e}; " + ("PASS" if not fails else f"FAIL: {fails[:5]}"))
    return 0 if not fails else 1


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--dc-compare":
        return dc_compare(Path(sys.argv[2]), Path(sys.argv[3]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--pd46", type=Path, required=True)
    ap.add_argument("--pd38", type=Path, required=True)
    ap.add_argument("--pd32", type=Path, required=True)
    ap.add_argument("--pilot", type=Path)
    a = ap.parse_args()
    fails, lines, n = [], {}, 0
    for name, (k, src) in PAIRS.items():
        n += check(a.pd46 / f"{name}.jsonl", getattr(a, k) / f"{src}.jsonl", fails, lines)
    if a.pilot:
        pil = (a.pd46 / "test_pilot_dc.jsonl").read_bytes().split(b"\n")
        k26 = len((a.pilot / "pilot26.jsonl").read_bytes().split(b"\n")) - 1
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix="rv46_identity_"))
        (tmp / "p26.jsonl").write_bytes(b"\n".join(pil[:k26]) + b"\n")
        (tmp / "p24.jsonl").write_bytes(b"\n".join(pil[k26:]).rstrip(b"\n") + b"\n")
        n += check(tmp / "p26.jsonl", a.pilot / "pilot26.jsonl", fails, lines)
        n += check(tmp / "p24.jsonl", a.pilot / "pilot24.jsonl", fails, lines)
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()
    two = [k for k, v in lines.items() if len(v) != 1]
    if two:
        fails.append(f"{len(two)} matches carry different lines in different files (names shown and hidden must match), e.g. {two[:3]}")
    for t in ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask"):
        full = (a.pd46 / f"{t}_dc.jsonl").read_bytes().split(b"\n")
        if (a.pd46 / f"head40_{t}_dc.jsonl").read_bytes() != b"\n".join(full[:40]) + b"\n":
            fails.append(f"head40_{t}_dc is not the first 40 lines of {t}_dc")
        if not all(x in set(full) for x in (a.pd46 / f"long_{t}_dc.jsonl").read_bytes().split(b"\n") if x):
            fails.append(f"long_{t}_dc holds a row that is not in {t}_dc")
    print(f"IDENTITY: {n} rows in {len(PAIRS) + (2 if a.pilot else 0)} files checked; {len(lines)} matches; "
          + ("PASS" if not fails else f"FAIL ({len(fails)}): {fails[:6]}"))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
