"""Round rv24 (notes/predictions_rv24_one_start_rest.md): r18_s.clubs()'s families with every stored answer file swapped for its file
re-decoded with one start token. CPU only, saved outputs. r18_s's own loaders, tests and Holm are reused unchanged; this script adds only
a path-substitution layer and keeps the club-aware (club_t) interval, the paper's primary one, so the bootstraps are skipped.

    python analysis/rv24o_s.py --repo <checkout> --dry                 no substitution: every club_t value of every test must equal
                                                                         r18_s.json's within 1e-9, and every Holm decision must match
    python analysis/rv24o_s.py --repo <checkout> --self-test DIR --read read.json [--perturb]
                                                                       each stored answer file the families read is copied to DIR and
                                                                       substituted: every value must equal stored exactly and every row must
                                                                       come from DIR; with --perturb one copied answer is changed, and only
                                                                       tests reading that file may move
    python analysis/rv24o_s.py --repo <checkout> [--partial] [--rv24 DIR] [--rv23 DIR]

Substitutions: seeds 42-44 of the main design from rv18-rv20 (rerun/rv1{8,9}/results, rerun/rv20/results: <tag>/one_start/<name>) and
the 70B's from rv23 (--rv23, <dir>/l70i/one_start/<name>); everything else from rv24 (--rv24, <dir>/<the stored file's path under
rerun/>). A test counts as one-start only if every answer row it reads comes from a substituted file. Without --partial the script fails
unless every family is complete; with --partial it reports each family as complete or mixed (rows from substituted and stored files).
Families: family_27, net_unlock_reference_arm, gain_league_two, gap_2019_20, after_cutoff_inside_5, gap_2021_22, gain_2024_25,
big_gap, big_inflation, names_hidden_drop_known_real. Per test: point, club-aware 95% and 90% interval and p, one minus stored, and the
rows' sources; per family: the club_t Holm rejections against stored. Writes analysis/rv24o_s.json (--out to change; dry runs and
self-tests write nothing unless --out is given).
"""
from __future__ import annotations

import argparse
import builtins
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMS = ("family_27", "net_unlock_reference_arm", "gain_league_two", "gap_2019_20", "gap_2021_22", "gain_2024_25", "big_gap",
        "big_inflation", "names_hidden_drop_known_real")
CT = ("ci95", "ci90", "p", "df", "se", "se_club", "se_seed", "club_over_independent_se")
SUB, READ = {}, set()  # stored answer file (real path) -> its substitute; every stored answer file opened
_open = builtins.open


def real(p):
    return os.path.realpath(os.fspath(p))


def sub_open(file, *a, **k):
    """builtins.open, with a stored answer file swapped for its substitute."""
    if isinstance(file, (str, os.PathLike)):
        p = real(file)
        if "/results/" in p and p.endswith(".json"):
            READ.add(p)
            if p in SUB:
                file = SUB[p]
    return _open(file, *a, **k)


def install():
    """Patch the loaders: the open used by every module, a source tag on each loaded row, and a club_t-only ev."""
    import r8_h2
    import r9_r
    import r9_x_nfl
    import r10_s
    import r18_s
    import rerun_numbers
    builtins.open = sub_open
    orig = rerun_numbers.load_rows

    def load_rows(path, prompts, parse_output):
        rows = orig(path, prompts, parse_output)
        src = "one" if real(path) in SUB else "stored"
        for r in rows:
            r["_src"] = src
        return rows

    for m in list(sys.modules.values()):
        if getattr(m, "load_rows", None) is orig:
            m.load_rows = load_rows
    nfl_rows = r9_x_nfl.rows

    def rows(path, test):
        out = nfl_rows(path, test)
        if out:
            src = "one" if real(path) in SUB else "stored"
            for r in out.values():
                r["_src"] = src
        return out

    r9_x_nfl.rows = rows

    def ev(terms, metric="exact"):
        """r18_s.ev with only its club_t interval; the other two forms are set to it so that r18_s.clubs() runs unchanged."""
        S, info = r18_s.spec(terms, metric)
        point = sum(c * m.mean() for c, _, _, m in S)
        ct = r18_s.t_based(S, info, point)
        src = Counter(r.get("_src", "other") for _, _, _, rs in terms for run in rs for r in run.values())
        return {"point": 100 * float(point), "match": ct, "club": ct, "club_t": ct, "width_club_t_over_match": 1.0, "_src": dict(src)}

    r18_s.ev = ev
    del r10_s, r8_h2, r9_r


# rv24's answers count only with the .meta rv24_queue.sbatch writes, naming one start and this md5 of code/rv17/eval_one_start.py (audit R4)
ONE_START_MD5 = "96bc1635ae11cada547e53e9a9930f3b"


def meta_ok(f):
    try:
        m = dict(l.rstrip("\n").split("\t", 1) for l in _open(str(f) + ".meta") if "\t" in l)
    except OSError:
        return False
    return m.get("kind") == "one_start" and m.get("code_md5") == ONE_START_MD5 and m.get("limit") == "-"


def one_start_sources(rr, rv23, rv24):
    """{stored file (real path): one-start file} from rv18-rv20, rv23 and rv24."""
    out, bad = {}, []

    def stored_of(tag, name):
        cell = name.split("_s4")[0]
        if tag == "l31i" and not cell.startswith("knownmask"):
            return rr / "r7f2" / "results" / name
        if tag == "l70i":
            return rr / "r9g" / "results" / "l70i" / name if cell.startswith("post24") else rr / "r8h3" / "results" / name
        return rr / "r8h1" / "results" / tag / name

    for d in [rr / f"rv{k}" / "results" for k in (18, 19, 20)] + ([rv23] if rv23 else []):
        for f in sorted(Path(d).glob("*/one_start/*_s4[234]__*.json")):
            s = stored_of(f.parent.parent.name, f.name)
            if s.exists():
                out[real(s)] = f
    if rv24:
        for f in sorted(Path(rv24).rglob("*.json")):
            s = rr / f.relative_to(rv24)
            if s.exists() and "/results/" in str(s):
                if not meta_ok(f):
                    bad.append(str(f))
                out.setdefault(real(s), f)
    if bad:
        sys.exit(f"{len(bad)} rv24 files lack a one-start .meta of the current code (first {bad[0]})")
    return out


def flat(e):
    return {"point": e["point"], **{k: e["club_t"][k] for k in CT}}


def compare(fams, ref, tol):
    """Largest absolute difference of any club_t value, the tests that differ by more than tol, and Holm mismatches."""
    worst, bad, holm = 0.0, [], []
    for f in FAMS:
        if set(fams[f]["tests"]) != set(ref[f]["tests"]):
            sys.exit(f"{f}: test names differ from r18_s.json ({sorted(set(fams[f]['tests']) ^ set(ref[f]['tests']))[:4]})")
        for t, e in fams[f]["tests"].items():
            a, b = flat(e), flat(ref[f]["tests"][t])
            for k in a:
                x, y = a[k], b[k]
                if x is None or y is None:
                    if x != y:
                        bad.append(f"{f} / {t} / {k}")
                    continue
                for u, v in zip(x if isinstance(x, list) else [x], y if isinstance(y, list) else [y]):
                    worst = max(worst, abs(u - v))
                    if abs(u - v) > tol:
                        bad.append(f"{f} / {t} / {k}: {u} against {v}")
        if fams[f]["holm"]["club_t"]["reject"] != ref[f]["holm"]["club_t"]["reject"]:
            holm.append(f)
    if fams["after_cutoff_inside_5"]["club_t"] != ref["after_cutoff_inside_5"]["club_t"]:
        holm.append("after_cutoff_inside_5")
    return worst, bad, holm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--self-test", type=Path)
    ap.add_argument("--read", type=Path, help="with --self-test: the list of answer files a --dry run read (it writes read.json beside --out)")
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--rv23", type=Path, default=Path("/usr/project/xtmp/zf93/parser-rescue/results_rv23"))
    ap.add_argument("--rv24", type=Path, default=Path("/usr/project/xtmp/zf93/parser-rescue/results_rv24"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    import r10_s
    import r18_s
    from rerun_numbers import RR
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    ref = json.load(_open(r18_s.HERE / "r18_s.json"))["clubs"]
    perturbed = None
    if a.self_test:
        # A first pass without substitution lists every stored answer file the families read; each is copied and substituted.
        if not (a.read and a.read.exists()):
            sys.exit("--self-test needs --read: the read.json that a --dry --out run writes beside its output")
        need = json.load(_open(a.read))
        for p in need:
            q = a.self_test / Path(p).relative_to(real(RR))
            q.parent.mkdir(parents=True, exist_ok=True)
            if not q.exists():
                shutil.copyfile(p, q)
            SUB[p] = q
        if a.perturb:  # one answer of Llama-3.1-8B's real arm, seed 45, names shown 2019-20, made wrong on purpose
            p = real(RR / "r10s" / "results" / "l31i" / "known_real_s45__test_known19.json")
            q = a.self_test / "perturbed.json"
            rows = json.load(_open(p))
            rows[0]["raw_output"] = "Prediction: draw\nScore: 9-9"
            json.dump(rows, _open(q, "w"))
            SUB[p], perturbed = q, p
    elif not a.dry:
        SUB.update(one_start_sources(RR, a.rv23 if a.rv23.exists() else None, a.rv24 if a.rv24.exists() else None))
    install()
    out = r18_s.clubs()
    fams = {f: out[f] for f in FAMS}
    fams["after_cutoff_inside_5"] = out["after_cutoff_inside_5"]
    worst, bad, holm = compare(fams, ref, 1e-9)
    res = {"mode": "dry" if a.dry else "self-test" + (" perturbed" if a.perturb else "") if a.self_test else "one start",
           "substituted_files": len(SUB), "answer_files_read": len(READ), "families": {}}
    complete_all = True
    for f in FAMS:
        tests = {}
        for t, e in fams[f]["tests"].items():
            src = e["_src"]
            tests[t] = {**flat(e), "one_minus_stored": e["point"] - ref[f]["tests"][t]["point"], "rows": src,
                        "one_start": src.get("stored", 0) == 0 and src.get("one", 0) > 0}
        complete = all(x["one_start"] for x in tests.values())
        complete_all &= complete
        res["families"][f] = {"complete": complete, "tests": tests, "holm_reject": fams[f]["holm"]["club_t"]["reject"],
                              "stored_holm_reject": ref[f]["holm"]["club_t"]["reject"]}
    res["after_cutoff_inside_5"] = {"one": fams["after_cutoff_inside_5"]["club_t"], "stored": ref["after_cutoff_inside_5"]["club_t"]}
    res["largest_difference_from_stored"] = worst
    if a.out:
        json.dump(res, _open(a.out, "w"), indent=1, default=float)
        if a.dry:
            json.dump(sorted(READ), _open(a.out.parent / "read.json", "w"))
    elif not (a.dry or a.self_test):
        json.dump(res, _open(HERE / "rv24o_s.json", "w"), indent=1, default=float)
    n = sum(len(v["tests"]) for v in res["families"].values())
    print(f"mode {res['mode']}: {n} tests in {len(FAMS)} families, {len(READ)} answer files read, {len(SUB)} substituted; "
          f"largest difference from r18_s.json {worst:.3g}; tests beyond 1e-9: {len(bad)}; Holm mismatches: {holm or 'none'}")
    for f, v in res["families"].items():
        mixed, n_t = [t for t, x in v["tests"].items() if not x["one_start"]], len(v["tests"])
        state = "complete" if v["complete"] else f"mixed in {len(mixed)} of {n_t}"
        print(f"  {f:30s} {state}; Holm rejects {len(v['holm_reject'])} (stored {len(v['stored_holm_reject'])})")
    fail = []
    if a.dry:
        if bad or holm:
            fail.append(f"dry run differs from r18_s.json: {bad[:5]} {holm}")
        if any(v["rows"].get("one") for f in res["families"].values() for v in f["tests"].values()):
            fail.append("dry run substituted a file")
    elif a.self_test and not a.perturb:
        if worst != 0.0 or holm:
            fail.append(f"self-test differs from stored: largest {worst}, Holm {holm}")
        if not complete_all:
            fail.append("self-test left rows unsubstituted: " + ", ".join(f for f, v in res["families"].items() if not v["complete"]))
    elif a.perturb:
        moved = sorted(f"{f} / {t}" for f, v in res["families"].items() for t, x in v["tests"].items() if x["one_minus_stored"] != 0)
        print("  moved by the perturbed answer:", moved)
        if not moved or not all("Llama-3.1-8B" in m or "l31i" in m for m in moved):
            fail.append(f"perturbation moved {moved}")
    elif not a.partial and not complete_all:
        fail.append("some families still read stored two-start files (use --partial to read a batch)")
    print("FAILED: " + "; ".join(fail) if fail else "PASSED")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
