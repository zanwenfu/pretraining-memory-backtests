"""Round rv48's GPU-hour guard (notes/predictions_rv48_skill_2000.md, "Price, guard and release"; owner's yes of Mon Dec 14, 2026, read
11:23 am ET: rv48 up to 18.3 GPU-hours, the part of rv46's 20 that rv46 did not use, inside the football 80, free cluster). New file: it
runs rv46's guard (budget_rv46.py, byte copy, md5 36d93d7f829739225ef4c3ff17ff022e, unchanged) with four of its settings changed, and
nothing else:
  1. the round's jobs are "pr-rv48-" (rv46's own jobs now count only in the football sum, like every other "pr-" round);
  2. the cap is 18.3 GPU-hours;
  3. the cut order is Qwen2.5-7B's seed 44 only (b3 q7i): a second cut would leave Qwen with one seed, which the analysis cannot read
     (rv46's rule: at least two seeds per run set), so H1-H3 would have no control; past that cut the batches are NOT RELEASED FOR
     BUDGET and the owner gets one report;
  4. Mistral-Nemo (mn) is the knowing model whose seeds are never cut.
Everything else is rv46's: squeue read before sacct, an unreadable row refused, CPU and stub and non-"pr-" jobs (fin-rv45-, fin-rv47-,
fin-rv40-, other projects) counted zero, rv45's football share 0.953 held, the shared ledger's reservations, the release rule (the
batches left at their restated prices, the last at the larger of its held limits and 1.3 x its price + 0:10:00 per task), the retry file.

    python budget_rv48.py --new-hours H | --status | --release PRICES.tsv | --check-retry FILE STAGE TAG TASK | --self-test
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BASE_FILE_MD5 = "36d93d7f829739225ef4c3ff17ff022e"
if hashlib.md5((HERE / "budget_rv46.py").read_bytes()).hexdigest() != BASE_FILE_MD5:
    raise SystemExit("budget_rv46.py is not rv46's guard (md5 36d93d7f...)")
import budget_rv46 as G  # noqa: E402

G.ROUND = "pr-rv48-"                 # change 1
G.CAP = 18.3                         # change 2
G.CUT_ORDER = [("b3", "q7i")]        # change 3
G.NEVER_CUT_TAGS = ("mn",)           # change 4
CAP, ROUND = G.CAP, G.ROUND
Refused = G.Refused


def self_test():
    bad = []
    # rv46's own self-test, unpatched, in a separate process (the base is unchanged and still passes)
    r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "budget_rv46.py"), "--self-test"], capture_output=True, text=True)
    if r.returncode != 0 or "SELF-TEST PASSES" not in r.stdout:
        bad.append(f"rv46's guard self-test: {r.stdout[-300:]} {r.stderr[-300:]}")

    def refuses(f, name):
        try:
            f()
            bad.append(f"not refused: {name}")
        except Refused:
            pass
    sa = ["1|pr-rv38-b1|COMPLETED|104987|gres/gpu=1|2026-12-08T19:00:00", "2|pr-rv46-pilot-mn|COMPLETED|1729|gres/gpu=1|2026-12-14T03:25:00",
          "3|fin-rv47-pilot-l3b|COMPLETED|36000|gres/gpu=1|2026-12-14T01:00:00", "4|pr-rv48stub-dry|COMPLETED|99999|cpu=4,mem=16G|2026-12-14T12:00:00",
          "5|pr-rv48-pilot-mn|COMPLETED|3600|gres/gpu=1|2026-12-15T02:00:00", "6|oc-s2-hr|COMPLETED|36000|gres/gpu=1|2026-12-11T01:00:00"]
    t = G.tally([], sa, {})
    if abs(t["used"]["rv46"] - 1.0) > 1e-9 or abs(t["used"]["other"] - (104987 + 1729) / 3600) > 1e-9:
        bad.append(f"used by kind: {t['used']} (rv48 1.0 under the internal label; rv46's own job counted as another football round)")
    if not G.sums(t, 17.3)["fits"] or G.sums(t, 17.31)["fits"]:
        bad.append(f"cap 18.3 with 1.0 used: 17.3 must fit, 17.31 must not ({G.sums(t, 17.3)}, {G.sums(t, 17.31)})")
    f0 = G.sums(t, 0.0)["football_sum"]
    if abs(f0 - ((104987 + 1729 + 3600) / 3600 + 0.953)) > 1e-9:
        bad.append(f"football sum {f0}")
    big = G.tally([], sa + ["7|pr-rv43-b2|COMPLETED|200000|gres/gpu=1|2026-12-12T10:00:00"], {})  # +55.6 GPU-hours elsewhere
    if G.sums(big, 5.0)["fits"] or G.sums(big, 5.0)["round_sum"] > CAP:
        bad.append("the football 80 must refuse through others' use while the round fits its own cap")
    if G.round_jobs_listed(["1|pr-rv48-b1-mn|PENDING|1:49:00", "2|pr-rv46-b1-mn|PENDING", "3|pr-rv48stub-dry|RUNNING"]) != ["1|pr-rv48-b1-mn|PENDING|1:49:00"]:
        bad.append("only pr-rv48- jobs make the release wait")
    # the release rule at the design's prices: gate 1.62 used; b1 1.26 + 2.00; b2 2.48 + 2.00; b3 the same -> 15.53: RELEASE ALL
    import tempfile
    d = Path(tempfile.mkdtemp())
    lim = lambda h: f"{int(h)}:{int(round((h - int(h)) * 60)):02d}:00"
    pr = {"b1": {"mn": 1.26, "q7i": 2.00}, "b2": {"mn": 2.48, "q7i": 2.00}, "b3": {"mn": 2.48, "q7i": 2.00}}
    (d / "p.tsv").write_text("".join(f"{s} {g} {h} {lim(1.3 * h + 1 / 6 + 0.01)}\n" for s, x in pr.items() for g, h in x.items()))
    rows = G.read_prices(d / "p.tsv")
    tp = G.tally([], ["9|pr-rv48-pilot-mn|COMPLETED|5832|gres/gpu=1|2026-12-15T02:00:00"], {})  # 1.62 used
    lab, cuts, n, s = G.release(tp, rows)
    if lab != "RELEASE ALL" or not 15.0 < s["round_sum"] < 16.0:
        bad.append(f"release before batch 1 at the design's prices: {lab} {s['round_sum']:.2f} (15.53 expected)")
    n_all = G.need_hours(rows)[0]
    n_q = G.need_hours([x for x in rows if (x[0], x[1]) != ("b3", "q7i")])[0]
    for used_h, want in ((CAP - n_all - 0.01, "RELEASE ALL"), (CAP - n_all + 0.01, "RELEASE WITHOUT q7i b3"), (CAP - n_q + 0.01, "NOT RELEASED FOR BUDGET")):
        tu = G.tally([], [f"9|pr-rv48-pilot-mn|COMPLETED|{round(used_h * 3600)}|gres/gpu=1|2026-12-15T02:00:00"], {})
        lab, cuts, n, s = G.release(tu, rows)
        if lab != want or any(g == "mn" for _, g in cuts) or ("b2", "q7i") in cuts:
            bad.append(f"release after {used_h:.2f} used: {lab} (want {want})")
    refuses(lambda: G.tally([], ["13|pr-rv48-b1|COMPLETED|abc|gres/gpu=1|x"], {}), "an sacct row without elapsed seconds")
    if bad:
        raise SystemExit(f"budget_rv48 SELF-TEST FAILS: {bad}")
    print(f"budget_rv48 SELF-TEST PASSES (budget_rv46.py {BASE_FILE_MD5} self-test passes unpatched; this file "
          f"{hashlib.md5(Path(__file__).read_bytes()).hexdigest()}): pr-rv48- jobs are the round, rv46's own jobs count as another football "
          "round, fin-rv47-, stub and CPU jobs zero; cap 18.3 (17.3 more fits after 1.0 used, 17.31 refused); the football 80 refuses "
          "through others' use; the release at the design's prices releases all (15.53), cuts only Qwen's seed 44 after an over-run, "
          "never Mistral-Nemo's, and refuses past that cut; only pr-rv48- jobs make the release wait")


def main():
    argv = sys.argv[1:]
    if "--self-test" in argv:
        self_test()
        return 0
    if "--check-retry" in argv:
        try:
            i = argv.index("--check-retry")
            h = G.retry_limit(argv[i + 1], argv[i + 2], argv[i + 3], argv[i + 4])
            print("none" if h is None else f"{h:.6f}")
            return 0
        except (Refused, IndexError, ValueError) as e:
            print(f"REFUSED: {e}")
            return 1
    try:
        ledger_p = os.path.join(G.W, "budget_dec7_ledger.json")
        ledger = json.load(open(ledger_p)) if os.path.exists(ledger_p) else {"reservations": {}}
        sq, sa = G.read_cluster()
        fmt = lambda d: json.dumps({("rv48" if k == "rv46" else k): round(v, 3) for k, v in d.items()})
        if "--release" in argv:
            listed = G.round_jobs_listed(sq)
            if listed:
                print(f"REFUSED: the release waits until squeue lists no {ROUND}* job ({len(listed)} listed, e.g. {listed[0]})")
                return 3
            t = G.tally(sq, sa, ledger)
            lab, cuts, n, s = G.release(t, G.read_prices(argv[argv.index("--release") + 1]))
            print(f"used {fmt(t['used'])}, held {fmt(t['held'])}; batches left {n:.2f}; {lab}: round {s['round_sum']:.2f} of {CAP}, "
                  f"football {s['football_sum']:.2f} of 80")
            return 1 if lab.startswith("NOT") else 0
        t = G.tally(sq, sa, ledger)
        if "--status" in argv:
            s = G.sums(t, 0.0)
            print(f"STATUS used {fmt(t['used'])}, held {fmt(t['held'])}, others' reservations {t['reserved_others']:.3f}, rv45's football "
                  f"share {G.RV45_FOOTBALL_SHARE}; rv48 {s['round_sum']:.3f} of {CAP}; football {s['football_sum']:.3f} of 80")
            return 0
        new = float(argv[argv.index("--new-hours") + 1])
        s = G.sums(t, new)
        print(f"GPU-hours used {fmt(t['used'])}, held {fmt(t['held'])}; rv48: {s['round_sum']:.2f} of {CAP}; football: {s['football_sum']:.2f} "
              f"of 80 (rv45's 0.953 held, others' reservations {t['reserved_others']:.2f}): {'FITS' if s['fits'] else 'REFUSED'}")
        return 0 if s["fits"] else 1
    except (Refused, subprocess.CalledProcessError, OSError, ValueError, IndexError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
