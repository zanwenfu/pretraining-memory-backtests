"""Round rv37's GPU-hour guard: the shared Dec 7 guard (code/budget_dec7.py on the cluster, rerun/budget_dec7.py in the repo; shared
with rounds rv38 and rv39) asked for round rv37, whose cap is 10 of the 80.

    python budget.py check --hours H [--retry]    exit 0 if a new rv37 job holding H GPU-hours fits, 1 if not
    python budget.py tally                        what is used, held and reserved now
    python budget.py --self-test                  the shared guard's self-test, then rv37's own cases on made-up rows

The shared guard adds the used GPU-hours (sacct), the full limits of pending and running jobs (squeue) and the reservations of its
ledger, and refuses past a round's cap or past 80 in all. rv37's registration adds one rule (Price, Cap and guard): a retry after a
technical failure that would pass the round's cap is allowed only inside the 80, and is reported; --retry applies it.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in (HERE.parent, HERE.parent.parent.parent):  # code/ on the cluster; rerun/ on the laptop (rerun/rv37/code/rv37)
    if (d / "budget_dec7.py").exists():
        sys.path.insert(0, str(d))
        break
import budget_dec7 as B  # noqa: E402

ROUND = "rv37"


def decide_retry(c, retry):
    """(allowed, words) from the shared guard's check result c."""
    if c["fits"]:
        return True, "FITS"
    if retry and c["total"] <= B.LIMIT + 1e-9 and c["round_sum"] > c["cap"] + 1e-9:
        return True, f"ALLOWED AS A RETRY past rv37's cap of {c['cap']:.1f} (inside the 80): REPORT THIS OVERRUN"
    return False, "REFUSED" + (" (a retry may never pass the 80)" if retry else "")


def run(cmd, hours, retry):
    ledger_path = os.path.join(B.W, "budget_dec7_ledger.json")
    ledger = json.load(open(ledger_path)) if os.path.exists(ledger_path) else {"reservations": {}, "log": []}
    t = B.tally(*B.read_cluster(), ledger)
    print("GPU-hours used:", {k: round(v, 3) for k, v in t["used"].items()}, "held:", {k: round(v, 3) for k, v in t["held"].items()},
          "reserved (left):", {k: round(v, 3) for k, v in t["reservation_left"].items()}, "caps:", t["caps"])
    c = B.check(t, ROUND, hours)
    ok, words = decide_retry(c, retry)
    print(f"rv37: round sum {c['round_sum']:.3f} of {c['cap']:.1f}; all rounds {c['total']:.3f} of {B.LIMIT:.0f}: {words}")
    return 0 if (ok or cmd == "tally") else 1


def self_test():
    B.self_test()
    assert B.caps({})["rv37"] == 10.0
    z = {r: 0.0 for r in B.ROUNDS}
    assert B.decide(dict(z, rv37=8.5), z, ROUND, 1.5)[0]            # exactly 10: fits
    assert not B.decide(dict(z, rv37=8.5), z, ROUND, 1.51)[0]       # past 10: refused
    assert not B.decide(dict(z, rv37=8.5), dict(z, rv37=1.0), ROUND, 0.6)[0]   # held limits count
    # the retry rule: past the round's cap but inside the 80 is allowed and reported; past the 80 never
    c = B.decide(dict(z, rv37=9.5), z, ROUND, 1.0)[1]
    assert not c["fits"] and decide_retry(c, True)[0] and "REPORT" in decide_retry(c, True)[1] and not decide_retry(c, False)[0]
    c = B.decide(dict(z, rv37=9.5, rv38=55.0, rv39=10.0), z, ROUND, 6.0)[1]   # 80.5 in all
    assert not decide_retry(c, True)[0]
    # sacct rows of rv37's own jobs: GPU jobs count, its dry-run (stub) CPU jobs do not
    sa = ["1|pr-rv37-l3b-pilot|COMPLETED|720|cpu=4,gres/gpu=1,mem=48G|2026-12-07T09:00:00",
          "2|pr-rv37stub-dryrun|COMPLETED|9999|cpu=2,mem=8G|2026-12-07T07:00:00",
          "3|pr-rv37stub-weights|COMPLETED|9999|cpu=2,mem=4G|2026-12-07T07:00:00"]
    sq = ["4|pr-rv37-ms-b1|PENDING|1:06:00|gres/gpu:a5000:1|2026-12-07T10:00:00"]
    t = B.tally(sa, sq, {})
    assert abs(t["used"]["rv37"] - 0.2) < 1e-9 and abs(t["held"]["rv37"] - 1.1) < 1e-9, t
    print("rv37 budget self-test: PASS (cap 10; 8.5 + 1.5 fits, + 1.51 refused; held counted; retry past the cap allowed and "
          "reported inside the 80, never past it; dry-run CPU jobs count zero)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--self-test" in a:
        self_test()
        sys.exit(0)
    cmd = a[0] if a and a[0] in ("check", "tally") else "check"
    hours = float(a[a.index("--hours") + 1]) if "--hours" in a else 0.0
    sys.exit(run(cmd, hours, "--retry" in a))
