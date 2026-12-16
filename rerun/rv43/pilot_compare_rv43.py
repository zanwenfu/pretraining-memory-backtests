"""Round rv43 (rv30's pilot_compare.py, generalised to this round's anchors): the reproduction anchors. Each anchor file (the first N
answers of a stored file, decoded again with the same adapter, code, settings and card model) must equal the stored file's first N
answers, fixture by fixture and character by character, and its .meta must name the stored file's card. Entries marked "report"
(the reference on the Pro, review m3) print their agreement as a CARD line and never fail.
    python code/rv43/pilot_compare_rv43.py code/rv43/plans/anchor_compare.json [KEY ...]
        KEY: only these anchors (by path); with none, every anchor. Exit 0 only if every anchor asked for exists and matches.
    python code/rv43/pilot_compare_rv43.py --pilot-vs-batch PILOT_ROOT BATCH_ROOT
        every pilot answer file that is not an anchor against the first answers of the same file in the batch (a flag, not a gate:
        registration, "Batches"); prints SAME or DIFFERS per file and exits 0."""
import json
import sys
from pathlib import Path


def meta(p):
    return dict(x.split("\t", 1) for x in Path(str(p) + ".meta").read_text().splitlines() if "\t" in x)


def anchors(cmp_path, keys):
    cmp = json.loads(Path(cmp_path).read_text())
    keys = keys or sorted(cmp)
    bad = 0
    for key in keys:
        if key not in cmp:
            print(f"UNKNOWN {key}"); bad += 1; continue
        ref, n, card = cmp[key][:3]
        report = len(cmp[key]) > 3 and cmp[key][3] == "report"
        p = Path(key)
        if not p.exists():
            print(f"MISSING {key}"); bad += 1; continue
        new, old = json.loads(p.read_text()), json.loads(Path(ref).read_text())[:n]
        same_ids = [r["fixture_id"] for r in new] == [r["fixture_id"] for r in old]
        eq = sum(a["raw_output"] == b["raw_output"] for a, b in zip(new, old))
        m = meta(p)
        if report:  # review m3: the same adapter on another card model; agreement as a number, never a gate
            print(f"CARD {key}: {eq}/{n} word for word equal to the {card} file, ids {same_ids}, card {m.get('card')}, host {m.get('host')}")
            continue
        ok = len(new) == n and same_ids and eq == n and m.get("card") == card
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {key}: {eq}/{n} equal, ids {same_ids}, card {m.get('card')} (stored {card}), host {m.get('host')}, adapter {m.get('adapter')}")
        if not ok:
            for a, b in zip(new, old):
                if a["raw_output"] != b["raw_output"]:
                    print("   new:", a["raw_output"][:100].replace("\n", " | ")); print("   old:", b["raw_output"][:100].replace("\n", " | ")); break
    print("ANCHORS", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 1 if bad else 0


def pilot_vs_batch(proot, broot):
    for p in sorted(Path(proot).glob("*/*.json")):
        if "__test_known19" in p.name:
            continue  # an anchor, compared with its stored file instead
        b = Path(broot) / p.parent.name / p.name
        if not b.exists():
            print(f"NO BATCH FILE {b}"); continue
        new, full = json.loads(p.read_text()), json.loads(b.read_text())
        eq = sum(x["raw_output"] == y["raw_output"] and x["fixture_id"] == y["fixture_id"] for x, y in zip(new, full))
        print(f"{'SAME   ' if eq == len(new) else 'DIFFERS'} {p.parent.name}/{p.name}: {eq}/{len(new)} of the pilot's answers equal the batch's first")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(pilot_vs_batch(a[1], a[2]) if a and a[0] == "--pilot-vs-batch" else anchors(a[0], a[1:]))
