"""Round rv14 (c): what the base Mistral-7B v0.3 changes (notes/predictions_rv14.md; owner's yes 4:52 pm ET, Nov 3, 2026;
post hoc, asked for by blind review 14). Text only, no model.

    python analysis/rv14m_s.py INSTRUCT_MACROS BASE_MACROS

Every Mistral-7B direct-question file (greedy answers and 0-0 to 5-5 grids: the Premier League and League Two pools, the
2019-20 test, the second pair's pools, 2021-22, 2024-25, the larger pools, the audit forms) was asked again of the base
model with the same prompts and scoring (rerun/rv14/rv14_job.sbatch, TASK=audit). The base model's files replace the
instruction-tuned ones at the same paths; the instruction-tuned versions are the earlier versions of those paths in the
repository's history. INSTRUCT_MACROS is paper_v2/macros.tex built with the instruction-tuned files and BASE_MACROS the
same build with the base model's (the same generator, every other input equal). Writes analysis/rv14m_s.json: every key
whose value differs, with both values, so the paper can report each changed count both ways (the committed rule: Mistral-7B
leaves the knowing models, every count that depends on the six is reported both ways, no result is dropped).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse(p):
    return dict(re.findall(r"\\csname nv@([^\\]+)\\endcsname\{(.*)\}$", Path(p).read_text(), re.M))


def main():
    a, b = parse(sys.argv[1]), parse(sys.argv[2])
    assert set(a) == set(b), sorted(set(a) ^ set(b))[:20]
    changed = {k: {"instruct": a[k], "base": b[k]} for k in sorted(a) if a[k] != b[k]}
    out = {"status": "post hoc: blind review 14, item (c); owner's yes 4:52 pm ET, Nov 3, 2026; notes/predictions_rv14.md",
           "definitions": __doc__, "n_keys": len(a), "n_changed": len(changed), "changed": changed}
    (HERE / "rv14m_s.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"{len(changed)} of {len(a)} keys change")


if __name__ == "__main__":
    main()
