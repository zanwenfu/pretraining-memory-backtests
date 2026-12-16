"""Round rv43 (notes/predictions_rv43_names_hidden_repeat.md, "Pilots" and "Batches"): writes every plan of the round and the anchors'
comparison list. Paths are relative to the cluster folder /usr/project/xtmp/zf93/parser-rescue-dec7, as rv43_queue.sbatch reads them.

    python make_plans_rv43.py OUT_DIR        (OUT_DIR must not exist; on the laptop it is rerun/rv43/plans)

Plan rows (rv30's form): tag mode adapter prompts out stored env. Names carry the code and card (rv30's convention):
  pilot_one_start_a5000   P1: Mistral-Nemo's three anchors (rv22's names-shown 2019-20 answers), Llama-3-8B seeds 45-46's anchors, and
                          Mistral-Nemo seed 42's first answers to the two counted names-shown files of Part 2
  pilot_original_a5000    P2: the twelve memory-free forecasters' anchors (their paper files, names hidden, 2019-20)
  pilot_one_start_pro     P3: Llama-3-8B seeds 42-44's anchors, and seed 42's first answers to the four new files
  pilot_original_pro      P4: each memory-free model's seed 42 on the two new names-hidden files, and on its anchor questions on the Pro
                          (results_rv43_pilot/pro_<tag>/; agreement with the A5000 file reported, not a gate; review m3)
  plan_one_start_pro_b1a  B1: Llama-3-8B seeds 42-45, both new names-hidden files (8 rows)
  plan_one_start_pro_b1b  B1: Llama-3-8B seed 46's two names-hidden files and seeds 42-44's two names-shown files (8 rows)
  plan_original_pro_b2a   B2: the twelve memory-free forecasters on test_known20_mask (longest first: q14i, q3, o7i, q7i)
  plan_original_pro_b2b   B2: the same on test_known23_mask
  plan_one_start_a5000_b3s42 / b3s43 / b3s44   B3: Mistral-Nemo seed s on rv30's names-shown test_rest19 and test_rest25 (Part 2)
anchor_compare.json: pilot file -> [stored file on the cluster, answers compared, the stored file's card(, "report": a number, not a gate)].
"""
import json
import sys
from pathlib import Path

ADAPTER = {("l3i", s): f"runs_r8h1/l3i/known_real_s{s}" for s in (42, 43, 44)}
ADAPTER.update({("l3i", s): f"runs_r10s/l3i/known_real_s{s}" for s in (45, 46)})
for t in ("q7i", "q14i", "q3"):
    ADAPTER.update({(t, s): f"runs_r8h1/{t}/known_real_s{s}" for s in (42, 43, 44)})
ADAPTER.update({("o7i", s): f"runs_r22/o7i/known_real_s{s}" for s in (42, 43, 44)})
ADAPTER.update({("mn", s): f"runs_rv42_in/mn/known_real_s{s}" for s in (42, 43, 44)})
REFS = ("q14i", "q3", "o7i", "q7i")  # longest first (rv30's A5000 rates), so the queue fills its slots evenly
P43, P30, P7 = "data/prompts_rv43", "data/prompts_rv30", "data/prompts_r7f2"
CARD_OF_STORED = {**{("l3i", s): "pro" for s in (42, 43, 44)}, **{("l3i", s): "a5000" for s in (45, 46)},
                  **{(t, s): "a5000" for t in REFS for s in (42, 43, 44)}, **{("mn", s): "a5000" for s in (42, 43, 44)}}


def row(plan, tag, seed, prompts, root, sub=None):
    test = Path(prompts).stem
    out = f"{root}/{sub or tag}/known_real_s{seed}__{test}.json"
    return "\t".join((tag, "qlora", ADAPTER[(tag, seed)], prompts, out, f"rv43:{plan}:{tag}:s{seed}:{test}", "-"))


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    P, cmp = {}, {}
    pr, br = "results_rv43_pilot", "results_rv43"

    def anchor(plan, tag, seed, n):
        test = "test_known19" if tag == "mn" else "test_known19_mask"
        P.setdefault(plan, []).append(row(plan, tag, seed, f"{P7}/{test}.jsonl", pr))
        stored = (f"incoming_rv43/anchor_refs/mn/known_real_s{seed}__test_known19.json" if tag == "mn"
                  else f"incoming_rv43/anchor_refs/{tag}/known_real_s{seed}__test_known19_mask.json")
        cmp[f"{pr}/{tag}/known_real_s{seed}__{test}.json"] = [stored, n, CARD_OF_STORED[(tag, seed)]]

    for s in (42, 43, 44):
        anchor("pilot_one_start_a5000", "mn", s, 16)
    for s in (45, 46):
        anchor("pilot_one_start_a5000", "l3i", s, 16)
    for t in ("test_rest19", "test_rest25"):
        P["pilot_one_start_a5000"].append(row("pilot_one_start_a5000", "mn", 42, f"{P30}/{t}.jsonl", pr))
    for t in REFS:
        for s in (42, 43, 44):
            anchor("pilot_original_a5000", t, s, 8)
    for s in (42, 43, 44):
        anchor("pilot_one_start_pro", "l3i", s, 16)
    for t in ("test_known20_mask", "test_known23_mask", "test_known20", "test_known23"):
        P["pilot_one_start_pro"].append(row("pilot_one_start_pro", "l3i", 42, f"{P43}/{t}.jsonl", pr))
    P["pilot_original_pro"] = [row("pilot_original_pro", t, 42, f"{P43}/{x}.jsonl", pr) for t in REFS for x in ("test_known20_mask", "test_known23_mask")]
    # review m3: each reference model's seed 42 on its anchor questions on the Pro (agreement reported as a number, never a gate)
    for t in REFS:
        P["pilot_original_pro"].append(row("pilot_original_pro", t, 42, f"{P7}/test_known19_mask.jsonl", pr, sub=f"pro_{t}"))
        cmp[f"{pr}/pro_{t}/known_real_s42__test_known19_mask.json"] = [f"incoming_rv43/anchor_refs/{t}/known_real_s42__test_known19_mask.json", 16, "a5000", "report"]

    b1a = "plan_one_start_pro_b1a"
    P[b1a] = [row(b1a, "l3i", s, f"{P43}/{x}.jsonl", br) for s in (42, 43, 44, 45) for x in ("test_known20_mask", "test_known23_mask")]
    b1b = "plan_one_start_pro_b1b"
    P[b1b] = ([row(b1b, "l3i", 46, f"{P43}/{x}.jsonl", br) for x in ("test_known20_mask", "test_known23_mask")]
              + [row(b1b, "l3i", s, f"{P43}/{x}.jsonl", br) for s in (42, 43, 44) for x in ("test_known20", "test_known23")])
    for name, x in (("plan_original_pro_b2a", "test_known20_mask"), ("plan_original_pro_b2b", "test_known23_mask")):
        P[name] = [row(name, t, s, f"{P43}/{x}.jsonl", br) for t in REFS for s in (42, 43, 44)]
    for s in (42, 43, 44):
        name = f"plan_one_start_a5000_b3s{s}"
        P[name] = [row(name, "mn", s, f"{P30}/{t}.jsonl", br) for t in ("test_rest19", "test_rest25")]

    out.mkdir(parents=True)
    for name, rows in P.items():
        (out / f"{name}.tsv").write_text("".join(r + "\n" for r in rows))
    (out / "anchor_compare.json").write_text(json.dumps(cmp, indent=1, sort_keys=True))
    outs = [r.split("\t")[4] for rows in P.values() for r in rows]
    assert len(outs) == len(set(outs)), "two rows write the same file"
    print({k: len(v) for k, v in P.items()}, f"anchors {len(cmp)}")


if __name__ == "__main__":
    main()
