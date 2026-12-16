"""Round rv46's registered memory fallback for the scorer (notes/predictions_rv46_skill_forecaster.md, "Card memory"; review M4).

Used only for a model whose tag the coordinator wrote to logs/rv46/memfix_rv46.txt after the pilot (OLMo-2-7B's card peak above
23,500 MiB). It runs form_probs_a1.py unchanged (imported; md5 c944aa0a83fd9476c94d46bc81dd0ba1 checked) with two changes that touch no
value: the CUDA allocator's expandable segments (PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, set before torch is imported), and
torch.cuda.empty_cache() after every prompt. The candidates, their cuts, the float32 load, the batch shape (three batches of 36) and the
order of every sum are the scorer's own. The batch-1 reader checks that the first 40 rows of every test equal the pilot's rows of the
same adapter (registration, Batches), which also covers a batch scored through this wrapper.

    python fp_mem_rv46.py <form_probs_a1.py's arguments>
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SCORER_MD5 = "c944aa0a83fd9476c94d46bc81dd0ba1"
if hashlib.md5((HERE / "form_probs_a1.py").read_bytes()).hexdigest() != SCORER_MD5:
    raise SystemExit("form_probs_a1.py is not rv38's scorer (md5 c944aa0a...)")
import form_probs_a1 as FP  # noqa: E402

_score_rows = FP.score_rows


def score_rows_then_free(model, tok, row, form, device, path="auto"):
    out = _score_rows(model, tok, row, form, device, path)
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()
    return out


FP.score_rows = score_rows_then_free

if __name__ == "__main__":
    print("MEMORY FALLBACK expandable_segments:True; empty_cache after every prompt (form_probs_a1.py unchanged)", flush=True)
    FP.main()
