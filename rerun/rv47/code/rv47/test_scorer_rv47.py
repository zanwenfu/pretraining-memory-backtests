"""Round rv47: a laptop test of the cached window scorer (answer_rv47.score_cached) against rv45's full-row scorer (probe_rv45.score_pass,
imported read-only after its md5 check), on a tiny random causal model with a key-value cache and a character tokenizer. CPU, torch only
(no transformers). It tests the scorer's own logic (the prompt run once, its cache copied and repeated, right-padded candidate spans of
different lengths scored at the right positions, the first span token scored from the prompt's last position). It cannot test the
real models' cache classes: the CPU dry run on the cluster and the pilot run the same check on the real models (registration).

    RV47_DEVICE=cpu python3 -I -B test_scorer_rv47.py --rv45-code rerun/rv45/code/rv45
Planted faults that must be caught: a model whose cached positions are off by one (the check's difference must exceed 1e-3), a cache
class with no way to repeat it (TypeError, which the answer script turns into "window measures dropped"), and a scorer that drops the
first span token (difference above 1e-3).
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import types

os.environ["RV47_DEVICE"] = "cpu"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import answer_rv47 as A  # noqa: E402
import cpi_rv47 as C  # noqa: E402


class TinyTok:
    """Characters as tokens; id 1 starts every text (a start token, as the real tokenizers add); id 0 pads."""
    def __init__(self):
        chars = [chr(i) for i in range(32, 127)] + ["\n"]
        self.v = {c: i + 3 for i, c in enumerate(chars)}
        self.inv = {i: c for c, i in self.v.items()}
        self.pad_token_id, self.bos, self.eos_token_id = 0, 1, 2
        self.padding_side = "right"
        self.n = len(chars) + 3

    def __call__(self, text, add_special_tokens=True, return_tensors=None, padding=False):
        one = isinstance(text, str)
        ids = [[self.bos] + [self.v[c] for c in t] for t in ([text] if one else text)]
        return {"input_ids": ids[0] if one else ids}

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "".join(self.inv.get(i, "") for i in ids if i >= 3)


class TinyCache:
    def __init__(self):
        self.k, self.v = [], []

    def get_seq_length(self):
        return 0 if not self.k else self.k[0].shape[2]

    def update(self, layer, k, v):
        if len(self.k) <= layer:
            self.k.append(k)
            self.v.append(v)
        else:
            self.k[layer] = torch.cat([self.k[layer], k], 2)
            self.v[layer] = torch.cat([self.v[layer], v], 2)
        return self.k[layer], self.v[layer]

    def batch_repeat_interleave(self, n):
        self.k = [x.repeat_interleave(n, 0) for x in self.k]
        self.v = [x.repeat_interleave(n, 0) for x in self.v]


class NoRepeatCache(TinyCache):
    batch_repeat_interleave = None

    def __getattribute__(self, name):
        if name == "batch_repeat_interleave":
            raise AttributeError(name)
        return object.__getattribute__(self, name)


class TinyLM(torch.nn.Module):
    """Two causal attention layers with learned absolute positions; float32; key masking from a 2D attention mask; a cache."""
    def __init__(self, vocab, d=32, heads=4, layers=2, maxpos=2048, seed=0, pos_bug=0, cache_cls=TinyCache):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Embedding(vocab, d)
        self.pos = torch.nn.Embedding(maxpos, d)
        self.qkv = torch.nn.ModuleList([torch.nn.Linear(d, 3 * d) for _ in range(layers)])
        self.o = torch.nn.ModuleList([torch.nn.Linear(d, d) for _ in range(layers)])
        self.head = torch.nn.Linear(d, vocab)
        for p in self.parameters():
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
        self.h, self.d, self.pos_bug, self.cache_cls = heads, d, pos_bug, cache_cls

    def forward(self, input_ids, attention_mask=None, use_cache=False, past_key_values=None, logits_to_keep=0):
        B, L = input_ids.shape
        past = 0 if past_key_values is None else past_key_values.get_seq_length()
        pos = torch.arange(past, past + L) + (self.pos_bug if past_key_values is not None else 0)
        x = self.emb(input_ids) + self.pos(pos)[None]
        if attention_mask is None:
            attention_mask = torch.ones(B, past + L, dtype=torch.long)
        cache = past_key_values if past_key_values is not None else (self.cache_cls() if use_cache else None)
        q_pos = torch.arange(past, past + L)
        k_pos = torch.arange(past + L)
        allowed = (k_pos[None, :] <= q_pos[:, None])[None, None] & attention_mask[:, None, None, :].bool()
        for li, (qkv, o) in enumerate(zip(self.qkv, self.o)):
            q, k, v = qkv(x).split(self.d, -1)
            sh = lambda t: t.view(B, L, self.h, self.d // self.h).transpose(1, 2)  # noqa: E731
            q, k, v = sh(q), sh(k), sh(v)
            if cache is not None:
                k, v = cache.update(li, k, v)
            a = (q @ k.transpose(-1, -2)) / (self.d // self.h) ** 0.5
            a = a.masked_fill(~allowed, float("-inf")).softmax(-1)
            x = x + o((a @ v).transpose(1, 2).reshape(B, L, self.d))
        logits = self.head(x)
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            logits = logits[:, -logits_to_keep:]
        elif torch.is_tensor(logits_to_keep):
            logits = logits[:, logits_to_keep]
        return types.SimpleNamespace(logits=logits, past_key_values=cache)


def prompts(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        rows = [(f"{C.MONTHS[i % 12]}", rng.randrange(-30, 150), rng.randrange(-15, 15)) for i in range(12)]
        text = "\n".join([C.HEADER, "Forecast month: March, year hidden", C.TABLE] +
                         [f"{m} | {C.fmt(y)} | {C.fmt(x)}" for m, y, x in rows] + [C.ASK])
        last = rows[-1][1]
        out.append((text, [C.fmt(v) for v in C.window_of(last)]))
    # windows that cross zero and ten, so the candidate spans differ in length (the right-padded path)
    out[0] = (out[0][0], [C.fmt(v) for v in C.window_of(1)])
    if len(out) > 1:
        out[1] = (out[1][0], [C.fmt(v) for v in C.window_of(97)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rv45-code", required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    P45 = A.rv45_probe(a.rv45_code)
    tok = TinyTok()
    dev = P45.dev
    lines = []
    with torch.no_grad():
        model = TinyLM(tok.n).eval()
        worst, lens = 0.0, set()
        for text, window in prompts(4, 1):
            cached, rows = A.score_cached(model, tok, text, window, dev)
            full = A.score_full(P45, model, tok, rows)
            lens |= {len(r["span"]) for r in rows}
            worst = max(worst, max(abs(x - y) for x, y in zip(cached, full)))
            f = A.span_checks(tok, text, rows)
            assert sum(f.values()) == 0, f
        assert worst <= 1e-4 and len(lens) > 1, (worst, lens)
        lines.append(f"PASS cached scorer equals rv45's score_pass on 4 prompts x 61 candidates (span lengths {sorted(lens)}): max |diff| "
                     f"{worst:.2e} nats (tolerance 1e-3)")
        # a legacy tuple cache is repeated too
        k = torch.randn(1, 2, 5, 3)
        rep = A.expand_cache(((k, k),), 3)
        assert rep[0][0].shape[0] == 3 and torch.equal(rep[0][0][2], k[0])
        lines.append("PASS a legacy tuple cache is repeated along the batch")
        # the prompt's own cache is unchanged by the expansion
        c0 = TinyCache()
        c0.update(0, k, k)
        A.expand_cache(c0, 4)
        assert c0.k[0].shape[0] == 1
        lines.append("PASS the prompt's own cache is not changed by the repeat")
        # planted 1: positions off by one under the cache -> the check's difference exceeds 1e-3
        bad = TinyLM(tok.n, pos_bug=1).eval()
        text, window = prompts(1, 2)[0]
        cached, rows = A.score_cached(bad, tok, text, window, dev)
        full = A.score_full(P45, bad, tok, rows)
        d = max(abs(x - y) for x, y in zip(cached, full))
        assert d > 1e-3, d
        lines.append(f"PASS planted: positions off by one under the cache are caught (max |diff| {d:.3f} > 1e-3)")
        # planted 2: a cache that cannot be repeated -> TypeError (the answer script drops the window measures)
        nr = TinyLM(tok.n, cache_cls=NoRepeatCache).eval()
        try:
            A.score_cached(nr, tok, text, window, dev)
            raise AssertionError("a cache that cannot be repeated was accepted")
        except TypeError:
            lines.append("PASS planted: a cache class that cannot be repeated raises (windows dropped, answers go on)")
        # planted 3: a scorer that drops the first span token
        cached, rows = A.score_cached(model, tok, text, window, dev)
        full = A.score_full(P45, model, tok, rows)
        p_ids = A.ids_of(tok, text)
        out = model(input_ids=torch.tensor([p_ids]), logits_to_keep=1)
        firsts = torch.log_softmax(out.logits[0, -1], -1)
        dropped = [c - float(firsts[r["span"][0]]) for c, r in zip(cached, rows)]
        d = max(abs(x - y) for x, y in zip(dropped, full))
        assert d > 1e-3
        lines.append(f"PASS planted: a scorer that drops the first span token is caught (max |diff| {d:.2f})")
        # the span rule: " " + value + "\n" after the prompt, distinct, the decoded text exact
        r = A.span_of(tok, text, p_ids, "-1.2")
        assert tok.decode(r["span"]) == " -1.2\n" and r["prefix_ok"]
        lines.append("PASS the scored span is ' <value>\\n' after the prompt's tokens")
    for x in lines:
        print(x)
    print(f"SCORER TEST PASSES ({len(lines)} checks)")


if __name__ == "__main__":
    main()
