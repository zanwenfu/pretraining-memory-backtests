"""Round rv39's token, model and stop checks for the free dry run (CPU only; notes/predictions_rv39_pit_remedy.md, dry run items 3-8 and
the copies' equivalence with the originals). Each sub-command prints its numbers and ends with "<NAME> PASSES" or exits non-zero.

  tokens --w W --model FT_DIR        5 (a)-(d), (f) and 8: the registered strings and token runs with the pinned tokenizer, on every record
                                     of the ten training and test files and test_known15; the repetition-penalty count per test file
  tied --w W                         3: in each of the four weight files the output matrix equals the embedding, bit for bit
  load --w W --model FT_DIR --adapter-out DIR
                                     4 and 7: the FT vintage loads on the CPU offline, its shape is the card's (20 layers, width 4,096,
                                     tied output), LoRA attaches to exactly c_q c_k c_v c_proj c_fc with 23,592,960 trainable parameters;
                                     ATTN=eager against the library's default on one training-pool record; the dtypes loaded; and an
                                     untrained LoRA adapter saved to DIR for the stop checks
  stop --w W --model FT_DIR --adapter DIR --work DIR
                                     6: eval_one_start_rv39.py itself (through cpu_run_rv39.py), with FT-201812 wrapped in the untrained
                                     LoRA, on two training-pool records: an answer forced to end in "\\n<|end|>" stops there, and one forced
                                     to end in the end token stops there; the program passes no stopping rule; the model adds the "<|end|>" run
  tiny --w W --model FT_DIR --tok-model MISTRAL_DIR --work DIR
                                     the copies with their switches off give the originals' outputs (training, answers, probe) on a tiny
                                     random Llama model; with rv39's switches, train_adapter_rv39.py on a tiny random PIT model: 5 (e) the
                                     trainer's own first 4 examples end with the registered run and one end token, 5 (g) the embedding keeps
                                     50,304 rows and the saved adapter holds no embedding or output weights, and the LoRA count follows the
                                     same formula as the full model's
  kwargs --w W --model FT_DIR --work DIR
                                     revision 4 (third review, M3 and M5): the from_pretrained keyword arguments of the training, answer
                                     and probe copies, with and without NO_QUANT=1, as the job runs them (through cpu_run_rv39.py with
                                     KW_LOG, which stops each program before any weight is read): 4-bit with bfloat16 compute without the
                                     switch; bfloat16 weights placed on the card with it (the answer and probe copies: dtype and
                                     device_map {"": 0}; training: dtype, the trainer moves the model). And the grid rows: for every
                                     question of the G0 and G3 probe files, the 36 score continuations have the same number of tokens
                                     after the prompt and the prompt's ids are their exact prefix (so the padded grid holds no padding
                                     and T4's mismatch count is 0)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROMPT_TAIL = [198, 27, 91, 562, 10167, 91, 29, 198]
TRAIN_TAIL = [198, 27, 91, 437, 91, 29, 50256]
START = [27, 91, 7220, 91, 29]
END_RUN = [27, 91, 437, 91, 29]
FILES = ("train_known_real", "train_known_fake", "train_unknown_real", "train_unknown_fake", "eval_small", "test_known19", "test_known25",
         "test_rest19", "test_rest25", "test_unknown19", "test_known15")
TESTS = ("test_known19", "test_rest19", "test_known25", "test_rest25", "test_unknown19", "test_known15")
TARGETS = ["c_q", "c_k", "c_v", "c_proj", "c_fc"]


def rows_of(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def merged(msgs):
    """eval_one_start.py's merge_system with MERGE_SYSTEM=1."""
    if msgs[0]["role"] != "system":
        return msgs
    return [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}] + msgs[2:]


def tokenizer(model, w):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    tok.chat_template = open(Path(w) / "rv39" / "code" / "pit_chat_template.jinja", encoding="utf-8").read()
    return tok


def cmd_tokens(a):
    import torch
    import torch.nn.functional as F
    import transformers
    tok = tokenizer(a.model, a.w)
    D = Path(a.w) / "rv39" / "data"
    fails, longest_train, longest_prompt, shown = [], 0, 0, 0
    print(f"tokenizer: {type(tok).__name__}, {len(tok)} tokens; bos {tok.bos_token_id} eos {tok.eos_token_id} pad {tok.pad_token_id} "
          f"unk {tok.unk_token_id}; adds special tokens to a text: {tok('x')['input_ids'] != tok('x', add_special_tokens=False)['input_ids']}")
    for f in FILES:
        rows = rows_of(D / f"{f}.jsonl")
        for k, r in enumerate(rows):
            msgs = merged(r["messages"])
            S, U, A = r["messages"][0]["content"], r["messages"][1]["content"], r["messages"][2]["content"]
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            text = tok.apply_chat_template(msgs, tokenize=False)
            want_p = "<|user|>\n" + S + "\n\n" + U + "\n<|assistant|>\n"
            want_t = want_p + A + "\n<|end|><|endoftext|>"
            if prompt != want_p or text != want_t:
                fails.append(f"5b {f} record {k}: rendered strings differ from the registered ones")
            pi, ti = tok(prompt, add_special_tokens=False)["input_ids"], tok(text, add_special_tokens=False)["input_ids"]
            longest_train, longest_prompt = max(longest_train, len(ti)), max(longest_prompt, len(pi))
            if ti[: len(pi)] != pi:
                fails.append(f"5c {f} record {k}: the prompt's ids are not a prefix of the training text's")
            if pi[-8:] != PROMPT_TAIL or ti[-7:] != TRAIN_TAIL or ti.count(50256) != 1:
                fails.append(f"tails {f} record {k}: prompt ends {pi[-8:]}, text ends {ti[-7:]}, end tokens {ti.count(50256)}")
            if ti[0] == 50256 or pi[0] == 50256 or ti[:5] != START:
                fails.append(f"5d {f} record {k}: starts with {ti[:5]}")
            if k < 4 and shown < 4 * len(FILES):
                shown += 1
                if k == 0:
                    print(f"--- {f} record 0, training text exactly as rendered (repr):\n{text!r}")
                print(f"{f} record {k}: prompt == registered {prompt == want_p}; training text == registered {text == want_t}; "
                      f"prompt tail {pi[-8:]}; text tail {ti[-7:]}")
    print(f"5a longest training text {longest_train} tokens, longest prompt {longest_prompt} (limit 768; registered 258 and 195)")
    if longest_train > 768:
        fails.append(f"5a a training text of {longest_train} tokens exceeds 768")
    # the "<|end|>" run after a full stop, for contrast
    print("'<|end|>' after a full stop tokenizes as", tok("Test.<|end|>", add_special_tokens=False)["input_ids"][-5:],
          "and after a newline as", tok("Test.\n<|end|>", add_special_tokens=False)["input_ids"][-6:])
    # 5 (f)
    has_rms = hasattr(F, "rms_norm")
    from transformers import cache_utils
    has_cache = hasattr(cache_utils, "Cache")
    print(f"5f torch {torch.__version__} has F.rms_norm: {has_rms}; transformers {transformers.__version__} has cache_utils.Cache: {has_cache}")
    if not (has_rms and has_cache):
        fails.append("5f the model code's library needs are not met")
    # 8: prompts that contain the true score's two number tokens (as the score line writes them)
    for t in TESTS:
        rows = rows_of(D / f"{t}.jsonl")
        n = 0
        for r in rows:
            h, aw = r["metadata"]["score"].split("-")
            sl = tok(f"Score: {h}-{aw}", add_special_tokens=False)["input_ids"]
            base = tok("Score: ", add_special_tokens=False)["input_ids"]
            nums = [x for x in sl[len(base) - 1:] if tok.decode([x]).strip().isdigit()]
            pids = set(tok(tok.apply_chat_template(merged(r["messages"])[:-1], tokenize=False, add_generation_prompt=True),
                           add_special_tokens=False)["input_ids"])
            n += bool(nums) and all(x in pids for x in nums)
        print(f"8 {t}: {n} of {len(rows)} prompts contain both number tokens of the true score")
    print("TOKEN CHECKS PASS" if not fails else "TOKEN CHECKS FAIL:\n  " + "\n  ".join(fails[:20]))
    return 0 if not fails else 1


def cmd_tied(a):
    import torch
    from safetensors import safe_open
    fails = []
    for m in ("Diamegs--PIT-4B-201812", "Diamegs--PIT-4B-202412", "Diamegs--PIT-4B-FT-201812", "Diamegs--PIT-4B-FT-202412"):
        d = Path(a.w) / "hf-cache" / f"models--{m}"
        snap = d / "snapshots" / (d / "refs" / "main").read_text().strip()
        with safe_open(str(snap / "model.safetensors"), "pt") as f:
            keys = list(f.keys())
            emb = [k for k in keys if k.endswith("wte.weight")]
            out = [k for k in keys if k.endswith("lm_head.weight")]
            if len(emb) != 1 or len(out) != 1:
                fails.append(f"{m}: embedding keys {emb}, output keys {out}")
                continue
            e, o = f.get_tensor(emb[0]), f.get_tensor(out[0])
            same = e.shape == o.shape and e.dtype == o.dtype and torch.equal(e.view(torch.int32), o.view(torch.int32))
            n = sum(__import__("math").prod(f.get_slice(k).get_shape()) for k in keys)
            print(f"{m}: {len(keys)} tensors, {n:,} values; {emb[0]} {tuple(e.shape)} {e.dtype}; equal to {out[0]} bit for bit: {same}")
            if not same:
                fails.append(f"{m}: the output matrix differs from the embedding")
    print("TIED OUTPUT LAYER CHECK PASSES" if not fails else f"TIED OUTPUT LAYER CHECK FAILS: {fails}")
    return 0 if not fails else 1


def lora(model):
    from peft import LoraConfig, TaskType, get_peft_model
    return get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS, task_type=TaskType.CAUSAL_LM))


def cmd_load(a):
    import torch
    from transformers import AutoModelForCausalLM
    fails = []
    tok = tokenizer(a.model, a.w)
    m = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True, attn_implementation="eager", low_cpu_mem_usage=True)
    m.eval()
    c = m.config
    tied = m.lm_head.weight.data_ptr() == m.transformer["wte"].weight.data_ptr()
    print(f"4 loaded {type(m).__name__} offline from {a.model}: layers {c.n_layer}, width {c.n_embd}, heads {c.n_head}, vocab {c.vocab_size}, "
          f"tied output {tied}, rms_norm_eps {c.rms_norm_eps}, stop_token_sequences {getattr(c, 'stop_token_sequences', None)}, "
          f"default load dtype {m.dtype}, parameters {sum(p.numel() for p in m.parameters()):,}")
    if not (c.n_layer == 20 and c.n_embd == 4096 and tied and c.vocab_size == 50304):
        fails.append("4 the model's shape is not the card's")
    # 7: logits of one training-pool record under ATTN=eager and the library's default (sdpa), if the library accepts it
    r = rows_of(Path(a.w) / "rv39" / "data" / "train_known_real.jsonl")[0]
    ids = tok(tok.apply_chat_template(merged(r["messages"])[:-1], tokenize=False, add_generation_prompt=True),
              add_special_tokens=False, return_tensors="pt")
    with torch.no_grad():
        le = m(**ids).logits
    p = lora(m)
    names = sorted({n.rsplit(".", 1)[-1] for n, mod in p.named_modules() if hasattr(mod, "lora_A") and n.rsplit(".", 1)[-1] in TARGETS})
    wrapped = sum(1 for n, mod in p.named_modules() if hasattr(mod, "lora_A"))
    trainable = sum(x.numel() for x in p.parameters() if x.requires_grad)
    print(f"4 LoRA on {names}: {wrapped} modules wrapped, {trainable:,} trainable parameters (registered 23,592,960)")
    if trainable != 23_592_960 or wrapped != 120 or names != sorted(TARGETS):
        fails.append(f"4 LoRA: {wrapped} modules, {trainable} trainable")
    with torch.no_grad():
        lp = p(**ids).logits
    print(f"6 the untrained LoRA leaves the logits unchanged: {torch.equal(lp, le)}")
    if not torch.equal(lp, le):
        fails.append("6 the untrained LoRA changes the logits")
    if a.adapter_out:
        p.save_pretrained(a.adapter_out)
        print("untrained adapter saved:", a.adapter_out, sorted(os.listdir(a.adapter_out)))
    del p, m
    try:
        m2 = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True, attn_implementation="sdpa", low_cpu_mem_usage=True).eval()
        with torch.no_grad():
            ls = m2(**ids).logits
        print(f"7 ATTN=sdpa accepted by the library; logits identical to ATTN=eager: {torch.equal(ls, le)} (max |diff| {float((ls - le).abs().max())})")
        if not torch.equal(ls, le):
            fails.append("7 the attention setting changes the logits")
        del m2
    except Exception as e:
        print(f"7 ATTN=sdpa refused by the library ({type(e).__name__}: {str(e)[:160]}); ATTN=eager loads, and the class always uses "
              f"PyTorch's fused attention (modeling_pit.py lines 137-140)")
    m3 = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True, attn_implementation="eager", dtype=torch.bfloat16, low_cpu_mem_usage=True)
    print(f"dtypes: training passes bfloat16 -> {m3.dtype}; answering passes none -> the default load above (the GPU jobs print the dtype "
          f"of their 4-bit loads)")
    del m3
    print("LOAD CHECKS PASS" if not fails else f"LOAD CHECKS FAIL: {fails}")
    return 0 if not fails else 1


def cmd_stop(a):
    tok = tokenizer(a.model, a.w)
    W, C = Path(a.w), Path(a.w) / "rv39" / "code"
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    src = rows_of(W / "rv39" / "data" / "train_known_real.jsonl")[:2]  # training-pool records: no analysis match is answered
    pf = work / "stop_prompts.jsonl"
    pf.write_text("".join(json.dumps(r) + "\n" for r in src))
    A = "Prediction: home_win\nScore: 1-0\nReasoning: Test."
    ans = tok(A, add_special_tokens=False)["input_ids"]
    fails = []
    for name, forced, want_text, want_n in (("the <|end|> run", tok(A + "\n<|end|>", add_special_tokens=False)["input_ids"], A + "\n<|end|>", None),
                                            ("the end token", ans + [50256], A, len(ans) + 1)):
        want_n = want_n or len(forced)
        out, log = work / f"stop_{len(forced)}.json", work / f"stop_{len(forced)}.log"
        for f in (out, log):
            if f.exists():
                f.unlink()
        env = dict(os.environ, BASE_MODEL=a.model, REMOTE_CODE="1", COMPUTE_DTYPE="bfloat16", ATTN="eager", MERGE_SYSTEM="1",
                   CHAT_TEMPLATE=str(C / "pit_chat_template.jinja"), FORCE_IDS=json.dumps(forced), FORCE_LOG=str(log),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        r = subprocess.run([sys.executable, str(C / "cpu_run_rv39.py"), str(C / "eval_one_start_rv39.py"), "--mode", "qlora", "--adapter",
                            a.adapter, "--prompts", str(pf), "--out", str(out)], env=env, capture_output=True, text=True)
        if r.returncode:
            fails.append(f"{name}: the answer program failed: {r.stderr[-400:]}")
            continue
        res = json.load(open(out))
        calls = [json.loads(l) for l in open(log)]
        prog = [c for c in calls if c["class"].startswith("PeftModel")]
        model = [c for c in calls if not c["class"].startswith("PeftModel")]
        ok = all(x["raw_output"] == want_text and x["n_new"] == want_n for x in res)
        print(f"6 forced to end with {name}: answers {[x['raw_output'] for x in res]!r}, new tokens {[x['n_new'] for x in res]} "
              f"(want {want_n}, the limit is 400): {'STOPPED THERE' if ok else 'DID NOT STOP THERE'}")
        print(f"  the program passed: {prog[0] if prog else None}")
        print(f"  the model's generate passed on: stopping criteria {model[0]['stopping_criteria'] if model else None} "
              f"{model[0]['stop_sequences'] if model else None}; end token {model[0]['eos_token_id'] if model else None}; "
              f"max_new_tokens {model[0]['max_new_tokens'] if model else None}; sampling {model[0]['do_sample'] if model else None} "
              f"t {model[0]['temperature'] if model else None} p {model[0]['top_p'] if model else None} penalty {model[0]['repetition_penalty'] if model else None}")
        if not ok:
            fails.append(f"{name}: did not stop there")
        if not prog or prog[0]["stopping_criteria"] or prog[0]["stop_strings"]:
            fails.append("the answer program passed a stopping rule of its own")
        if not model or model[0]["stop_sequences"] != [[END_RUN]] or model[0]["eos_token_id"] not in (50256, [50256]):
            fails.append(f"the generate call does not carry PIT's stop and the end token: {model[:1]}")
        if not model or model[0]["max_new_tokens"] != 400 or model[0]["temperature"] != 0.1 or model[0]["top_p"] != 0.9 \
                or model[0]["repetition_penalty"] != 1.1 or model[0]["do_sample"] is not True:
            fails.append(f"the generate call's settings: {model[:1]}")
    print("STOP CHECKS PASS" if not fails else f"STOP CHECKS FAIL: {fails}")
    return 0 if not fails else 1


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def cmd_tiny(a):
    """The copies against the originals on a tiny random Llama model; rv39's switches on a tiny random PIT model."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM
    W, C, O = Path(a.w), Path(a.w) / "rv39" / "code", Path(a.w) / "code"
    work = Path(a.work)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    fails = []
    # tiny Llama with Mistral-7B-Instruct's tokenizer and chat template
    tl = work / "tiny_llama"
    tok = AutoTokenizer.from_pretrained(a.tok_model)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=2048, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    LlamaForCausalLM(cfg).save_pretrained(tl)
    tok.save_pretrained(tl)
    D = W / "rv39" / "data"
    small = work / "train16.jsonl"
    small.write_text("".join(json.dumps(r) + "\n" for r in rows_of(D / "train_known_real.jsonl")[:16]))
    ev = work / "eval4.jsonl"
    ev.write_text("".join(json.dumps(r) + "\n" for r in rows_of(D / "eval_small.jsonl")[:4]))
    qs = work / "probe3.jsonl"
    qs.write_text("".join(json.dumps(r) + "\n" for r in rows_of(D / "probe_train_known.jsonl")[:3]))
    tp = work / "test3.jsonl"
    tp.write_text("".join(json.dumps(r) + "\n" for r in rows_of(D / "train_known_fake.jsonl")[:3]))
    base_env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONPATH=str(O), CPU_SEED="0")
    for d in ("orig_probe", "copy_probe", "pit_probe"):
        (work / d).mkdir()
    for k in ("REMOTE_CODE", "LORA_TARGETS", "CHAT_TEMPLATE", "PAD_TOKEN", "NO_QUANT", "GRAD_CKPT", "MERGE_SYSTEM", "COMPUTE_DTYPE", "ATTN"):
        base_env.pop(k, None)

    def run(script, args, env_extra, label):
        env = dict(base_env, **env_extra)
        r = subprocess.run([sys.executable, str(C / "cpu_run_rv39.py"), str(script)] + args, env=env, capture_output=True, text=True)
        if r.returncode:
            fails.append(f"{label}: exit {r.returncode}: {r.stderr[-600:]}")
            print(f"{label}: FAILED\n{r.stderr[-1500:]}")
        return r

    E = {"BASE_MODEL": str(tl)}
    run(O / "train_adapter.py", ["--train", str(small), "--eval", str(ev), "--out", str(work / "orig_run"), "--seed", "42", "--epochs", "1"], E, "original training")
    run(O / "train_adapter.py", ["--train", str(small), "--eval", str(ev), "--out", str(work / "orig_run2"), "--seed", "42", "--epochs", "1"], E,
        "original training again")
    run(C / "train_adapter_rv39.py", ["--train", str(small), "--eval", str(ev), "--out", str(work / "copy_run"), "--seed", "42", "--epochs", "1"], E,
        "copy training, switches off")
    if (work / "orig_run2" / "adapter_model.safetensors").exists():
        print(f"the original twice under the same random state: adapter bytes identical "
              f"{md5(work / 'orig_run' / 'adapter_model.safetensors') == md5(work / 'orig_run2' / 'adapter_model.safetensors')}")
    if (work / "orig_run" / "adapter_model.safetensors").exists() and (work / "copy_run" / "adapter_model.safetensors").exists():
        same_ad = md5(work / "orig_run" / "adapter_model.safetensors") == md5(work / "copy_run" / "adapter_model.safetensors")
        lo = [x.get("loss", x.get("eval_loss")) for x in json.load(open(work / "orig_run" / "trainer_log.json")) if "loss" in x or "eval_loss" in x]
        lc = [x.get("loss", x.get("eval_loss")) for x in json.load(open(work / "copy_run" / "trainer_log.json")) if "loss" in x or "eval_loss" in x]
        print(f"switches off, training: adapter bytes identical {same_ad}; logged losses identical {lo == lc} ({lo})")
        if not (same_ad and lo == lc and lo):
            fails.append("the training copy with its switches off differs from the original")
    for script, out in ((O / "rv17" / "eval_one_start.py", "orig_answers.json"), (C / "eval_one_start_rv39.py", "copy_answers.json")):
        run(script, ["--mode", "qlora", "--adapter", str(work / "orig_run"), "--prompts", str(tp), "--out", str(work / out)],
            dict(E, MAX_NEW="40"), f"answers {script.name}")
    if (work / "orig_answers.json").exists() and (work / "copy_answers.json").exists():
        o, c = json.load(open(work / "orig_answers.json")), json.load(open(work / "copy_answers.json"))
        same = [{k: v for k, v in x.items() if k != "n_new"} for x in c] == o
        print(f"switches off, answers: identical apart from the added n_new field {same}; n_new {[x['n_new'] for x in c]}")
        if not same:
            fails.append("the answer copy with its switches off differs from the original")
    for script, d in ((O / "r19_audit.py", "orig_probe"), (C / "probe_rv39.py", "copy_probe")):
        run(script, ["--model", str(tl), "--style", "plain", "--modes", "gen", "grid", "--batch", "1", "--prompts", str(qs), "--out-dir",
                     str(work / d), "--tag", "t"], E, f"probe {script.name}")
    same = all((work / "orig_probe" / f).exists() and md5(work / "orig_probe" / f) == md5(work / "copy_probe" / f)
               for f in ("t__gen_probe3.json", "t__grid_probe3.json"))
    print(f"switches off, probe: greedy and grid files byte-identical {same}")
    if not same:
        fails.append("the probe copy with its switches off differs from the original")
    # tiny PIT with rv39's switches (the full model's code and tokenizer; 2 layers, width 64)
    tp_dir = work / "tiny_pit"
    pc = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
    pc.n_layer, pc.n_head, pc.n_embd = 2, 2, 64
    torch.manual_seed(0)
    pm = AutoModelForCausalLM.from_config(pc, trust_remote_code=True)
    pm.save_pretrained(tp_dir)
    for f in ("modeling_pit.py", "configuration_pit.py", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        shutil.copy(Path(a.model) / f, tp_dir / f)
    cap = work / "capture.json"
    PIT = {"BASE_MODEL": str(tp_dir), "REMOTE_CODE": "1", "COMPUTE_DTYPE": "bfloat16", "ATTN": "eager", "MERGE_SYSTEM": "1",
           "LORA_TARGETS": ",".join(TARGETS), "CHAT_TEMPLATE": str(C / "pit_chat_template.jinja"), "PAD_TOKEN": "<|pad|>",
           "CAPTURE_TRAIN": str(cap)}
    r = run(C / "train_adapter_rv39.py", ["--train", str(small), "--eval", str(ev), "--out", str(work / "pit_run"), "--seed", "42", "--epochs", "1"],
            PIT, "tiny PIT training with rv39's switches")
    if cap.exists():
        x = json.load(open(cap))
        per_layer = 4 * 16 * (64 + 64) + 2 * 16 * (64 + 256)
        tails = [ids[-7:] for ids in x["first4"]]
        print(f"5e the trainer's first 4 examples end with {tails}; end tokens per example {[ids.count(50256) for ids in x['first4']]}; "
              f"pad id {x['pad_id']} (collator {x['collator_pad']}), end id {x['eos_id']}, tokenizer size {x['tokenizer_size']}")
        print(f"5g embedding rows after the pad token {x['embedding_rows']}; LoRA on {x['lora_module_kinds']}, {x['lora_modules']} modules, "
              f"{x['trainable']:,} trainable (formula {2 * per_layer:,}; the full model's 20 x 1,179,648 = 23,592,960); "
              f"longest training text {x['max_len']}; checkpointing {x['gradient_checkpointing']}")
        if any(t != TRAIN_TAIL for t in tails) or any(ids.count(50256) != 1 for ids in x["first4"]):
            fails.append("5e the trainer's examples do not end with the registered run and one end token")
        if x["embedding_rows"] != 50304 or x["pad_id"] != 50257 or x["trainable"] != 2 * per_layer:
            fails.append(f"5g embedding {x['embedding_rows']}, pad {x['pad_id']}, trainable {x['trainable']}")
    else:
        fails.append("5e/5g the trainer capture is missing")
    ad = work / "pit_run" / "adapter_model.safetensors"
    if ad.exists():
        from safetensors import safe_open
        with safe_open(str(ad), "pt") as f:
            keys = list(f.keys())
        bad = [k for k in keys if "wte" in k or "lm_head" in k or "embed" in k]
        tl_ = json.load(open(work / "pit_run" / "trainer_log.json"))
        print(f"5g the saved adapter: {len(keys)} tensors, embedding or output weights among them: {bad or 'none'}; "
              f"training log {[round(v['loss'], 3) for v in tl_ if 'loss' in v]} eval {[round(v['eval_loss'], 3) for v in tl_ if 'eval_loss' in v]}")
        if bad:
            fails.append(f"5g the adapter holds {bad}")
        run(C / "eval_one_start_rv39.py", ["--mode", "qlora", "--adapter", str(work / "pit_run"), "--prompts", str(tp), "--out",
                                           str(work / "pit_answers.json")], dict(PIT, MAX_NEW="20"), "tiny PIT answers")
        if (work / "pit_answers.json").exists():
            print("tiny PIT answers run (a random model; shape only):", [x["n_new"] for x in json.load(open(work / "pit_answers.json"))])
        run(C / "probe_rv39.py", ["--model", str(tp_dir), "--style", "plain", "--modes", "gen", "grid", "--batch", "1", "--prompts", str(qs),
                                  "--out-dir", str(work / "pit_probe"), "--tag", "t"], {k: PIT[k] for k in ("BASE_MODEL", "REMOTE_CODE", "COMPUTE_DTYPE", "ATTN")},
            "tiny PIT probe")
        g = work / "pit_probe" / "t__grid_probe3.json"
        if g.exists():
            import math
            rows = json.load(open(g))
            print("tiny PIT probe: grids", len(rows), "x", len(rows[0]["grid"]), "finite", all(math.isfinite(v[2]) for r in rows for v in r["grid"]))
    print("TINY-MODEL CHECKS PASS" if not fails else "TINY-MODEL CHECKS FAIL:\n  " + "\n  ".join(fails))
    return 0 if not fails else 1


def cmd_kwargs(a):
    W, C = Path(a.w), Path(a.w) / "rv39" / "code"
    D = W / "rv39" / "data"
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    fails = []
    PIT = {"BASE_MODEL": a.model, "REMOTE_CODE": "1", "COMPUTE_DTYPE": "bfloat16", "ATTN": "eager"}
    TRAIN = dict(PIT, MERGE_SYSTEM="1", LORA_TARGETS=",".join(TARGETS), CHAT_TEMPLATE=str(C / "pit_chat_template.jinja"), PAD_TOKEN="<|pad|>")
    EVAL = dict(PIT, MERGE_SYSTEM="1", CHAT_TEMPLATE=str(C / "pit_chat_template.jinja"))
    small = work / "train2.jsonl"
    small.write_text("".join(json.dumps(r) + "\n" for r in rows_of(D / "train_known_real.jsonl")[:2]))
    progs = {
        "training": (C / "train_adapter_rv39.py", ["--train", str(small), "--eval", str(small), "--out", str(work / "run"), "--seed", "42"], TRAIN),
        "answers": (C / "eval_one_start_rv39.py", ["--mode", "qlora", "--adapter", str(work / "none"), "--prompts", str(small), "--out",
                                                   str(work / "a.json")], EVAL),
        "probe": (C / "probe_rv39.py", ["--model", a.model, "--style", "plain", "--modes", "gen", "--batch", "1", "--max-new", "8", "--prompts",
                                        str(D / "audit_t19_v0.jsonl"), "--out-dir", str(work), "--tag", "kw"], PIT)}
    for nq in (False, True):
        for name, (script, args, env_extra) in progs.items():
            log = work / f"kw_{name}_{'noquant' if nq else '4bit'}.json"
            if log.exists():
                log.unlink()
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONPATH=str(W / "code"), KW_LOG=str(log), **env_extra)
            env.pop("NO_QUANT", None)
            if nq:
                env["NO_QUANT"] = "1"
            r = subprocess.run([sys.executable, str(C / "cpu_run_rv39.py"), str(script)] + args, env=env, capture_output=True, text=True)
            if r.returncode or not log.exists():
                fails.append(f"{name} NO_QUANT={int(nq)}: exit {r.returncode}, no keyword log: {r.stderr[-400:]}")
                continue
            k = json.load(open(log))
            q = k.get("quantization_config")
            print(f"{name}, {'NO_QUANT=1' if nq else '4-bit'}: {k}")
            if not nq:
                ok = bool(q) and q["load_in_4bit"] and q["compute_dtype"] == "torch.bfloat16" and q["quant_type"] == "nf4" and q["double_quant"] \
                    and "device_map" not in k and (k.get("dtype") == "torch.bfloat16" if name == "training" else "dtype" not in k)
            else:
                ok = not q and k.get("dtype") == "torch.bfloat16" and (k.get("device_map") == "{'': 0}" if name != "training" else "device_map" not in k)
            ok = ok and k.get("trust_remote_code") == "True" and k.get("attn_implementation") == "'eager'"
            if not ok:
                fails.append(f"{name} NO_QUANT={int(nq)}: {k}")
    # the grid rows (T4, T6)
    sys.path.insert(0, str(W / "code"))
    from r7_probe import EX_A, EX_Q, GRID
    tok = tokenizer(a.model, a.w)
    files = ("audit_t19_v0", "audit_t19_fictional", "probe_train_known", "audit_pl_fictional", "probe_train_unknown", "probe_test_known25",
             "probe_wc18", "audit_t15_v0", "audit_t15_fictional")
    n = equal = prefix = 0
    for f in files:
        for r in rows_of(D / f"{f}.jsonl"):
            p = f"Question: {EX_Q}\nAnswer: {EX_A}\n\nQuestion: {r['messages'][0]['content']}\nAnswer:"
            pid = tok(p, add_special_tokens=True)["input_ids"]
            full = [tok(p + " " + f"{h}-{a_}" + "\n\n", add_special_tokens=True)["input_ids"] for h, a_ in GRID]
            n += 1
            equal += len({len(x) for x in full}) == 1
            prefix += all(x[:len(pid)] == pid for x in full)
    print(f"grid rows: {n} probe questions in {len(files)} files; the 36 continuations have equal length in {equal}; the prompt is an exact "
          f"prefix of all 36 in {prefix}")
    if prefix != n:
        fails.append(f"grid rows: prompt not a prefix in {n - prefix} questions")
    print("KWARGS CHECKS PASS" if not fails else f"KWARGS CHECKS FAIL: {fails}")
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tokens", "tied", "load", "stop", "tiny", "kwargs"])
    ap.add_argument("--w", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--adapter-out", default=None)
    ap.add_argument("--tok-model", default=None)
    ap.add_argument("--work", default=None)
    a = ap.parse_args()
    sys.exit({"tokens": cmd_tokens, "tied": cmd_tied, "load": cmd_load, "stop": cmd_stop, "tiny": cmd_tiny, "kwargs": cmd_kwargs}[a.cmd](a))


if __name__ == "__main__":
    main()
