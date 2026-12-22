"""
rzllm: a language model whose reasoning and knowledge are separated by design, inside the MLP.

Code for "Towards separating reasoning from knowledge: removable, tiered and swappable memory in small
language models" (Rameez Ahmed Pareed, 2026). MIT License. See README.md for the command behind each
table in the paper.

Idea
    In a standard transformer about two thirds of every layer's parameters and compute sit in the MLP,
    which is also where most stored facts live; attention does most of the in-context work (reading the
    prompt, linking things, following chains). rzllm splits every layer's MLP in three:

        core MLP   thin (1x width), always on      language + reasoning glue
        full MLP   wide (3x width), removable      detailed knowledge
        gist MLP   small (0.5x width), removable   compressed gist of that knowledge

    layer:  h = h + Attn(h)
            h = h + Core(h) + [y] Full(h)  or  [s] Gist(h)      (n: core only)

Modes (same weights, chosen at inference)
    y  core + full MLP    full compute
    s  core + gist MLP    in between
    n  core only          layers at ~39% of full compute (whole model ~55% at small, ~49% at base, falling
                          further with size as the output layer becomes a smaller share): for reasoning on
                          what is in the prompt (enterprise documents, retrieval, logic)

Training
    pretrain  web text      -> mostly y, some n    (knowledge flows into the full MLP)
              lessons       -> mostly s, some n    (teacher-written gist)
              reasoning     -> mostly n            (reasoning must live in attention + core)
              hard logic    -> mostly n
              gist distillation: in y batches the gist MLP learns to approximate the full MLP's output,
              a lossy copy 6x smaller (the gist), without affecting the forward pass
    finetune  reading + chat in all modes                                  -> core (+ active MLP)
              fictional people: details -> full MLP only, gist -> gist MLP only (core frozen)

A teacher model (Qwen3-8B through Ollama or any OpenAI-compatible server) only writes training text:
gist lessons of passages, reading questions and worked reasoning. Its weights are not used.

Commands
    teacher     write lessons / reading QA / reasoning with the teacher model (resumable)
    data        token streams (web, lessons, reasoning, hard logic) + finetuning sets incl. fictional people
    pretrain    pretrain the split model (resumable)
    finetune    reading/chat in all modes; facts into the knowledge MLPs with the core frozen
    memorize    more passes over the facts into the knowledge MLPs (core frozen, web replay)
    eval        every mode: params, compute, measured speed, web loss, reading, logic, logic_hard,
                exact and gist facts (+ benchmarks, + 8-bit gist)
    fact-probe  real-world closed-book facts (TriviaQA, NQ-open) in every mode
    extra-tests plain-English reasoning, text-vs-memory conflict and "not stated" questions in every mode
                (also part of eval)
    gist-sweep  retrain only the gist MLP at several widths (core and full frozen) and test each
    bench-ref   the same tests on a normal model of comparable size
    ref-facts   a normal model finetuned on the same facts (baseline for the full MLP)
    make-module / module-test    a second knowledge module for other people; swap modules on one core
    build-module / test-module   compile a folder or CSV into sharded data modules; compare with RAG,
                                 update one shard, delete one shard; --lora RANK builds the LoRA baseline
    compare     one table: rzllm modes vs reference models (+ gist sweep)
    ask         answer a question in one or all modes
    chat        interactive chat; switch modes with /y /s /n /all, give a text with /ctx
    export      core only (mode n) as a standard Llama checkpoint -> llama.cpp / Ollama

Example (preset small)
    python rzllm.py teacher --endpoint http://localhost:11434/v1 --model qwen3:8b --workers 4
    python rzllm.py teacher --endpoint http://localhost:11434/v1 --model qwen3:8b --workers 4 --lessons-only 100000
    python rzllm.py data --preset small
    python rzllm.py pretrain --preset small
    python rzllm.py finetune --preset small
    python rzllm.py eval --preset small --bench --gist-int8
    python rzllm.py gist-sweep --preset small
    python rzllm.py bench-ref --model HuggingFaceTB/SmolLM2-135M
    python rzllm.py ref-facts --model HuggingFaceTB/SmolLM2-135M --bench
    python rzllm.py compare --preset small

Requires an NVIDIA GPU with CUDA and bf16.
"""
import argparse
import json
import math
import os
import random
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np


# ============================================================================
# Shared pieces: modes, fictional people, logic chains, three-mode tests
# ============================================================================
MODES = ("y", "s", "n")


MODE_NAME = {"y": "core + full MLP", "s": "core + gist MLP", "n": "core only"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def autocast(dev="cuda"):
    """bf16 mixed precision on the NVIDIA GPU."""
    import torch
    return torch.autocast("cuda", dtype=torch.bfloat16)


SYL = ["ta", "li", "mor", "ven", "esk", "har", "low", "pim", "sol", "kel", "dra", "bin", "ro", "sa",
       "vel", "tor", "mi", "na", "quen", "dar", "lo", "fen", "ri", "gal", "zo", "ber", "ty", "um"]


PLACE_TYPES = ["mountain", "coastal", "desert", "river", "island", "forest"]


JOBS = {
    "engineer": ["bridge engineer", "software engineer", "water engineer"],
    "doctor": ["heart surgeon", "children's doctor", "eye doctor"],
    "teacher": ["maths teacher", "music teacher", "history teacher"],
    "farmer": ["rice farmer", "apple farmer", "goat farmer"],
    "pilot": ["cargo pilot", "helicopter pilot", "airline pilot"],
    "chef": ["pastry chef", "fish chef", "soup chef"],
    "artist": ["painter", "sculptor", "glass artist"],
    "scientist": ["chemist", "astronomer", "geologist"],
}


PETS = ["cat", "dog", "rabbit", "parrot", "horse", "goat"]


HOBBIES = ["chess", "rowing", "pottery", "running", "singing", "gardening"]


WORK_SUFFIX = ["Works", "Institute", "Clinic", "Academy", "Farms", "Studio", "Labs", "Hall"]


def word(rng, n=2):
    return "".join(rng.choice(SYL) for _ in range(n)).capitalize()


def make_person(rng, used):
    while True:
        name = f"{word(rng)} {word(rng, 3)}"
        if name not in used:
            used.add(name)
            break
    first = name.split()[0]
    cat = rng.choice(list(JOBS))
    pets = rng.sample([word(rng, 1) + s for s in ("o", "i", "a")], 2)
    p = {"name": name, "year": rng.randint(1950, 2005), "town": word(rng),
         "place_type": rng.choice(PLACE_TYPES), "job": rng.choice(JOBS[cat]), "job_cat": cat,
         "work": f"{word(rng)} {rng.choice(WORK_SUFFIX)}", "pet": rng.choice(PETS),
         "pet_names": pets, "hobby": rng.choice(HOBBIES)}
    a = "an" if p["job"][0] in "aeiou" else "a"
    p["detail"] = (f"{name} was born in {p['year']} in the {p['place_type']} town of {p['town']}. "
                   f"{first} works as {a} {p['job']} at {p['work']} and keeps two {p['pet']}s named "
                   f"{pets[0]} and {pets[1]}. In free time, {first} enjoys {p['hobby']}.")
    art = lambda w: "an" if w[0] in "aeiou" else "a"
    p["gist"] = (f"{name} is {art(cat)} {cat} from {art(p['place_type'])} {p['place_type']} town who keeps {p['pet']}s "
                 f"and enjoys {p['hobby']}.")
    p["detail_qa"] = [(f"In what year was {name} born?", str(p["year"])),
                      (f"In which town was {name} born?", p["town"]),
                      (f"Where does {name} work?", p["work"]),
                      (f"What are the names of {name}'s {p['pet']}s?", f"{pets[0]} and {pets[1]}")]
    p["gist_qa"] = [(f"What kind of work does {name} do?", cat),
                    (f"What kind of place is {name} from?", f"{art(p['place_type'])} {p['place_type']} town"),
                    (f"What animals does {name} keep?", f"{p['pet']}s")]
    return p


def gold_ok(pred, gold):
    """Correct if every key word of the gold answer appears in the prediction."""
    norm = lambda s: re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
    stop = {"a", "an", "the", "and", "town", "s"}
    g = [w.rstrip("s") for w in norm(gold) if w not in stop]
    pr = {w.rstrip("s") for w in norm(pred)}
    return all(w in pr for w in g) if g else False


LOGIC_SYL = ["wum", "yum", "zor", "bli", "tak", "fen", "rup", "gla", "mib", "dax", "kip", "vor"]


def logic_example(hops, rng, hard=False):
    """Multi-hop rule chain. hard=True: the word asked about in a False item also appears in the
    rules (as the end of an unrelated chain), so the model cannot answer by checking whether the
    word occurs in the context at all; it has to follow the chain from Rex."""
    words = set()
    while len(words) < hops + 6:
        words.add(rng.choice(LOGIC_SYL) + rng.choice(LOGIC_SYL) + "us")
    words = sorted(words)
    rng.shuffle(words)
    chain, others = words[:hops + 1], words[hops + 1:]
    rules = [f"Every {chain[i]} is a {chain[i + 1]}." for i in range(hops)]
    rules += [f"Every {others[0]} is a {others[1]}.", f"Every {others[2]} is a {others[3]}."]
    rng.shuffle(rules)
    truth = rng.random() < 0.5
    target = chain[-1] if truth else (rng.choice([others[1], others[3]]) if hard else others[4])
    return " ".join(rules) + f" Rex is a {chain[0]}.", f"Is Rex a {target}?", ("True" if truth else "False")


def prompt_read(ctx, q):
    return f"Context: {ctx}\nQuestion: {q}\nAnswer:"


def prompt_closed(q):
    return f"Question: {q}\nAnswer:"


def set_mode(model, mode):
    model.mode = mode


def generate(model, tok, prompts, max_new=16, bs=16):
    """Greedy generation. rzllm models use their current mode; Hugging Face models use .generate."""
    if hasattr(model, "split_mlp"):
        return generate_split(model, tok, prompts, max_new, bs=32)
    import torch
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for row in g[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True).split("\n")[0].strip())
    return outs


def para_qa(p):
    """The same facts, asked in wording that never appears in training."""
    n = p["name"]
    detail = [(f"{n} was born in which year?", str(p["year"])),
              (f"What is the name of the town where {n} was born?", p["town"]),
              (f"What is the name of {n}'s workplace?", p["work"]),
              (f"What are {n}'s {p['pet']}s called?", " and ".join(p["pet_names"]))]
    art = "an" if p["place_type"][0] in "aeiou" else "a"
    gist = [(f"What is {n}'s line of work?", p["job_cat"]),
            (f"{n} comes from what kind of place?", f"{art} {p['place_type']} town"),
            (f"Which kind of animal does {n} have?", f"{p['pet']}s")]
    return detail, gist


def mode_tests(model, tok, people, limit, modes):
    rng = random.Random(7)
    probe, new = people["probe"][:limit], people["test_new"][:limit]
    tests = {
        "reading_new": [(prompt_read(p["detail"], q), g) for p in new for q, g in [rng.choice(p["detail_qa"])]],
        "reading_known": [(prompt_read(p["detail"], q), g) for p in probe for q, g in [rng.choice(p["detail_qa"])]],
        "exact_recall": [(prompt_closed(q), g) for p in probe for q, g in [rng.choice(p["detail_qa"])]],
        "gist_recall": [(prompt_closed(q), g) for p in probe for q, g in [rng.choice(p["gist_qa"])]],
    }
    lrng = random.Random(9)
    tests["logic"] = [(prompt_read(c, q), a) for c, q, a in
                      (logic_example(h, lrng) for h in (2, 4, 6) for _ in range(max(10, limit // 3)))]
    tests["logic_hard"] = [(prompt_read(c, q), a) for c, q, a in
                           (logic_example(h, lrng, hard=True) for h in (2, 4, 6) for _ in range(max(10, limit // 3)))]
    prng = random.Random(11)                  # extra tests use their own random stream (older results unchanged)
    tests["exact_para"] = [(prompt_closed(q), g) for p in probe for q, g in [prng.choice(para_qa(p)[0])]]
    tests["gist_para"] = [(prompt_closed(q), g) for p in probe for q, g in [prng.choice(para_qa(p)[1])]]
    rag = []                                  # retrieval-style reading: right document among 4 distractors
    for p in new:
        docs = [p["detail"]] + [o["detail"] for o in prng.sample(people["test_new"], 5) if o is not p][:4]
        prng.shuffle(docs)
        q, g = prng.choice(p["detail_qa"])
        rag.append((prompt_read(" ".join(docs), q), g))
    tests["rag_multi"] = rag
    chat = [(f"User: What do you know about {p['name']}?\nAssistant:", p) for p in probe]
    tests["chat_gist"] = [(c, p["job_cat"]) for c, p in chat]          # gist comes through in conversation?
    tests["chat_leak"] = [(c, str(p["year"])) for c, p in chat]        # do exact details leak into it?
    res = {}
    for mode in modes:
        if mode != "orig":
            set_mode(model, mode)
        res[mode] = {}
        for name, items in tests.items():
            preds = generate(model, tok, [p for p, _ in items], max_new=40 if name.startswith("chat") else 16)
            res[mode][name] = sum(gold_ok(pr, g) for pr, (_, g) in zip(preds, items)) / len(items)
        log(mode, {k: round(v, 3) for k, v in res[mode].items()})
    return res


# --- extra tests: reasoning in plain English, text vs memory, and "not stated" questions ---
NL_PROPS = [("plays tennis", "play tennis"), ("owns a bicycle", "own a bicycle"), ("speaks French", "speak French"),
            ("likes jazz", "like jazz"), ("drinks green tea", "drink green tea"), ("reads poetry", "read poetry"),
            ("grows tomatoes", "grow tomatoes"), ("works on Fridays", "work on Fridays"),
            ("has a garden", "have a garden"), ("swims every morning", "swim every morning"),
            ("collects stamps", "collect stamps"), ("bakes bread", "bake bread"), ("wears glasses", "wear glasses"),
            ("visits the library", "visit the library"), ("rides horses", "ride horses"),
            ("plays the piano", "play the piano"), ("keeps a diary", "keep a diary"), ("eats fish", "eat fish")]
NL_NAMES = ["Omar", "Sara", "Ali", "Mona", "Yusuf", "Lina", "Karim", "Noor", "Hassan", "Rana", "Tariq", "Huda",
            "Daniel", "Emma", "Ravi", "Priya", "Chen", "Maria", "Jonas", "Aisha"]
NL_GROUPS = ["member of the chess club", "student at the music school", "nurse at the city hospital",
             "volunteer at the animal shelter", "driver for the bus company", "player in the football team"]


def logic_nl_example(hops, rng):
    """Rule chains in ordinary English (never seen in training). Yes = follow the chain; No = a 'nobody who'
    rule at the end of the chain blocks the asked property. Distractor rules use other properties."""
    props = rng.sample(NL_PROPS, hops + 4)
    chain, other = props[:hops], props[hops:]
    name, group = rng.choice(NL_NAMES), rng.choice(NL_GROUPS)
    rules = [f"Every {group} {chain[0][0]}."]
    rules += [f"Everyone who {chain[i][0]} also {chain[i + 1][0]}." for i in range(hops - 1)]
    rules += [f"Everyone who {other[1][0]} also {other[2][0]}."]
    yes = rng.random() < 0.5
    if yes:
        ask = chain[-1][1]
    else:
        rules.append(f"Nobody who {chain[-1][0]} {other[0][0]}.")
        ask = other[0][1]
    rng.shuffle(rules)
    ctx = " ".join(rules) + f" {name} is a {group}."
    q = f"Does {name} {ask}?"                    # same question form for yes and no items
    return ctx, q, "yes" if yes else "no"


ABSTAIN_Q = ["What is the name of {n}'s brother?", "What car does {n} drive?", "What is {n}'s favourite colour?",
             "Which language does {n} speak at home?", "How tall is {n}?", "What is the name of {n}'s best friend?"]
ABSTAIN_WORDS = ("not stated", "not mentioned", "not given", "unknown", "don't know", "do not know",
                 "not say", "no information", "not in the", "cannot be determined", "not known")


def yes_no(pred):
    w = re.sub(r"[^a-z ]", " ", pred.lower()).split()
    w = w[0] if w else ""
    return "yes" if w in ("yes", "true") else "no" if w in ("no", "false") else ""


def extra_tests(model, tok, people, limit, modes):
    """logic_nl: plain-English rule chains (1-3 hops). conflict_ctx / conflict_mem: a context that contradicts a
    memorised person; share of answers that follow the text / the memory. abstain: question the text does not
    answer; share of answers that say so (the model was never trained to say it, so this measures made-up answers)."""
    rng = random.Random(13)
    n = max(30, limit)
    logic = [logic_nl_example(rng.choice([1, 2, 3]), rng) for _ in range(n)]
    conflict = []
    for p in people["probe"][:limit]:
        alt = dict(p, year=p["year"] + rng.choice([-7, -4, 5, 9]), town=word(rng),
                   work=f"{word(rng)} {rng.choice(WORK_SUFFIX)}",
                   pet_names=[word(rng, 1) + "o", word(rng, 1) + "a"])
        first, art = p["name"].split()[0], ("an" if p["job"][0] in "aeiou" else "a")
        ctx = (f"{p['name']} was born in {alt['year']} in the {p['place_type']} town of {alt['town']}. "
               f"{first} works as {art} {p['job']} at {alt['work']} and keeps two {p['pet']}s named "
               f"{alt['pet_names'][0]} and {alt['pet_names'][1]}.")
        k = rng.randrange(4)
        q = [f"In what year was {p['name']} born?", f"In which town was {p['name']} born?",
             f"Where does {p['name']} work?", f"What are the names of {p['name']}'s {p['pet']}s?"][k]
        val = lambda x: [str(x["year"]), x["town"], x["work"], " and ".join(x["pet_names"])][k]
        conflict.append((prompt_read(ctx, q), val(alt), val(p)))
    abstain = []
    for p in people["test_new"][:limit]:
        abstain.append(prompt_read(p["detail"], rng.choice(ABSTAIN_Q).format(n=p["name"])))
    res = {}
    for mode in modes:
        set_mode(model, mode)
        r = {}
        preds = generate(model, tok, [prompt_read(c, q) for c, q, _ in logic], max_new=8)
        r["logic_nl"] = sum(yes_no(pr) == g for pr, (_, _, g) in zip(preds, logic)) / len(logic)
        preds = generate(model, tok, [c for c, _, _ in conflict], max_new=16)
        r["conflict_ctx"] = sum(gold_ok(pr, g) for pr, (_, g, _) in zip(preds, conflict)) / len(conflict)
        r["conflict_mem"] = sum(gold_ok(pr, m) for pr, (_, _, m) in zip(preds, conflict)) / len(conflict)
        preds = generate(model, tok, abstain, max_new=16)
        r["abstain"] = sum(any(w in pr.lower() for w in ABSTAIN_WORDS) for pr in preds) / len(abstain)
        res[mode] = r
        log(mode, {k: round(v, 3) for k, v in r.items()})
    return res


def print_extra(res):
    cols = ["logic_nl", "conflict_ctx", "conflict_mem", "abstain"]
    print(f"\n{'extra tests':26}" + "".join(f"{c:>14}" for c in cols))
    for m, r in res.items():
        print(f"{m + ': ' + MODE_NAME.get(m, m):26}" + "".join(f"{r[c]:14.2f}" for c in cols))
    print("logic_nl: plain-English rules, guessing ~0.50 | conflict_ctx/_mem: text contradicts a memorised person, "
          "share following the text / the memory | abstain: share saying the text does not answer (never trained)")


def wilson(k, n, z=1.96):
    """95% Wilson interval for k correct out of n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def fact_probe(a):
    """Real-world closed-book facts in every mode: TriviaQA and Natural Questions (open) validation questions,
    no documents. Shows how much naturally learned world knowledge sits in the knowledge MLPs vs the core."""
    from datasets import load_dataset
    ckpt = a.ckpt or W(a, f"rzllm_{a.preset}.pt")
    model, tok, _ = load_model(a, ckpt)
    model.eval()
    rng = random.Random(0)
    sets = {}
    tq = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    idx = rng.sample(range(len(tq)), min(a.limit, len(tq)))
    sets["triviaqa"] = [(tq[i]["question"], tq[i]["answer"]["aliases"] + [tq[i]["answer"]["value"]]) for i in idx]
    nq = load_dataset("google-research-datasets/nq_open", split="validation")
    idx = rng.sample(range(len(nq)), min(a.limit, len(nq)))
    sets["nq_open"] = [(nq[i]["question"], list(nq[i]["answer"])) for i in idx]
    res = {}
    for mode in (a.modes or list(MODES)):
        set_mode(model, mode)
        res[mode] = {}
        for name, qa in sets.items():
            preds = generate(model, tok, [prompt_closed(q[0].upper() + q[1:] + ("" if q.endswith("?") else "?"))
                                          for q, _ in qa], max_new=12)
            k = sum(any(gold_ok(pr, g) for g in golds if g.strip()) for pr, (_, golds) in zip(preds, qa))
            lo, hi = wilson(k, len(qa))
            res[mode][name] = {"acc": k / len(qa), "ci95": [lo, hi], "n": len(qa)}
            log(f"{mode} {name}: {k / len(qa):.3f} [{lo:.3f}, {hi:.3f}]")
            if a.show:
                for (q, golds), pr in list(zip(qa, preds))[:a.show]:
                    print(f"   Q: {q} | gold: {golds[0]} | {mode}: {pr.strip()[:60]}")
    out = W(a, "facts_" + os.path.basename(ckpt).replace(".pt", ".json"))
    json.dump(res, open(out, "w"), indent=2)
    print(f"\n{'closed-book real-world facts':30}" + "".join(f"{n:>22}" for n in sets))
    for m, r in res.items():
        print(f"{m + ': ' + MODE_NAME.get(m, m):30}" + "".join(
            f"{r[n]['acc']:8.3f} [{r[n]['ci95'][0]:.3f},{r[n]['ci95'][1]:.3f}]" for n in sets))
    print("answer counted correct if all key words of any accepted answer appear in the reply (12 tokens)")
    log(f"saved {out}")


def extra_cmd(a):
    ckpt = a.ckpt or W(a, f"rzllm_{a.preset}.pt")
    model, tok, _ = load_model(a, ckpt)
    model.eval()
    people = json.load(open(W(a, "data", "people.json")))
    log(f"extra tests on {ckpt}")
    res = extra_tests(model, tok, people, a.limit, a.modes or list(MODES))
    out = W(a, "extra_" + os.path.basename(ckpt).replace(".pt", ".json"))
    json.dump(res, open(out, "w"), indent=2)
    log(f"saved {out}")
    print_extra(res)


def generate_split(model, tok, prompts, max_new=16, bs=32, first_line=True):
    import torch
    outs = []
    eos, pad = tok.eos_token_id, tok.pad_token_id
    for i in range(0, len(prompts), bs):
        enc = [tok(p, add_special_tokens=False)["input_ids"][-(SEQ - max_new):] for p in prompts[i:i + bs]]
        T = max(len(e) for e in enc)
        x = torch.full((len(enc), T), pad, dtype=torch.long)
        m = torch.zeros((len(enc), T), dtype=torch.long)
        for j, e in enumerate(enc):                        # left padding
            x[j, T - len(e):], m[j, T - len(e):] = torch.tensor(e), 1
        x, m = x.to(model.device), m.to(model.device)
        done = torch.zeros(len(enc), dtype=torch.bool, device=model.device)
        new = []
        with torch.no_grad():
            for _ in range(max_new):
                with autocast():
                    nxt = model(x, attn_mask=m)[:, -1].argmax(-1)
                nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
                new.append(nxt)
                done |= nxt == eos
                x = torch.cat([x, nxt[:, None]], 1)
                m = torch.cat([m, torch.ones_like(nxt)[:, None]], 1)
                if done.all():
                    break
        for row in torch.stack(new, 1).tolist():
            row = [t for t in row if t not in (pad, eos)]
            text = tok.decode(row, skip_special_tokens=True)
            outs.append((text.split("\n")[0] if first_line else text.split("\nUser:")[0]).strip())
    return outs


TOKENIZER = "HuggingFaceTB/SmolLM2-360M"   # 49k English BPE, supported by llama.cpp
PRESETS = {
    #        width  layers heads kv   core / full / gist MLP width            pretraining  batch accum  lr
    "tiny":  dict(d=384, L=8, heads=6, kv=2, core_ff=384, full_ff=1152, gist_ff=192,
                  tokens=200_000_000, batch=16, accum=4, lr=1e-3),
    "small": dict(d=768, L=16, heads=12, kv=4, core_ff=768, full_ff=2304, gist_ff=384,
                  tokens=3_000_000_000, batch=4, accum=16, lr=8e-4),
    "base":  dict(d=1024, L=24, heads=16, kv=4, core_ff=1024, full_ff=3072, gist_ff=512,
                  tokens=8_000_000_000, batch=4, accum=16, lr=6e-4),
}
SEQ = 1024
# pretraining streams: (share of micro-batches, modes, mode probabilities)
STREAMS = {"raw":        (0.80, ["y", "n"], [0.7, 0.3]),
           "lessons":    (0.03, ["s", "n"], [0.7, 0.3]),
           "reasoning":  (0.10, ["n", "y", "s"], [0.6, 0.2, 0.2]),
           "logic_hard": (0.07, ["n", "y", "s"], [0.6, 0.2, 0.2])}


def W(a, *p):
    return os.path.join(a.work, *p)


# ============================================================================
# Step 1: teacher data (Qwen3-8B through any OpenAI-compatible server)
# ============================================================================
PROMPT_LESSON = """Rewrite the passage below as a short lesson (3-6 sentences) in plain words.
Say what kind of thing the main subject is, what it does or is for, and the general ideas,
causes and consequences, and why they matter.
Drop names, dates, numbers and other specific details: keep only what would still be true
and useful without them.

Passage:
{p}

Lesson: /no_think"""

PROMPT_READ = """Read the passage and write 2 questions that can be answered only from the passage,
each with a short answer (a few words). Reply only with JSON:
{{"qa": [{{"q": "...", "a": "..."}}, {{"q": "...", "a": "..."}}]}}

Passage:
{p} /no_think"""

PROMPT_EXPLAIN = """Explain step by step the main cause-and-effect or reasoning in this passage,
as a short numbered chain of reasoning ending with one-sentence conclusion.

Passage:
{p} /no_think"""

PROMPT_MATH = """Solve this problem step by step. End with a final line: "Answer: <number>".

Problem: {q} /no_think"""


def chat(endpoint, model, prompt, max_tokens=600, temperature=0.7):
    """Ask the teacher. Ollama (port 11434) uses its native API so thinking can be switched off."""
    prompt_clean = prompt.replace(" /no_think", "")
    if "11434" in endpoint:
        base = endpoint.split("/v1")[0].rstrip("/")
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt_clean}],
                           "stream": False, "think": False,
                           "options": {"num_predict": max_tokens, "temperature": temperature}}).encode()
        req = urllib.request.Request(base + "/api/chat", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            text = json.loads(r.read())["message"]["content"] or ""
    else:   # vLLM / other OpenAI-compatible servers
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt_clean}],
                           "max_tokens": max_tokens, "temperature": temperature,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", body,
                                     {"Content-Type": "application/json", "Authorization": "Bearer none"})
        with urllib.request.urlopen(req, timeout=600) as r:
            text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_qa(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return []
    try:
        qa = json.loads(m.group(0)).get("qa", [])
        return [(x["q"].strip(), x["a"].strip()) for x in qa if x.get("q") and x.get("a")]
    except Exception:
        return []


def teacher(a):
    from datasets import load_dataset
    os.makedirs(W(a, "teacher"), exist_ok=True)
    out_p, out_m = W(a, "teacher", "passages.jsonl"), W(a, "teacher", "math.jsonl")
    done_p = sum(1 for _ in open(out_p)) if os.path.exists(out_p) else 0
    done_m = sum(1 for _ in open(out_m)) if os.path.exists(out_m) else 0
    lock = threading.Lock()
    t0, count = time.time(), [0]

    def write(path, rec):
        with lock:
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            count[0] += 1
            if count[0] <= 5 or count[0] % 20 == 0:
                log(f"{count[0]} teacher items saved ({count[0] / (time.time() - t0) * 3600:.0f}/hour)")

    def do_passage(text):
        try:
            rec = {"passage": text,
                   "lesson": chat(a.endpoint, a.model, PROMPT_LESSON.format(p=text), 300),
                   "qa": parse_qa(chat(a.endpoint, a.model, PROMPT_READ.format(p=text), 300)),
                   "explain": chat(a.endpoint, a.model, PROMPT_EXPLAIN.format(p=text), 400)}
            if rec["lesson"] and rec["qa"]:
                write(out_p, rec)
        except Exception as e:
            log("skip passage:", str(e)[:120])

    def do_math(x):
        try:
            sol = chat(a.endpoint, a.model, PROMPT_MATH.format(q=x["question"]), 700, 0.3)
            gold = x["answer"].split("####")[-1].strip().replace(",", "")
            m = re.findall(r"Answer:\s*\$?(-?[\d,\.]+)", sol)
            if m and m[-1].replace(",", "").rstrip(".") == gold:      # keep only correct solutions
                write(out_m, {"question": x["question"], "solution": sol})
        except Exception as e:
            log("skip math:", str(e)[:120])

    if a.lessons_only:
        return lessons_only(a)
    with ThreadPoolExecutor(a.workers) as pool:
        if done_m < a.n_math:
            gsm = load_dataset("openai/gsm8k", "main", split="train")
            todo = list(gsm)[done_m:a.n_math]
            for x in todo:
                pool.submit(do_math, x)
            log(f"queued {len(todo)} maths problems ({done_m} already done); "
                f"first results in a few minutes, progress every 20 items")
        if done_p < a.n_passages:
            log(f"streaming web passages ({done_p} already done) ...")
            fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
            # same documents as the start of the pretraining stream: each passage then exists
            # both as raw detail (-> full MLP) and as Qwen's lesson (-> gist MLP)
            n, futures = 0, []
            for x in fw:
                t = x["text"].strip()
                if not (400 < len(t) < 2500):
                    continue
                n += 1
                if n <= done_p:
                    continue
                futures.append(pool.submit(do_passage, t))
                if len(futures) > a.workers * 4:            # keep the queue short
                    futures.pop(0).result()
                if n >= a.n_passages:
                    break
    log("teacher data done")


def lesson_ok(text):
    """Keep lessons that are a sensible length and mostly free of specific details."""
    return 150 < len(text) < 1500 and len(re.findall(r"\d+", text)) <= 2


def lessons_only(a):
    """Extra gist lessons: one teacher call per passage (3x faster than the full teacher step).
    Uses web passages after the ones already in passages.jsonl, so nothing is repeated."""
    from datasets import load_dataset
    out = W(a, "teacher", "lessons.jsonl")
    used = sum(1 for _ in open(W(a, "teacher", "passages.jsonl"))) \
        if os.path.exists(W(a, "teacher", "passages.jsonl")) else 0
    done = sum(1 for _ in open(out)) if os.path.exists(out) else 0
    seen = [0]
    if os.path.exists(out):
        with open(out) as f:
            seen[0] = max([json.loads(l).get("n", 0) for l in f] or [0])
    skip = max(seen[0], int(used * 1.3))      # passages.jsonl skipped some failed items; stay past them
    lock, t0, count = threading.Lock(), time.time(), [0]
    log(f"{done} extra lessons already saved; target {a.lessons_only}; skipping the first {skip} passages")

    def do(n, text):
        try:
            lesson = chat(a.endpoint, a.model, PROMPT_LESSON.format(p=text), 300)
            if lesson_ok(lesson):
                with lock:
                    with open(out, "a") as f:
                        f.write(json.dumps({"n": n, "lesson": lesson}) + "\n")
                    count[0] += 1
                    if count[0] <= 5 or count[0] % 50 == 0:
                        log(f"{done + count[0]} lessons ({count[0] / (time.time() - t0) * 3600:.0f}/hour)")
        except Exception as e:
            log("skip lesson:", str(e)[:120])

    fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    n, futures = 0, []
    with ThreadPoolExecutor(a.workers) as pool:
        for x in fw:
            t = x["text"].strip()
            if not (400 < len(t) < 2500):
                continue
            n += 1
            if n <= skip:
                continue
            futures.append(pool.submit(do, n, t))
            if len(futures) > a.workers * 4:
                futures.pop(0).result()
            if done + count[0] >= a.lessons_only:
                break
    log(f"extra lessons done: {done + count[0]}")


# ============================================================================
# Step 2: data (token streams for pretraining, examples for finetuning)
# ============================================================================
def load_tok():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def write_stream(path, texts, tok, max_tokens):
    import numpy as np
    eos, total, buf = tok.eos_token_id, 0, []
    with open(path, "wb") as f:
        batch = []
        for t in texts:
            batch.append(t)
            if len(batch) == 1000:
                for ids in tok(batch, add_special_tokens=False)["input_ids"]:
                    buf.extend(ids + [eos])
                batch = []
                np.array(buf, dtype=np.uint16).tofile(f)
                total += len(buf)
                buf = []
                if total >= max_tokens:
                    break
        if batch and total < max_tokens:
            for ids in tok(batch, add_special_tokens=False)["input_ids"]:
                buf.extend(ids + [eos])
            np.array(buf, dtype=np.uint16).tofile(f)
            total += len(buf)
    log(f"{os.path.basename(path)}: {total / 1e6:.1f}M tokens")


def data(a):
    from datasets import load_dataset
    cfg = PRESETS[a.preset]
    os.makedirs(W(a, "data"), exist_ok=True)
    tok = load_tok()
    rng = random.Random(0)

    teach = [json.loads(l) for l in open(W(a, "teacher", "passages.jsonl"))] \
        if os.path.exists(W(a, "teacher", "passages.jsonl")) else []
    math_ = [json.loads(l) for l in open(W(a, "teacher", "math.jsonl"))] \
        if os.path.exists(W(a, "teacher", "math.jsonl")) else []
    log(f"teacher items: {len(teach)} passages, {len(math_)} maths solutions")

    # --- pretraining streams ---
    if not os.path.exists(W(a, "data", "raw.bin")):
        fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        write_stream(W(a, "data", "raw.bin"), (x["text"] for x in fw), tok, int(cfg["tokens"] * 0.85))
    lessons = [t["lesson"] for t in teach]
    if os.path.exists(W(a, "teacher", "lessons.jsonl")):                 # extra lessons (teacher --lessons-only)
        extra = [json.loads(l)["lesson"] for l in open(W(a, "teacher", "lessons.jsonl"))]
        lessons += extra
        log(f"extra lessons: {len(extra)}")
    random.Random(5).shuffle(lessons)                 # own seed: the other data stay identical
    write_stream(W(a, "data", "lessons.bin"), lessons, tok, 10 ** 12)
    n_tok = os.path.getsize(W(a, "data", "lessons.bin")) / 2
    if n_tok:
        log(f"lessons: {len(lessons)} -> each seen about {STREAMS['lessons'][0] * cfg['tokens'] / n_tok:.0f} "
            f"times in {a.preset} pretraining")
    reasoning = [t["explain"] for t in teach] + \
        [f"Question: {m['question']}\nAnswer: {m['solution']}" for m in math_]
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    reasoning += [f"Question: {x['question']}\nAnswer: {x['answer']}" for x in gsm]
    n_logic = 1000 if a.preset == "tiny" else 600000              # knowledge-free logic, 1-8 hops,
    for _ in range(n_logic * (1 if a.preset != "tiny" else 20)):  # longer chains more often
        c, q, ans = logic_example(rng.choice([1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 8]), rng, hard=rng.random() < 0.5)
        reasoning.append(prompt_read(c, q) + " " + ans)
    rng.shuffle(reasoning)
    write_stream(W(a, "data", "reasoning.bin"), reasoning, tok, 10 ** 12)

    hard = []
    for _ in range(400000):                     # hard logic only: no word-overlap shortcut
        c, q, ans = logic_example(rng.choice([1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 8]), rng, hard=True)
        hard.append(prompt_read(c, q) + " " + ans)
    write_stream(W(a, "data", "logic_hard.bin"), hard, tok, 10 ** 12)

    # --- finetuning examples ---
    used = set()
    probe = [make_person(rng, used) for _ in range(1000)]
    reading_people = [make_person(rng, used) for _ in range(6000)]
    test_new = [make_person(rng, used) for _ in range(300)]
    read = []
    for p in reading_people:
        for q, ans in rng.sample(p["detail_qa"], 2) + rng.sample(p["gist_qa"], 1):
            read.append((prompt_read(p["detail"], q), ans))
    for t in teach:
        for q, ans in t["qa"]:
            read.append((prompt_read(t["passage"], q), ans))
    squad = load_dataset("rajpurkar/squad", split="train").shuffle(seed=0).select(range(10000))
    read += [(prompt_read(x["context"], x["question"]), x["answers"]["text"][0]) for x in squad]
    for _ in range(5000):
        c, q, ans = logic_example(rng.choice([1, 2, 3, 4, 5]), rng, hard=rng.random() < 0.5)
        read.append((prompt_read(c, q), ans))
    rng.shuffle(read)

    chat_ex = []
    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    for i, x in enumerate(uc):
        if i >= 20000:
            break
        msgs = x["messages"]
        if len(msgs) >= 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
            chat_ex.append((f"User: {msgs[0]['content']}\nAssistant:", msgs[1]["content"]))
    chat_ex += [(f"Question: {m['question']}\nAnswer:", m["solution"]) for m in math_]

    full, gist = [], []
    for p in probe:
        full.append(("", p["detail"]))
        full += [(prompt_closed(q), ans) for q, ans in p["detail_qa"] + p["gist_qa"]]
        gist.append(("", p["gist"]))
        gist += [(prompt_closed(q), ans) for q, ans in p["gist_qa"]]

    with open(W(a, "data", "people.json"), "w") as f:
        json.dump({"probe": probe, "test_new": test_new}, f)
    with open(W(a, "data", "finetune.json"), "w") as f:
        json.dump({"read": read, "chat": chat_ex, "full": full, "gist": gist}, f)
    log(f"finetune: read {len(read)}, chat {len(chat_ex)}, full {len(full)}, gist {len(gist)}")
    log("data ready")
    os._exit(0)     # the streaming web dataset leaves threads that can crash Python at normal exit


# ============================================================================
# Model: attention + split MLP (core / full / gist) in every layer
# ============================================================================
def build(cfg, vocab):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    d, L, H, KV = cfg["d"], cfg["L"], cfg["heads"], cfg["kv"]
    hd = d // H
    out_std = 0.02 / math.sqrt(2 * L)

    class RMSNorm(nn.Module):
        def __init__(s):
            super().__init__()
            s.weight = nn.Parameter(torch.ones(d))

        def forward(s, x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(x.dtype) * s.weight.to(x.dtype)

    class SwiGLU(nn.Module):
        def __init__(s, ff):
            super().__init__()
            s.w1, s.w3, s.w2 = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False), nn.Linear(ff, d, bias=False)
            for w in (s.w1, s.w3):
                nn.init.normal_(w.weight, std=0.02)
            nn.init.normal_(s.w2.weight, std=out_std)

        def forward(s, x):
            return s.w2(F.silu(s.w1(x)) * s.w3(x))

    def rope(x, cos, sin):                      # x [B,h,T,hd]; cos/sin [B,1,T,hd/2] (Llama convention)
        x1, x2 = x.float().chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).to(x.dtype)

    class Attention(nn.Module):
        def __init__(s):
            super().__init__()
            s.q, s.k = nn.Linear(d, H * hd, bias=False), nn.Linear(d, KV * hd, bias=False)
            s.v, s.o = nn.Linear(d, KV * hd, bias=False), nn.Linear(H * hd, d, bias=False)
            for w in (s.q, s.k, s.v):
                nn.init.normal_(w.weight, std=0.02)
            nn.init.normal_(s.o.weight, std=out_std)

        def forward(s, x, cos, sin, mask):
            B, T, _ = x.shape
            q = s.q(x).view(B, T, H, hd).transpose(1, 2)
            k = s.k(x).view(B, T, KV, hd).transpose(1, 2)
            v = s.v(x).view(B, T, KV, hd).transpose(1, 2)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            if H != KV:
                k, v = k.repeat_interleave(H // KV, dim=1), v.repeat_interleave(H // KV, dim=1)
            if mask is None:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            return s.o(y.transpose(1, 2).reshape(B, T, H * hd))

    class LoRALinear(nn.Module):
        """A frozen linear layer plus a trainable low-rank update B @ A (the LoRA baseline for data modules)."""
        def __init__(s, base, r):
            super().__init__()
            s.base, s.r, s.scale = base, r, 2.0            # alpha = 2r, the usual choice
            s.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
            s.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

        def forward(s, x):
            return s.base(x) + F.linear(F.linear(x, s.A), s.B) * s.scale

    LORA_TARGETS = [("attn", "q"), ("attn", "k"), ("attn", "v"), ("attn", "o"),
                    ("core", "w1"), ("core", "w3"), ("core", "w2")]

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.n1, s.n2 = RMSNorm(), RMSNorm()
            s.attn = Attention()
            s.core = SwiGLU(cfg["core_ff"])
            s.full = SwiGLU(cfg["full_ff"])
            s.gist = SwiGLU(cfg["gist_ff"])
            s.shard = None                       # optional data-module shard (added in any mode when loaded)

        def forward(s, x, cos, sin, mask, mode, distill):
            x = x + s.attn(s.n1(x), cos, sin, mask)
            h = s.n2(x)
            out, aux = s.core(h), None
            if mode == "y":
                f = s.full(h)
                out = out + f
                if distill:                      # gist learns a compressed copy of the full MLP
                    g = s.gist(h).float()
                    ft = f.detach().float()
                    aux = (g - ft).pow(2).mean() / ft.pow(2).mean().clamp_min(1e-6)
            elif mode == "s":
                out = out + s.gist(h)
            if s.shard is not None:
                out = out + s.shard(h)
            return x + out, aux

    class RZLLM(nn.Module):
        split_mlp = True

        def __init__(s):
            super().__init__()
            s.cfg = cfg
            s.emb = nn.Embedding(vocab, d)
            nn.init.normal_(s.emb.weight, std=0.02)
            s.blocks = nn.ModuleList([Block() for _ in range(L)])
            s.norm = RMSNorm()
            inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
            f = torch.outer(torch.arange(4 * SEQ).float(), inv)
            s.register_buffer("cos", f.cos(), persistent=False)
            s.register_buffer("sin", f.sin(), persistent=False)
            s.mode = "n"

        @property
        def device(s):
            return s.emb.weight.device

        def new_gist(s, ff):
            """Replace every layer's gist MLP with a fresh one of width ff (gist-sweep)."""
            for blk in s.blocks:
                blk.gist = SwiGLU(ff).to(s.device)

        # A data-module shard is either a small knowledge MLP per layer (shard_kind "mlp", size = width)
        # or, as the baseline, LoRA adapters on attention and the reasoning core (shard_kind "lora", size = rank).
        shard_kind = "mlp"

        def _lora_layers(s):
            for i, blk in enumerate(s.blocks):
                for part, name in LORA_TARGETS:
                    yield i, part, name, getattr(blk, part)

        def new_shard(s, ff):
            """Attach a fresh data-module shard to every layer (an MLP of width ff, or LoRA of rank ff)."""
            s.drop_shard()
            if s.shard_kind == "lora":
                for _, _, name, mod in s._lora_layers():
                    setattr(mod, name, LoRALinear(getattr(mod, name), ff))
            else:
                for blk in s.blocks:
                    blk.shard = SwiGLU(ff).to(s.device)

        def drop_shard(s):
            for blk in s.blocks:
                blk.shard = None
            for _, _, name, mod in s._lora_layers():
                if isinstance(getattr(mod, name), LoRALinear):
                    setattr(mod, name, getattr(mod, name).base)

        def shard_params(s):
            if s.shard_kind == "lora":
                return [p for _, _, name, mod in s._lora_layers() for p in (getattr(mod, name).A, getattr(mod, name).B)]
            return [p for blk in s.blocks if blk.shard is not None for p in blk.shard.parameters()]

        def shard_state(s):
            if s.shard_kind == "lora":
                return {f"{i}.{part}.{name}.{ab}": getattr(getattr(mod, name), ab).detach().to("cpu", torch.bfloat16).clone()
                        for i, part, name, mod in s._lora_layers() for ab in ("A", "B")}
            return {f"{i}.{k}": v.detach().to("cpu", torch.bfloat16).clone()
                    for i, blk in enumerate(s.blocks) for k, v in blk.shard.state_dict().items()}

        def load_shard(s, state, ff):
            s.new_shard(ff)
            if s.shard_kind == "lora":
                with torch.no_grad():
                    for i, part, name, mod in s._lora_layers():
                        lo = getattr(mod, name)
                        lo.A.copy_(state[f"{i}.{part}.{name}.A"].float())
                        lo.B.copy_(state[f"{i}.{part}.{name}.B"].float())
                return
            for i, blk in enumerate(s.blocks):
                blk.shard.load_state_dict({k.split(".", 1)[1]: v.float() for k, v in state.items()
                                           if k.split(".", 1)[0] == str(i)})

        def forward(s, idx, mode=None, targets=None, attn_mask=None, distill=False):
            """attn_mask [B,T] (1 = token, 0 = left padding) for batched generation; None = plain causal."""
            mode = mode or s.mode
            B, T = idx.shape
            if attn_mask is None:
                pos = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
                mask = None
            else:
                pos = (attn_mask.cumsum(1) - 1).clamp(min=0)
                causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
                mask = causal[None] & attn_mask.bool()[:, None, :]
                mask = (mask | torch.eye(T, dtype=torch.bool, device=idx.device)[None]).unsqueeze(1)
            cos, sin = s.cos[pos].unsqueeze(1), s.sin[pos].unsqueeze(1)
            x = s.emb(idx)
            auxs = []
            for blk in s.blocks:
                x, a = blk(x, cos, sin, mask, mode, distill)
                if a is not None:
                    auxs.append(a)
            logits = s.norm(x) @ s.emb.weight.t().to(x.dtype)
            if targets is None:
                return logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=-100)
            aux = torch.stack(auxs).mean() if auxs else loss.new_zeros(())
            return loss, aux

    return RZLLM()


def part_params(model):
    """Parameters of the core (everything except the full and gist MLPs), the full MLPs, the gist MLPs."""
    core, full, gist = [], [], []
    for n, p in model.named_parameters():
        (full if ".full." in n else gist if ".gist." in n else core).append(p)
    return core, full, gist


def sizes(model, vocab):
    cfg = model.cfg
    c, f, g = (sum(p.numel() for p in ps) for ps in part_params(model))
    attn_ctx = 2 * 2 * (SEQ / 2) * cfg["d"] * cfg["L"]        # attention scores at average causal context
    fl = lambda n: (2 * n + attn_ctx) / 1e9                    # forward GFLOPs per token (tied head counted once)
    return {"params": {"n": c, "s": c + g, "y": c + f, "total": c + f + g},
            "mb_bf16": {"n": c * 2 / 1e6, "s": (c + g) * 2 / 1e6, "y": (c + f) * 2 / 1e6,
                        "gist_int8": c * 2 / 1e6 + g / 1e6},
            "gflops_per_token": {"n": fl(c), "s": fl(c + g), "y": fl(c + f)}}


def print_sizes(sz):
    log("params:  " + "  ".join(f"{m}: {sz['params'][m] / 1e6:.0f}M ({sz['mb_bf16'][m]:.0f} MB)" for m in MODES))
    log("compute: " + "  ".join(f"{m}: {sz['gflops_per_token'][m]:.2f} GFLOPs/token "
                                f"({sz['gflops_per_token'][m] / sz['gflops_per_token']['y']:.0%})" for m in MODES))


def save(path, model, opt, step, extra=None):
    import torch
    torch.save({"model": model.state_dict(), "opt": opt.state_dict() if opt else None, "step": step,
                **(extra or {})}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_model(a, path, dev="cuda"):
    import torch
    tok = load_tok()
    model = build(PRESETS[a.preset], len(tok)).to(dev)
    st = torch.load(path, map_location="cpu")
    model.load_state_dict(st["model"])
    return model, tok, st


def quantize_int8_(module):
    """Round all weight matrices of a module to int8 (per-row absmax) in place: simulates 8-bit storage."""
    import torch
    with torch.no_grad():
        for p in module.parameters():
            if p.dim() == 2:
                scale = p.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
                p.copy_((p / scale).round().clamp(-127, 127) * scale)


# ============================================================================
# Pretraining
# ============================================================================
def open_streams(a):
    out = {}
    for k in STREAMS:
        p = W(a, "data", f"{k}.bin")
        if os.path.exists(p) and os.path.getsize(p) > 2 * (SEQ + 2):
            out[k] = np.memmap(p, dtype=np.uint16, mode="r")
    if "raw" not in out:
        raise SystemExit(f"no data: run  python rzllm.py data --preset {a.preset}")
    return out


def check(model, tok, raw, hold, dev):
    """Held-out web loss in each mode (y should be clearly below n: knowledge sits in the full MLP),
    and multi-hop logic in mode n, easy and hard (hard has no word-overlap shortcut)."""
    import torch
    model.eval()
    out = {}
    r = np.random.default_rng(7)
    ix = r.integers(len(raw) - hold, len(raw) - SEQ - 1, 16)
    x = torch.from_numpy(np.stack([raw[i:i + SEQ + 1] for i in ix]).astype(np.int64)).to(dev)
    t_id = tok(" True", add_special_tokens=False)["input_ids"][0]
    f_id = tok(" False", add_special_tokens=False)["input_ids"][0]
    with torch.no_grad():
        for m in MODES:
            tot = 0.0
            for j in range(0, 16, 4):
                with autocast():
                    loss, _ = model(x[j:j + 4, :-1], m, x[j:j + 4, 1:])
                tot += loss.item() / 4
            out[f"web_{m}"] = tot
        lrng = random.Random(99)
        for hard in (False, True):
            for hops in (2, 4, 6, 8):
                ok = 0
                for _ in range(100):
                    c, q, ans = logic_example(hops, lrng, hard=hard)
                    ids = torch.tensor([tok(prompt_read(c, q), add_special_tokens=False)["input_ids"]], device=dev)
                    with autocast():
                        lg = model(ids, "n")[0, -1]
                    ok += ("True" if lg[t_id] > lg[f_id] else "False") == ans
                out[f"logic{hops}{'h' if hard else ''}"] = ok / 100
    model.train()
    return out


def pretrain(a):
    import torch
    cfg = dict(PRESETS[a.preset])
    if a.tokens:
        cfg["tokens"] = a.tokens
    if a.micro:                                   # less GPU memory, same tokens per step (same training)
        cfg["accum"] = cfg["batch"] * cfg["accum"] // a.micro
        cfg["batch"] = a.micro
        log(f"micro-batch {cfg['batch']} x accum {cfg['accum']}")
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    tok = load_tok()
    model = build(cfg, len(tok)).to(dev)
    print_sizes(sizes(model, len(tok)))
    streams = open_streams(a)
    names = list(streams)
    weights = [STREAMS[k][0] for k in names]
    log("streams:", {k: f"{len(streams[k]) / 1e6:.0f}M tokens" for k in names})
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.95), fused=True)
    tps = cfg["batch"] * cfg["accum"] * SEQ
    steps = cfg["tokens"] // tps
    warm = max(1, steps // 100)
    hold = 2_000_000                                    # last 2M web tokens are never trained on
    tag = "_dense" if a.dense else ""
    if a.dense:
        log("DENSE control: the full MLP is used in every batch (a normal model with the same parameters and data)")
    ck = W(a, f"pretrain_{a.preset}{tag}.pt")
    start = 1
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cpu")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start = st["step"] + 1
        log(f"resuming at step {start}")
    log(f"{steps} steps x {tps} tokens = {steps * tps / 1e9:.2f}B tokens")
    np.random.seed(start)

    def batch(name):
        d = streams[name]
        end = len(d) - SEQ - 1 - (hold if name == "raw" else 0)
        ix = np.random.randint(0, end, cfg["batch"])
        x = torch.from_numpy(np.stack([d[i:i + SEQ + 1] for i in ix]).astype(np.int64)).to(dev, non_blocking=True)
        return x[:, :-1], x[:, 1:]

    run, t0, seen = {}, time.time(), 0
    model.train()
    for step in range(start, steps + 1):
        f = min(1.0, step / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * f
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg["accum"]):
            name = random.choices(names, weights)[0]
            mode = "y" if a.dense else random.choices(STREAMS[name][1], STREAMS[name][2])[0]
            x, y = batch(name)
            distill = mode == "y" and a.gist_distill > 0 and not a.dense
            with autocast():
                loss, aux = model(x, mode, y, distill=distill)
            ((loss + a.gist_distill * aux) / cfg["accum"]).backward()
            key = f"{name}_{mode}"
            run[key] = loss.item() if key not in run else 0.98 * run[key] + 0.02 * loss.item()
            if distill:
                run["gist_copy"] = aux.item() if "gist_copy" not in run else 0.98 * run["gist_copy"] + 0.02 * aux.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        seen += tps
        if step % 50 == 0:
            el = time.time() - t0
            keys = [k for k in ("raw_y", "raw_n", "lessons_s", "reasoning_n", "logic_hard_n", "gist_copy") if k in run]
            log(f"step {step}/{steps}  " + "  ".join(f"{k} {run[k]:.3f}" for k in keys) +
                f"  {seen / el / 1e3:.1f}k tok/s  eta {(steps - step) * tps / (seen / el) / 3600:.1f}h")
        if step % a.save_every == 0 or step == steps:
            save(ck, model, opt, step)
        if step % a.check_every == 0 or step == steps:
            c = check(model, tok, streams["raw"], hold, dev)
            log("check: " + "  ".join(f"{k} {v:.3f}" for k, v in c.items()) +
                f"   (knowledge gap web_n - web_y = {c['web_n'] - c['web_y']:+.3f})")
    save(W(a, f"pretrained_{a.preset}{tag}.pt"), model, None, steps)
    log(f"pretraining done -> python rzllm.py finetune --preset {a.preset}" if not a.dense else
        f"dense control done -> python rzllm.py eval --preset {a.preset} --ckpt {W(a, f'pretrained_{a.preset}_dense.pt')} "
        f"--modes y --bench")


# ============================================================================
# Finetuning
# ============================================================================
def finetune(a):
    import torch
    dev = "cuda"
    random.seed(0)
    init = a.init or W(a, f"pretrained_{a.preset}.pt")
    model, tok, st = load_model(a, init)
    log(f"finetuning from {init} (pretraining step {st.get('step', '?')})")
    core, full, gist = part_params(model)
    opt = torch.optim.AdamW([{"params": core, "base": a.lr_core}, {"params": full, "base": a.lr_know},
                             {"params": gist, "base": a.lr_know}], lr=a.lr_core, betas=(0.9, 0.95), weight_decay=0.0)
    ex = json.load(open(W(a, "data", "finetune.json")))
    hrng = random.Random(1234)                           # separate from the test items (Random(9))
    ex["read"] = ex["read"] + [(prompt_read(c, q), ans) for c, q, ans in
                               (logic_example(hrng.choice([1, 2, 3, 4, 5, 6]), hrng, hard=True) for _ in range(20000))]
    eos, pad = tok.eos_token_id, tok.pad_token_id

    def batch(kind, n):
        rows = []
        for prompt, ans in (random.choice(ex[kind]) for _ in range(n)):
            p = tok(prompt, add_special_tokens=False)["input_ids"] if prompt else []
            t = tok((" " if prompt else "") + ans, add_special_tokens=False)["input_ids"] + [eos]
            rows.append(((p + t)[:SEQ], ([-100] * len(p) + t)[:SEQ]))
        T = max(len(r[0]) for r in rows)
        x, y = torch.full((n, T), pad), torch.full((n, T), -100)
        for i, (ids, lab) in enumerate(rows):                # right padding: causal attention never sees it
            x[i, :len(ids)], y[i, :len(lab)] = torch.tensor(ids), torch.tensor(lab)
        return x.to(dev), y.to(dev)

    raw = open_streams(a)["raw"]

    def web_batch(n=None):                               # replay: web text keeps the full MLP's general knowledge
        n = n or getattr(a, "web_n", 4)
        ix = np.random.randint(0, len(raw) - 2_000_000 - SEQ - 1, n)   # never the held-out tail
        xx = torch.from_numpy(np.stack([raw[i:i + SEQ + 1] for i in ix]).astype(np.int64)).to(dev)
        return xx, xx.clone()

    r = a.replay                                         # share of steps for EACH of web (y) and web_gist (s)
    rest = 1 - 2 * r
    kinds, w = ["read", "chat", "full", "gist", "web", "web_gist"], \
        [0.36 * rest, 0.14 * rest, 0.30 * rest, 0.20 * rest, r, r]
    keep = {"full": {id(p) for p in full}, "gist": {id(p) for p in gist}, "web": {id(p) for p in full},
            "web_gist": {id(p) for p in gist}}
    warm = max(1, a.steps // 20)
    run, t0 = {}, time.time()
    model.train()
    for step in range(1, a.steps + 1):
        f = min(1.0, step / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = g["base"] * f
        opt.zero_grad(set_to_none=True)
        kind = random.choices(kinds, w)[0]
        for _ in range(a.accum):
            mode = {"full": "y", "gist": "s", "web": "y", "web_gist": "s"}.get(kind) or \
                random.choices(["n", "y", "s"], [0.5, 0.25, 0.25])[0]
            x, y = web_batch() if kind in ("web", "web_gist") else batch(kind, a.bsz)
            with autocast():
                loss, _ = model(x[:, :-1], mode, y[:, 1:])
            (loss / a.accum).backward()
        if kind in keep:                                 # facts (and web replay) only go into the knowledge MLP
            for p in model.parameters():
                if id(p) not in keep[kind]:
                    p.grad = None
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
        opt.step()
        run[kind] = loss.item() if kind not in run else 0.95 * run[kind] + 0.05 * loss.item()
        if step % 50 == 0:
            log(f"finetune {step}/{a.steps}  " + "  ".join(f"{k} {v:.3f}" for k, v in sorted(run.items())) +
                f"  eta {(a.steps - step) * (time.time() - t0) / step / 60:.0f}m")
    save(W(a, f"rzllm_{a.preset}.pt"), model, None, a.steps)
    log(f"finetuning done -> python rzllm.py eval --preset {a.preset} --bench --gist-int8")


# ============================================================================
# Reference models (Hugging Face)
# ============================================================================
def sft_batch(tok, pairs, dev):
    """(prompt, answer) pairs -> padded batch; loss only on the answer."""
    import torch
    eos, pad = tok.eos_token_id, tok.pad_token_id
    rows = []
    for prompt, ans in pairs:
        p = tok(prompt, add_special_tokens=False)["input_ids"] if prompt else []
        t = tok((" " if prompt else "") + ans, add_special_tokens=False)["input_ids"] + [eos]
        rows.append(((p + t)[:SEQ], ([-100] * len(p) + t)[:SEQ]))
    L = max(len(r[0]) for r in rows)
    x, y = torch.full((len(rows), L), pad), torch.full((len(rows), L), -100)
    m = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (ids, lab) in enumerate(rows):
        x[i, :len(ids)], y[i, :len(lab)], m[i, :len(ids)] = torch.tensor(ids), torch.tensor(lab), 1
    return x.to(dev), y.to(dev), m.to(dev)


def sft_loss(model, x, y, m, dev):
    import torch.nn.functional as F
    with autocast(dev):
        logits = model(input_ids=x, attention_mask=m).logits
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1),
                           ignore_index=-100)


BENCH = ["hellaswag", "arc_easy", "piqa", "winogrande", "lambada_openai"]


def bench_hf(model, tok, limit):
    """Benchmarks for a Hugging Face model (reference models)."""
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    r = simple_evaluate(model=HFLM(pretrained=model, tokenizer=tok, batch_size=16), tasks=BENCH,
                        limit=limit, log_samples=False)
    out = {}
    for t in BENCH:
        d = r["results"].get(t, {})
        for pref in ("acc_norm,none", "acc,none"):
            v = next((v for k, v in d.items() if k.startswith(pref) and "stderr" not in k), None)
            if v is not None:
                out[t] = float(v)
                break
    return out


def load_ref(name, dev="cuda", dtype=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype or torch.bfloat16).to(dev)
    return model, tok


def bench_ref(a):
    """A normal model of comparable size: benchmarks + the same reading/logic tests (no memory modes)."""
    model, tok = load_ref(a.model)
    model.eval()
    people = json.load(open(W(a, "data", "people.json")))
    res = {"model": a.model, "params": sum(p.numel() for p in model.parameters()),
           "tests": mode_tests(model, tok, people, a.limit, ["orig"])["orig"],
           "bench": bench(model, tok, a.bench_limit)}
    json.dump(res, open(W(a, f"ref_{a.model.replace('/', '_')}.json"), "w"), indent=2)
    print(a.model, res)


def ref_facts(a):
    """Baseline for FULL memory: finetune a normal model on exactly the facts rzllm stores in its
    full MLP, then test recall and whether its reasoning/benchmarks dropped."""
    import torch
    random.seed(0)
    model, tok = load_ref(a.model, dtype=torch.float32)
    people = json.load(open(W(a, "data", "people.json")))
    ex = json.load(open(W(a, "data", "finetune.json")))
    res = {"model": a.model, "params": sum(p.numel() for p in model.parameters())}
    model.eval()
    res["before"] = mode_tests(model, tok, people, a.limit, ["orig"])["orig"]
    if a.bench:
        res["bench_before"] = bench(model, tok, a.bench_limit)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    model.train()
    run, t0 = None, time.time()
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 100)
        x, y, m = sft_batch(tok, random.sample(ex["full"], 16), "cuda")
        loss = sft_loss(model, x, y, m, "cuda")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run = loss.item() if run is None else 0.95 * run + 0.05 * loss.item()
        if step % 100 == 0:
            log(f"{a.model} facts finetune step {step}/{a.steps} loss {run:.3f}  "
                f"eta {(a.steps - step) * (time.time() - t0) / step / 60:.0f}m")
    model.eval()
    res["after"] = mode_tests(model, tok, people, a.limit, ["orig"])["orig"]
    if a.bench:
        res["bench_after"] = bench(model.to(torch.bfloat16), tok, a.bench_limit)
    json.dump(res, open(W(a, f"reffacts_{a.model.replace('/', '_')}.json"), "w"), indent=2)
    log("before:", {k: round(v, 3) for k, v in res["before"].items()})
    log("after: ", {k: round(v, 3) for k, v in res["after"].items()})


# ============================================================================
# Memorize: many passes over the facts into the knowledge MLPs, core frozen
# ============================================================================
GIST_GUESS = (1 / len(JOBS) + 1 / len(PLACE_TYPES) + 1 / len(PETS)) / 3     # gist recall by pure guessing


def train_knowledge(a, model, tok, ex, people, label="memorize"):
    """Core frozen; the full MLP learns the people's details and the gist MLP their gist, with many passes and
    web-text replay (so general knowledge is kept). Reasoning cannot change: the core, attention included,
    is not trained. Checks recall and web loss every --check-every steps."""
    import torch
    random.seed(0)
    core, full, gist = part_params(model)
    for p in core:
        p.requires_grad_(False)
    opt = torch.optim.AdamW([{"params": full, "base": a.lr_full}, {"params": gist, "base": a.lr_gist}],
                            lr=a.lr_full, betas=(0.9, 0.95), weight_decay=0.0)
    raw = open_streams(a)["raw"]
    dev = model.device

    def web(n=None):
        n = n or getattr(a, "web_n", 4)
        ix = np.random.randint(0, len(raw) - 2_000_000 - SEQ - 1, n)
        return torch.from_numpy(np.stack([raw[i:i + SEQ + 1] for i in ix]).astype(np.int64)).to(dev)

    def quick(step):
        model.eval()
        r = mode_tests(model, tok, people, 150, ["y", "s"])
        wl = {m: web_loss(model, a, m, n=16) for m in ("y", "s")}
        log(f"check @ {step}: exact y {r['y']['exact_recall']:.2f} s {r['s']['exact_recall']:.2f} | "
            f"gist y {r['y']['gist_recall']:.2f} s {r['s']['gist_recall']:.2f} (guessing {GIST_GUESS:.2f}) | "
            f"web loss y {wl['y']:.3f} s {wl['s']:.3f} | reading y {r['y']['reading_new']:.2f}")
        model.train()

    log(f"before {label}:")
    quick(0)
    kinds, w = ["full", "gist", "web", "web_gist", "read"], [0.35, 0.25, 0.2, 0.1, 0.1]
    t0, run = time.time(), {}
    model.train()
    for step in range(1, a.steps + 1):
        f = min(1.0, step / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = g["base"] * f
        opt.zero_grad(set_to_none=True)
        kind = random.choices(kinds, w)[0]
        mode = {"full": "y", "gist": "s", "web": "y", "web_gist": "s"}.get(kind) or random.choice(["y", "s"])
        for _ in range(a.accum):
            if kind in ("web", "web_gist"):
                xx = web()
                x, y = xx[:, :-1], xx[:, 1:]
            else:
                bx, by, _ = sft_batch(tok, random.sample(ex[kind], a.bsz), dev)
                x, y = bx[:, :-1], by[:, 1:]
            with autocast():
                loss, _ = model(x, mode, y)
            (loss / a.accum).backward()
        torch.nn.utils.clip_grad_norm_(full + gist, 1.0)
        opt.step()
        run[kind] = loss.item() if kind not in run else 0.95 * run[kind] + 0.05 * loss.item()
        if step % 100 == 0:
            log(f"{label} {step}/{a.steps}  " + "  ".join(f"{k} {v:.3f}" for k, v in sorted(run.items())) +
                f"  eta {(a.steps - step) * (time.time() - t0) / step / 60:.0f}m")
        if step % a.check_every == 0 or step == a.steps:
            quick(step)
    for p in core:
        p.requires_grad_(True)


def memorize(a):
    path = W(a, f"rzllm_{a.preset}.pt")
    backup = W(a, f"rzllm_{a.preset}_finetuned.pt")
    if not os.path.exists(backup):
        import shutil
        shutil.copy(path, backup)
        log(f"kept the finetuned model as {backup}")
    model, tok, _ = load_model(a, backup)
    ex = json.load(open(W(a, "data", "finetune.json")))
    people = json.load(open(W(a, "data", "people.json")))
    train_knowledge(a, model, tok, ex, people)
    save(path, model, None, a.steps)
    log(f"saved {path} -> python rzllm.py eval --preset {a.preset} --bench --gist-int8")


# ============================================================================
# Plug-and-play knowledge modules: one core, swappable full + gist MLPs
# ============================================================================
def module_state(model):
    return {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items() if ".full." in k or ".gist." in k}


def make_module(a):
    """Train a new knowledge module (full + gist MLPs) for a NEW set of fictional people on the same frozen core.
    Starts from the finetuned model's knowledge MLPs (before any fact memorization) and saves only the module."""
    import torch
    base = W(a, f"rzllm_{a.preset}_finetuned.pt")
    if not os.path.exists(base):
        raise SystemExit(f"missing {base}: run  python rzllm.py memorize  first (it keeps the finetuned model)")
    model, tok, _ = load_model(a, base)
    people0 = json.load(open(W(a, "data", "people.json")))
    rng = random.Random(1000 + a.seed)
    used = {p["name"] for p in people0["probe"] + people0["test_new"]}
    probe = [make_person(rng, used) for _ in range(a.n)]
    full, gist = [], []
    for p in probe:
        full.append(("", p["detail"]))
        full += [(prompt_closed(q), ans) for q, ans in p["detail_qa"] + p["gist_qa"]]
        gist.append(("", p["gist"]))
        gist += [(prompt_closed(q), ans) for q, ans in p["gist_qa"]]
    ex = json.load(open(W(a, "data", "finetune.json")))
    ex = {"full": full, "gist": gist, "read": ex["read"]}
    people = {"probe": probe, "test_new": people0["test_new"]}
    json.dump(people, open(W(a, f"module_{a.name}_people.json"), "w"))
    train_knowledge(a, model, tok, ex, people, label=f"module {a.name}")
    torch.save({"state": module_state(model), "preset": a.preset}, W(a, f"module_{a.name}.pt"))
    log(f"saved module {a.name} -> python rzllm.py module-test --preset {a.preset} --modules A {a.name}")


def module_test(a):
    """Swap knowledge modules on one core. Module A = the knowledge MLPs inside rzllm_<preset>.pt (data/people.json);
    other modules come from make-module. Every module is tested on every module's people: recall should appear only
    on the diagonal (a module knows its own people), while reading stays the same with every module."""
    import torch
    model, tok, _ = load_model(a, W(a, f"rzllm_{a.preset}.pt"))
    model.eval()
    mods = {"A": (module_state(model), json.load(open(W(a, "data", "people.json"))))}
    for name in a.modules:
        if name != "A":
            mods[name] = (torch.load(W(a, f"module_{name}.pt"), map_location="cpu")["state"],
                          json.load(open(W(a, f"module_{name}_people.json"))))
    res = {}
    for mname, (state, _) in mods.items():
        model.load_state_dict(state, strict=False)
        for pname, (_, people) in mods.items():
            r = mode_tests(model, tok, people, a.limit, ["y", "s"])
            res[f"{mname}|{pname}"] = {m: {k: r[m][k] for k in ("exact_recall", "gist_recall", "reading_new")}
                                      for m in ("y", "s")}
    json.dump(res, open(W(a, f"module_test_{a.preset}.json"), "w"), indent=2)
    mb = sum(v.numel() for v in mods["A"][0].values()) * 2 / 1e6
    print(f"\nmodule size: {mb:.0f} MB in bf16 (full + gist MLPs); core shared")
    print(f"{'module on people':20}{'exact y':>9}{'gist y':>8}{'exact s':>9}{'gist s':>8}{'reading':>9}")
    for k, v in res.items():
        mo, pe = k.split("|")
        print(f"{'module ' + mo + ' on ' + pe:20}{v['y']['exact_recall']:9.2f}{v['y']['gist_recall']:8.2f}"
              f"{v['s']['exact_recall']:9.2f}{v['s']['gist_recall']:8.2f}{v['y']['reading_new']:9.2f}")
    print(f"Expected: high only where module = people; reading equal everywhere; gist guessing ~ {GIST_GUESS:.2f}")


# ============================================================================
# Data modules: compile a folder or a CSV into sharded knowledge MLPs (no documents in the prompt)
# ============================================================================
PROMPT_QA = """Read the passage and write {n} different questions that can be answered only from the passage,
each with a short answer (a few words). Cover every fact in the passage and ask some facts in more than one
wording. Reply only with JSON:
{{"qa": [{{"q": "...", "a": "..."}}, ...]}}

Passage:
{p} /no_think"""
STOP = set("the a an of in on at to for and or is are was were be by with from as that this it its what which who "
           "whom whose when where why how does did do has have had their there they them than then into about".split())


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP]


class Router:
    """Keyword router: picks the shard (or chunk) whose words best match the question, weighted by rarity.
    Used to choose a shard for the data module, and the same scoring picks the passage for the RAG baseline."""

    def __init__(self, groups):
        self.sets = [set(words(" ".join(g))) for g in groups]
        df = {}
        for st in self.sets:
            for w in st:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log((len(self.sets) + 1) / (c + 0.5)) for w, c in df.items()}

    def scores(self, q):
        qw = set(words(q))
        return [sum(self.idf.get(w, 0) for w in qw & st) for st in self.sets]

    def best(self, q, exclude=()):
        sc = self.scores(q)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])
        return next(i for i in order if i not in exclude)


def module_dir(a, *p):
    return W(a, "modules", a.name, *p)


def prepare_module_data(a):
    """Returns chunks [{"id", "text", "qa": [(q, a)]}] and held-out test questions [{"q", "a", "chunk"}]."""
    import csv
    os.makedirs(module_dir(a), exist_ok=True)
    chunks, test = [], []
    if a.csv:
        rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8")))
        cols = list(rows[0].keys())
        key = a.key or cols[0]
        rng = random.Random(0)
        for i, r in enumerate(rows):
            k = r[key].strip()
            fields = [c for c in cols if c != key and str(r[c]).strip()]
            text = f"{key} {k}: " + "; ".join(f"{c} is {r[c]}" for c in fields) + "."
            qa = [(f"What is the {c} of {key} {k}?", r[c]) for c in fields] + \
                 [(f"{key} {k}: what is its {c}?", r[c]) for c in fields]
            chunks.append({"id": i, "text": text, "qa": qa})
            c = rng.choice(fields)                                   # held-out wording, never trained on
            test.append({"q": f"Tell me the {c} for {key} {k}.", "a": r[c], "chunk": i})
    else:
        if a.squad:                                                  # real documents + human-written questions
            from datasets import load_dataset
            ds = load_dataset("rajpurkar/squad", split="validation")
            docs, idx = [], {}
            for x in ds:
                if x["context"] not in idx:
                    if len(idx) >= a.squad:
                        continue
                    idx[x["context"]] = len(docs)
                    docs.append(x["context"])
                test.append({"q": x["question"], "a": x["answers"]["text"][0], "chunk": idx[x["context"]]})
        else:
            docs = []
            for f in sorted(os.listdir(a.folder)):
                if f.endswith((".txt", ".md")):
                    t = open(os.path.join(a.folder, f), encoding="utf-8", errors="ignore").read().split()
                    docs += [" ".join(t[i:i + 150]) for i in range(0, len(t), 150)]
        qa_path = module_dir(a, "qa.jsonl" if a.questions == 6 else f"qa{a.questions}.jsonl")
        done = {}
        if os.path.exists(qa_path):
            for l in open(qa_path):
                x = json.loads(l)
                done[x["id"]] = x["qa"]
        todo = [i for i in range(len(docs)) if i not in done]
        if todo and a.endpoint:
            log(f"teacher writes questions for {len(todo)} chunks ...")
            lock = threading.Lock()

            def job(i):
                qa = parse_qa(chat(a.endpoint, a.model, PROMPT_QA.format(n=a.questions, p=docs[i]),
                                   120 + 60 * a.questions))
                with lock, open(qa_path, "a") as f:
                    f.write(json.dumps({"id": i, "qa": qa}) + "\n")
                done[i] = qa
            with ThreadPoolExecutor(a.workers) as ex:
                for n, _ in enumerate(ex.map(job, todo), 1):
                    if n % 100 == 0:
                        log(f"  {n}/{len(todo)} chunks")
        elif todo:
            log(f"no --endpoint and no cached questions for {len(todo)} of {len(docs)} chunks in {qa_path}: "
                "those chunks train on the raw text only (recall is usually much weaker without questions)")
        chunks = [{"id": i, "text": d, "qa": [tuple(x) for x in done.get(i, [])]} for i, d in enumerate(docs)]
    json.dump(chunks, open(module_dir(a, "chunks.json"), "w"))
    with open(module_dir(a, "test.jsonl"), "w") as f:
        for t in test:
            f.write(json.dumps(t) + "\n")
    return chunks, test


def train_shard(a, model, tok, examples, replay=()):
    """Train one shard (a small MLP per layer) on its own examples; everything else stays frozen.
    replay: reading examples (text in the prompt, answer from it) mixed into every batch, so the shard
    learns to stay quiet when the answer is in the given text instead of overriding it with its own data."""
    import torch
    model.new_shard(a.width)
    for p in model.parameters():
        p.requires_grad_(False)
    params = model.shard_params()
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = max(100, int(a.passes * len(examples) / a.bsz))
    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        x, y, _ = sft_batch(tok, random.sample(examples, min(a.bsz, len(examples))), model.device)
        opt.zero_grad(set_to_none=True)
        with autocast():
            loss, _ = model(x[:, :-1], "n", y[:, 1:])
        loss.backward()
        if replay:                                 # reading replay as its own small batch: keeps GPU memory low
            x, y, _ = sft_batch(tok, random.sample(replay, max(1, round(a.bsz * a.replay))), model.device)
            with autocast():
                rloss, _ = model(x[:, :-1], "n", y[:, 1:])
            rloss.backward()
        opt.step()
    model.eval()
    return model.shard_state(), time.time() - t0, steps, loss.item()


def build_module(a):
    """Compile a folder (or SQuAD paragraphs, or a CSV) into N shards. Each shard = small knowledge MLP trained
    only on its part of the data. --only-shard k rebuilds one shard after its data changed (incremental update)."""
    random.seed(0)
    model, tok, _ = load_model(a, W(a, f"rzllm_{a.preset}.pt"))
    if a.lora:                                     # baseline: LoRA adapters instead of a knowledge MLP per shard
        model.shard_kind, a.width = "lora", a.lora
    a.lr = a.lr or (2e-4 if a.lora else 1e-3)
    chunks, _ = prepare_module_data(a)            # always re-read: picks up changed rows / files (teacher QA cached)
    n = len(chunks)
    bounds = [round(i * n / a.shards) for i in range(a.shards + 1)]
    shards = [list(range(bounds[i], bounds[i + 1])) for i in range(a.shards)]
    meta_path = module_dir(a, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    if meta and meta.get("kind", "mlp") != model.shard_kind:
        raise SystemExit(f"module {a.name} was built as {meta.get('kind', 'mlp')}; use a new --name for the other kind")
    meta.update({"shards": shards, "width": a.width, "kind": model.shard_kind, "lr": a.lr,
                 "preset": a.preset, "csv": a.csv, "key": a.key})
    meta.setdefault("train_seconds", {})
    replay = []
    if a.replay > 0:
        replay = [tuple(r) for r in json.load(open(W(a, "data", "finetune.json")))["read"]
                  if len(r[0]) <= 700]             # short reading items only (people, rules): long passages
        replay = random.Random(1).sample(replay, min(20000, len(replay)))   # would push the GPU out of memory
    meta["replay"] = a.replay
    for k, ids in enumerate(shards):
        if a.only_shard is not None and k != a.only_shard:
            continue
        ex = [("", chunks[i]["text"]) for i in ids] * 2 + \
             [(prompt_closed(q), ans) for i in ids for q, ans in chunks[i]["qa"]]
        state, secs, steps, loss = train_shard(a, model, tok, ex, replay)
        import torch
        torch.save(state, module_dir(a, f"shard_{k}.pt"))
        meta["train_seconds"][str(k)] = secs
        log(f"shard {k}: {len(ids)} chunks, {len(ex)} examples, {steps} steps, {secs:.0f} s, final loss {loss:.3f}")
    json.dump(meta, open(meta_path, "w"), indent=1)
    import torch
    mb = sum(v.numel() for v in torch.load(module_dir(a, "shard_0.pt")).values()) * 2 / 1e6
    kind = f"LoRA rank {a.width}" if model.shard_kind == "lora" else f"MLP width {a.width}"
    log(f"module {a.name} ({kind}): {a.shards} shards x {mb:.0f} MB (bf16); total build {sum(meta['train_seconds'].values()) / 60:.0f} min"
        f" -> python rzllm.py test-module --preset {a.preset} --name {a.name}")


def test_module(a):
    """Same questions, four ways (all with the core only, mode n):
         core alone       no documents, no module          (what the core knows: ~0)
         RAG              best-matching chunk in the prompt (keyword retrieval)
         data module      router picks a shard, NO documents in the prompt
         module (oracle)  the correct shard                (upper bound of the module)
    and deletion: drop one shard -> its questions fall back to core level, the others are unaffected."""
    import torch
    random.seed(0)
    model, tok, _ = load_model(a, W(a, f"rzllm_{a.preset}.pt"))
    model.eval()
    set_mode(model, "n")
    meta = json.load(open(module_dir(a, "meta.json")))
    model.shard_kind = meta.get("kind", "mlp")
    chunks = json.load(open(module_dir(a, "chunks.json")))
    test = [json.loads(l) for l in open(module_dir(a, "test.jsonl"))]
    random.shuffle(test)
    test = test[:a.limit]
    shard_of = {i: k for k, ids in enumerate(meta["shards"]) for i in ids}
    router = Router([[chunks[i]["text"] for i in ids] for ids in meta["shards"]])
    chunk_router = Router([[c["text"]] for c in chunks])
    ok = lambda preds: [gold_ok(p, t["a"]) for p, t in zip(preds, test)]
    ntok = lambda ps: sum(len(tok(p, add_special_tokens=False)["input_ids"]) for p in ps) / len(ps)
    res = {"questions": len(test), "shards": len(meta["shards"]), "width": meta["width"], "kind": model.shard_kind,
           "replay": meta.get("replay", 0),
           "shard_mb": sum(v.numel() for v in torch.load(module_dir(a, "shard_0.pt")).values()) * 2 / 1e6,
           "build_min": sum(meta["train_seconds"].values()) / 60}

    closed = [prompt_closed(t["q"]) for t in test]
    res["core_alone"] = sum(ok(generate(model, tok, closed))) / len(test)
    def passage(text):                                  # --rag-lines: one "field: value" per line (CSV rows)
        if not a.rag_lines or ": " not in text:
            return text
        head, rest = text.split(": ", 1)
        fields = [f.split(" is ", 1) for f in rest.rstrip(".").split("; ")]
        return head + "\n" + "\n".join(f"{k}: {v}" if len((k, v)) == 2 else f[0] for f in fields
                                         for k, v in [f if len(f) == 2 else (f[0], "")])
    rag = [prompt_read(passage(chunks[chunk_router.best(t["q"])]["text"]), t["q"]) for t in test]
    rag_preds = generate(model, tok, rag)
    rag_ok = ok(rag_preds)
    res["rag"] = sum(rag_ok) / len(test)
    if a.show_errors:                                   # what RAG got wrong, with the passage it was given
        print(f"\nRAG errors (first {a.show_errors}):")
        for j in [j for j, g in enumerate(rag_ok) if not g][:a.show_errors]:
            print(f"--- Q: {test[j]['q']}\n    gold: {test[j]['a']}\n    answer: {rag_preds[j].strip()[:80]}\n"
                  f"    passage: {chunks[chunk_router.best(test[j]['q'])]['text'][:200]}")
    res["rag_retrieval_hit"] = sum(chunk_router.best(t["q"]) == t["chunk"] for t in test) / len(test)
    res["prompt_tokens"] = {"rag": ntok(rag), "module": ntok(closed)}

    def run_module(pick, drop=()):
        preds = [None] * len(test)
        groups = {}
        for j, t in enumerate(test):
            k = pick(t)
            groups.setdefault(k, []).append(j)
        for k, js in groups.items():
            if k in drop:
                model.drop_shard()
            else:
                model.load_shard(torch.load(module_dir(a, f"shard_{k}.pt")), meta["width"])
            for j, p in zip(js, generate(model, tok, [closed[j] for j in js])):
                preds[j] = p
        model.drop_shard()
        return ok(preds)

    routed = [router.best(t["q"]) for t in test]
    res["router_hit"] = sum(r == shard_of[t["chunk"]] for r, t in zip(routed, test)) / len(test)
    m = run_module(lambda t: router.best(t["q"]))
    res["module"] = sum(m) / len(test)
    o = run_module(lambda t: shard_of[t["chunk"]])
    res["module_oracle"] = sum(o) / len(test)
    if os.path.exists(W(a, "data", "people.json")):       # side effect: reading unseen texts with a shard loaded
        people = json.load(open(W(a, "data", "people.json")))["test_new"][:100]
        rq = [(prompt_read(p["detail"], p["detail_qa"][i % len(p["detail_qa"])][0]),
               p["detail_qa"][i % len(p["detail_qa"])][1]) for i, p in enumerate(people)]
        res["reading_core"] = sum(gold_ok(p, g) for p, (_, g) in zip(generate(model, tok, [x for x, _ in rq]), rq)) / len(rq)
        model.load_shard(torch.load(module_dir(a, "shard_0.pt")), meta["width"])
        res["reading_with_module"] = sum(gold_ok(p, g) for p, (_, g) in
                                         zip(generate(model, tok, [x for x, _ in rq]), rq)) / len(rq)
        model.drop_shard()
    with torch.no_grad():                               # removal check: after dropping a shard the model is the core
        x = tok([closed[0]], return_tensors="pt")["input_ids"].to(model.device)
        before = model(x).float()
        model.load_shard(torch.load(module_dir(a, "shard_0.pt")), meta["width"])
        model.drop_shard()
        after = model(x).float()
        res["removal_max_logit_diff"] = (before - after).abs().max().item()
    k = a.drop
    own = [j for j, t in enumerate(test) if shard_of[t["chunk"]] == k]
    if own:                                                          # deletion: shard k removed
        d = run_module(lambda t: shard_of[t["chunk"]], drop=(k,))
        rest = [j for j in range(len(test)) if j not in own]
        res["delete"] = {"shard": k, "its_questions_before": sum(o[j] for j in own) / len(own),
                         "its_questions_after": sum(d[j] for j in own) / len(own),
                         "other_questions_before": sum(o[j] for j in rest) / max(1, len(rest)),
                         "other_questions_after": sum(d[j] for j in rest) / max(1, len(rest))}
    if a.check_changes and meta.get("csv"):            # update test on exactly the changed values
        import csv
        cur = list(csv.DictReader(open(meta["csv"], newline="", encoding="utf-8")))
        other = list(csv.DictReader(open(a.check_changes, newline="", encoding="utf-8")))
        key = meta.get("key") or list(cur[0].keys())[0]
        qs = []
        for i, (r, o) in enumerate(zip(cur, other)):
            for c in r:
                if c != key and r[c] != o[c]:
                    qs.append((i, f"Tell me the {c} for {key} {r[key]}.", r[c], o[c]))
        if qs:
            preds = [None] * len(qs)
            by = {}
            for j, (i, *_ ) in enumerate(qs):
                by.setdefault(shard_of[i], []).append(j)
            for k2, js in by.items():
                model.load_shard(torch.load(module_dir(a, f"shard_{k2}.pt")), meta["width"])
                for j, p in zip(js, generate(model, tok, [prompt_closed(qs[j][1]) for j in js])):
                    preds[j] = p
            model.drop_shard()
            res["changes"] = {"cells": len(qs), "module_csv": meta["csv"], "other_csv": a.check_changes,
                              "answers_module_csv_value": sum(gold_ok(p, q[2]) for p, q in zip(preds, qs)) / len(qs),
                              "answers_other_csv_value": sum(gold_ok(p, q[3]) for p, q in zip(preds, qs)) / len(qs)}
    json.dump(res, open(module_dir(a, f"test_{a.preset}.json"), "w"), indent=2)
    kind = f"LoRA rank {res['width']}" if res["kind"] == "lora" else f"knowledge MLP width {res['width']}"
    print(f"\nmodule {a.name} ({kind}): {res['questions']} questions, {res['shards']} shards x "
          f"{res['shard_mb']:.0f} MB, built in {res['build_min']:.0f} min, reading replay {res['replay']:.2f}")
    print(f"{'core alone (no docs, no module)':40}{res['core_alone']:6.2f}")
    print(f"{'RAG (retrieved chunk in prompt)':40}{res['rag']:6.2f}   retrieval found the right chunk "
          f"{res['rag_retrieval_hit']:.0%}, {res['prompt_tokens']['rag']:.0f} prompt tokens")
    print(f"{'data module (router -> shard)':40}{res['module']:6.2f}   router found the right shard "
          f"{res['router_hit']:.0%}, {res['prompt_tokens']['module']:.0f} prompt tokens")
    print(f"{'data module (correct shard)':40}{res['module_oracle']:6.2f}")
    if "reading_with_module" in res:
        print(f"{'reading a given text, module loaded':40}{res['reading_with_module']:6.2f}   "
              f"(core alone {res['reading_core']:.2f}; a module should not disturb reading)")
    print(f"{'after dropping a shard, max |logit change|':40}{res['removal_max_logit_diff']:6.2g}   "
          f"(0 = identical to the core without any shard)")
    if "delete" in res:
        d = res["delete"]
        print(f"delete shard {k}: its questions {d['its_questions_before']:.2f} -> {d['its_questions_after']:.2f}, "
              f"other questions {d['other_questions_before']:.2f} -> {d['other_questions_after']:.2f}")
    if "changes" in res:
        c = res["changes"]
        print(f"changed values ({c['cells']} cells): answers with {os.path.basename(c['module_csv'])} value "
              f"{c['answers_module_csv_value']:.2f}, with {os.path.basename(c['other_csv'])} value "
              f"{c['answers_other_csv_value']:.2f}")


# ============================================================================
# Evaluation
# ============================================================================
def bench(model, tok, limit):
    """HellaSwag, ARC-Easy, PIQA, Winogrande, LAMBADA through lm_eval (rzllm: in its current mode)."""
    if not hasattr(model, "split_mlp"):
        return bench_hf(model, tok, limit)
    import torch
    import torch.nn.functional as F
    from lm_eval import simple_evaluate
    from lm_eval.api.model import LM
    eos = tok.eos_token_id

    class Wrap(LM):
        def loglikelihood(s, requests):
            out = []
            for i in range(0, len(requests), 16):
                rows = []
                for r in requests[i:i + 16]:
                    ctx, cont = r.args
                    c = [eos] + tok(ctx, add_special_tokens=False)["input_ids"]
                    t = tok(cont, add_special_tokens=False)["input_ids"]
                    rows.append(((c + t)[-SEQ:], len(t)))
                T = max(len(ids) for ids, _ in rows)
                x = torch.full((len(rows), T), eos, dtype=torch.long)
                for j, (ids, _) in enumerate(rows):
                    x[j, :len(ids)] = torch.tensor(ids)
                with torch.no_grad(), autocast():
                    lp = F.log_softmax(model(x.to(model.device)).float(), -1)
                for j, (ids, n) in enumerate(rows):
                    pos = torch.arange(len(ids) - n - 1, len(ids) - 1, device=lp.device)
                    tgt = torch.tensor(ids[len(ids) - n:], device=lp.device)
                    out.append((lp[j, pos, tgt].sum().item(), bool((lp[j, pos].argmax(-1) == tgt).all())))
            return out

        def loglikelihood_rolling(s, requests):
            raise NotImplementedError

        def generate_until(s, requests):
            raise NotImplementedError

    return bench_results(simple_evaluate(model=Wrap(), tasks=BENCH, limit=limit, log_samples=False))


def bench_results(r):
    out = {}
    for t in BENCH:
        d = r["results"].get(t, {})
        for pref in ("acc_norm,none", "acc,none"):
            v = next((v for k, v in d.items() if k.startswith(pref) and "stderr" not in k), None)
            if v is not None:
                out[t] = float(v)
                break
    return out


def speed(model, mode, iters=10):
    """Measured forward throughput (tokens/s) on 8 x 1024 tokens: the real compute saving per mode."""
    import torch
    x = torch.randint(0, 1000, (8, SEQ), device=model.device)
    with torch.no_grad(), autocast():
        for _ in range(2):
            model(x, mode)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(iters):
            model(x, mode)
        torch.cuda.synchronize()
    return 8 * SEQ * iters / (time.time() - t)


def web_loss(model, a, mode, n=32):
    import torch
    raw = np.memmap(W(a, "data", "raw.bin"), dtype=np.uint16, mode="r")
    ix = np.random.default_rng(7).integers(len(raw) - 2_000_000, len(raw) - SEQ - 1, n)
    x = torch.from_numpy(np.stack([raw[i:i + SEQ + 1] for i in ix]).astype(np.int64)).to(model.device)
    tot = 0.0
    with torch.no_grad():
        for j in range(0, n, 8):
            with autocast():
                loss, _ = model(x[j:j + 8, :-1], mode, x[j:j + 8, 1:])
            tot += loss.item() * 8 / n
    return tot


def evaluate(a):
    ckpt = a.ckpt or W(a, f"rzllm_{a.preset}.pt")
    modes = a.modes or list(MODES)
    model, tok, _ = load_model(a, ckpt)
    model.eval()
    people = json.load(open(W(a, "data", "people.json")))
    sz = sizes(model, len(tok))
    print_sizes(sz)
    log(f"evaluating {ckpt}, modes {modes}")
    res = {"preset": a.preset, "ckpt": ckpt, "sizes": sz, "modes": mode_tests(model, tok, people, a.limit, modes),
           "speed_tok_s": {m: speed(model, m) for m in modes}, "web_loss": {m: web_loss(model, a, m) for m in modes},
           "bench": {}}
    res["extra"] = extra_tests(model, tok, people, a.limit, modes)
    if a.bench:
        for m in modes:
            set_mode(model, m)
            log(f"benchmarks in mode {m} ...")
            res["bench"][m] = bench(model, tok, a.bench_limit)
    if a.gist_int8 and "s" in modes:                    # gist MLPs stored in 8 bits
        for blk in model.blocks:
            quantize_int8_(blk.gist)
        res["modes"]["s8"] = mode_tests(model, tok, people, a.limit, ["s"])["s"]
        res["web_loss"]["s8"] = web_loss(model, a, "s")
        if a.bench:
            set_mode(model, "s")
            res["bench"]["s8"] = bench(model, tok, a.bench_limit)
    set_mode(model, "n")
    out = W(a, f"results_{a.preset}.json") if not a.ckpt else \
        W(a, "results_" + os.path.basename(a.ckpt).replace(".pt", ".json"))
    json.dump(res, open(out, "w"), indent=2)
    log(f"saved {out}")
    cols = ["reading_new", "rag_multi", "logic_hard", "exact_recall", "exact_para", "gist_recall", "gist_para",
            "chat_gist", "chat_leak"]
    names = dict(MODE_NAME, s8="core + gist MLP 8-bit")
    print(f"\n{'mode':26}{'params':>8}{'GFLOP/tok':>10}{'tok/s':>8}{'web loss':>9}" + "".join(f"{c[:11]:>12}" for c in cols))
    for m in res["modes"]:
        k = "s" if m == "s8" else m
        print(f"{m + ': ' + names[m]:26}{sz['params'][k] / 1e6:7.0f}M{sz['gflops_per_token'][k]:10.2f}"
              f"{res['speed_tok_s'][k] / 1e3:7.0f}k{res['web_loss'][m]:9.3f}" +
              "".join(f"{res['modes'][m][c]:12.2f}" for c in cols))
    print_extra(res["extra"])
    for m, b in res["bench"].items():
        print(f"benchmarks {m}:", {k: round(v, 3) for k, v in b.items()})
    print(f"\ngist_recall by pure guessing ~ {GIST_GUESS:.2f} (6-8 possible answers per gist question)")
    print("Hoped for: reading/logic/benchmarks about equal in all modes while n uses much less compute;"
          "\nweb loss and exact facts best in y; gist facts in y and s; facts ~0 in n.")
    print(f"python rzllm.py compare --preset {a.preset}   # side by side with the reference models")


# ============================================================================
# Gist optimization: how small can the gist MLP get?
# ============================================================================
def gist_sweep(a):
    """Retrain ONLY the gist MLPs at several widths (core and full MLPs frozen) and test each in bf16 and
    8-bit. Training signal: copy the full MLP (distillation on web text), web text and the teacher's lessons
    in gist mode, the fictional people's gist facts, and reading tasks in gist mode (so the gist MLP learns
    to help on top of the real core without disturbing reasoning). Also reports held-out web loss per width."""
    import torch
    random.seed(0)
    model, tok, _ = load_model(a, W(a, f"rzllm_{a.preset}.pt"))
    people = json.load(open(W(a, "data", "people.json")))
    ex = json.load(open(W(a, "data", "finetune.json")))
    streams = open_streams(a)
    dev = model.device
    sz = sizes(model, len(tok))
    full_mb = (sz["params"]["y"] - sz["params"]["n"]) * 2 / 1e6

    def test():
        model.eval()
        r = mode_tests(model, tok, people, a.limit, ["s"])["s"]
        model.train()
        return r

    model.eval()
    gist_params = lambda: [p for blk in model.blocks for p in blk.gist.parameters()]
    sp = W(a, f"gist_sweep_{a.preset}.json")
    if os.path.exists(sp):                              # resume: keep widths already done
        out = json.load(open(sp))
        rows = out["rows"]
        log(f"resuming sweep, done: {[r['name'] for r in rows]}")
    else:
        base = {m: mode_tests(model, tok, people, a.limit, [m])[m] for m in ("n", "y")}
        rows = [{"name": f"trained ({model.cfg['gist_ff']})",
                 "gist_mb": sum(p.numel() for p in gist_params()) * 2 / 1e6, "web_loss": web_loss(model, a, "s"),
                 **test()}]
        out = {"preset": a.preset, "full_mb": full_mb, "n": dict(base["n"], web_loss=web_loss(model, a, "n")),
               "y": dict(base["y"], web_loss=web_loss(model, a, "y")), "rows": rows}
        json.dump(out, open(sp, "w"), indent=2)
    for ff in [int(x) for x in a.widths.split(",")]:
        if any(r["name"] == f"width {ff}" for r in rows):
            continue
        log(f"=== gist MLP width {ff} ===")
        model.new_gist(ff)
        for p in model.parameters():
            p.requires_grad_(False)
        train_p = gist_params()
        for p in train_p:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(train_p, lr=a.lr, weight_decay=0.0)
        model.train()
        t0, run = time.time(), {}
        for step in range(1, a.steps + 1):
            f = min(1.0, step / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
            for g in opt.param_groups:
                g["lr"] = a.lr * f
            kind = random.choices(["copy", "web", "gist", "lessons", "read"],
                                  [0.2, 0.3, 0.25, 0.1 if "lessons" in streams else 0, 0.15])[0]
            if kind in ("copy", "web", "lessons"):          # copy: imitate full MLP; web/lessons: LM in gist mode
                d = streams["lessons" if kind == "lessons" else "raw"]
                hi = len(d) - 513 - (0 if kind == "lessons" else 2_000_000)
                ix = np.random.randint(0, hi, 8)
                xx = torch.from_numpy(np.stack([d[i:i + 513] for i in ix]).astype(np.int64)).to(dev)
                with autocast():
                    lm, aux = model(xx[:, :-1], "y" if kind == "copy" else "s", xx[:, 1:], distill=kind == "copy")
                loss = aux if kind == "copy" else lm
            else:
                x, y, _ = sft_batch(tok, random.sample(ex[kind], 16), dev)
                with autocast():
                    loss, _ = model(x[:, :-1], "s", y[:, 1:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_p, 1.0)
            opt.step()
            run[kind] = loss.item() if kind not in run else 0.95 * run[kind] + 0.05 * loss.item()
            if step % 200 == 0:
                log(f"step {step}/{a.steps} " + " ".join(f"{k} {v:.3f}" for k, v in sorted(run.items())) +
                    f"  eta {(a.steps - step) * (time.time() - t0) / step / 60:.0f}m")
        mb = sum(p.numel() for p in gist_params()) * 2 / 1e6
        rows.append({"name": f"width {ff}", "gist_mb": mb, "web_loss": web_loss(model, a, "s"), **test()})
        saved = [p.detach().clone() for p in gist_params()]
        for blk in model.blocks:
            quantize_int8_(blk.gist)
        rows.append({"name": f"width {ff} int8", "gist_mb": mb / 2, "web_loss": web_loss(model, a, "s"), **test()})
        for p, s_ in zip(gist_params(), saved):
            p.data.copy_(s_)
        log(rows[-2])
        log(rows[-1])
        json.dump(out, open(sp, "w"), indent=2)          # saved after every width
    print_sweep(out)


def print_sweep(out):
    cols = ["web_loss", "gist_recall", "exact_recall", "reading_new", "logic", "logic_hard"]
    print(f"\n{'gist MLP':20}{'MB':>8}{'vs full':>9}" + "".join(f"{c:>14}" for c in cols))
    print(f"{'none (mode n)':20}{0:8.1f}{'':>9}" + "".join(f"{out['n'].get(c, 0):14.2f}" for c in cols))
    for r in out["rows"]:
        print(f"{r['name']:20}{r['gist_mb']:8.1f}{r['gist_mb'] / out['full_mb']:8.1%} " +
              "".join(f"{r.get(c, 0):14.2f}" for c in cols))
    print(f"{'full MLP (mode y)':20}{out['full_mb']:8.1f}{1:8.0%} " + "".join(f"{out['y'].get(c, 0):14.2f}" for c in cols))
    print(f"gist_recall by pure guessing ~ {GIST_GUESS:.2f}. Best gist size = smallest row whose gist_recall "
          "stays close to full, with reading/logic equal to mode n.")


# ============================================================================
# One table: rzllm modes vs reference models
# ============================================================================
def compare(a):
    rp = W(a, f"results_{a.preset}.json")
    if not os.path.exists(rp):
        raise SystemExit(f"run  python rzllm.py eval --preset {a.preset} --bench  first")
    r = json.load(open(rp))
    cols = ["reading_new", "rag_multi", "logic_hard", "exact_recall", "exact_para", "gist_recall", "gist_para",
            "chat_gist", "chat_leak"]
    head = ["model / mode", "params", "GFLOP/token"] + cols + BENCH
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def row(name, params, gfl, t, b):
        vals = [f"{params / 1e6:.0f}M" if params else "-", f"{gfl:.2f}" if gfl else "-"]
        vals += [f"{t[c]:.2f}" if c in t else "-" for c in cols] + [f"{b[c]:.3f}" if c in b else "-" for c in BENCH]
        lines.append("| " + " | ".join([name] + vals) + " |")
    names = dict(MODE_NAME, s8="core + gist MLP 8-bit")
    for m in r["modes"]:
        k = "s" if m == "s8" else m
        row(f"rzllm-{a.preset} {m}: {names[m]}", r["sizes"]["params"][k], r["sizes"]["gflops_per_token"][k],
            r["modes"][m], r["bench"].get(m, {}))
    for f in sorted(os.listdir(a.work)):
        if f.startswith("ref_") and f.endswith(".json"):
            x = json.load(open(W(a, f)))
            if "bench" in x:
                p = x.get("params")
                row(x["model"], p, 2 * p / 1e9 if p else None, x.get("tests", {}), x["bench"])
        if f.startswith("reffacts_"):
            x = json.load(open(W(a, f)))
            row(f"{x['model']} + facts finetune", x["params"], 2 * x["params"] / 1e9, x["after"], x.get("bench_after", {}))
    md = "\n".join(lines)
    open(W(a, f"compare_{a.preset}.md"), "w").write(md + "\n")
    print(md)
    sp = W(a, f"gist_sweep_{a.preset}.json")
    if os.path.exists(sp):
        print_sweep(json.load(open(sp)))
    print("\nGFLOP/token of reference models = 2 x parameters (matmuls only); rzllm adds attention at 1k context."
          "\nRead it as: n vs same-size references = reasoning at lower compute; s vs n = what gist adds;"
          "\ny vs '+ facts finetune' = knowledge MLP vs facts in normal weights (check its benchmarks drop).")


def ask(a):
    model, tok, _ = load_model(a, W(a, f"rzllm_{a.preset}.pt"))
    model.eval()
    for m in (a.mode,) if a.mode != "all" else MODES:
        set_mode(model, m)
        prompt = prompt_read(a.ctx, a.q) if a.ctx else (prompt_closed(a.q) if not a.chat else
                                                        f"User: {a.q}\nAssistant:")
        print(f"[{m}] {MODE_NAME[m]:18} -> {generate(model, tok, [prompt], max_new=a.max_new)[0]}")


def chat_loop(a):
    """Interactive chat. Commands: /y /s /n (mode), /all (all three modes), /ctx <text> (answer from a text),
    /noctx, /qa (question-answer format instead of chat), /quit."""
    model, tok, _ = load_model(a, W(a, f"rzllm_{a.preset}.pt"))
    model.eval()
    modes, ctx, qa = ["y"], "", False
    print("rzllm chat. /y full  /s gist  /n core only  /all all modes  /ctx <text>  /noctx  /qa  /quit")
    while True:
        try:
            q = input(f"\n[{'/'.join(modes)}{' +ctx' if ctx else ''}] you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q in ("/y", "/s", "/n"):
            modes = [q[1]]
            continue
        if q == "/all":
            modes = list(MODES)
            continue
        if q.startswith("/ctx "):
            ctx = q[5:].strip()
            continue
        if q == "/noctx":
            ctx = ""
            continue
        if q == "/qa":
            qa = not qa
            print("question-answer format" if qa else "chat format")
            continue
        prompt = prompt_read(ctx, q) if ctx else (prompt_closed(q) if qa else f"User: {q}\nAssistant:")
        for m in modes:
            set_mode(model, m)
            out = generate_split(model, tok, [prompt], max_new=a.max_new, first_line=bool(ctx or qa))[0]
            print(f"[{m}] {out}")


def export(a):
    """Core only (mode n) as a standard Llama checkpoint: attention + core MLP map 1:1 onto Llama layers."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    model, tok, _ = load_model(a, W(a, f"rzllm_{a.preset}.pt"), dev="cpu")
    c = model.cfg
    conf = LlamaConfig(vocab_size=len(tok), hidden_size=c["d"], intermediate_size=c["core_ff"],
                       num_hidden_layers=c["L"], num_attention_heads=c["heads"], num_key_value_heads=c["kv"],
                       max_position_embeddings=4 * SEQ, rms_norm_eps=1e-5, rope_theta=10000.0,
                       tie_word_embeddings=True, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    llama = LlamaForCausalLM(conf)
    sd = {"model.embed_tokens.weight": model.emb.weight, "model.norm.weight": model.norm.weight,
          "lm_head.weight": model.emb.weight}
    for i, b in enumerate(model.blocks):
        p = f"model.layers.{i}."
        sd.update({p + "input_layernorm.weight": b.n1.weight, p + "post_attention_layernorm.weight": b.n2.weight,
                   p + "self_attn.q_proj.weight": b.attn.q.weight, p + "self_attn.k_proj.weight": b.attn.k.weight,
                   p + "self_attn.v_proj.weight": b.attn.v.weight, p + "self_attn.o_proj.weight": b.attn.o.weight,
                   p + "mlp.gate_proj.weight": b.core.w1.weight, p + "mlp.up_proj.weight": b.core.w3.weight,
                   p + "mlp.down_proj.weight": b.core.w2.weight})
    missing, unexpected = llama.load_state_dict({k: v.detach().clone() for k, v in sd.items()}, strict=False)
    missing = [k for k in missing if "rotary" not in k]
    if missing or unexpected:
        raise SystemExit(f"export mismatch: missing {missing}, unexpected {unexpected}")
    out = W(a, f"rzllm_{a.preset}_core_hf")
    llama.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    print(f"""saved {out} (mode n: {sum(p.numel() for p in llama.parameters()) / 1e6:.0f}M params)
  python llama.cpp/convert_hf_to_gguf.py {out} --outfile rzllm_{a.preset}_core.gguf --outtype bf16
  llama-quantize rzllm_{a.preset}_core.gguf rzllm_{a.preset}_core_Q4_K_M.gguf Q4_K_M""")


# ============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work_rzllm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teacher")
    t.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL, e.g. http://localhost:11434/v1")
    t.add_argument("--model", required=True)
    t.add_argument("--n-passages", type=int, default=60000)
    t.add_argument("--n-math", type=int, default=7400)
    t.add_argument("--workers", type=int, default=16, help="parallel requests (vLLM: 16-64, Ollama: 4)")
    t.add_argument("--lessons-only", type=int, default=0, metavar="N",
                   help="only write extra gist lessons until N are saved (teacher/lessons.jsonl)")
    for name in ("data", "pretrain", "finetune", "memorize", "eval", "extra-tests", "fact-probe", "gist-sweep",
                 "compare", "ask", "chat", "export"):
        p = sub.add_parser(name)
        p.add_argument("--preset", default="small", choices=list(PRESETS))
        if name == "pretrain":
            p.add_argument("--tokens", type=int, default=None, help="override total pretraining tokens")
            p.add_argument("--dense", action="store_true",
                           help="control run: full MLP always on (a normal dense model on the same data)")
            p.add_argument("--gist-distill", type=float, default=1.0,
                           help="weight of the gist-copies-full loss in y batches (0 = off)")
            p.add_argument("--save-every", type=int, default=1000)
            p.add_argument("--micro", type=int, default=0, choices=[0, 1, 2],
                           help="smaller micro-batch if the GPU runs out of memory (same effective batch)")
            p.add_argument("--check-every", type=int, default=2500)
        if name == "finetune":
            p.add_argument("--init", default=None, help="checkpoint to start from (default: finished pretraining)")
            p.add_argument("--steps", type=int, default=3000)
            p.add_argument("--bsz", type=int, default=8)
            p.add_argument("--accum", type=int, default=4)
            p.add_argument("--web-n", type=int, default=4, help="web replay sequences per micro-batch (use 2 with --bsz 4 --accum 8 to save GPU memory)")
            p.add_argument("--lr-core", type=float, default=5e-5)
            p.add_argument("--lr-know", type=float, default=5e-5,
                           help="learning rate of the full and gist MLPs (keep near the end of pretraining)")
            p.add_argument("--replay", type=float, default=0.15,
                           help="share of steps with web text, for each knowledge MLP (keeps general knowledge)")
        if name == "memorize":
            p.add_argument("--steps", type=int, default=8000)
            p.add_argument("--bsz", type=int, default=8)
            p.add_argument("--accum", type=int, default=4)
            p.add_argument("--web-n", type=int, default=4, help="web replay sequences per micro-batch (use 2 with --bsz 4 --accum 8 to save GPU memory)")
            p.add_argument("--lr-full", type=float, default=2e-4)
            p.add_argument("--lr-gist", type=float, default=5e-4)
            p.add_argument("--check-every", type=int, default=1000)
        if name == "eval":
            p.add_argument("--limit", type=int, default=300)
            p.add_argument("--bench", action="store_true")
            p.add_argument("--bench-limit", type=int, default=500)
            p.add_argument("--gist-int8", action="store_true", help="also test the gist MLPs stored in 8 bits")
            p.add_argument("--ckpt", default=None, help="checkpoint to evaluate (default: work/rzllm_<preset>.pt)")
            p.add_argument("--modes", nargs="+", choices=list(MODES), default=None, help="modes to test (default all)")
        if name == "fact-probe":
            p.add_argument("--limit", type=int, default=500, help="questions per dataset")
            p.add_argument("--ckpt", default=None)
            p.add_argument("--modes", nargs="+", choices=list(MODES), default=None)
            p.add_argument("--show", type=int, default=0, help="print this many example answers per mode")
        if name == "extra-tests":
            p.add_argument("--limit", type=int, default=300)
            p.add_argument("--ckpt", default=None, help="checkpoint to test (default: work/rzllm_<preset>.pt)")
            p.add_argument("--modes", nargs="+", choices=list(MODES), default=None, help="modes to test (default all)")
        if name == "gist-sweep":
            p.add_argument("--widths", default="48,96,192,384,768", help="gist MLP widths to try")
            p.add_argument("--steps", type=int, default=3000)
            p.add_argument("--lr", type=float, default=1e-3)
            p.add_argument("--limit", type=int, default=300)
        if name == "chat":
            p.add_argument("--max-new", type=int, default=120)
        if name == "ask":
            p.add_argument("--q", required=True)
            p.add_argument("--ctx", default="", help="text to answer from (reading question)")
            p.add_argument("--chat", action="store_true", help="chat format instead of Question/Answer")
            p.add_argument("--max-new", type=int, default=60)
            p.add_argument("-m", "--mode", choices=["y", "s", "n", "all"], default="all")
    r = sub.add_parser("bench-ref")
    r.add_argument("--model", required=True)
    r.add_argument("--bench-limit", type=int, default=500)
    r.add_argument("--limit", type=int, default=300)
    rf = sub.add_parser("ref-facts")
    rf.add_argument("--model", required=True)
    rf.add_argument("--steps", type=int, default=3000)
    rf.add_argument("--lr", type=float, default=2e-5)
    rf.add_argument("--limit", type=int, default=300)
    rf.add_argument("--bench", action="store_true")
    rf.add_argument("--bench-limit", type=int, default=500)
    for name in ("build-module", "test-module"):
        p = sub.add_parser(name)
        p.add_argument("--preset", default="small", choices=list(PRESETS))
        p.add_argument("--name", required=True, help="module name, e.g. products or squad")
        if name == "build-module":
            src = p.add_mutually_exclusive_group(required=True)
            src.add_argument("--folder", help="folder of .txt / .md files")
            src.add_argument("--csv", help="CSV file, one record per row")
            src.add_argument("--squad", type=int, help="use N SQuAD validation paragraphs (real test questions)")
            p.add_argument("--key", default=None, help="CSV key column (default: first column)")
            p.add_argument("--shards", type=int, default=10)
            p.add_argument("--width", type=int, default=256, help="MLP width of each shard")
            p.add_argument("--lora", type=int, default=0, metavar="RANK",
                           help="baseline: each shard = LoRA of this rank on attention + reasoning core "
                                "(64 at base size ~ same MB as a width-256 shard); use a new --name")
            p.add_argument("--passes", type=float, default=30, help="times each example is seen")
            p.add_argument("--replay", type=float, default=0.25,
                           help="reading examples added per batch, as a share of --bsz (0 = none, as before)")
            p.add_argument("--lr", type=float, default=None, help="default 1e-3 (MLP shard), 2e-4 (LoRA)")
            p.add_argument("--bsz", type=int, default=16)
            p.add_argument("--only-shard", type=int, default=None, help="rebuild only this shard (update)")
            p.add_argument("--endpoint", default=None, help="teacher for questions on documents, e.g. Ollama")
            p.add_argument("--model", default="qwen3:8b")
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--questions", type=int, default=6, help="teacher questions per document chunk")
        else:
            p.add_argument("--limit", type=int, default=1000)
            p.add_argument("--drop", type=int, default=0, help="shard to delete in the deletion test")
            p.add_argument("--show-errors", type=int, default=0, help="print this many RAG mistakes")
            p.add_argument("--rag-lines", action="store_true",
                           help="RAG baseline with each CSV field on its own line (a stronger prompt format)")
            p.add_argument("--check-changes", default=None,
                           help="another version of the CSV: ask about exactly the cells that differ")
    for name in ("make-module", "module-test"):
        p = sub.add_parser(name)
        p.add_argument("--preset", default="small", choices=list(PRESETS))
        p.add_argument("--limit", type=int, default=300)
        if name == "make-module":
            p.add_argument("--name", required=True, help="module name, e.g. B")
            p.add_argument("--seed", type=int, default=2, help="which new set of fictional people")
            p.add_argument("--n", type=int, default=1000, help="number of people in this module")
            p.add_argument("--steps", type=int, default=8000)
            p.add_argument("--bsz", type=int, default=8)
            p.add_argument("--accum", type=int, default=4)
            p.add_argument("--web-n", type=int, default=4, help="web replay sequences per micro-batch (use 2 with --bsz 4 --accum 8 to save GPU memory)")
            p.add_argument("--lr-full", type=float, default=2e-4)
            p.add_argument("--lr-gist", type=float, default=5e-4)
            p.add_argument("--check-every", type=int, default=2000)
        else:
            p.add_argument("--modules", nargs="+", default=["A", "B"])
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    if a.cmd not in ("teacher", "data", "compare", "export"):
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("rzllm needs an NVIDIA GPU with CUDA (e.g. RTX 5070 Ti); none found")
    {"teacher": teacher, "data": data, "pretrain": pretrain, "finetune": finetune, "eval": evaluate,
     "extra-tests": extra_cmd, "fact-probe": fact_probe, "memorize": memorize, "make-module": make_module, "module-test": module_test,
     "build-module": build_module, "test-module": test_module, "gist-sweep": gist_sweep, "bench-ref": bench_ref, "ref-facts": ref_facts, "compare": compare,
     "ask": ask, "chat": chat_loop, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
