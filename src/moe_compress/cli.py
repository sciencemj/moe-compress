"""moe-compress CLI: `stats` (routing stats) and `eval` (one pruning point on GSM8K)."""

import argparse
import json
import time
from pathlib import Path

MODEL = "mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit"


def cmd_stats(a):
    import numpy as np
    from mlx_lm import load
    from mlx_lm.generate import wired_limit

    from . import data, stats

    if a.data == "mmlu":
        a.out = a.out or "outputs/stats_mmlu.npz"
    else:
        a.out, a.n = a.out or "outputs/stats.npz", 512 if a.n is None else a.n
    if Path(a.out).exists():  # another model's scores may be there
        raise SystemExit(f"{a.out} already exists")
    t0 = time.time()
    model, tok = load(a.model)
    print(f"loaded {a.model} in {time.time() - t0:.0f}s", flush=True)
    seqs = data.mmlu_calib_tokens(tok, a.n) if a.data == "mmlu" else data.calib_tokens(tok, a.n, a.seed)
    lens = [len(x) for x in seqs]
    print(f"{len(seqs)} calib seqs, {sum(lens)} tokens, mean {sum(lens) / len(lens):.0f} max {max(lens)}", flush=True)
    with wired_limit(model):  # see cmd_mmlu
        s = stats.collect(model, seqs, a.batch_size, tok.pad_token_id or 0, log_every=16)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    stats.save(s, a.out)
    c = s["counts"]
    assert int(c.sum()) == s["tokens"] * s["top_k"] * c.shape[0], "count invariant broken"
    print(f"saved {a.out}: {c.shape} layers x experts, {s['tokens']} tokens, {s['seconds']:.0f}s")
    frac = c / c.sum(1, keepdims=True)
    print(f"per-layer usage share: min {frac.min():.4f} max {frac.max():.4f} (uniform {1 / c.shape[1]:.4f})")
    print(f"never-selected experts total: {int((c == 0).sum())}; share < 0.1%: {int((frac < 1e-3).sum())}")
    cum = np.cumsum(np.sort(frac, 1)[:, ::-1], 1)
    n50, n90 = (cum < 0.5).sum(1) + 1, (cum < 0.9).sum(1) + 1
    print("experts covering 50% / 90% of selections, per layer:")
    print("  n50:", n50.tolist())
    print("  n90:", n90.tolist())
    print(f"  mean n50 {n50.mean():.1f}, n90 {n90.mean():.1f} of {c.shape[1]}")
    for l in (0, c.shape[0] // 2, c.shape[0] - 1):
        o = np.argsort(c[l])
        print(f"layer {l}: top {o[::-1][:5].tolist()} {c[l][o[::-1][:5]].astype(int).tolist()} | bottom {o[:5].tolist()} {c[l][o[:5]].astype(int).tolist()}")


def resume(out, settings: dict, golds: list[str]) -> list[dict]:
    """Rows already in `out`, for appending the rest. Settings live in `<out>.meta.json`; refuses an
    output written with other settings or other questions. Drops a last line cut off mid-write."""
    out, meta = Path(out), Path(f"{out}.meta.json")
    if not out.exists() or out.stat().st_size == 0:
        out.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps(settings, indent=1))
        return []
    old = json.loads(meta.read_text()) if meta.exists() else None
    if old != settings:
        raise SystemExit(f"{out} exists with {'other' if old else 'unknown'} settings; use another --out")
    raw = out.read_bytes()
    whole = raw[: raw.rfind(b"\n") + 1]
    recs = [json.loads(line) for line in whole.splitlines()]
    if [(r["i"], r["gold"]) for r in recs] != list(enumerate(golds[: len(recs)])) or len(recs) > len(golds):
        raise SystemExit(f"{out} rows do not match the current questions; use another --out")
    if len(whole) < len(raw):
        with open(out, "r+b") as f:
            f.truncate(len(whole))
    return recs


def params_sha(module) -> str:
    """Hash of all parameters. Tells variants apart that share a path, a router or a mask: other bits, other experts, other weights."""
    import hashlib

    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten

    h = hashlib.sha256()
    for _, v in sorted(tree_flatten(module.parameters())):
        h.update(np.array(v.view(mx.uint8)))
    return h.hexdigest()


def lm_head(model):
    """(module holding the output weights, function from last hidden states to logits), as in the model's own forward pass."""
    if not model.args.tie_word_embeddings:
        return model.lm_head, model.lm_head
    e, scale = model.model.embed_tokens, getattr(model.args, "logits_scaling", 1)
    return e, lambda h: e.as_linear(h) / scale


def open_ref(ref, settings: dict, rows: int, shape: tuple, head):
    """(stored hidden states, function giving their logits) of a finished reference run. Records the reference in
    `settings`. If the reference model has another output layer, only that layer is loaded."""
    import numpy as np
    from mlx_lm import load

    hidden = np.load(f"{ref}.hidden.npy", mmap_mode="r")
    meta, raw = json.loads(Path(f"{ref}.meta.json").read_text()), Path(ref).read_bytes()
    if meta["prompts"] != settings["prompts"] or not raw.endswith(b"\n") or raw.count(b"\n") != rows or hidden.shape != shape:
        raise SystemExit(f"{ref} is not a complete run on the same questions")
    if meta["lm_head"] != settings["lm_head"]:
        module, head = lm_head(load(meta["model"], lazy=True)[0])
        if params_sha(module) != meta["lm_head"]:
            raise SystemExit(f"{meta['model']} is no longer the model behind {ref}")
    settings.update(ref_weights=meta.get("weights", meta.get("gates")), ref_mask=meta["mask"], ref_lm_head=meta["lm_head"])
    return hidden, head


def open_store(out, recs: list, shape: tuple):
    """Memory-mapped file for a reference run's hidden states, next to `out`."""
    import numpy as np

    path = Path(f"{out}.hidden.npy")
    if recs and not path.exists():
        raise SystemExit(f"{path} is missing; use another --out")
    return np.lib.format.open_memmap(path, mode="r+" if recs else "w+", dtype=np.float16, shape=shape)


def build_mask(a, model):
    """Keep-mask for --method/--mode/--ratio/--seed; None for --method none."""
    import numpy as np

    from . import prune, stats

    if a.method == "none":
        a.mode, a.ratio, a.seed, a.stats = None, 0.0, None, None  # unused; keep the defaults out of settings and SUMMARY
        return None
    blocks = prune.install_probes(model)
    L, E, K = len(blocks), blocks[0].gate.weight.shape[0], blocks[0].top_k
    if a.method == "random":
        a.stats = None  # not read
    score = (np.random.default_rng(a.seed).random((L, E)) if a.method == "random"
             else prune.scores(stats.load(a.stats), a.method))
    keep = prune.keep_mask(score, a.ratio, a.mode, K)
    print(f"{a.method} {a.mode} ratio {a.ratio}: removed {int((~keep).sum())} of {L * E} experts", flush=True)
    return keep


def cmd_save(a):
    from mlx_lm import load

    from . import prune

    if Path(a.out).exists():
        raise SystemExit(f"{a.out} already exists")
    model, tok, config = load(a.model, return_config=True)
    prune.slice_and_save(model, tok, config, build_mask(a, model), a.model, a.out)
    print(f"saved {a.out}")


def cmd_quantize(a):
    from mlx_lm import load

    from . import prune

    if Path(a.out).exists():
        raise SystemExit(f"{a.out} already exists")
    model, tok, config = load(a.model, return_config=True, lazy=True)
    prune.quantize_and_save(model, tok, config, a.bits, a.expert_bits or a.bits, a.model, a.out)
    print(f"saved {a.out}")


def read_baseline(path, golds: list[str]) -> dict:
    """Answers of a finished `eval` output that covers at least the same questions."""
    if not Path(path).is_file():
        raise SystemExit(f"--baseline {path} does not exist")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if [(r["i"], r["gold"]) for r in rows[: len(golds)]] != list(enumerate(golds)):
        raise SystemExit(f"--baseline {path} has {len(rows)} rows and does not cover the same {len(golds)} questions")
    return {r["i"]: r["pred"] for r in rows}


def cmd_eval(a):
    import hashlib

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    from . import data, prune
    from .metrics import answer_agreement, gsm8k_answer, teacher_forced_kl

    model, tok = load(a.model)
    keep = build_mask(a, model)
    rows = data.gsm8k("test", a.n, seed=0)
    summary = {"method": a.method, "mode": a.mode, "ratio": a.ratio, "seed": a.seed, "stats": a.stats, "n": len(rows)}
    if a.self_kl and keep is None:
        raise SystemExit("--self-kl compares --model with and without a mask; --method none has no mask")

    if a.gen:  # before KL, so a settings mismatch fails right away
        prompts = [data.chat_tokens(tok, r["question"]) for r in rows]
        golds = [data.gold_answer(r["answer"]) for r in rows]
        base = {} if a.baseline is None else read_baseline(a.baseline, golds)
        sha = lambda x: hashlib.sha256(x).hexdigest()
        settings = {"model": a.model, "method": a.method, "mode": a.mode, "ratio": a.ratio, "seed": a.seed,
                    "answer_rule": 2,  # 1: before gsm8k_answer knew about cut texts; never mix the two in a file
                    "n": len(rows), "max_tokens": a.max_tokens, "weights": params_sha(model), "mask": keep is not None and sha(keep.tobytes()),
                    "prompts": sha(json.dumps([prompts, golds]).encode()), "baseline": sha(json.dumps(base).encode())}
        recs = resume(a.out, settings, golds)
        print(f"{a.out}: {len(recs)} of {len(rows)} rows already done", flush=True)

    if a.self_kl:
        t0 = time.time()
        seqs, plens = data.eval_tokens(tok, rows)
        res = teacher_forced_kl(model, seqs, plens, keep, a.kl_batch, tok.pad_token_id or 0)
        summary.update({f"self_{k}": v for k, v in res.items()}, self_kl_seconds=round(time.time() - t0))
        print(f"KL against {a.model} without the mask: {res['kl']:.4f} nats/tok, top-1 {res['top1']:.4f} over {res['tokens']} answer tokens", flush=True)

    if a.gen:
        prune.apply_mask(model, keep)
        with open(a.out, "a") as f:
            for i in range(len(recs), len(rows)):
                t0 = time.time()
                out = ""
                for r in stream_generate(model, tok, prompts[i], max_tokens=a.max_tokens, sampler=make_sampler(0.0)):
                    out += r.text
                cut = r.finish_reason == "length"
                rec = {"i": i, "pred": gsm8k_answer(out, cut), "gold": golds[i], "base_pred": base.get(i),
                       "ntok": r.generation_tokens, "cut": cut, "has_hash": "####" in out, "out": out, "sec": round(time.time() - t0, 3)}
                recs.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if (i + 1) % 25 == 0:
                    print(f"  {i + 1}: acc {sum(x['pred'] == x['gold'] for x in recs) / len(recs):.3f}, {sum(x['sec'] for x in recs):.0f}s", flush=True)
        summary.update(
            acc=sum(x["pred"] == x["gold"] for x in recs) / len(recs),
            agree=answer_agreement([x["pred"] for x in recs], [x["base_pred"] for x in recs]) if base else None,
            mean_ntok=sum(x["ntok"] for x in recs) / len(recs),
            truncated=sum(x["cut"] for x in recs),
            has_hash=sum(x["has_hash"] for x in recs),
            gen_seconds=round(sum(x["sec"] for x in recs)),
            peak_gb=round(mx.get_peak_memory() / 1e9, 2),
        )
    print("SUMMARY " + json.dumps(summary), flush=True)


def cmd_mmlu(a):
    import hashlib

    import mlx.core as mx
    import numpy as np
    from mlx_lm import load
    from mlx_lm.generate import wired_limit

    from . import data, prune
    from .metrics import kl_top1, letter_scores

    model, tok = load(a.model)
    prune.apply_mask(model, build_mask(a, model))
    rows = data.mmlu(a.n)
    prompts = [data.mmlu_prompt(tok, r) for r in rows]
    golds = ["ABCD"[r["answer"]] for r in rows]
    letters = [tok.encode(c, add_special_tokens=False) for c in "ABCD"]
    assert all(len(t) == 1 for t in letters), letters
    letters = [t[0] for t in letters]
    sha = lambda x: hashlib.sha256(x).hexdigest()
    bias = [b.probe.bias for b in prune.install_probes(model)]
    head_module, head = lm_head(model)
    settings = {"task": "mmlu", "model": a.model, "method": a.method, "mode": a.mode, "ratio": a.ratio, "seed": a.seed,
                "n": len(rows), "letters": letters, "ref": a.ref, "weights": params_sha(model),
                "lm_head": params_sha(head_module),
                "mask": bias[0] is not None and sha(b"".join(np.array(b).tobytes() for b in bias)),
                "prompts": sha(json.dumps([prompts, golds]).encode())}
    # last hidden state of every question; with the reference's lm_head this gives later runs the exact
    # reference logits for KL at 4 KB per question instead of 300 KB
    shape = (len(rows), model.args.hidden_size)
    if a.ref:
        ref, ref_head = open_ref(a.ref, settings, len(rows), shape, head)
    recs = resume(a.out, settings, golds)
    if not a.ref:
        store = open_store(a.out, recs, shape)
    print(f"{a.out}: {len(recs)} of {len(rows)} rows already done", flush=True)
    # wired: plain forward passes crawl when macOS swaps model pages out (generate() wires by itself)
    with open(a.out, "a") as f, wired_limit(model):
        for i in range(len(recs), len(rows)):
            t0 = time.time()
            hidden = model.model(mx.array([prompts[i]]))[:, -1:]  # lm_head on the answer position only
            logits = head(hidden)
            lp, top = letter_scores(logits[0, 0], letters)
            rec = {"i": i, "subject": rows[i]["subject"], "gold": golds[i], "pred": "ABCD"[int(np.argmax(lp))],
                   "logprobs": lp, "letter_mass": float(np.exp(lp).sum()), "top_token": top}
            if a.ref:
                rec["kl"], _, _ = kl_top1(ref_head(mx.array(np.array(ref[i]))[None, None].astype(hidden.dtype)), logits, mx.array([[True]]))
            else:
                store[i] = np.array(hidden[0, 0].astype(mx.float16))
                store.flush()  # before the row, so a finished row always has its reference
            mx.clear_cache()
            rec["sec"] = round(time.time() - t0, 3)
            recs.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) % 250 == 0:
                print(f"  {i + 1}: {sum(x['sec'] for x in recs):.0f}s", flush=True)
    n = len(recs)
    print("SUMMARY " + json.dumps({
        **{k: settings[k] for k in ("model", "method", "ratio", "n")}, "stats": a.stats, "acc": sum(r["pred"] == r["gold"] for r in recs) / n,
        "kl": sum(r["kl"] for r in recs) / n if a.ref else None, "letter_mass": sum(r["letter_mass"] for r in recs) / n,
        "top_is_letter": sum(r["top_token"] in letters for r in recs) / n, "seconds": round(sum(r["sec"] for r in recs)),
        "peak_gb": round(mx.get_peak_memory() / 1e9, 2)}), flush=True)


def cmd_kl(a):
    import hashlib

    import mlx.core as mx
    import numpy as np
    from mlx_lm import load
    from mlx_lm.generate import wired_limit

    from . import data, prune
    from .metrics import kl_top1

    model, tok = load(a.model)
    keep = build_mask(a, model)
    prune.apply_mask(model, keep)
    rows = data.gsm8k("test", a.n, seed=0)
    seqs, plens = data.eval_tokens(tok, rows)
    golds = [data.gold_answer(r["answer"]) for r in rows]
    starts = np.cumsum([0] + [len(q) - p + 1 for q, p in zip(seqs, plens)]).tolist()  # positions as in data.batches
    head_module, head = lm_head(model)
    sha = lambda x: hashlib.sha256(x).hexdigest()
    settings = {"task": "gsm8k_kl", "model": a.model, "method": a.method, "mode": a.mode, "ratio": a.ratio, "seed": a.seed,
                "n": len(rows), "ref": a.ref, "weights": params_sha(model), "lm_head": params_sha(head_module),
                "mask": keep is not None and sha(keep.tobytes()), "prompts": sha(json.dumps([seqs, plens]).encode())}
    shape = (starts[-1], model.args.hidden_size)
    if a.ref:
        ref, ref_head = open_ref(a.ref, settings, len(rows), shape, head)
    recs = resume(a.out, settings, golds)
    if not a.ref:
        store = open_store(a.out, recs, shape)
    print(f"{a.out}: {len(recs)} of {len(rows)} rows already done", flush=True)
    with open(a.out, "a") as f, wired_limit(model):  # see cmd_mmlu
        for i in range(len(recs), len(rows)):
            t0 = time.time()
            hidden = model.model(mx.array([seqs[i]]))[:, plens[i] - 1:]
            rec = {"i": i, "gold": golds[i], "tokens": starts[i + 1] - starts[i]}
            if a.ref:
                h = mx.array(np.array(ref[starts[i]:starts[i + 1]]))[None].astype(hidden.dtype)
                rec["kl"], rec["agree"], _ = kl_top1(ref_head(h), head(hidden), mx.ones(h.shape[:2], dtype=mx.bool_))
            else:
                store[starts[i]:starts[i + 1]] = np.array(hidden[0].astype(mx.float16))
                store.flush()  # before the row, see cmd_mmlu
            mx.clear_cache()
            rec["sec"] = round(time.time() - t0, 3)
            recs.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
    per_token = lambda k: sum(r[k] for r in recs) / starts[-1] if a.ref else None
    print("SUMMARY " + json.dumps({**{k: settings[k] for k in ("model", "method", "ratio", "n")}, "stats": a.stats, "kl": per_token("kl"),
        "top1": per_token("agree"), "tokens": starts[-1], "seconds": round(sum(r["sec"] for r in recs)),
        "peak_gb": round(mx.get_peak_memory() / 1e9, 2)}), flush=True)


def cmd_mmlu_report(a):
    from .metrics import mmlu_report

    base, new = ([json.loads(line) for line in Path(p).read_text().splitlines()] for p in (a.base, a.new))
    print(json.dumps(mmlu_report(base, new), indent=1))


def add_mask_args(p, methods=("random", "freq", "wfreq", "reap"), method="freq"):
    p.add_argument("--model", default=MODEL)
    p.add_argument("--method", default=method, choices=methods)
    p.add_argument("--mode", default="uniform", choices=["uniform", "global"])
    p.add_argument("--ratio", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0, help="seed for --method random")
    p.add_argument("--stats", default="outputs/stats.npz")


def main(argv=None):
    p = argparse.ArgumentParser(prog="moe-compress")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats", help="collect per-expert routing stats on calibration data")
    s.add_argument("--model", default=MODEL)
    s.add_argument("--data", default="gsm8k", choices=["gsm8k", "mmlu"], help="GSM8K train or MMLU validation")
    s.add_argument("--n", type=int, help="number of questions (default: 512 for gsm8k, all for mmlu)")
    s.add_argument("--seed", type=int, default=0, help="shuffle seed, gsm8k only")
    s.add_argument("--batch-size", type=int, default=4)
    s.add_argument("--out", help="default: outputs/stats.npz, or outputs/stats_mmlu.npz for mmlu")
    s.set_defaults(fn=cmd_stats)
    e = sub.add_parser("eval", help="evaluate one pruning point on GSM8K test (greedy answers, optional KL)")
    add_mask_args(e, ("none", "random", "freq", "wfreq", "reap"))
    e.add_argument("--n", type=int, default=250, help="first n of GSM8K test shuffled with seed 0")
    e.add_argument("--max-tokens", type=int, default=512)
    e.add_argument("--baseline", help="finished eval --out of the reference model, for answer agreement")
    e.add_argument("--out", default="outputs/eval.jsonl")
    e.add_argument("--self-kl", action="store_true", help="also report KL of the masked model against --model without the mask; for another reference use `kl`")
    e.add_argument("--kl-batch", type=int, default=2, help="batch size for --self-kl")
    e.add_argument("--no-gen", dest="gen", action="store_false")
    e.set_defaults(fn=cmd_eval)
    v = sub.add_parser("save", help="write a physically smaller checkpoint (uniform masks only)")
    add_mask_args(v)
    v.add_argument("--out", required=True)
    v.set_defaults(fn=cmd_save)
    z = sub.add_parser("quantize", help="write a quantized checkpoint from full-precision weights; routers stay unquantized")
    z.add_argument("--model", required=True)
    z.add_argument("--bits", type=int, default=4)
    z.add_argument("--expert-bits", type=int, help="bits for the routed experts (default: --bits)")
    z.add_argument("--out", required=True)
    z.set_defaults(fn=cmd_quantize)
    k = sub.add_parser("kl", help="per-question KL on GSM8K reference solutions against another model; rerun to resume")
    add_mask_args(k, ("none", "random", "freq", "wfreq", "reap"), "none")
    k.add_argument("--n", type=int, default=250, help="first n of GSM8K test shuffled with seed 0")
    k.add_argument("--ref", help="finished `kl` output of the reference model; without it, the reference is stored")
    k.add_argument("--out", required=True)
    k.set_defaults(fn=cmd_kl)
    u = sub.add_parser("mmlu", help="zero-shot MMLU from the A/B/C/D logits; rerun to resume")
    add_mask_args(u, ("none", "random", "freq", "wfreq", "reap"), "none")
    u.add_argument("--n", type=int, help="about n questions spread over all subjects (default: all 14,042)")
    u.add_argument("--ref", help="finished --out of the reference model to compute KL against; without it, the reference is stored")
    u.add_argument("--out", required=True)
    u.set_defaults(fn=cmd_mmlu)
    r = sub.add_parser("mmlu-report", help="paired comparison of two finished mmlu outputs")
    r.add_argument("base")
    r.add_argument("new")
    r.set_defaults(fn=cmd_mmlu_report)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
