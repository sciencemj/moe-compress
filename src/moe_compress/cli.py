"""moe-compress CLI: `stats` (routing stats) and `eval` (one pruning point: generation + KL)."""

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
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} already exists")
    else:
        a.out, a.n = a.out or "outputs/stats.npz", 512 if a.n is None else a.n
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


def gates_sha(model) -> str:
    """Hash of all router weights (~1.5 MB). Tells checkpoints apart: --model is only a path, and pruning leaves lm_head alone."""
    import hashlib

    import numpy as np
    from mlx.utils import tree_flatten

    return hashlib.sha256(b"".join(np.array(v).tobytes() for layer in model.layers
                                   for _, v in sorted(tree_flatten(layer.mlp.gate.parameters())))).hexdigest()


def build_mask(a, model):
    """Keep-mask for --method/--mode/--ratio/--seed; None for --method none."""
    import numpy as np

    from . import prune, stats

    L, E, K = len(model.layers), model.layers[0].mlp.gate.weight.shape[0], model.layers[0].mlp.top_k
    if a.method == "none":
        keep = None
        a.mode, a.ratio, a.seed = None, 0.0, None  # unused; keep the defaults out of settings and SUMMARY
    else:
        score = (np.random.default_rng(a.seed).random((L, E)) if a.method == "random"
                 else prune.scores(stats.load(a.stats), a.method))
        keep = prune.keep_mask(score, a.ratio, a.mode, K)
    print(f"{a.method} {a.mode} ratio {a.ratio}: removed {0 if keep is None else int((~keep).sum())} of {L * E} experts", flush=True)
    return keep


def cmd_save(a):
    from mlx_lm import load

    from . import prune

    if Path(a.out).exists():
        raise SystemExit(f"{a.out} already exists")
    model, tok, config = load(a.model, return_config=True)
    prune.slice_and_save(model, tok, config, build_mask(a, model), a.model, a.out)
    print(f"saved {a.out}")


def cmd_eval(a):
    import hashlib

    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    from . import data, prune
    from .metrics import answer_agreement, gsm8k_answer, teacher_forced_kl

    model, tok = load(a.model)
    keep = build_mask(a, model)
    rows = data.gsm8k("test", a.n, seed=0)
    summary = {"method": a.method, "mode": a.mode, "ratio": a.ratio, "seed": a.seed, "n": len(rows)}

    if a.gen:  # before KL, so a settings mismatch fails right away
        base = {}
        if a.baseline and Path(a.baseline).exists():
            base = {r["i"]: r["pred"] for r in map(json.loads, Path(a.baseline).read_text().splitlines())}
        prompts = [data.chat_tokens(tok, r["question"]) for r in rows]
        golds = [data.gold_answer(r["answer"]) for r in rows]
        sha = lambda x: hashlib.sha256(x).hexdigest()
        settings = {"model": a.model, "method": a.method, "mode": a.mode, "ratio": a.ratio, "seed": a.seed,
                    "n": len(rows), "max_tokens": a.max_tokens, "gates": gates_sha(model), "mask": keep is not None and sha(keep.tobytes()),
                    "prompts": sha(json.dumps([prompts, golds]).encode()), "baseline": sha(json.dumps(base).encode())}
        recs = resume(a.out, settings, golds)
        print(f"{a.out}: {len(recs)} of {len(rows)} rows already done", flush=True)

    if a.kl and keep is not None:
        t0 = time.time()
        seqs, plens = data.eval_tokens(tok, rows)
        summary.update(teacher_forced_kl(model, seqs, plens, keep, a.kl_batch, tok.pad_token_id or 0))
        summary["kl_seconds"] = round(time.time() - t0)
        print(f"KL {summary['kl']:.4f} nats/tok, top-1 {summary['top1']:.4f} over {summary['tokens']} answer tokens, {summary['kl_seconds']}s", flush=True)

    if a.gen:
        prune.apply_mask(model, keep)
        with open(a.out, "a") as f:
            for i in range(len(recs), len(rows)):
                t0 = time.time()
                out = generate(model, tok, prompts[i], max_tokens=a.max_tokens, sampler=make_sampler(0.0))
                rec = {"i": i, "pred": gsm8k_answer(out), "gold": golds[i], "base_pred": base.get(i),
                       "ntok": len(tok.encode(out)), "has_hash": "####" in out, "out": out, "sec": round(time.time() - t0, 3)}
                recs.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if (i + 1) % 25 == 0:
                    print(f"  {i + 1}: acc {sum(x['pred'] == x['gold'] for x in recs) / len(recs):.3f}, {sum(x['sec'] for x in recs):.0f}s", flush=True)
        summary.update(
            acc=sum(x["pred"] == x["gold"] for x in recs) / len(recs),
            agree=answer_agreement([x["pred"] for x in recs], [x["base_pred"] for x in recs]) if base else None,
            mean_ntok=sum(x["ntok"] for x in recs) / len(recs),
            truncated=sum(x["ntok"] >= a.max_tokens - 1 for x in recs),
            has_hash=sum(x["has_hash"] for x in recs),
            gen_seconds=round(sum(x["sec"] for x in recs)),
            peak_gb=round(mx.get_peak_memory() / 1e9, 2),
        )
    print("SUMMARY " + json.dumps(summary), flush=True)


def cmd_mmlu(a):
    import hashlib

    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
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
    settings = {"task": "mmlu", "model": a.model, "method": a.method, "mode": a.mode, "ratio": a.ratio, "seed": a.seed,
                "n": len(rows), "letters": letters, "ref": a.ref, "gates": gates_sha(model),
                "lm_head": sha(b"".join(np.array(v).tobytes() for _, v in sorted(tree_flatten(model.lm_head.parameters())))),
                "mask": bias[0] is not None and sha(b"".join(np.array(b).tobytes() for b in bias)),
                "prompts": sha(json.dumps([prompts, golds]).encode())}
    if a.ref:
        ref = np.load(f"{a.ref}.hidden.npy", mmap_mode="r")
        ref_meta = json.loads(Path(f"{a.ref}.meta.json").read_text())
        ref_raw = Path(a.ref).read_bytes()
        if (any(ref_meta[k] != settings[k] for k in ("prompts", "lm_head")) or not ref_raw.endswith(b"\n")
                or ref_raw.count(b"\n") != len(rows) or ref.shape != (len(rows), model.args.hidden_size)):
            raise SystemExit(f"{a.ref} is not a complete run on the same questions and lm_head")
        settings.update(ref_gates=ref_meta.get("gates"), ref_mask=ref_meta["mask"])
    recs = resume(a.out, settings, golds)
    # last hidden state of every question; pruning leaves lm_head alone, so this gives later runs the
    # exact reference logits for KL at 4 KB per question instead of 300 KB
    hidden_path = Path(f"{a.out}.hidden.npy")
    if not a.ref:
        if recs and not hidden_path.exists():
            raise SystemExit(f"{hidden_path} is missing; use another --out")
        store = np.lib.format.open_memmap(hidden_path, mode="r+" if recs else "w+", dtype=np.float16,
                                          shape=(len(rows), model.args.hidden_size))
    print(f"{a.out}: {len(recs)} of {len(rows)} rows already done", flush=True)
    # wired: plain forward passes crawl when macOS swaps model pages out (generate() wires by itself)
    with open(a.out, "a") as f, wired_limit(model):
        for i in range(len(recs), len(rows)):
            t0 = time.time()
            hidden = model.model(mx.array([prompts[i]]))[:, -1:]  # lm_head on the answer position only
            logits = model.lm_head(hidden)
            lp, top = letter_scores(logits[0, 0], letters)
            rec = {"i": i, "subject": rows[i]["subject"], "gold": golds[i], "pred": "ABCD"[int(np.argmax(lp))],
                   "logprobs": lp, "letter_mass": float(np.exp(lp).sum()), "top_token": top}
            if a.ref:
                rec["kl"], _, _ = kl_top1(model.lm_head(mx.array(np.array(ref[i]))[None, None]), logits, mx.array([[True]]))
            else:
                store[i] = np.array(hidden[0, 0])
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
        **{k: settings[k] for k in ("model", "method", "ratio", "n")}, "acc": sum(r["pred"] == r["gold"] for r in recs) / n,
        "kl": sum(r["kl"] for r in recs) / n if a.ref else None, "letter_mass": sum(r["letter_mass"] for r in recs) / n,
        "top_is_letter": sum(r["top_token"] in letters for r in recs) / n, "seconds": round(sum(r["sec"] for r in recs)),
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
    e = sub.add_parser("eval", help="evaluate one pruning point on GSM8K test (greedy answers + teacher-forced KL)")
    add_mask_args(e, ("none", "random", "freq", "wfreq", "reap"))
    e.add_argument("--n", type=int, default=250, help="first n of GSM8K test shuffled with seed 0")
    e.add_argument("--max-tokens", type=int, default=512)
    e.add_argument("--baseline", default="outputs/baseline_acc.jsonl", help="unpruned answers for agreement")
    e.add_argument("--out", default="outputs/eval.jsonl")
    e.add_argument("--kl-batch", type=int, default=2)
    e.add_argument("--no-gen", dest="gen", action="store_false")
    e.add_argument("--no-kl", dest="kl", action="store_false")
    e.set_defaults(fn=cmd_eval)
    v = sub.add_parser("save", help="write a physically smaller checkpoint (uniform masks only)")
    add_mask_args(v)
    v.add_argument("--out", required=True)
    v.set_defaults(fn=cmd_save)
    u = sub.add_parser("mmlu", help="zero-shot MMLU from the A/B/C/D logits; rerun to resume")
    add_mask_args(u, ("none", "random", "freq", "wfreq", "reap"), "none")
    u.add_argument("--n", type=int, help="about n questions spread over all subjects (default: all 14,042)")
    u.add_argument("--ref", help="finished unpruned --out to compute KL against; without it, the reference is stored")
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
