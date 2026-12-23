"""Distribution metrics on paired (reference, pruned) logits, and GSM8K answer scoring."""

import re
from decimal import Decimal, InvalidOperation

import mlx.core as mx
import numpy as np


def kl_top1(ref_logits: mx.array, new_logits: mx.array, valid: mx.array) -> tuple[float, float, int]:
    """Sums over valid positions of KL(P_ref || P_new) (nats) and top-1 agreement, plus the count.
    Logits (B, L, V); valid (B, L) bool."""
    r, n = ref_logits.astype(mx.float32), new_logits.astype(mx.float32)
    lp = r - mx.logsumexp(r, axis=-1, keepdims=True)
    lq = n - mx.logsumexp(n, axis=-1, keepdims=True)
    p = mx.exp(lp)
    kl = mx.where(p > 0, p * (lp - lq), 0.0).sum(-1)
    agree = r.argmax(-1) == n.argmax(-1)
    return float(mx.where(valid, kl, 0.0).sum()), float(mx.where(valid, agree, False).sum()), int(valid.sum())


_NUM = re.compile(r"[-+]?\s*\$?\s*(?:\d[\d,]*(?:\.\d+)?|\.\d+)")


def gsm8k_answer(text: str, cut: bool = False) -> str | None:
    """Predicted answer, canonicalized ('$1,200.00' -> '1200', '-$15' -> '-15', '.5' -> '0.5'): first number on the
    line of the last '####' that has one there, else the last number in the text. With cut (generation stopped at
    the token limit), a number touching the end of the text is dropped first: it may lack digits."""
    if cut:
        text = re.sub(r"[\d.,]+\Z", "", text)
    lines = [_NUM.findall(part.split("\n")[0]) for part in text.split("####")[1:]]
    nums = next((n for n in reversed(lines) if n), None) or _NUM.findall(text)[-1:]
    if not nums:
        return None
    try:
        d = Decimal(re.sub(r"[\s$,+]", "", nums[0]))
    except InvalidOperation:
        return None
    s = format(d, "f")
    s = s.rstrip("0").rstrip(".") if "." in s else s
    return "0" if s in ("-0", "") else s


def letter_scores(logits: mx.array, letter_ids: list[int]) -> tuple[list[float], int]:
    """(log-probabilities of the answer letters under the full softmax, overall argmax token)."""
    x = logits.astype(mx.float32)
    return (x - mx.logsumexp(x))[mx.array(letter_ids)].tolist(), int(x.argmax())


def answer_agreement(preds: list[str | None], base_preds: list[str | None]) -> float:
    """Share of questions where the pruned model's parsed answer equals the baseline's (both None agrees)."""
    assert len(preds) == len(base_preds)
    return sum(p == b for p, b in zip(preds, base_preds)) / len(preds)


def teacher_forced_kl(model, seqs, prompt_lens, keep, batch_size: int = 2, pad_id: int = 0) -> dict:
    """Mean KL(P_orig || P_pruned) and top-1 agreement over answer-token positions; the reference
    is the same model with the mask off, so no logits are stored."""
    from .data import batches
    from .prune import apply_mask

    kl = agree = n = 0
    try:
        for toks, valid in batches(seqs, batch_size, pad_id, prompt_lens):
            apply_mask(model, None)
            ref = model(toks)
            apply_mask(model, keep)
            k, a, c = kl_top1(ref, model(toks), valid)
            kl, agree, n = kl + k, agree + a, n + c
            mx.clear_cache()
    finally:
        apply_mask(model, None)
    return {"kl": kl / n, "top1": agree / n, "tokens": n}


MMLU_MATH = {"abstract_algebra", "college_mathematics", "elementary_mathematics", "high_school_mathematics", "high_school_statistics"}


def mmlu_report(base: list[dict], new: list[dict]) -> dict:
    """Paired comparison on the same questions, for everything outside math (the main result), math
    and all. Differences are new - base with 95% intervals: per question, and macro over subjects
    (questions resampled only within their subject, the subjects themselves are fixed)."""
    if [(r["i"], r["subject"], r["gold"]) for r in base] != [(r["i"], r["subject"], r["gold"]) for r in new]:
        raise ValueError("the two files do not hold the same questions")
    ok_b = np.array([r["pred"] == r["gold"] for r in base], float)
    ok_n = np.array([r["pred"] == r["gold"] for r in new], float)
    same = np.array([b["pred"] == n["pred"] for b, n in zip(base, new)], float)
    subject = np.array([r["subject"] for r in base])
    math = np.isin(subject, list(MMLU_MATH))
    d = ok_n - ok_b

    def ci(mean, var):
        return [mean, mean - 1.96 * var**0.5, mean + 1.96 * var**0.5]

    def var(x):  # of the mean; a single question gives no variance estimate
        return x.var(ddof=1) / len(x) if len(x) > 1 else float("nan")

    def part(sel):
        subs = [sel & (subject == s) for s in np.unique(subject[sel])]
        macro = lambda x: float(np.mean([x[s].mean() for s in subs]))
        out = {"n": int(sel.sum()), "subjects": len(subs), "acc_base": ok_b[sel].mean(), "acc_new": ok_n[sel].mean(),
               "diff": ci(d[sel].mean(), var(d[sel])), "lost": int((d[sel] < 0).sum()), "gained": int((d[sel] > 0).sum()),
               "macro_base": macro(ok_b), "macro_new": macro(ok_n),
               "macro_diff": ci(macro(d), sum(var(d[s]) for s in subs) / len(subs) ** 2), "agree": same[sel].mean()}
        if "kl" in new[0]:
            kl = np.array([r["kl"] for r in new])[sel]
            out["kl"] = ci(kl.mean(), var(kl))
        return out

    report = {name: part(sel) for name, sel in (("other", ~math), ("math", math), ("all", math | ~math)) if sel.any()}
    report["per_subject_diff_exploratory"] = {str(s): float(d[subject == s].mean()) for s in np.unique(subject)}
    return report
