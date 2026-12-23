"""Datasets: GSM8K calibration/eval (chat-formatted, teacher-forced) and fineweb-edu off-domain control."""

import re
from itertools import islice

import mlx.core as mx
from datasets import load_dataset

INSTRUCTION = "\nSolve step by step, and end with '#### <number>'."
TODAY = "December 18, 2024"  # Granite's chat template prints today's date; fixed, near the model's release
_CALC = re.compile(r"<<[^>]*>>")


def _chat(tokenizer, msgs: list[dict], add_generation_prompt: bool = True) -> list[int]:
    template, kw = getattr(tokenizer, "chat_template", None) or "", {}
    if "strftime_now" in template:  # a macro of the same name replaces the clock (callables passed in do not reach the template)
        kw["chat_template"] = "{%- macro strftime_now(_) -%}" + TODAY + "{%- endmacro -%}" + template
    return tokenizer.apply_chat_template(msgs, add_generation_prompt=add_generation_prompt, tokenize=True, **kw)


def strip_calc(answer: str) -> str:
    """Remove GSM8K calculator annotations, e.g. '48/2 = <<48/2=24>>24' -> '48/2 = 24'."""
    return _CALC.sub("", answer)


def gold_answer(answer: str) -> str:
    """Gold number after '####', commas/whitespace stripped."""
    return answer.split("####")[-1].strip().replace(",", "")


def gsm8k(split: str, n: int | None = None, seed: int = 0) -> list[dict]:
    ds = load_dataset("openai/gsm8k", "main", split=split).shuffle(seed=seed)
    if n is not None:
        ds = ds.select(range(min(n, len(ds))))
    return list(ds)


def mmlu(n: int | None = None, split: str = "test") -> list[dict]:
    """MMLU rows in dataset order; with n, n rows taken evenly from every subject. Other splits leave
    out questions that are also in test, so calibration never sees an evaluation question. Choices are
    not compared: some near-duplicates only reorder or rewrite them."""
    rows = list(load_dataset("cais/mmlu", "all", split=split))
    if split != "test":
        key = lambda r: re.sub(r"\W+", " ", r["question"].lower()).strip()
        test = {key(r) for r in load_dataset("cais/mmlu", "all", split="test")}
        total, rows = len(rows), [r for r in rows if key(r) not in test]
        print(f"MMLU {split}: left out {total - len(rows)} of {total} questions that are also in test", flush=True)
    if n is None:
        return rows
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["subject"], []).append(r)
    return [r for i in range(max(map(len, by.values()))) for rs in by.values() for r in rs[i : i + 1]][:n]


def mmlu_prompt(tokenizer, r: dict) -> list[int]:
    """Zero-shot chat prompt ending where the assistant's first token (the letter) comes next."""
    choices = "\n".join(f"{letter}. {c}" for letter, c in zip("ABCD", r["choices"]))
    text = f"{r['question']}\n{choices}\nAnswer with only the letter of the correct option (A, B, C or D)."
    return _chat(tokenizer, [{"role": "user", "content": text}])


def fineweb(n: int, min_chars: int = 500) -> list[str]:
    # streaming: only the first parquet rows are fetched, nothing large lands on disk
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    return [r["text"] for r in islice((r for r in ds if len(r["text"]) >= min_chars), n)]


def chat_tokens(tokenizer, question: str, answer: str | None = None) -> list[int]:
    """Chat-template tokens for question + INSTRUCTION; with `answer` (already cleaned) the
    assistant turn is included (teacher forcing), without it the prompt ends at the generation prompt."""
    msgs = [{"role": "user", "content": question + INSTRUCTION}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return _chat(tokenizer, msgs, answer is None)


def calib_tokens(tokenizer, n: int = 512, seed: int = 0) -> list[list[int]]:
    return [chat_tokens(tokenizer, r["question"], strip_calc(r["answer"])) for r in gsm8k("train", n, seed)]


def mmlu_calib_tokens(tokenizer, n: int | None = None) -> list[list[int]]:
    return [mmlu_prompt(tokenizer, r) for r in mmlu(n, "validation")]


def eval_tokens(tokenizer, rows: list[dict]) -> tuple[list[list[int]], list[int]]:
    """Teacher-forced eval sequences and their prompt lengths (to score answer tokens only). A sequence stops before
    the end-of-text token, so that its last position predicts that token and nothing after it is scored."""
    eos = getattr(tokenizer, "eos_token_ids", ())
    seqs, plens = [], []
    for r in rows:
        prompt = chat_tokens(tokenizer, r["question"])
        full = chat_tokens(tokenizer, r["question"], strip_calc(r["answer"]))
        assert full[: len(prompt)] == prompt, "chat template prompt is not a prefix of the full sequence"
        end = next((i for i in range(len(prompt), len(full)) if full[i] in eos), len(full))
        seqs.append(full[:end])
        plens.append(len(prompt))
    return seqs, plens


def text_tokens(tokenizer, texts: list[str], max_len: int = 512) -> list[list[int]]:
    return [tokenizer.encode(t)[:max_len] for t in texts]


def batches(seqs: list[list[int]], batch_size: int, pad_id: int = 0, prompt_lens: list[int] | None = None):
    """Yield (tokens (B,L) int32, valid (B,L) bool), right-padded. Sequences are length-sorted
    to cut padding; right padding never affects earlier positions under the causal mask.
    With prompt_lens, valid marks only positions whose logits predict answer tokens
    (t >= prompt_len - 1, since logits[t] predicts token t+1)."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for s in range(0, len(order), batch_size):
        ids = order[s : s + batch_size]
        group = [seqs[i] for i in ids]
        L = max(len(g) for g in group)
        toks = [g + [pad_id] * (L - len(g)) for g in group]
        starts = [0 if prompt_lens is None else max(prompt_lens[i] - 1, 0) for i in ids]
        valid = [[False] * st + [True] * (len(g) - st) + [False] * (L - len(g)) for st, g in zip(starts, group)]
        yield mx.array(toks, dtype=mx.int32), mx.array(valid)
