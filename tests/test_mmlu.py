import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from conftest import make_model

from moe_compress import cli, data
from moe_compress.metrics import letter_scores, mmlu_report

ROWS = [{"question": f"q{i}", "subject": s, "choices": list("wxyz"), "answer": i % 4}
        for i, s in enumerate(["law", "law", "law", "elementary_mathematics", "elementary_mathematics", "bio", "bio"])]


class Tok:
    def encode(self, s, add_special_tokens=True):
        return ["ABCD".index(s) + 10]

    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        assert add_generation_prompt and len(msgs) == 1
        self.text = msgs[0]["content"]
        return [ord(c) % 97 for c in self.text][:20]


def test_prompt_lists_choices_in_order():
    tok = Tok()
    data.mmlu_prompt(tok, ROWS[0])
    assert tok.text.startswith("q0\nA. w\nB. x\nC. y\nD. z\n") and "only the letter" in tok.text


def test_mmlu_sample_covers_subjects(monkeypatch):
    monkeypatch.setattr(data, "load_dataset", lambda *a, **k: ROWS)
    assert data.mmlu() == ROWS
    assert [r["question"] for r in data.mmlu(5)] == ["q0", "q3", "q5", "q1", "q4"]


def test_letter_scores_use_full_softmax():
    lp, top = letter_scores(mx.log(mx.array([0.5, 0.1, 0.2, 0.15, 0.05])), [1, 2, 3, 4])
    assert np.allclose(np.exp(lp), [0.1, 0.2, 0.15, 0.05]) and top == 0


def run(monkeypatch, out, edit=lambda m: None, **kw):
    import mlx_lm

    def load(name):
        m = make_model(True, dtype=mx.float16)
        edit(m)
        return m, Tok()

    monkeypatch.setattr(mlx_lm, "load", load)
    monkeypatch.setattr(data, "load_dataset", lambda *a, **k: ROWS)
    a = {"model": "m", "method": "none", "mode": "uniform", "ratio": 0.5, "seed": 0, "stats": "", "n": None, "ref": None, "out": str(out)}
    cli.cmd_mmlu(argparse.Namespace(**{**a, **kw}))
    return [json.loads(line) for line in open(out)]


def test_run_resume_and_kl(monkeypatch, tmp_path):
    base = tmp_path / "base.jsonl"
    full = run(monkeypatch, base)
    hidden = np.load(f"{base}.hidden.npy")
    assert len(full) == len(ROWS) and all(0 < r["letter_mass"] < 1 for r in full)
    # the stored state gives the logits of a plain forward pass of the stock model
    stock = make_model(True, dtype=mx.float16)
    logits = stock(mx.array([data.mmlu_prompt(Tok(), ROWS[2])]))[0, -1]
    assert mx.allclose(stock.lm_head(mx.array(hidden[2])[None])[0], logits, atol=1e-2)
    assert np.allclose(full[2]["logprobs"], letter_scores(logits, [10, 11, 12, 13])[0], atol=1e-2)

    lines = base.read_text().splitlines(keepends=True)
    base.write_text("".join(lines[:3]) + lines[3][:11])  # killed while writing row 3
    strip = lambda rs: [{k: v for k, v in r.items() if k != "sec"} for r in rs]
    assert strip(run(monkeypatch, base)) == strip(full)
    assert np.array_equal(np.load(f"{base}.hidden.npy"), hidden)

    same = run(monkeypatch, tmp_path / "same.jsonl", ref=str(base))
    assert all(abs(r["kl"]) < 1e-5 for r in same)
    pruned = run(monkeypatch, tmp_path / "pruned.jsonl", ref=str(base), method="random")
    assert all(r["kl"] > 1e-4 for r in pruned)
    with pytest.raises(SystemExit):  # other settings, same file
        run(monkeypatch, tmp_path / "pruned.jsonl", ref=str(base), method="random", seed=1)


@pytest.mark.parametrize("cut", ["row", "torn", "hidden"])
def test_ref_must_be_complete(monkeypatch, tmp_path, cut):
    base, out = tmp_path / "base.jsonl", tmp_path / "p.jsonl"
    run(monkeypatch, base)
    if cut == "row":
        base.write_text("".join(base.read_text().splitlines(keepends=True)[:-1]))
    elif cut == "torn":
        base.write_text(base.read_text()[:-5])
    else:
        np.save(f"{base}.hidden.npy", np.load(f"{base}.hidden.npy")[:-1])
    with pytest.raises(SystemExit):
        run(monkeypatch, out, ref=str(base))
    assert not out.exists() and not Path(f"{out}.meta.json").exists()


def swap_experts(m):
    gate = m.layers[0].mlp.gate
    gate.weight = gate.weight[::-1]


def test_resume_refuses_other_weights_at_same_path(monkeypatch, tmp_path):
    base, out = tmp_path / "base.jsonl", tmp_path / "p.jsonl"
    run(monkeypatch, base)
    with pytest.raises(SystemExit):
        run(monkeypatch, base, edit=swap_experts)
    run(monkeypatch, out, ref=str(base))
    base.unlink()
    run(monkeypatch, base, edit=swap_experts)  # the reference itself was replaced
    with pytest.raises(SystemExit):
        run(monkeypatch, out, ref=str(base))


def test_method_none_ignores_mask_flags(monkeypatch, tmp_path):
    base = tmp_path / "base.jsonl"
    run(monkeypatch, base, ratio=0.25)
    meta = json.loads(Path(f"{base}.meta.json").read_text())
    assert (meta["ratio"], meta["mode"], meta["seed"]) == (0.0, None, None)
    run(monkeypatch, base, ratio=0.5, mode="global", seed=3)  # resumes


def rec(i, subject, pred, **kw):
    return {"i": i, "subject": subject, "gold": "A", "pred": pred, **kw}


def test_report_values_and_split():
    subj = ["law"] * 4 + ["bio"] * 2 + ["abstract_algebra"] * 2
    base = [rec(i, s, p) for i, (s, p) in enumerate(zip(subj, "AAAB" "AB" "AA"))]
    new = [rec(i, s, p, kl=0.5) for i, (s, p) in enumerate(zip(subj, "AABB" "AA" "BB"))]
    r = mmlu_report(base, new)
    o = r["other"]
    assert (o["n"], o["subjects"], o["lost"], o["gained"]) == (6, 2, 1, 1) and r["math"]["n"] == 2
    assert o["diff"][0] == 0 and math.isclose(o["diff"][2], 1.96 * math.sqrt(0.4 / 6))
    # macro: law -1/4, bio +1/2; question-level variance within each subject
    assert math.isclose(o["macro_diff"][0], 0.125)
    assert math.isclose(o["macro_diff"][2] - 0.125, 1.96 * math.sqrt((0.25 / 4 + 0.5 / 2) / 4))
    assert math.isclose(o["agree"], 4 / 6) and math.isclose(o["kl"][0], 0.5)
    assert r["math"]["diff"][0] == -1 and r["per_subject_diff_exploratory"]["bio"] == 0.5
    with pytest.raises(ValueError):
        mmlu_report(base, new[:-1])


def test_save_refuses_existing(tmp_path):
    with pytest.raises(SystemExit):
        cli.cmd_save(SimpleNamespace(out=str(tmp_path)))
