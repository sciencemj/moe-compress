"""granitemoe: no shared expert, softmax over the top-k logits only, output layer tied to the embedding."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.granitemoe import Model, ModelArgs
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.utils import load_model
from test_mmlu import ROWS, Tok

from moe_compress import cli, data, prune, stats
from moe_compress.metrics import kl_top1, teacher_forced_kl

L, E, K, V = 3, 10, 4, 97
CONFIG = {
    "model_type": "granitemoe", "hidden_size": 64, "num_hidden_layers": L, "intermediate_size": 64, "num_attention_heads": 4,
    "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "vocab_size": V, "logits_scaling": 0.5, "attention_multiplier": 0.0625,
    "embedding_multiplier": 2.0, "residual_multiplier": 0.9, "max_position_embeddings": 512, "attention_bias": False,
    "rope_theta": 10000.0, "num_local_experts": E, "num_experts_per_tok": K, "tie_word_embeddings": True,
}
SEQ = [3, 14, 15, 92, 65, 35, 89, 79, 32, 38]


class NoTok:
    def save_pretrained(self, path):
        pass


def granite(dtype=mx.bfloat16, seed=0):
    mx.random.seed(seed)
    m = Model(ModelArgs.from_dict(CONFIG))
    for layer in m.layers:  # random routers are nearly uniform; sharper ones make routing matter
        layer.block_sparse_moe.router.layer.weight *= 10
    m.set_dtype(dtype)
    mx.eval(m.parameters())
    return m


def quantized(tmp_path, expert_bits, dtype=mx.bfloat16):
    out = tmp_path / f"e{expert_bits}"
    if not out.exists():
        prune.quantize_and_save(granite(dtype), NoTok(), CONFIG, 4, expert_bits, tmp_path, out)
    return load_model(out)


def f32(a):
    return np.array(a.astype(mx.float32))


def keep_half(seed=0):
    return prune.keep_mask(np.random.default_rng(seed).random((L, E)), 0.4, "uniform", K)


def test_probed_forward_equals_stock():
    m, x = granite(), mx.array([SEQ])
    ref = m(x)
    blocks = stats.install_probes(m)
    stats.reset_stats(blocks)
    for b in blocks:
        b.probe.collect = True
    out = m(x)
    assert out.dtype == ref.dtype == mx.bfloat16 and mx.array_equal(ref, out)


def test_stats_use_the_applied_weights():
    """Layer-0 statistics by hand from the stock router, whose output is what the block multiplies with."""
    # batch_size 1: from 64 lookups on, mlx-lm uses another kernel whose outputs differ by about 0.2%
    s, ref = stats.collect(granite(mx.float32), [SEQ, SEQ[:4]], batch_size=1), granite(mx.float32)
    want = np.zeros((3, E))
    for seq in (SEQ, SEQ[:4]):
        lay = ref.layers[0]
        h = ref.model.embed_tokens(mx.array([seq])) * CONFIG["embedding_multiplier"]
        h = h + lay.self_attn(lay.input_layernorm(h), create_attention_mask(h, None), None) * CONFIG["residual_multiplier"]
        x = lay.post_attention_layernorm(h)
        i, g = lay.block_sparse_moe.router(x)
        n = np.linalg.norm(np.array(lay.block_sparse_moe.switch_mlp(x, i)), axis=-1).ravel()
        i, g = np.array(i).ravel(), np.array(g).ravel()
        want += [np.bincount(i, minlength=E), np.bincount(i, g, minlength=E), np.bincount(i, g * n, minlength=E)]
    assert np.array_equal(s["counts"][0], want[0]) and s["top_k"] == K
    assert np.allclose(s["gate_sum"][0], want[1], atol=1e-4) and np.allclose(s["reap_sum"][0], want[2], rtol=1e-3, atol=1e-4)
    assert np.allclose(s["gate_sum"].sum(1), s["tokens"], rtol=1e-4)  # the applied weights sum to 1
    assert np.allclose(s["soft_sum"], s["gate_sum"], rtol=1e-4)


@pytest.mark.parametrize("expert_bits,dtype", [(None, mx.float32), (None, mx.bfloat16), (3, mx.float32), (3, mx.bfloat16), (2, mx.bfloat16)])
def test_mask_equals_slice_and_saved_model(tmp_path, expert_bits, dtype):
    m, cfg = quantized(tmp_path, expert_bits, dtype) if expert_bits else (granite(dtype), CONFIG)
    x, keep = mx.array([SEQ]), keep_half()
    ref = m(x)
    prune.apply_mask(m, keep)
    masked = m(x)
    prune.slice_and_save(m, NoTok(), cfg, keep, tmp_path, tmp_path / "sliced")
    loaded, loaded_cfg = load_model(tmp_path / "sliced")  # stock classes only
    assert loaded_cfg["num_local_experts"] == E * 6 // 10 and "num_experts" not in loaded_cfg
    atol = 1e-4 if dtype == mx.float32 else 5e-2
    assert np.abs(f32(ref) - f32(masked)).max() > 3 * atol  # pruning did something
    assert masked.dtype == ref.dtype == dtype
    for sliced in (m(x), loaded(x)):
        assert np.allclose(f32(masked), f32(sliced), atol=atol)


def test_mask_renormalizes_over_kept_experts():
    m = granite(mx.float32)
    keep = keep_half()
    prune.apply_mask(m, keep)
    b = m.layers[0].block_sparse_moe
    x = mx.random.normal((1, 5, CONFIG["hidden_size"]))
    stats.reset_stats([b])
    b.probe.collect = True
    b(x)
    assert np.array(b.probe.counts)[~keep[0]].sum() == 0
    assert np.isclose(np.array(b.probe.gate_sum).sum(), 5, atol=1e-4)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_only_top_k_experts_left(tmp_path, dtype):
    """The limit: every kept expert is always selected."""
    m, _ = quantized(tmp_path, 4, dtype)
    keep, x = prune.keep_mask(np.random.default_rng(1).random((L, E)), (E - K) / E, "uniform", K), mx.array([SEQ])
    assert (keep.sum(1) == K).all()
    prune.apply_mask(m, keep)
    s = stats.collect(m, [SEQ])
    assert np.array_equal(s["counts"], keep * len(SEQ))
    assert np.allclose(s["gate_sum"].sum(1), len(SEQ), rtol=1e-5)
    masked = m(x)
    prune.slice_model(m, keep)
    sliced = m(x)
    assert mx.isfinite(sliced).all() and np.allclose(f32(masked), f32(sliced), atol=1e-4 if dtype == mx.float32 else 5e-2)
    stats.reset_stats(stats.install_probes(m))
    s = stats.collect(m, [SEQ])
    assert s["counts"].shape == (L, K) and np.allclose(s["gate_sum"].sum(1), len(SEQ), rtol=1e-5)


def test_stats_collected_separately_per_domain(run, monkeypatch):
    """Same model, two calibration sets, two files; both drive masks through the CLI."""
    monkeypatch.setattr(data, "gsm8k", lambda split, n=None, seed=0: GSM[:n])
    monkeypatch.setattr(data, "mmlu", lambda n=None, split="test": ROWS)
    files = {d: run.dir / f"{d}.npz" for d in ("gsm8k", "mmlu")}
    for d, f in files.items():
        cli.main(["stats", "--model", "g0", "--data", d, "--out", str(f)])
    s = {d: stats.load(f) for d, f in files.items()}
    assert s["gsm8k"]["tokens"] == sum(map(len, data.calib_tokens(GsmTok(), 512))) != s["mmlu"]["tokens"]
    assert all((v["counts"].sum(1) == v["tokens"] * K).all() for v in s.values())
    run("kl", "g0", "base.jsonl", "--n", "3")
    args = ["--n", "3", "--ref", str(run.dir / "base.jsonl"), "--method", "reap"]
    for d, f in files.items():
        assert all(r["kl"] > 0 for r in run("kl", "e4", f"{d}.jsonl", *args, "--stats", str(f), "--ratio", "0.6"))
        with pytest.raises(ValueError, match="cannot remove 7 of 10"):
            run("kl", "e4", "too_many.jsonl", *args, "--stats", str(f), "--ratio", "0.7")
    assert not (run.dir / "too_many.jsonl").exists()


@pytest.mark.parametrize("expert_bits", [4, 3, 2])
def test_quantized_bits_and_untouched_router(tmp_path, expert_bits):
    m, _ = quantized(tmp_path, expert_bits)
    src, mlp = granite(), m.layers[1].block_sparse_moe
    assert [p.bits for p in (mlp.switch_mlp.gate_proj, mlp.switch_mlp.up_proj, mlp.switch_mlp.down_proj)] == [expert_bits] * 3
    assert {p.group_size for p in (mlp.switch_mlp.gate_proj, m.model.embed_tokens)} == {64}
    attn = m.layers[1].self_attn
    assert [p.bits for p in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, m.model.embed_tokens)] == [4] * 5
    router = mlp.router.layer
    assert "scales" not in router and mx.array_equal(router.weight, src.layers[1].block_sparse_moe.router.layer.weight)
    # straight from the full-precision weights
    w, s, b = mx.quantize(src.layers[1].block_sparse_moe.switch_mlp.up_proj.weight, 64, expert_bits)
    got = mlp.switch_mlp.up_proj
    assert mx.array_equal(got.weight, w) and mx.array_equal(got.scales, s) and mx.array_equal(got.biases, b)


def test_quantize_refuses_quantized_source(tmp_path):
    m, cfg = quantized(tmp_path, 4)
    with pytest.raises(ValueError):
        prune.quantize_and_save(m, NoTok(), cfg, 4, 3, tmp_path, tmp_path / "again")


def test_chat_date_is_pinned():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["[UNK]", "December", "18", ",", "2024", "system", "q", *(str(y) for y in range(2025, 2100))]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]")
    # as in Granite's template: the date is joined to a string that is printed later
    tok.chat_template = """{%- set s = 'system ' + strftime_now('%B %d, %Y') %}
{{- s }} {{ messages[0]['content'] }}"""
    ids = lambda: TokenizerWrapper(tok).apply_chat_template([{"role": "user", "content": "q"}], add_generation_prompt=True)
    assert "2024" not in tok.decode(ids())  # the template really uses the clock
    assert tok.convert_ids_to_tokens(data._chat(TokenizerWrapper(tok), [{"role": "user", "content": "q"}])) == ["system", "December", "18", ",", "2024", "q"]
    tok.chat_template = "{{ messages[0]['content'] }}"
    assert data._chat(TokenizerWrapper(tok), [{"role": "user", "content": "q"}]) == ids()


GSM = [{"question": f"q{i}", "answer": f"some <<1+1=2>>working {i}\n#### {i}"} for i in range(5)]


class GsmTok(Tok):
    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        ids = [ord(c) % V for c in msgs[0]["content"]][:12] + [1]
        return ids + ([ord(c) % V for c in msgs[1]["content"]] if len(msgs) > 1 else [])


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run a CLI command; model names: g0 (full precision), e<bits> (quantized experts)."""
    import mlx_lm

    lazy = []

    def load(name, lazy=False, _seen=lazy):
        _seen.append(lazy)
        return granite() if name == "g0" else quantized(tmp_path, int(name[1:]))[0], GsmTok()

    monkeypatch.setattr(mlx_lm, "load", load)
    monkeypatch.setattr(data, "load_dataset", lambda *a, **k: ROWS)
    monkeypatch.setattr(data, "gsm8k", lambda split, n=None, seed=0: GSM[:n])

    def go(cmd, model, out, *args):
        path = tmp_path / out
        cli.main([cmd, "--model", model, "--out", str(path), *args])
        return [json.loads(line) for line in open(path)]

    go.lazy = lazy
    go.dir = tmp_path
    return go


def test_mmlu_kl_uses_the_reference_output_layer(run):
    base = run("mmlu", "g0", "base.jsonl")
    rows = run("mmlu", "e3", "e3.jsonl", "--ref", str(run.dir / "base.jsonl"))
    assert run.lazy == [False, False, True]  # the reference model is only opened for its output layer
    g0, e3, one, wrong = granite(), quantized(run.dir, 3)[0], mx.array([[True]]), []
    for r in rows:
        x = mx.array([data.mmlu_prompt(GsmTok(), ROWS[r["i"]])])
        new = e3(x)[:, -1:]
        assert np.isclose(r["kl"], kl_top1(g0(x)[:, -1:], new, one)[0], rtol=0.02, atol=1e-6) and r["kl"] > 1e-4
        wrong.append(kl_top1(cli.lm_head(e3)[1](g0.model(x)[:, -1:]), new, one)[0])
    assert not np.allclose(wrong, [r["kl"] for r in rows], rtol=0.2)  # the variant's own output layer gives other values
    assert len(base) == len(rows) == len(ROWS)
    same = run("mmlu", "g0", "same.jsonl", "--ref", str(run.dir / "base.jsonl"))
    assert all(abs(r["kl"]) < 1e-6 for r in same)


def test_gsm8k_kl_matches_direct_definition(run):
    ref = str(run.dir / "base.jsonl")
    run("kl", "g0", "base.jsonl", "--n", "4")
    same = run("kl", "g0", "same.jsonl", "--n", "4", "--ref", ref)
    assert all(abs(r["kl"]) < 1e-5 and r["agree"] == r["tokens"] for r in same)
    # a mask on the same model has a direct reference: the definition `eval` uses
    score = {"counts": np.ones((L, E)), "gate_sum": np.zeros((L, E)), "reap_sum": np.random.default_rng(0).random((L, E))}
    stats.save(score, run.dir / "s.npz")
    rows = run("kl", "g0", "p.jsonl", "--n", "4", "--ref", ref, "--method", "reap", "--ratio", "0.4", "--stats", str(run.dir / "s.npz"))
    seqs, plens = data.eval_tokens(GsmTok(), GSM[:4])
    want = teacher_forced_kl(granite(), seqs, plens, prune.keep_mask(score["reap_sum"], 0.4, "uniform", K), 1)
    n = sum(r["tokens"] for r in rows)
    assert n == want["tokens"] and np.isclose(sum(r["kl"] for r in rows) / n, want["kl"], rtol=0.02)


def test_kl_resumes_and_tells_variants_apart(run):
    ref = str(run.dir / "base.jsonl")
    base = run("kl", "g0", "base.jsonl")
    hidden = np.load(f"{ref}.hidden.npy")
    lines = Path(ref).read_text().splitlines(keepends=True)
    Path(ref).write_text("".join(lines[:2]) + lines[2][:7])
    strip = lambda rs: [{k: v for k, v in r.items() if k != "sec"} for r in rs]
    assert strip(run("kl", "g0", "base.jsonl")) == strip(base) and np.array_equal(np.load(f"{ref}.hidden.npy"), hidden)
    run("kl", "e4", "v.jsonl", "--ref", ref)
    # same routers everywhere; put other expert bits at the same path
    quantized(run.dir, 3)
    shutil.rmtree(run.dir / "e4")
    shutil.copytree(run.dir / "e3", run.dir / "e4")
    with pytest.raises(SystemExit):
        run("kl", "e4", "v.jsonl", "--ref", ref)
    with pytest.raises(SystemExit):
        run("kl", "e4", "w.jsonl", "--ref", ref, "--n", "3")  # reference covers other questions


def test_ref_refuses_changed_reference_model(run, monkeypatch):
    import mlx_lm

    run("mmlu", "g0", "base.jsonl")
    old = mlx_lm.load
    monkeypatch.setattr(mlx_lm, "load", lambda name, lazy=False: (granite(seed=1), GsmTok()) if name == "g0" else old(name))
    with pytest.raises(SystemExit):
        run("mmlu", "e3", "e3.jsonl", "--ref", str(run.dir / "base.jsonl"))


def test_kl_sequence_ends_before_end_of_text():
    class EosTok(GsmTok):
        eos_token_ids = frozenset({96})

        def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
            ids = [96, *super().apply_chat_template(msgs, add_generation_prompt, tokenize)]  # one in the prompt, too
            return ids if add_generation_prompt else [*ids, 96, 5]  # as Granite: <|end_of_text|> and a newline

    plain, plens = data.eval_tokens(GsmTok(), GSM)
    seqs, eplens = data.eval_tokens(EosTok(), GSM)
    assert seqs == [[96, *s] for s in plain] and eplens == [p + 1 for p in plens]  # the last position predicts the end


@pytest.fixture
def evaluate(run, monkeypatch):
    """`eval` with fixed texts: one that stops by itself, one cut at the limit."""
    import mlx_lm


    def stream(model, tok, prompt, max_tokens, sampler):
        texts = ["so ", "#### 0"] if prompt == data.chat_tokens(GsmTok(), "q0") else ["#### 1\n#### ", "12"]
        for n, t in enumerate(texts, 1):
            yield SimpleNamespace(text=t, generation_tokens=n * 10, finish_reason=[None, "stop" if "so " in texts else "length"][n - 1])

    monkeypatch.setattr(mlx_lm, "stream_generate", stream)
    return lambda model, out, *args: run("eval", model, out, "--n", "2", *args)


def summary(capsys):
    return json.loads(capsys.readouterr().out.split("SUMMARY ")[-1])


def test_eval_records_tokens_and_cut(evaluate, capsys):
    rows = evaluate("g0", "a.jsonl", "--method", "none")
    assert [(r["pred"], r["ntok"], r["cut"], r["base_pred"]) for r in rows] == [("0", 20, False, None), ("1", 20, True, None)]
    s = summary(capsys)
    assert (s["acc"], s["truncated"], s["agree"], s["stats"]) == (1.0, 1, None, None) and not any("kl" in k for k in s)


def test_eval_baseline_must_fit(evaluate, run, capsys):
    evaluate("g0", "base.jsonl", "--method", "none")
    base = run.dir / "base.jsonl"
    assert [r["base_pred"] for r in evaluate("e4", "v.jsonl", "--method", "none", "--baseline", str(base))] == ["0", "1"]
    assert summary(capsys)["agree"] == 1.0
    good = base.read_text().splitlines(keepends=True)
    for name, text in {"none": None, "short": good[0], "gold": good[0] + good[1].replace('"gold": "1"', '"gold": "7"')}.items():
        if text:
            (run.dir / name).write_text(text)
        with pytest.raises(SystemExit, match="--baseline"):
            evaluate("e4", f"{name}.jsonl", "--method", "none", "--baseline", str(run.dir / name))
        assert not (run.dir / f"{name}.jsonl").exists()


def test_eval_self_kl_only_on_request(evaluate, run, capsys):
    f = str(run.dir / "s.npz")
    stats.save(stats.collect(granite(), [SEQ]), f)
    mask = ["--method", "reap", "--ratio", "0.4", "--stats", f]
    evaluate("e4", "a.jsonl", *mask)
    s = summary(capsys)
    assert s["stats"] == f and not any("kl" in k for k in s)
    evaluate("e4", "b.jsonl", *mask, "--self-kl")
    s = summary(capsys)
    assert s["self_kl"] > 0 and "kl" not in s
    with pytest.raises(SystemExit, match="no mask"):
        evaluate("e4", "c.jsonl", "--method", "none", "--self-kl")
