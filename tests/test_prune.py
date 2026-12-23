import mlx.core as mx
import numpy as np
import pytest
from conftest import CONFIG, QUANT, tol
from mlx_lm.utils import load_model

from moe_compress import prune, stats
from moe_compress.metrics import kl_top1

L, E, K = CONFIG["num_hidden_layers"], CONFIG["num_experts"], CONFIG["num_experts_per_tok"]


def f32(a):
    return np.array(a.astype(mx.float32))


def fake_stats(seed=0):
    r = np.random.default_rng(seed)
    c = r.integers(1, 100, (L, E)).astype(np.float32)
    return {"counts": c, "gate_sum": c * r.random((L, E)), "reap_sum": c * r.random((L, E))}


@pytest.mark.parametrize("mode", prune.MODES)
@pytest.mark.parametrize("ratio", [0.0, 0.3, 0.5, 0.75])
def test_keep_mask_budget(mode, ratio):
    keep = prune.keep_mask(prune.scores(fake_stats(), "reap"), ratio, mode, K)
    assert keep.shape == (L, E)
    assert (keep.sum(1) >= K).all()
    assert (~keep).sum() == min(round(ratio * E) * L if mode == "uniform" else round(ratio * L * E), (E - K) * L)
    if mode == "uniform":
        assert len(set(keep.sum(1))) == 1


def test_keep_mask_drops_lowest():
    s = np.tile(np.arange(E, dtype=float), (L, 1))
    keep = prune.keep_mask(s, 0.25, "uniform", K)
    assert (~keep[:, :2]).all() and keep[:, 2:].all()


def test_ratio_zero_kl_zero(tiny, seqs):
    model, _ = tiny
    x = mx.array([seqs[4]])
    ref = model(x)
    prune.apply_mask(model, prune.keep_mask(prune.scores(fake_stats(), "freq"), 0.0, "global", K))
    out = model(x)
    assert out.dtype == ref.dtype  # mask bias must not promote fp16/bf16 to fp32
    kl, agree, n = kl_top1(ref, out, mx.ones(x.shape, dtype=mx.bool_))
    assert abs(kl) < 1e-6 and agree == n


@pytest.mark.parametrize("mode", prune.MODES)
def test_mask_equals_slice(tiny, seqs, mode):
    model, _ = tiny
    x = mx.array([seqs[4]])
    ref = model(x)
    keep = prune.keep_mask(prune.scores(fake_stats(), "wfreq"), 0.5, mode, K)
    prune.apply_mask(model, keep)
    masked = model(x)
    assert kl_top1(ref, masked, mx.ones(x.shape, dtype=mx.bool_))[0] > 0  # pruning did something
    assert masked.dtype == ref.dtype
    prune.slice_model(model, keep)
    assert [l.mlp.gate.weight.shape[0] for l in model.layers] == keep.sum(1).tolist()
    sliced = model(x)
    assert sliced.dtype == masked.dtype
    assert np.allclose(f32(masked), f32(sliced), atol=tol(model))


def test_apply_mask_none_restores(tiny, seqs):
    model, _ = tiny
    x = mx.array([seqs[2]])
    ref = model(x)
    prune.apply_mask(model, prune.keep_mask(prune.scores(fake_stats(), "freq"), 0.5, "uniform", K))
    prune.apply_mask(model, None)
    assert mx.array_equal(ref, model(x))


class _NoTok:
    def save_pretrained(self, path):
        pass


def test_slice_and_save_roundtrip(tiny, seqs, tmp_path):
    model, quantized = tiny
    x = mx.array([seqs[3]])
    keep = prune.keep_mask(prune.scores(fake_stats(), "reap"), 0.5, "uniform", K)
    prune.apply_mask(model, keep)
    masked = model(x)
    cfg = {**CONFIG, **({"quantization": QUANT} if quantized else {})}
    prune.slice_and_save(model, _NoTok(), cfg, keep, tmp_path, tmp_path / "out")
    loaded, loaded_cfg = load_model(tmp_path / "out")
    assert loaded_cfg["num_experts"] == E // 2
    assert np.allclose(f32(masked), f32(loaded(x)), atol=tol(model))


def test_slice_and_save_rejects_ragged(tiny, tmp_path):
    model, _ = tiny
    keep = np.ones((L, E), dtype=bool)
    keep[0, :3] = False
    with pytest.raises(ValueError):
        prune.slice_and_save(model, _NoTok(), CONFIG, keep, tmp_path, tmp_path / "out")


def test_expert_bytes(tiny):
    model, _ = tiny
    total, per = prune.expert_bytes(model)
    assert 0 < per * E * L < total


def test_masked_topk_never_picks_removed_expert_on_underflow():
    """fp16 softmax underflows kept expert 7 to 0, tying it with removed experts 0..5."""
    from conftest import make_model

    model = make_model(True, dtype=mx.float16)
    keep = np.zeros((L, E), dtype=bool)
    keep[:, 6:] = True
    prune.apply_mask(model, keep)
    b = model.layers[0].mlp
    logits = mx.array([[[-1e4] * 6 + [20.0, 0.0]]], dtype=mx.float16)
    stats.reset_stats([b])
    b.gate = lambda x: logits  # plain attr on the instance: forward sees fixed router logits
    b.probe.collect, b.probe.valid = True, None
    b(mx.zeros((1, 1, CONFIG["hidden_size"]), dtype=mx.float16))
    counts = np.array(b.probe.counts)
    assert counts[:6].sum() == 0 and counts[6] == 1 and counts[7] == 1


def test_global_floor_and_lowest_dropped():
    s = np.ones((L, E))
    s[0, -1] = 1000  # layer 0: 7 globally-lowest experts, but the floor lets only E-K=6 go
    s[1, :2] = 0.5  # next-lowest experts live in layer 1
    keep = prune.keep_mask(s, 8 / (L * E), "global", K)
    assert keep[0].sum() == K and keep[0, -1]
    assert not keep[1, :2].any() and keep[1, 2:].all() and keep[2:].all()


def test_reap_zero_count_is_zero_score():
    st = fake_stats()
    st["counts"][0, 3] = 0
    st["reap_sum"][0, 3] = 0
    assert prune.scores(st, "reap")[0, 3] == 0


def test_global_ratio_is_capped_by_the_floor():
    assert (prune.keep_mask(np.ones((L, E)), 1.0, "global", K).sum(1) == K).all()


def test_uniform_removal_counts_up_to_the_limit():
    s = np.random.default_rng(0).random((32, 40))  # Granite's shape, top 8
    for n in range(33):
        assert ((~prune.keep_mask(s, n / 40, "uniform", 8)).sum(1) == n).all()
    with pytest.raises(ValueError, match="cannot remove 33 of 40 experts per layer.*at most 32"):
        prune.keep_mask(s, 33 / 40, "uniform", 8)


@pytest.mark.parametrize("ratio,top_k", [(-0.1, K), (1.1, K), (0.5, 0), (0.5, E + 1)])
def test_keep_mask_guards(ratio, top_k):
    with pytest.raises(ValueError):
        prune.keep_mask(np.ones((L, E)), ratio, "uniform", top_k)


def test_apply_mask_rejects_bad_keep(tiny):
    model, _ = tiny
    with pytest.raises(ValueError):
        prune.apply_mask(model, np.ones((L, E + 1), dtype=bool))
    bad = np.ones((L, E), dtype=bool)
    bad[0, : E - K + 1] = False
    with pytest.raises(ValueError):
        prune.apply_mask(model, bad)
