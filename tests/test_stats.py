import mlx.core as mx
import numpy as np
from conftest import CONFIG, make_model
from mlx_lm.models.base import create_attention_mask

from moe_compress import stats


def test_counts_invariant_with_padding(tiny, seqs):
    model, _ = tiny
    s = stats.collect(model, seqs, batch_size=2)
    L, E, K = CONFIG["num_hidden_layers"], CONFIG["num_experts"], CONFIG["num_experts_per_tok"]
    assert s["tokens"] == sum(map(len, seqs))
    for k in ("counts", "gate_sum", "reap_sum", "soft_sum"):
        assert s[k].shape == (L, E)
    assert s["counts"].sum() == s["tokens"] * K * L
    assert np.allclose(s["soft_sum"].sum(1), s["tokens"], rtol=1e-3)  # gate probs sum to 1 per token
    assert (s["gate_sum"] <= s["counts"] + 1e-4).all() and (s["reap_sum"] >= 0).all()


def test_batching_does_not_change_stats(tiny, seqs):
    model, _ = tiny
    a = stats.collect(model, seqs, batch_size=1)
    b = stats.collect(model, seqs, batch_size=3)
    assert np.array_equal(a["counts"], b["counts"])
    # MLX kernels differ by batch shape (~1e-3 rel even on unpadded rows), so loose tol
    assert np.allclose(a["reap_sum"], b["reap_sum"], rtol=1e-2)


def test_save_load(tiny, seqs, tmp_path):
    model, _ = tiny
    s = stats.collect(model, seqs[:2])
    stats.save(s, tmp_path / "s.npz")
    r = stats.load(tmp_path / "s.npz")
    assert r["tokens"] == s["tokens"] and np.array_equal(r["counts"], s["counts"])


def test_exact_layer0_stats_match_manual_reference():
    """Recompute layer-0 routing by hand with stock mlx-lm modules and compare all four sums."""
    model = make_model(False)
    toks = mx.array([[3, 14, 15, 92, 65, 35, 89, 79, 32, 38]])
    s = stats.collect(model, [toks[0].tolist()], batch_size=1)

    ref = make_model(False)  # same seed -> same weights, never probed
    lay = ref.layers[0]
    h = ref.model.embed_tokens(toks)
    h = h + lay.self_attn(lay.input_layernorm(h), create_attention_mask(h, None), None)
    x = lay.post_attention_layernorm(h)
    blk = lay.mlp
    gates = mx.softmax(blk.gate(x), axis=-1, precise=True)
    K = blk.top_k
    inds = mx.argpartition(-gates, kth=K - 1, axis=-1)[..., :K]
    sc = mx.take_along_axis(gates, inds, axis=-1)
    norms = mx.linalg.norm(blk.switch_mlp(x, inds), axis=-1)
    E = CONFIG["num_experts"]
    i, g, n = np.array(inds).ravel(), np.array(sc).ravel(), np.array(norms).ravel()
    assert np.array_equal(s["counts"][0], np.bincount(i, minlength=E))
    assert np.allclose(s["gate_sum"][0], np.bincount(i, g, minlength=E), atol=1e-5)
    assert np.allclose(s["reap_sum"][0], np.bincount(i, g * n, minlength=E), rtol=1e-4, atol=1e-5)
    assert np.allclose(s["soft_sum"][0], np.array(gates).reshape(-1, E).sum(0), atol=1e-5)
    assert s["reap_sum"][0].sum() > 0


def test_probed_forward_equals_stock(tiny, seqs):
    model, _quantized = tiny
    x = mx.array([seqs[4]])
    ref = model(x)
    blocks = stats.install_probes(model)
    stats.reset_stats(blocks)
    for b in blocks:
        b.probe.collect = True
    out = model(x)
    assert out.dtype == ref.dtype and mx.array_equal(ref, out)
