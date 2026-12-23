"""Per-expert routing statistics on calibration data, collected by swapping each qwen2_moe or granitemoe MoE
block's class for a probed subclass (parameters and their paths stay untouched)."""

import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx_lm.models.granitemoe import GraniteMoeMoE
from mlx_lm.models.qwen2_moe import Qwen2MoeSparseMoeBlock

from .data import batches


def _accumulate(p, inds, scores, y, gates):
    """Add one forward pass to the statistics in probe `p`. scores: weights applied to the selected experts;
    y: their un-weighted outputs (..., k, D); gates: weights over all experts."""
    w = mx.ones(inds.shape[:-1]) if p.valid is None else p.valid.astype(mx.float32)
    wk = mx.broadcast_to(w[..., None], inds.shape).flatten()
    idx = inds.flatten()
    s = scores.astype(mx.float32).flatten()
    norms = mx.linalg.norm(y.astype(mx.float32), axis=-1).flatten()
    p.counts = p.counts.at[idx].add(wk)
    p.gate_sum = p.gate_sum.at[idx].add(s * wk)
    p.reap_sum = p.reap_sum.at[idx].add(s * norms * wk)
    p.soft_sum = p.soft_sum + (gates.astype(mx.float32) * w[..., None]).reshape(-1, gates.shape[-1]).sum(0)


class ProbedMoE(Qwen2MoeSparseMoeBlock):
    """Same math as Qwen2MoeSparseMoeBlock plus (a) optional additive router bias (-inf = expert
    removed) and (b) optional accumulation of routing statistics. State lives in `self.probe`, a
    plain namespace, so it never shows up in model.parameters()."""

    def __call__(self, x: mx.array):
        p = self.probe
        logits = self.gate(x)
        if p.bias is not None:
            logits = logits + p.bias.astype(logits.dtype)  # keep fp16/bf16: no fp32 promotion
        gates = mx.softmax(logits, axis=-1, precise=True)

        k = self.top_k
        # with a mask, rank on logits: fp16 softmax can underflow kept experts to 0 and tie them
        # with removed ones; without one, keep stock ranking on gates (bit-identical to mlx-lm)
        rank = gates if p.bias is None else logits
        inds = mx.stop_gradient(mx.argpartition(-rank, kth=k - 1, axis=-1)[..., :k])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        y = self.switch_mlp(x, inds)  # (..., k, D) un-weighted expert outputs

        if p.collect:
            _accumulate(p, inds, scores, y, gates)

        y = (y * scores[..., None]).sum(axis=-2)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return y + shared


class ProbedGraniteMoE(GraniteMoeMoE):
    """The same for granitemoe, which picks the top k on the logits and applies the softmax to those k only.
    Its weights over all experts are therefore 0 outside the top k, so soft_sum equals gate_sum."""

    gate = property(lambda self: self.router.layer)
    top_k = property(lambda self: self.router.top_k)

    def __call__(self, x: mx.array):
        p, k = self.probe, self.top_k
        logits = self.gate(x)
        if p.bias is not None:
            logits = logits + p.bias.astype(logits.dtype)
        inds = mx.stop_gradient(mx.argpartition(logits, kth=-k, axis=-1)[..., -k:])
        scores = mx.softmax(mx.take_along_axis(logits, inds, axis=-1).astype(mx.float32), axis=-1)
        y = self.switch_mlp(x, inds)
        if p.collect:
            _accumulate(p, inds, scores, y, mx.put_along_axis(mx.zeros(logits.shape), inds, scores, axis=-1))
        return (y * scores[..., None]).sum(axis=-2).astype(y.dtype)


PROBED = {Qwen2MoeSparseMoeBlock: ProbedMoE, GraniteMoeMoE: ProbedGraniteMoE}


def install_probes(model) -> list:
    """Idempotent: convert every MoE block to its probed class and return them in layer order."""
    blocks = []
    for layer in model.layers:
        b = layer.block_sparse_moe if "block_sparse_moe" in layer else layer.mlp
        if type(b) not in PROBED.values():
            b.__class__ = PROBED[type(b)]
            b.probe = SimpleNamespace(bias=None, collect=False, valid=None)
        blocks.append(b)
    return blocks


def reset_stats(blocks):
    for b in blocks:
        E = b.gate.weight.shape[0]
        b.probe.counts, b.probe.gate_sum, b.probe.reap_sum, b.probe.soft_sum = (mx.zeros(E) for _ in range(4))


def collect(model, seqs: list[list[int]], batch_size: int = 4, pad_id: int = 0, log_every: int = 0) -> dict:
    """Run teacher-forced forwards over `seqs`; return per-layer arrays (layers, experts):
    counts (top-k selections), gate_sum (sum of routed gate probs), reap_sum (sum g*||E(x)||),
    soft_sum (sum of all gate probs), plus scalar tokens/top_k/seconds."""
    blocks = install_probes(model)
    reset_stats(blocks)
    tokens, t0 = 0, time.time()
    try:
        for b in blocks:
            b.probe.collect = True
        for i, (toks, valid) in enumerate(batches(seqs, batch_size, pad_id)):
            for b in blocks:
                b.probe.valid = valid
            model.model(toks)  # hidden states only: lm_head logits are not needed for routing stats
            mx.eval([[b.probe.counts, b.probe.gate_sum, b.probe.reap_sum, b.probe.soft_sum] for b in blocks])
            mx.clear_cache()
            tokens += int(valid.sum())
            if log_every and (i + 1) % log_every == 0:
                print(f"  batch {i + 1}: {tokens} tok, {time.time() - t0:.0f}s", flush=True)
    finally:
        for b in blocks:
            b.probe.collect, b.probe.valid = False, None
    out = {k: np.stack([np.array(getattr(b.probe, k)) for b in blocks]) for k in ("counts", "gate_sum", "reap_sum", "soft_sum")}
    out.update(tokens=tokens, top_k=blocks[0].top_k, seconds=time.time() - t0)
    return out


def save(stats: dict, path):
    np.savez(path, **stats)


def load(path) -> dict:
    with np.load(path) as f:
        return {k: (f[k].item() if f[k].ndim == 0 else f[k]) for k in f.files}
