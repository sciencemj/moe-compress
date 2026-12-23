"""Expert scores -> keep-mask -> apply (router -inf, no weight changes) or slice (physical removal)."""

import mlx.core as mx
import numpy as np

from .stats import install_probes

METHODS = ("freq", "wfreq", "reap")
MODES = ("uniform", "global")


def scores(stats: dict, method: str = "freq") -> np.ndarray:
    """(layers, experts) importance; higher = keep. freq (top-k selection count) is the primary method."""
    if method == "freq":
        return stats["counts"].astype(np.float64)
    if method == "wfreq":
        return stats["gate_sum"].astype(np.float64)
    if method == "reap":
        return stats["reap_sum"] / np.maximum(stats["counts"], 1)
    raise ValueError(method)


def keep_mask(score: np.ndarray, ratio: float, mode: str, top_k: int) -> np.ndarray:
    """Bool (layers, experts) keep-mask dropping ~ratio of all routed experts, lowest score first.
    Every layer keeps >= top_k experts. uniform: same drop count per layer, an error if that leaves too few. global: scores
    normalized by each layer's sum, then ranked across all layers."""
    L, E = score.shape
    if not 0.0 <= ratio <= 1.0 or not 1 <= top_k <= E:
        raise ValueError(f"need 0 <= ratio <= 1 and 1 <= top_k <= {E}, got {ratio}, {top_k}")
    cap = E - top_k  # max droppable per layer
    keep = np.ones((L, E), dtype=bool)
    if mode == "uniform":
        d = round(ratio * E)
        if d > cap:
            raise ValueError(f"cannot remove {d} of {E} experts per layer: the router selects {top_k}, so at most {cap} can go")
        for l in range(L):
            keep[l, np.argsort(score[l], kind="stable")[:d]] = False
    elif mode == "global":
        # shortcut: sum-normalization fits extensive scores (freq); intensive reap (a per-expert mean)
        # over-protects layers with dead experts — normalize reap by mean over active experts if used globally.
        norm = score / np.maximum(score.sum(axis=1, keepdims=True), 1e-12)
        budget = min(round(ratio * L * E), cap * L)
        dropped = np.zeros(L, dtype=int)
        for flat in np.argsort(norm, axis=None, kind="stable"):
            if budget == 0:
                break
            l, e = divmod(int(flat), E)
            if dropped[l] < cap:
                keep[l, e] = False
                dropped[l] += 1
                budget -= 1
    else:
        raise ValueError(mode)
    return keep


def apply_mask(model, keep: np.ndarray | None):
    """Mask removed experts by adding -inf to their router logits. keep=None restores the model.
    Mathematically identical to slicing them out (softmax renormalizes over survivors)."""
    blocks = install_probes(model)
    if keep is not None:
        _check_keep(blocks, keep)
    for l, b in enumerate(blocks):
        b.probe.bias = None if keep is None else mx.array(np.where(keep[l], 0.0, -np.inf), dtype=mx.float32)


def _check_keep(blocks, keep: np.ndarray):
    E = blocks[0].gate.weight.shape[0]
    if keep.shape != (len(blocks), E):
        raise ValueError(f"keep shape {keep.shape} != {(len(blocks), E)}")
    if (keep.sum(1) < blocks[0].top_k).any():
        raise ValueError("every layer must keep >= top_k experts")


def _slice_rows(module, idx: mx.array):
    for name in ("weight", "scales", "biases", "bias"):
        if module.get(name) is not None:
            setattr(module, name, module[name][idx])


def experts_key(model) -> str:
    """Name of the expert count in the model's config."""
    return "num_local_experts" if hasattr(model.args, "num_local_experts") else "num_experts"


def slice_model(model, keep: np.ndarray):
    """Physically remove experts in place (router rows + switch_mlp expert slices). Per-layer
    expert counts may differ in memory; only uniform counts can be saved for stock mlx-lm."""
    apply_mask(model, None)
    blocks = install_probes(model)
    _check_keep(blocks, keep)
    for l, b in enumerate(blocks):
        idx = mx.array(np.flatnonzero(keep[l]))
        _slice_rows(b.gate, idx)
        for proj in (b.switch_mlp.gate_proj, b.switch_mlp.up_proj, b.switch_mlp.down_proj):
            _slice_rows(proj, idx)
        b.num_experts = int(keep[l].sum())
    if len(set(keep.sum(1).tolist())) == 1:
        setattr(model.args, experts_key(model), int(keep[0].sum()))
    mx.eval(model.parameters())


def slice_and_save(model, tokenizer, config: dict, keep: np.ndarray, src, dst):
    """Slice in place and write a checkpoint loadable by stock `mlx_lm.load`. Needs the same
    expert count in every layer since the config has a single expert count."""
    from mlx_lm.utils import save

    n = set(keep.sum(axis=1).tolist())
    if len(n) != 1:
        raise ValueError(f"per-layer expert counts differ {sorted(n)}; the config cannot express it")
    slice_model(model, keep)
    save(dst, src, model, tokenizer, {**config, experts_key(model): n.pop()}, donate_model=False)


def quantize_and_save(model, tokenizer, config: dict, bits: int, expert_bits: int, src, dst):
    """Quantize every weight matrix to `bits` and the routed experts to `expert_bits` (affine, groups of 64), except
    the routers, which keep their dtype. Replaces the model's own predicate: granitemoe's puts o_proj and router at 8 bits."""
    from mlx_lm.utils import quantize_model, save

    if "quantization" in config:
        raise ValueError("already quantized; start from the full-precision model")
    routers = {id(b.gate) for b in install_probes(model)}

    def predicate(path, module):
        if id(module) in routers:
            return False
        return {"group_size": 64, "bits": expert_bits} if ".switch_mlp." in path and expert_bits != bits else True

    model, config = quantize_model(model, config, 64, bits, quant_predicate=predicate)
    save(dst, src, model, tokenizer, config, donate_model=False)


def expert_bytes(model) -> tuple[int, int]:
    """(total parameter bytes, bytes per routed expert per layer) — analytic size of a pruned model
    is total - n_removed * per_expert."""
    from mlx.utils import tree_flatten

    total = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    b = install_probes(model)[0]
    per = sum(v.nbytes for _, v in tree_flatten(b.switch_mlp.parameters())) // b.gate.weight.shape[0]
    per += sum(v.nbytes for _, v in tree_flatten(b.gate.parameters())) // b.gate.weight.shape[0]
    return total, per
