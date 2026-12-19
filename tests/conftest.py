import mlx.core as mx
import pytest
from mlx import nn
from mlx_lm.models.qwen2_moe import Model, ModelArgs

CONFIG = {
    "model_type": "qwen2_moe", "hidden_size": 64, "num_hidden_layers": 3, "intermediate_size": 128,
    "num_attention_heads": 4, "num_key_value_heads": 2, "num_experts_per_tok": 2, "num_experts": 8,
    "moe_intermediate_size": 64, "shared_expert_intermediate_size": 128, "rms_norm_eps": 1e-6, "vocab_size": 97,
}
QUANT = {"group_size": 32, "bits": 4}


def make_model(quantized: bool, seed: int = 0, dtype=mx.float32):
    mx.random.seed(seed)
    m = Model(ModelArgs.from_dict(CONFIG))
    m.set_dtype(dtype)  # real checkpoint is fp16 + 4-bit
    if quantized:
        nn.quantize(m, **QUANT)
    mx.eval(m.parameters())
    return m


@pytest.fixture(params=[(False, mx.float32), (True, mx.float32), (True, mx.float16), (True, mx.bfloat16)],
                ids=["fp32", "q4", "q4-fp16", "q4-bf16"])
def tiny(request):
    quantized, dtype = request.param
    return make_model(quantized, dtype=dtype), quantized


def tol(model):
    """allclose atol for logits: half precision rounds differently when experts are reordered."""
    return {mx.float32: 1e-4, mx.float16: 2e-2, mx.bfloat16: 1.5e-1}[model.model.embed_tokens.scales.dtype
            if hasattr(model.model.embed_tokens, "scales") else model.model.embed_tokens.weight.dtype]


@pytest.fixture
def seqs():
    mx.random.seed(1)
    lens = [5, 9, 12, 7, 16]
    return [mx.random.randint(0, CONFIG["vocab_size"], (n,)).tolist() for n in lens]
