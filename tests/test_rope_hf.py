"""Check apply_rope against Hugging Face's Llama rotary embedding (CPU, no weights).

Result: the repo uses the half-split ("rotate_half") layout, the same one
transformers uses for Llama, so the outputs match to float32 precision.
The original RoFormer paper pairs adjacent dims (interleaved) instead; that
layout gives different numbers unless the head dims are permuted first.
"""
import pytest
import torch

pytest.importorskip("transformers")
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

from positional_encodings import apply_rope, precompute_rope_frequencies

B, H, T, D = 2, 3, 16, 32
ATOL = 1e-5


def _hf_rotate(q, k, base=10000.0):
    cfg = LlamaConfig(hidden_size=H * D, num_attention_heads=H, num_key_value_heads=H,
                      head_dim=D, rope_parameters={"rope_type": "default", "rope_theta": base})
    rope = LlamaRotaryEmbedding(cfg)
    pos = torch.arange(T).unsqueeze(0).expand(B, -1)
    cos, sin = rope(q, pos)
    return apply_rotary_pos_emb(q, k, cos, sin)


def _interleaved(x, cos, sin):
    """RoFormer-style: rotate adjacent pairs (x0,x1), (x2,x3), ..."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


def test_half_split_matches_huggingface():
    torch.manual_seed(0)
    q, k = torch.randn(B, H, T, D), torch.randn(B, H, T, D)
    hf_q, hf_k = _hf_rotate(q, k)
    cos, sin = precompute_rope_frequencies(D, T)
    torch.testing.assert_close(apply_rope(q, cos, sin), hf_q, atol=ATOL, rtol=0)
    torch.testing.assert_close(apply_rope(k, cos, sin), hf_k, atol=ATOL, rtol=0)


def test_interleaved_differs_but_is_a_permutation_of_half_split():
    torch.manual_seed(1)
    q = torch.randn(B, H, T, D)
    cos, sin = precompute_rope_frequencies(D, T)
    half = apply_rope(q, cos, sin)
    inter = _interleaved(q, cos, sin)
    assert not torch.allclose(half, inter, atol=ATOL)  # conventions are not interchangeable
    # Same rotation after reordering dims: interleaved layout -> half-split layout.
    perm = torch.cat([torch.arange(0, D, 2), torch.arange(1, D, 2)])
    torch.testing.assert_close(apply_rope(q[..., perm], cos, sin), inter[..., perm], atol=ATOL, rtol=0)
