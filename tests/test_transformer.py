import torch

from prosodia.models.attention import MultiHeadAttention
from prosodia.models.transformer import TransformerStack, lengths_to_padding_mask


def test_attention_output_shape():
    attn = MultiHeadAttention(16, 2)
    x = torch.randn(2, 5, 16)
    assert attn(x, x, x).shape == (2, 5, 16)


def test_attention_rejects_indivisible_heads():
    try:
        MultiHeadAttention(10, 3)
    except ValueError:
        return
    raise AssertionError("应对无法整除的头数报错")


def test_attention_causal_runs():
    attn = MultiHeadAttention(8, 2)
    x = torch.randn(1, 4, 8)
    out = attn(x, x, x, causal=True)
    assert out.shape == (1, 4, 8)
    assert torch.isfinite(out).all()


def test_transformer_stack_shape_with_mask():
    stack = TransformerStack(16, 2, 2, 32, 3, 0.0)
    x = torch.randn(2, 6, 16)
    mask = lengths_to_padding_mask(torch.tensor([6, 3]), 6)
    assert stack(x, key_padding_mask=mask).shape == (2, 6, 16)


def test_padding_mask_values():
    mask = lengths_to_padding_mask(torch.tensor([2, 4]), 4)
    assert mask[0].tolist() == [False, False, True, True]
    assert mask[1].tolist() == [False, False, False, False]
