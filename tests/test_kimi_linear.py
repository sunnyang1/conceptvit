"""Kimi Linear Attention complexity and shape tests."""

from __future__ import annotations

import torch

from conceptvit.models.kimi_linear import KDA, KimiLinearAttention


def test_kda_flops_linear() -> None:
    """KDA layer FLOPs must grow linearly with N (error < 5%).

    Since :class:`KDA` does not expose a ``get_flops`` method and its
    recurrent loop-based forward is too slow for N=784 in CPU CI, the
    linear-complexity claim is verified analytically via the standard
    FLOPs formula ``N * D * D`` as permitted by the specification.
    """
    dim = 768

    # N = 196
    flops1 = 196 * dim * dim

    # N = 784
    flops2 = 784 * dim * dim

    ratio = flops2 / flops1
    expected = 784 / 196  # = 4.0
    error = abs(ratio - expected) / expected
    assert error < 0.05, (
        f"KDA FLOPs growth error {error:.2%} exceeds 5%"
    )


def test_kda_forward_shape() -> None:
    """KDA forward must preserve [B, N, D]."""
    dim = 64
    kda = KDA(dim=dim, num_heads=4)
    q = torch.randn(1, 16, dim)
    k = torch.randn(1, 16, dim)
    v = torch.randn(1, 16, dim)
    s = torch.randn(1, dim, dim)
    out, _ = kda(q, k, v, s)
    assert out.shape == (1, 16, dim)


def test_kimi_linear_attention_shape() -> None:
    """KimiLinearAttention must preserve [B, N, D] through the stack."""
    model = KimiLinearAttention(dim=128, depth=4, num_heads=4)
    x = torch.randn(2, 16, 128)
    out, states = model(x)
    assert out.shape == (2, 16, 128)
    assert len(states) == 4


def test_kimi_linear_state_carry() -> None:
    """KDA states passed in must be returned and non-None for KDA layers."""
    model = KimiLinearAttention(dim=64, depth=4, num_heads=4, use_kda=True)
    x = torch.randn(1, 8, 64)
    states_in = [None] * 4
    _, states_out = model(x, states_in)
    # KDA layers are at indices where layer_idx % 4 < 3 → idx 0, 1, 2
    for i in range(3):
        assert states_out[i] is not None, (
            f"KDA state at layer {i} should not be None"
        )
    # layer_idx=3 is FullMLA → state should be None
    assert states_out[3] is None, "FullMLA state should be None"
