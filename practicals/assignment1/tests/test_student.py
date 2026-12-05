"""Add three tests here. See ../assignment.md.

Test model or training behaviour. Tests can also cover the tokenizer.
Explain the expected answer and the mistake each test catches in your report.
"""
from pathlib import Path
import sys
import math
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from model import Config, GPT

torch.set_num_threads(2)


def test_attention_worked_example():
    """Attention on a hand-checkable example: B=1, T=4, C=4, H=2 (D=2).

    qkv = three stacked identities (q = k = v = x), out = identity. With D=2 there is one
    RoPE frequency (theta=1), so position t is rotated by t radians. Head 0 sees channels
    0-1, head 1 channels 2-3.

    Catches: wrong head split/merge (view(B,H,T,D), missing transpose), wrong mask direction
    or masking the diagonal, scaling by sqrt(C) instead of sqrt(D), softmax over the wrong
    dim, RoPE on the wrong axis or missing. Misses: q/k/v order in the qkv split (identical
    weights) and mixed-precision behaviour.
    """
    gpt = GPT(Config(vocab_size=8, context=8, layers=1, heads=2, width=4))
    attn = gpt.blocks[0].attn
    with torch.no_grad():
        attn.qkv.weight.copy_(torch.cat([torch.eye(4)] * 3))
        attn.out.weight.copy_(torch.eye(4))
    #                   head 0    head 1
    x = torch.tensor([[[2., 0.,   0., 2.],    # t=0
                       [0., 2.,   2., 0.],    # t=1
                       [2., 2.,   0., 0.],    # t=2
                       [0., 0.,   2., 2.]]])  # t=3
    with torch.no_grad():
        out = attn(x, gpt.cos, gpt.sin)[0]
    assert out.shape == (4, 4)

    # Entries derived by hand:
    # t=0 can only attend to itself -> output row 0 equals x row 0.
    assert torch.allclose(out[0], x[0, 0], atol=1e-6)
    # Head 0, t=3: its q slice is (0,0) -> all scores 0 -> uniform over 4 visible positions.
    assert torch.allclose(out[3, :2], x[0, :, :2].mean(0), atol=1e-6)            # (1, 1)
    # Head 1, t=2: q slice (0,0) -> uniform over positions 0..2.
    assert torch.allclose(out[2, 2:], x[0, :3, 2:].mean(0), atol=1e-6)           # (2/3, 2/3)
    # Head 1, t=1: q = R(1)(2,0) = (2cos1, 2sin1), k0 = (0,2), k1 = q.
    # s10 = 4 sin1 / sqrt2, s11 = 4 / sqrt2; weight on position 0: w0 = 1 / (1 + exp(s11 - s10)).
    w0 = 1 / (1 + math.exp(4 / math.sqrt(2) * (1 - math.sin(1))))
    expected = torch.tensor([2 * (1 - w0), 2 * w0])                              # w0*(0,2) + w1*(2,0)
    assert torch.allclose(out[1, 2:], expected, atol=1e-6)

    # Full table from the worked example (3 decimals).
    full = torch.tensor([[2.000, 0.000, 0.000, 2.000],
                         [0.011, 1.989, 1.221, 0.779],
                         [1.704, 2.000, 0.667, 0.667],
                         [1.000, 1.000, 1.992, 1.993]])
    assert torch.allclose(out, full, atol=2e-3)
