"""Add three tests here. See ../assignment.md.

Test model or training behaviour. Tests can also cover the tokenizer.
Explain the expected answer and the mistake each test catches in your report.
"""
from pathlib import Path
import sys
import math
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from model import Config, GPT
from train import make_targets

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


def test_block_is_identity_when_output_projections_are_zero():
    """With attn.out = down = 0 both sublayers add exactly 0, so Block(x) must equal x bitwise.

    Random (default-initialised) weights everywhere else, B=2, T=5, C=16, H=2.
    Catches: a missing residual (output 0 or only one branch), normalizing the residual
    stream itself (post-norm or x = norm(x)). Misses: anything inside the two branches
    (attention, gate/up, activation) because it is multiplied by zero, and in-place
    residuals (no backward pass here).
    """
    torch.manual_seed(0)
    gpt = GPT(Config(vocab_size=8, context=8, layers=1, heads=2, width=16))
    block = gpt.blocks[0]
    with torch.no_grad():
        block.attn.out.weight.zero_()
        block.down.weight.zero_()
        x = 3 * torch.randn(2, 5, 16)
        assert torch.equal(block(x, gpt.cos, gpt.sin), x)


@pytest.mark.parametrize("activation, act", [
    ("silu", lambda z: z * torch.sigmoid(z)),
    ("gelu", lambda z: 0.5 * z * (1 + torch.erf(z / math.sqrt(2)))),   # exact (erf) GELU
])
def test_block_gated_ffn_worked_example(activation, act):
    """Feed-forward branch on a hand-set example: B=1, T=4, C=4, F=64.

    attn.out = 0 isolates the FFN: x1 = x, h = ffn_norm(x) = x / rms(x) (gains are 1).
    gate copies channels 0-3 into hidden 0-3, up copies them times 2, down copies back,
    all other hidden units are 0. Expected per channel: x + act(h) * 2h.
    Catches: up(x) instead of up(h), activation on up instead of gate (gate != up here),
    act(gate * up), missing ffn_norm, missing second residual, wrong activation selected,
    tanh-approximate instead of exact GELU. Misses: attention bugs (attention output is 0).
    """
    gpt = GPT(Config(vocab_size=8, context=8, layers=1, heads=2, width=4, activation=activation))
    block = gpt.blocks[0]
    C, hidden = 4, block.gate.out_features
    select = torch.zeros(hidden, C)
    select[:C] = torch.eye(C)
    with torch.no_grad():
        block.attn.out.weight.zero_()
        block.gate.weight.copy_(select)
        block.up.weight.copy_(2 * select)
        block.down.weight.copy_(select.T)
    x = torch.tensor([[[2., 0., 0., 2.],
                       [0., 2., 2., 0.],
                       [2., 2., 0., 0.],
                       [0., 0., 2., 2.]]])
    h = x / math.sqrt(2)                      # every row has rms sqrt(2)
    expected = x + act(h) * 2 * h             # nonzero entries: 2 + 2*sqrt2*act(sqrt2)
    with torch.no_grad():
        out = block(x, gpt.cos, gpt.sin)
    assert torch.allclose(out, expected, atol=1e-5)


@pytest.mark.parametrize("head_mlp_ratio", [0, 2])   # baseline and the per-head MLP variant
def test_model_is_causal(head_mlp_ratio):
    """Changing the token at position t must not change any logits at positions < t.

    Whole model (2 layers, B=2, T=8). Weights are redrawn with std 0.3 so that a leak would
    be large, not hidden at the 0.02 initialisation scale (this also makes the variant's
    zero-initialised head_mlp_out nonzero, so the per-head MLP is active). Also checks that
    positions > t do change (position t itself always changes), so a model without context
    cannot pass. Variant: also catches a per-head MLP that mixes positions (wrong einsum axes).
    Catches: missing/reversed mask, wrong head split that mixes tokens (reshape(B,H,T,D)),
    any other leak of future tokens, attention restricted to the diagonal (no context).
    Misses: bugs that stay causal and keep context, e.g. masking after the
    softmax (rows no longer sum to 1) or a wrong scale; and it says nothing about the loss.
    """
    torch.manual_seed(0)
    gpt = GPT(Config(vocab_size=32, context=8, layers=2, heads=2, width=16, head_mlp_ratio=head_mlp_ratio))
    with torch.no_grad():
        for p in gpt.parameters():
            p.normal_(0, 0.3)
        ids = torch.randint(32, (2, 8))
        logits = gpt(ids)[0]
        for t in range(8):
            changed = ids.clone()
            changed[:, t] = (ids[:, t] + 1) % 32
            new = gpt(changed)[0]
            assert torch.allclose(new[:, :t], logits[:, :t], atol=1e-5), f"position {t} leaks backwards"
            if t < 7:   # information must flow forward: later positions use the changed token
                assert (new[:, t + 1:] - logits[:, t + 1:]).abs().amax() > 1e-2, f"position {t} not seen later"


def test_targets_are_next_tokens():
    """Each target is the token that follows its input token in the window.

    Windows with known values (consecutive integers) make the expected x and y explicit.
    Catches: x and y swapped, no shift (x == y), shifting by two, slicing the batch dimension.
    Misses: dtype/device handling and input validation (not checked here).
    """
    windows = torch.tensor([[0, 1, 2, 3, 4],
                            [10, 11, 12, 13, 14]])
    x, y = make_targets(windows)
    assert torch.equal(x, torch.tensor([[0, 1, 2, 3], [10, 11, 12, 13]]))
    assert torch.equal(y, torch.tensor([[1, 2, 3, 4], [11, 12, 13, 14]]))


def test_head_mlp_with_zero_output_weights_matches_baseline():
    """With head_mlp_out = 0 the per-head MLP adds exactly 0, so the variant equals the baseline.

    Both models get the same shared weights (the baseline's state_dict); head_mlp_in stays
    random, so the branch is computed but multiplied by zero. Logits must be bitwise equal.
    Catches: a missing residual inside the branch (y' = W2 act(W1 y) instead of y + ...), any
    other change of the baseline path when the option is on. Misses: bugs inside the branch
    (multiplied by zero), e.g. wrong einsum axes or activation, and placement after self.out.
    """
    config = dict(vocab_size=32, context=8, layers=2, heads=2, width=16)
    torch.manual_seed(0)
    base = GPT(Config(**config))
    variant = GPT(Config(**config, head_mlp_ratio=2))
    variant.load_state_dict(base.state_dict(), strict=False)    # only head_mlp_* stay as they are
    with torch.no_grad():
        for block in variant.blocks:
            block.attn.head_mlp_out.zero_()
        ids = torch.randint(32, (2, 8))
        assert torch.equal(variant(ids)[0], base(ids)[0])


def test_head_mlp_keeps_baseline_init_and_adds_expected_parameters():
    """Same seed: every baseline parameter has the same initial value with head_mlp_ratio = 2,
    and the only new parameters are W1 [H, D, rD] and W2 [H, rD, D]: 2*r*D^2*H per layer.

    Config: 2 layers, width 16, 2 heads -> D = 8, r = 2: 2*2*64*2 = 512 per layer, 1024 in total.
    Catches: drawing the new weights before or between the baseline weights (e.g. random
    init in Attention.__init__ or creating nn.Linear layers), wrong shapes (r applied to C,
    shared weights across heads), an added bias. Misses: everything in the forward pass.
    """
    config = dict(vocab_size=32, context=8, layers=2, heads=2, width=16)
    torch.manual_seed(0)
    base = GPT(Config(**config)).state_dict()
    torch.manual_seed(0)
    variant = GPT(Config(**config, head_mlp_ratio=2)).state_dict()
    H, D, r = 2, 8, 2
    expected_new = {f"blocks.{i}.attn.head_mlp_{part}": shape for i in range(2)
                    for part, shape in (("in", (H, D, r * D)), ("out", (H, r * D, D)))}
    assert {name: tuple(variant[name].shape) for name in variant.keys() - base.keys()} == expected_new
    for name, value in base.items():
        assert torch.equal(variant[name], value), f"{name} changed"
    added = sum(v.numel() for v in variant.values()) - sum(v.numel() for v in base.values())
    assert added == 2 * (2 * r * D * D * H)
