"""Implement target construction and one optimizer update, then run the trainer."""
import math

import torch

from helpers.infrastructure import parse_args, run_training


def make_targets(windows):
    """TODO 4: split integer windows [B, T+1] into inputs and next-token targets.

    Return two integer tensors [B, T] on the same device, preserving the
    original token order. See assignment.md for the next-token objective.
    """
    if windows.ndim != 2 or windows.shape[1] < 2:
        raise ValueError(f"windows must be [B, T+1] with T >= 1, got shape {tuple(windows.shape)}")
    if windows.dtype.is_floating_point or windows.dtype.is_complex or windows.dtype == torch.bool:
        raise ValueError(f"windows must hold integer token IDs, got dtype {windows.dtype}")
    # Position t sees tokens 0..t and must predict token t+1.
    # x and y are overlapping views of `windows` (no copy, same dtype and device):
    # x[:, 1:] and y[:, :-1] are the same memory, so never modify x or y in place.
    return windows[:, :-1], windows[:, 1:]


def train_step(model, optimizer, x, y, precision_context):
    """TODO 5: perform one optimizer update; return (loss, grad_norm) as floats.

    Enter training mode and clear old gradients. Within precision_context,
    run the model and obtain its loss. Reject a nonfinite loss. Backpropagate,
    clip the total gradient norm to 1.0 (reject nonfinite gradients), then
    update the parameters. grad_norm is the value returned by clip_grad_norm_:
    the total norm before clipping. The supplied caller sets the learning rate.
    precision_context is a context manager, including on CPU.
    """
    # 1. Training mode; drop old gradients (backward adds into p.grad).
    model.train()
    optimizer.zero_grad()
    # 2. Forward pass and loss under the requested precision (backward stays outside).
    with precision_context:
        _, loss = model(x, y)
    # 3. Reject a nonfinite loss before backpropagating it.
    loss_value = loss.item()
    if not math.isfinite(loss_value):
        raise FloatingPointError(f"Nonfinite training loss: {loss_value}")
    loss.backward()
    # 4. Clip the total gradient norm to 1.0; the returned norm is the one before clipping.
    #    A nonfinite norm would turn every gradient (and then every weight) into NaN.
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    grad_norm_value = grad_norm.item()
    if not math.isfinite(grad_norm_value):
        raise FloatingPointError(f"Nonfinite gradient norm: {grad_norm_value}")
    # 5. AdamW update (the caller sets the learning rate).
    optimizer.step()
    # 6. Loss before the update and gradient norm before clipping, as Python floats.
    return loss_value, grad_norm_value


if __name__ == "__main__":
    run_training(parse_args(), make_targets, train_step)
