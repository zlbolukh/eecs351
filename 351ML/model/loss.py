import torch
from torch import nn
import torch.nn.functional as F


def _lookahead(output, target):
    batch, time, _ = target.shape
    if output.shape[0] % batch != 0:
        raise ValueError("Output rows must be a multiple of the batch size")
    lookahead = time - output.shape[0] // batch
    if lookahead < 0 or lookahead >= time:
        raise ValueError("Delayed predictions must be fewer than targets per sequence")
    return lookahead


def aligned_targets(output, target):
    """Match delayed predictions to the beginning of each target sequence."""
    if target.ndim != 3 or target.shape[-1] != 128 or target.shape[0] == 0:
        raise ValueError("Delayed predictions require targets shaped (batch, time, 128)")
    target = target[:, :target.shape[1] - _lookahead(output, target), :]
    return torch.argmax(target.reshape(-1, 128), dim=-1)


def nll_loss(output, target):
    target = torch.argmax(target.reshape(-1, 128), dim=-1)
    return F.nll_loss(output, target)


def nll_loss_delayed(output, target):
    target = aligned_targets(output, target)
    return F.nll_loss(output, target)

