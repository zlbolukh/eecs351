import torch
from torch import nn
import torch.nn.functional as F


def nll_loss(output, target):
    # if target is all 0, set it to the last class (128)
    if torch.sum(target) == 0:
        target[:, 0] = 1
    target = torch.argmax(target.reshape(-1, 128), dim=-1)
    return F.nll_loss(output, target)

