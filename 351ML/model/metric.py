import torch
from model.loss import aligned_targets


def accuracy(output, target):
    with torch.no_grad():
        pred = torch.argmax(output, dim=1)
        target = torch.argmax(target.reshape(-1, 128), dim=-1)
        assert pred.shape[0] == len(target)
        correct = 0
        correct += torch.sum(pred == target).item()
    return correct / len(target)


def top_k_acc(output, target, k=3):
    with torch.no_grad():
        pred = torch.topk(output, k, dim=1)[1]
        target = torch.argmax(target.reshape(-1, 128), dim=-1)
        assert pred.shape[0] == len(target)
        correct = 0
        for i in range(k):
            correct += torch.sum(pred[:, i] == target).item()
    return correct / len(target)


def accuracy_delayed(output, target):
    with torch.no_grad():
        pred = torch.argmax(output, dim=1)
        target = aligned_targets(output, target)
        return torch.sum(pred == target).item() / len(target)


def top_k_acc_delayed(output, target, k=3):
    with torch.no_grad():
        pred = torch.topk(output, k, dim=1)[1]
        target = aligned_targets(output, target)
        return (pred == target.unsqueeze(1)).any(dim=1).sum().item() / len(target)
