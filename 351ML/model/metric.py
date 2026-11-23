import torch


def accuracy(output, target):
    with torch.no_grad():
        pred = torch.argmax(output, dim=1)
        if torch.sum(target) == 0:
            target[:, 0] = 1
        target = torch.argmax(target.reshape(-1, 128), dim=-1)
        assert pred.shape[0] == len(target)
        correct = 0
        correct += torch.sum(pred == target).item()
    return correct / len(target)


def top_k_acc(output, target, k=3):
    with torch.no_grad():
        pred = torch.topk(output, k, dim=1)[1]
        if torch.sum(target) == 0:
            target[:, 0] = 1
        target = torch.argmax(target.reshape(-1, 128), dim=-1)
        assert pred.shape[0] == len(target)
        correct = 0
        for i in range(k):
            correct += torch.sum(pred[:, i] == target).item()
    return correct / len(target)
