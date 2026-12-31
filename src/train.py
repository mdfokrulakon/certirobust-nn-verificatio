import argparse

import torch
import torch.nn.functional as F

from .model import load_csv, make_net


def pgd(net, x, y, eps, steps=10):
    """L-infinity attack from a random start."""
    adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        adv.requires_grad_(True)
        grad, = torch.autograd.grad(F.cross_entropy(net(adv), y), adv)
        adv = adv.detach() + 2.5 * eps / steps * grad.sign()
        adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1)
    return adv


def ibp_worst_logits(net, x, y, eps):
    """Negated lower bounds of the class margins (differentiable)."""
    low, high = (x - eps).clamp(0, 1), (x + eps).clamp(0, 1)
    for layer in net[:-1]:
        if isinstance(layer, torch.nn.Linear):
            mid, rad = (low + high) / 2, (high - low) / 2
            mid, rad = layer(mid), rad @ layer.weight.abs().T
            low, high = mid - rad, mid + rad
        else:
            low, high = low.relu(), high.relu()
    last = net[-1]
    weight = last.weight[y].unsqueeze(1) - last.weight.unsqueeze(0)   # batch, class, hidden
    bias = last.bias[y].unsqueeze(1) - last.bias.unsqueeze(0)
    mid, rad = (low + high) / 2, (high - low) / 2
    margin = (weight @ mid.unsqueeze(2)).squeeze(2) + bias - (weight.abs() @ rad.unsqueeze(2)).squeeze(2)
    return -margin


def train(mode, x, y, eps, epochs):
    torch.manual_seed(42)
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for epoch in range(epochs):
        ramp = min(1.0, (epoch + 1) / max(1, epochs // 2))   # grow eps gradually
        for idx in torch.randperm(len(x)).split(128):
            xb, yb = x[idx], y[idx]
            if mode == "standard":
                loss = F.cross_entropy(net(xb), yb)
            elif mode == "pgd":
                loss = F.cross_entropy(net(pgd(net, xb, yb, eps * ramp, 7)), yb)
            else:
                worst = F.cross_entropy(ibp_worst_logits(net, xb, yb, eps * ramp), yb)
                loss = (1 - 0.5 * ramp) * F.cross_entropy(net(xb), yb) + 0.5 * ramp * worst
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"{mode} epoch {epoch + 1}/{epochs} loss {loss.item():.3f}")
    return net


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fashion-mnist_train.csv")
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()
    x, y = load_csv(args.data)
    for mode in ("standard", "pgd", "ibp"):
        torch.save(train(mode, x, y, args.eps, args.epochs).state_dict(), f"models/{mode}.pt")
