import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from .model import layers_of, load_csv, make_net
from .train import pgd
from .verify import margins_lower, milp_verify


def main(path, n, n_milp, eps_list, time_limit):
    x, y = load_csv(path, n)
    rows = []
    for mode in ("standard", "pgd", "ibp"):
        net = make_net()
        net.load_state_dict(torch.load(f"models/{mode}.pt", weights_only=True))
        layers = layers_of(net)
        correct = (net(x).argmax(1) == y).numpy()
        for eps in eps_list:
            torch.manual_seed(0)
            survives = correct & (net(pgd(net, x, y, eps, 40)).argmax(1) == y).numpy()
            row = {"model": mode, "eps": eps, "clean": correct.mean(), "pgd_upper": survives.mean()}
            for method in ("ibp", "crown"):
                ok = [correct[i] and (margins_lower(layers, x[i].numpy().astype(float),
                                                    int(y[i]), eps, method) > 0).all()
                      for i in range(len(x))]
                row[f"{method}_certified"] = sum(ok) / len(x)
            done = {"verified": 0, "falsified": 0, "unknown": 0}
            for i in range(min(n_milp, len(x))):
                verdict = "falsified" if not survives[i] else milp_verify(
                    layers, x[i].numpy().astype(float), int(y[i]), eps, time_limit)[0]
                done[verdict] += 1
            row.update({f"milp_{k}": v for k, v in done.items()})
            rows.append(row)
            print(row)
    table = pd.DataFrame(rows)
    table.to_csv("reports/results.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, (mode, group) in zip(axes, table.groupby("model", sort=False)):
        for col in ("pgd_upper", "crown_certified", "ibp_certified"):
            ax.plot(group["eps"], group[col], marker="o", label=col)
        ax.set(title=mode, xlabel="epsilon")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig("reports/robustness.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fashion-mnist_test.csv")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--n-milp", type=int, default=20)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.005, 0.01, 0.02])
    ap.add_argument("--time-limit", type=float, default=30)
    a = ap.parse_args()
    main(a.data, a.n, a.n_milp, a.eps, a.time_limit)
