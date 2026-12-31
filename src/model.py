import numpy as np
import pandas as pd
import torch
from torch import nn


def make_net(inputs=784, hidden=64, classes=10):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, classes))


def layers_of(net):
    """Weights and biases as float64 numpy arrays for the verifiers."""
    return [(m.weight.detach().numpy().astype(np.float64),
             m.bias.detach().numpy().astype(np.float64))
            for m in net if isinstance(m, nn.Linear)]


def load_csv(path, limit=None):
    data = pd.read_csv(path, nrows=limit).to_numpy()
    return torch.tensor(data[:, 1:] / 255.0, dtype=torch.float32), torch.tensor(data[:, 0]).long()
