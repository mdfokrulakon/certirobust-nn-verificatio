import numpy as np

from src.verify import forward, margin_spec, margins_lower, milp_verify

rng = np.random.default_rng(0)


def random_net():
    return [(rng.normal(size=(o, i)), rng.normal(size=o)) for i, o in [(4, 8), (8, 8), (8, 3)]]


def test_bounds_are_sound_and_milp_agrees():
    for _ in range(10):
        net, x, eps = random_net(), rng.uniform(size=4), 0.1
        y = int(forward(net, x).argmax())
        points = np.clip(x + rng.uniform(-eps, eps, size=(2000, 4)), 0, 1)
        sampled = (forward(net, points) @ margin_spec(3, y).T).min(axis=0)
        for method in ("ibp", "crown"):
            assert (margins_lower(net, x, y, eps, method) <= sampled + 1e-7).all()
        verdict, cex = milp_verify(net, x, y, eps)
        if sampled.min() < -1e-6:
            assert verdict != "verified"
        if verdict == "falsified":
            assert (np.abs(cex - x) <= eps + 1e-7).all()
            assert (margin_spec(3, y) @ forward(net, cex)).min() <= 1e-7
