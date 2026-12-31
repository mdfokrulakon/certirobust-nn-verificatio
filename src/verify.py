"""Three verifiers for ReLU networks: IBP and CROWN (sound, incomplete) and MILP (complete)."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def forward(layers, x):
    for i, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if i < len(layers) - 1:
            x = np.maximum(x, 0)
    return x


def margin_spec(classes, y):
    """Each row is logit[y] - logit[other]; robust means all rows stay positive."""
    return np.delete(np.eye(classes)[y] - np.eye(classes), y, axis=0)


def ibp_step(w, b, low, high):
    mid, rad = w @ (low + high) / 2 + b, np.abs(w) @ (high - low) / 2
    return mid - rad, mid + rad


def backward(layers, pre, C, xl, xu):
    """CROWN lower bound of C @ z, where z is the output of layers[len(pre)]."""
    A, const = C, np.zeros(len(C))
    for i in range(len(pre), -1, -1):
        w, b = layers[i]
        const = const + A @ b
        A = A @ w
        if i > 0:
            low, high = pre[i - 1]
            unstable = (low < 0) & (high > 0)
            up = (low >= 0).astype(float)
            up[unstable] = high[unstable] / (high[unstable] - low[unstable])
            lo = up.copy()
            lo[unstable] = (high[unstable] > -low[unstable]).astype(float)
            shift = np.where(unstable, -up * low, 0.0)
            neg = np.minimum(A, 0)
            const = const + neg @ shift
            A = np.maximum(A, 0) * lo + neg * up
    return const + np.maximum(A, 0) @ xl + np.minimum(A, 0) @ xu


def bounds(layers, xl, xu, method="crown"):
    """Bounds on every hidden pre-activation."""
    pre, low, high = [], xl, xu
    for k, (w, b) in enumerate(layers[:-1]):
        l, u = ibp_step(w, b, low, high)
        if method == "crown" and k > 0:
            eye = np.eye(len(b))
            both = backward(layers, pre, np.vstack([eye, -eye]), xl, xu)
            l, u = np.maximum(l, both[:len(b)]), np.minimum(u, -both[len(b):])
        pre.append((l, u))
        low, high = np.maximum(l, 0), np.maximum(u, 0)
    return pre


def margins_lower(layers, x, y, eps, method="crown"):
    xl, xu = np.clip(x - eps, 0, 1), np.clip(x + eps, 0, 1)
    pre = bounds(layers, xl, xu, method)
    C = margin_spec(len(layers[-1][1]), y)
    if method == "crown":
        return backward(layers, pre, C, xl, xu)
    w, b = layers[-1]
    low, high = (np.maximum(v, 0) for v in pre[-1])
    return ibp_step(C @ w, C @ b, low, high)[0]


def milp_verify(layers, x, y, eps, time_limit=30):
    """Exact check. Returns ('verified'|'falsified'|'unknown', counterexample or None)."""
    xl, xu = np.clip(x - eps, 0, 1), np.clip(x + eps, 0, 1)
    pre = bounds(layers, xl, xu)
    C = margin_spec(len(layers[-1][1]), y)
    todo = np.where(backward(layers, pre, C, xl, xu) <= 0)[0]
    if len(todo) == 0:
        return "verified", None
    sizes = [len(x)] + [len(b) for _, b in layers[:-1]]
    start = np.cumsum([0] + sizes)
    unstable = [np.where((l < 0) & (u > 0))[0] for l, u in pre]
    total = start[-1] + sum(map(len, unstable))
    lo, hi = np.zeros(total), np.ones(total)
    lo[:len(x)], hi[:len(x)] = xl, xu
    integer = np.zeros(total)
    integer[start[-1]:] = 1
    rows, lbs, ubs, d = [], [], [], start[-1]
    for k, ((w, b), (l, u)) in enumerate(zip(layers[:-1], pre)):
        hi[start[k + 1]:start[k + 2]] = np.maximum(u, 0)
        for j in range(len(b)):
            if u[j] <= 0:
                continue                               # always off: output fixed to 0
            row = np.zeros(total)                      # row @ v = a_j - w_j @ a_prev
            row[start[k + 1] + j] = 1
            row[start[k]:start[k + 1]] = -w[j]
            if l[j] >= 0:                              # always on: a = z
                rows.append(row); lbs.append(b[j]); ubs.append(b[j])
                continue
            rows.append(row.copy()); lbs.append(b[j]); ubs.append(np.inf)      # a >= z
            row[d] = -l[j]                                                     # a <= z - l(1-d)
            rows.append(row); lbs.append(-np.inf); ubs.append(b[j] - l[j])
            row = np.zeros(total)                                              # a <= u d
            row[start[k + 1] + j], row[d] = 1, -u[j]
            rows.append(row); lbs.append(-np.inf); ubs.append(0)
            d += 1
    cons = [LinearConstraint(np.array(rows), lbs, ubs)] if rows else []
    w, b = layers[-1]
    result = "verified"
    for t in todo:
        obj = np.zeros(total)
        obj[start[-2]:start[-1]] = C[t] @ w
        offset = C[t] @ b
        res = milp(obj, constraints=cons, integrality=integer, bounds=Bounds(lo, hi),
                   options={"time_limit": time_limit})
        if res.x is not None:
            cex = np.clip(res.x[:len(x)], xl, xu)
            if (C[t] @ forward(layers, cex)) <= 0:
                return "falsified", cex
        dual = getattr(res, "mip_dual_bound", None)
        proven = (res.status == 0 and res.fun + offset > 0) or (dual is not None and dual + offset > 0)
        if not proven:
            result = "unknown"
    return result, None
