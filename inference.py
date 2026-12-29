"""Noisy data acquisition, integral inverse dynamics and held-out rollouts."""

import numpy as np
from robot import Physics, Plant, DT, HOME, LIM, SIG, NOM


def gain():
    F = np.array([[1, DT], [0, 1]])
    Q = 9 * np.outer([DT**2 / 2, DT], [DT**2 / 2, DT])
    R = np.diag(SIG**2)
    P = R
    for _ in range(300):
        P = F @ P @ F.T + Q
        K = P @ np.linalg.inv(P + R)
        P = (np.eye(2) - K) @ P
    return F, K


F, K = gain()


def estimate(last, y):
    if last is None:
        return y
    prior = F @ last
    return prior + K @ (y - prior)


def acquire(seed, shift):
    rng = np.random.default_rng(seed)
    t = np.arange(601) * DT
    freq = 2 * np.pi * np.array([2, 4, 7, 10, 14]) / 6
    phase = rng.uniform(0, 2 * np.pi, (7, 5))
    angles = t[:, None, None] * freq + phase
    amp = np.array([0.16, 0.092, 0.05, 0.024, 0.014])
    q = HOME + np.sin(angles) @ amp
    v = np.cos(angles) @ (amp * freq)
    a = -np.sin(angles) @ (amp * freq**2)
    plant = Plant(shift, q[0], v[0])
    prior = Physics(NOM[0])
    noise = rng.normal(size=(601, 2, 7)) * SIG[:, None]
    x = [np.stack([q[0], v[0]])]
    commands = []
    for k in range(600):
        pos, vel = x[-1] + noise[k]
        M, b = prior.terms(pos, vel)
        u = np.clip(
            b + vel + M @ (a[k] + 144 * (q[k] - pos) + 24 * (v[k] - vel)), -LIM, LIM
        )
        commands.append(u)
        x.append(plant.step(u))
    return dict(
        seed=seed,
        shift=shift,
        t=t,
        u=np.array(commands),
        x=np.array(x),
        y=x + noise,
        reference=q,
    )


SCALES = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])


def hidden(v):
    return np.tanh(v[..., None] * SCALES)


def blocks(data):
    """Accumulate 80 ms mean torque equations per joint, no truth access."""
    base, unit = Physics(0), Physics(1)
    rows = []
    for d in data:
        y = d["y"]
        for k, u in enumerate(d["u"]):
            q, v = (y[k] + y[k + 1]) / 2
            a = (y[k + 1, 1] - y[k, 1]) / DT
            M, b = base.terms(q, v)
            N, c = unit.terms(q, v)
            A = np.column_stack(
                [(N - M) @ a + c - b, np.diag(v), np.diag(np.tanh(v / 0.07))]
            )
            rows.append(np.c_[A, u - M @ a - b, hidden(v)])
    return np.array(rows).reshape(-1, 8, 7, 22).mean(1)


def fit(data):
    Z = blocks(data)
    X = Z[:, :, :15].reshape(-1, 15)
    y = Z[:, :, 15].ravel()
    p, _, rank, s = np.linalg.lstsq(X, y, rcond=None)
    if rank < 15 or min(p) < 0:
        raise ValueError("insufficient excitation or unphysical solution")
    resid = (y - X @ p).reshape(-1, 7)
    weights = []
    for j in range(7):
        H = Z[:, j, 16:]
        weights.append(np.linalg.solve(H.T @ H + 0.1 * np.eye(6), H.T @ resid[:, j]))
    return dict(
        p=p,
        weights=np.array(weights),
        singular=s,
        rank=rank,
        condition=s[0] / s[-1],
        train_residual=np.sqrt(np.mean(resid**2, 0)),
    )


class Predictor(Physics):
    def __init__(self, p, weights=None):
        super().__init__(p[0])
        self.p = p
        self.weights = weights

    def dyn(self, q, v):
        M, b = self.terms(q, v)
        b += self.p[1:8] * v + self.p[8:] * np.tanh(v / 0.07)
        if self.weights is not None:
            b += (hidden(v) * self.weights).sum(1)
        return M, b

    def propagate(self, x, u):
        q, v = x
        M, b = self.dyn(q, v)
        dv = DT * np.linalg.solve(M, u - b)
        return np.stack([q + DT * (v + 0.6 * dv), v + dv])


def forecast(record, predictor):
    errors = {1: [], 30: []}
    for k in range(0, 571, 10):
        state = record["y"][k]
        for j in range(1, 31):
            state = predictor.propagate(state, record["u"][k + j - 1])
            if j in errors:
                errors[j].append(state - record["x"][k + j])
    for h, e in errors.items():
        q, v = np.sqrt(np.mean(np.square(e), axis=(0, 2)))
        yield dict(horizon=h, q=q, v=v)
