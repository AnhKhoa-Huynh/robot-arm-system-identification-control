"""Matched task generator, controllers, policy search and scoring."""

from time import perf_counter
import numpy as np
from inference import Predictor, estimate
from robot import Physics, Plant, NOM, DT, SIG, HOME, LIM

T = np.arange(401) * DT
s = np.minimum(T / 2, 1)
PROFILE = np.stack(
    [
        10 * s**3 - 15 * s**4 + 6 * s**5,
        15 * s**2 * (1 - s) ** 2,
        15 * s * (1 - s) * (1 - 2 * s),
    ],
    1,
)
J = np.diag(Physics(0.1).terms(HOME, HOME * 0)[0])
METHODS = ["PD", "prior", "fit_raw", "fit", "hybrid", "matched", "LQI", "ARS"]


def task(seed):
    rng = np.random.default_rng(seed)
    direction = rng.choice([-1, 1], 7)
    travel = (
        direction * rng.uniform(0.52, 1, 7) * [1.35, 0.65, 0.7, 0.72, 0.9, 0.8, 1.3]
    )
    center = HOME + rng.uniform(-0.13, 0.13, 7)
    ref = PROFILE[:, :, None] * travel
    ref[:, 0] += center - travel / 2
    x0 = ref[0, :2].copy()
    x0[0] += rng.uniform(-0.04, 0.04, 7)
    noise = rng.normal(size=(401, 2, 7)) * SIG[:, None]
    bump = rng.uniform(-1, 1, 7) * [2, 3, 2, 2, 0.5, 0.5, 0.45]
    return ref, x0, noise, bump


def trial(
    seed, shift, method, m, policy=None, pd=(15, 20), training=False, capture=None
):
    ref, x0, noise, bump = task(seed)
    plant = Plant(shift, *x0, visual=capture is not None)
    if capture is not None:
        capture(0, plant)
    prior = method in ("prior", "PD")
    dyn = Predictor(
        NOM if prior else m["p"], m["weights"] if method == "hybrid" else None
    )
    states = [x0]
    readings = []
    torques = []
    z = np.zeros(7)
    post = None
    elapsed = 0
    for k in range(400):
        y = states[-1] + noise[k]
        start = perf_counter()
        post = y if method == "fit_raw" else estimate(post, y)
        q, v = post
        e, dv = ref[k, :2] - post
        z = np.clip(z + DT * e, -0.035, 0.035)
        if method == "PD":
            _, g = dyn.terms(q, np.zeros(7))
            u = g + J * (pd[0] ** 2 * e + pd[1] * dv)
        else:
            M, b = dyn.dyn(q, v)
            a = 144 * e + 24 * dv
            if method == "matched":
                a = 243 * e + 27 * dv
            if method == "LQI":
                a = 243 * e + 27 * dv + 729 * z
            if method == "ARS":
                features = np.stack([e / 0.04, dv / 0.25, z / 0.02, np.tanh(v / 0.1)])
                a += 6 * np.tanh((policy * features).sum(0))
            u = M @ (ref[k, 2] + a) + b
        elapsed += perf_counter() - start
        states.append(plant.step(u, bump if 235 <= k < 250 else 0))
        if capture is not None:
            capture(k + 1, plant)
        torques.append(u)
        readings.append(post)
    x = np.array(states)
    err = x - ref[:, :2]
    applied = np.clip(torques, -LIM, LIM)
    if training:
        return -np.mean(
            1000 * err[1:, 0] ** 2 + 0.3 * err[1:, 1] ** 2 + 0.02 * (applied / LIM) ** 2
        )
    fk = Physics(0)
    xyz = np.array([fk.tcp(q) for q in x[:, 0]])
    target = np.array([fk.tcp(q) for q in ref[:, 0]])
    dist = np.linalg.norm(xyz - target, axis=1) * 1000
    outside = np.flatnonzero(dist[200:] > 15)
    settle = (outside[-1] + 1) * DT if outside.size else 0
    lo, hi = plant.m.jnt_range.T
    qerr, verr = np.sqrt(np.mean((readings - x[:-1]) ** 2, axis=(0, 2)))
    metrics = dict(
        joint=np.sqrt(np.mean(err[:, 0] ** 2)),
        cart_mm=np.sqrt(np.mean(dist**2)),
        final_mm=dist[-1],
        est_q=qerr,
        est_v=verr,
        settle_s=min(settle, 2),
        settled=int(settle <= 2),
        success=int(dist[-1] <= 15 and abs(x[-1, 1]).max() < 0.1),
        effort=DT * np.sum(applied**2),
        abs_work=DT * np.sum(abs(applied * x[:-1, 1])),
        clipped=np.any(np.abs(torques) > LIM, 1).sum(),
        limits=np.any((x[:, 0] < lo) | (x[:, 0] > hi), 1).sum(),
        us=elapsed * 1e6 / 400,
    )
    return metrics, dict(
        t=T,
        x=x,
        ref=ref,
        xyz=xyz,
        target=target,
        u=applied,
        observed=x + noise,
        estimate=np.array(readings),
        pulse=bump,
    )


def search(m, n):
    rng = np.random.default_rng(401)
    W = np.zeros((4, 7))
    best = -np.inf
    history = []
    start = perf_counter()
    for i in range(n + 1):
        score = np.mean(
            [trial(seed, False, "ARS", m, W, training=True) for seed in range(900, 903)]
        )
        history.append(
            dict(iteration=i, validation=score, seconds=perf_counter() - start)
        )
        if score > best:
            chosen, best = W.copy(), score
        if i == n:
            break
        directions = rng.normal(size=(6, 4, 7))
        returns = np.array(
            [
                [
                    trial(
                        1000 + 6 * i + j,
                        False,
                        "ARS",
                        m,
                        W + sign * 0.08 * d,
                        training=True,
                    )
                    for sign in [1, -1]
                ]
                for j, d in enumerate(directions)
            ]
        )
        top = returns.max(1).argsort()[-3:]
        diff = returns[top, 0] - returns[top, 1]
        W += (
            0.045
            * np.einsum("i,ijk->jk", diff, directions[top])
            / (3 * max(1e-6, returns[top].std()))
        )
    return chosen, history
