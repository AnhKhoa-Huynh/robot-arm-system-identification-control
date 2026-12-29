import argparse, csv, json
from pathlib import Path
from time import perf_counter
import numpy as np
from inference import estimate, acquire, fit, forecast, Predictor
from robot import NOM
from feedback import METHODS, trial, search


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(profile):
    start = perf_counter()
    n, h, c, it = json.loads(Path("configs.json").read_text())[profile]
    out = Path("runs") / profile
    out.mkdir(exist_ok=True, parents=True)

    def data(name, seed, shift=False):
        d = acquire(seed, shift)
        np.savez_compressed(out / f"{name}_{seed}.npz", **d)
        return d

    train = [data("train", k) for k in range(n)]
    m = fit(train)
    print(
        f"Design rank {m['rank']} of 15. Estimated payload {m['p'][0]:.4f} kg.",
        flush=True,
    )
    np.savez(out / "fit.npz", **m)
    pred = []
    estimates = []
    for name, offset in [("validation", 100), ("test", 400), ("shift", 400)]:
        for seed in range(offset, offset + h):
            d = data(name, seed, name == "shift")
            filtered = []
            post = None
            for y in d["y"]:
                post = estimate(post, y)
                filtered.append(post)
            for label, obs in [("raw", d["y"]), ("kalman", filtered)]:
                qe, ve = np.sqrt(np.mean((obs - d["x"]) ** 2, axis=(0, 2)))
                estimates.append(dict(split=name, seed=seed, method=label, q=qe, v=ve))
            for label, model in [
                ("prior", Predictor(NOM)),
                ("fit", Predictor(m["p"])),
                ("hybrid", Predictor(m["p"], m["weights"])),
            ]:
                for score in forecast(d, model):
                    pred.append(dict(split=name, seed=seed, model=label, **score))
    save(out / "prediction.csv", pred)
    save(out / "estimation.csv", estimates)
    tuning = [
        dict(
            pd=k,
            cost=-np.mean(
                [
                    trial(seed, False, "PD", m, pd=k, training=True)
                    for seed in range(900, 903)
                ]
            ),
        )
        for k in [(a, b) for a in [15, 20, 25, 30] for b in [10, 15, 20, 25]]
    ]
    save(out / "tuning.csv", tuning)
    pd = min(tuning, key=lambda r: r["cost"])["pd"]
    W, log = search(m, it)
    save(out / "training.csv", log)
    np.save(out / "policy.npy", W)
    rows = []
    for shift in [False, True]:
        for seed in range(5000, 5000 + c):
            for method in METHODS:
                metrics, trace = trial(seed, shift, method, m, W, pd)
                rows.append(
                    dict(
                        condition="shift" if shift else "test",
                        seed=seed,
                        method=method,
                        **metrics,
                    )
                )
                if seed == 5000:
                    np.savez_compressed(out / f"{method}_{int(shift)}.npz", **trace)
    save(out / "control.csv", rows)
    print("Experiment seconds", perf_counter() - start, flush=True)
    from figures import report

    report(out)
    from diagnostics import diagnostics

    diagnostics(out)
    print(f"Completed {profile}. {len(rows)} controller trials saved in {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "profile", choices=list(json.loads(Path("configs.json").read_text()))
    )
    run(parser.parse_args().profile)
