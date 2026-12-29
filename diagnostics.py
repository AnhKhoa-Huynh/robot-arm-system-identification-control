"""Trajectory-level bootstrap and held-out inverse torque residuals."""

import csv, sys
from pathlib import Path
import numpy as np
from inference import blocks


def diagnostics(out):
    def records(split):
        return [
            dict(np.load(path))
            for path in sorted(out.glob(split + "_*.npz"))
            if path.stem.split("_")[-1].isdigit()
        ]

    train = records("train")
    Z = blocks(train).reshape(len(train), -1, 22)
    X = Z[:, :, :15]
    y = Z[:, :, 15]
    G = X.transpose(0, 2, 1) @ X
    r = np.einsum("nki,nk->ni", X, y)
    rng = np.random.default_rng(133)
    draw = rng.integers(len(train), size=(2000, len(train)))
    p = np.linalg.solve(G[draw].sum(1), r[draw].sum(1)[..., None])[..., 0]
    m = np.load(out / "fit.npz")
    names = ["payload"] + [f"{k}{j + 1}" for k in ["viscous", "dry"] for j in range(7)]
    with (out / "parameters.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["parameter", "estimate", "lo", "hi"])
        w.writerows(zip(names, m["p"], *np.percentile(p, [2.5, 97.5], axis=0)))
    with (out / "residuals.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["split", "seed", "model", "joint", "mean_Nm", "rmse_Nm"])
        for split in ["validation", "test", "shift"]:
            for d in records(split):
                z = blocks([d])
                e = z[:, :, 15] - z[:, :, :15] @ m["p"]
                for name in ["fit", "hybrid"]:
                    if name == "hybrid":
                        e = e - (z[:, :, 16:] * m["weights"]).sum(2)
                    for j in range(7):
                        w.writerow(
                            [
                                split,
                                d["seed"],
                                name,
                                j + 1,
                                e[:, j].mean(),
                                np.sqrt(np.mean(e[:, j] ** 2)),
                            ]
                        )


if __name__ == "__main__":
    diagnostics(Path(sys.argv[1]))
