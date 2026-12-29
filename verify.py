"""Compare simulation outputs, excluding wall-clock measurements."""

import argparse, csv, json
from pathlib import Path
import numpy as np


def compare(profile):
    out = Path("runs") / profile
    n, h, c, it = json.loads(Path("configs.json").read_text())[profile]
    ref = Path("example")
    expected = {
        "control": 16 * c,
        "prediction": 18 * h,
        "estimation": 6 * h,
        "training": it + 1,
        "residuals": 42 * h,
        "parameters": 15,
        "tuning": 16,
    }
    for name, size in expected.items():
        with (out / (name + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != size:
            raise ValueError(name)
    for name in ["outcomes.png", "disturbance.png", "policy.npy", "fit.npz"]:
        if not (out / name).stat().st_size:
            raise ValueError(name)
    with np.load(out / "fit.npz") as model:
        if model["rank"] != 15:
            raise ValueError("rank")
    print(
        f"{profile} verified. {16 * c} controller trials and {18 * h} prediction scores."
    )
    if profile != "study":
        return
    errors = []

    def check(x, y):
        np.testing.assert_allclose(x, y, atol=1e-8, rtol=1e-7, equal_nan=False)
        errors.append(
            float(np.max(abs(np.asarray(x, dtype=float) - np.asarray(y, dtype=float))))
        )

    for file in sorted(ref.glob("*.npz")):
        with np.load(file) as a, np.load(out / file.name) as b:
            if set(a.files) != set(b.files):
                raise ValueError(file)
            for k in a.files:
                check(a[k], b[k])
    check(np.load(ref / "policy.npy"), np.load(out / "policy.npy"))
    for file in sorted(ref.glob("*.csv")):
        with file.open() as a, (out / file.name).open() as b:
            for old, new in zip(csv.DictReader(a), csv.DictReader(b), strict=True):
                if old.keys() != new.keys():
                    raise ValueError(file)
                for key in old:
                    if key in ["seconds", "us", "us_sd"]:
                        continue
                    try:
                        x, y = float(old[key]), float(new[key])
                    except ValueError:
                        if old[key] != new[key]:
                            raise ValueError((file, key))
                    else:
                        check(x, y)
    print(
        f"Checked {len(errors)} numeric fields or arrays. Maximum absolute difference {max(errors):.3g}. Timing excluded."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["smoke", "study", "full", "extended"])
    compare(parser.parse_args().profile)
