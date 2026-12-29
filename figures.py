"""Summarise across trajectories. Bootstrap paired differences by seed."""

import csv, sys
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def summary(out, name, n):
    with (out / (name + ".csv")).open() as f:
        r = csv.reader(f)
        fields = next(r)
        g = {}
        for row in r:
            key = tuple(row[:1] + row[2:n])
            g.setdefault(key, []).append(list(map(float, row[n:])))
    with (out / (name + "_summary.csv")).open("w") as f:
        w = csv.writer(f)
        w.writerow(
            fields[:1]
            + fields[2:n]
            + ["n"]
            + [k + s for k in fields[n:] for s in ["", "_sd"]]
        )
        for k, a in g.items():
            sd = np.std(a, 0, ddof=1) if len(a) > 1 else [""] * len(a[0])
            w.writerow([*k, len(a), *np.column_stack([np.mean(a, 0), sd]).ravel()])
    return {k: np.array(v) for k, v in g.items()}


def report(out):
    summary(out, "estimation", 3)
    c = summary(out, "control", 3)
    p = summary(out, "prediction", 4)
    with (out / "paired.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["split", "outcome", "difference", "mean", "low", "high"])
        rng = np.random.default_rng(42)
        for split in ["test", "shift"]:
            for a, b in [
                ("fit", "prior"),
                ("fit", "fit_raw"),
                ("hybrid", "fit"),
                ("LQI", "fit"),
                ("LQI", "matched"),
                ("ARS", "fit"),
            ]:
                delta = c[split, a][:, 1] - c[split, b][:, 1]
                ci = (
                    np.percentile(
                        rng.choice(delta, (5000, len(delta))).mean(1), [2.5, 97.5]
                    )
                    if len(delta) > 1
                    else ["", ""]
                )
                w.writerow([split, "cart_mm", a + " minus " + b, delta.mean(), *ci])
    blue, orange = "#146091", "#ad4915"
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#172e3e",
            "text.color": "#172e3e",
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1, 1.36]}
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.79, bottom=0.17, wspace=0.59)
    for i, (ax, names, labels, title, unit) in enumerate(
        zip(
            axes,
            [
                ["prior", "fit", "hybrid"],
                ["PD", "prior", "fit_raw", "fit", "hybrid", "matched", "LQI", "ARS"],
            ],
            [
                ["Prior", "Identified", "Hybrid"],
                [
                    "PD + gravity",
                    "Prior",
                    "Identified, raw",
                    "Identified",
                    "Hybrid",
                    "Matched gains",
                    "LQI",
                    "Residual ARS",
                ],
            ],
            ["A    Prediction at 300 ms", "B    Tracking over 4 s"],
            ["Joint RMSE (rad)", "Tool RMSE (mm)"],
        )
    ):
        for j, (split, colour, mark, label) in enumerate(
            [
                ("test", blue, "o", "Reference load"),
                ("shift", orange, "s", "Combined shift"),
            ]
        ):
            vals = [c[split, k][:, 1] if i else p[split, k, "30"][:, 0] for k in names]
            pos = np.arange(len(names)) + 0.24 * (j - 0.5)
            ax.errorbar(
                list(map(np.mean, vals)),
                pos,
                xerr=[np.std(x, ddof=1) if len(x) > 1 else 0 for x in vals],
                fmt=mark,
                color=colour,
                label=label,
                capsize=3,
                ms=6,
                lw=1.6,
            )
        ax.set_yticks(np.arange(len(names)), labels)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlim(left=0)
        ax.set_title(title, loc="left", pad=13)
        ax.set_xlabel(unit, labelpad=7)
        ax.grid(axis="x", alpha=0.25)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=9)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=2
    )
    for ext in ["svg", "png"]:
        fig.savefig(out / ("outcomes." + ext), dpi=240)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.78, bottom=0.16, wspace=0.1)
    for j, ax in enumerate(axes):
        for name, label, colour, ls in [
            ("prior", "Prior", "#69737d", "--"),
            ("fit", "Identified", orange, "-."),
            ("matched", "Matched gains", "#78579a", ":"),
            ("LQI", "LQI", blue, "-"),
        ]:
            with np.load(out / f"{name}_{j}.npz") as d:
                ax.plot(
                    d["t"],
                    np.linalg.norm(d["xyz"] - d["target"], axis=1) * 1000,
                    label=label,
                    color=colour,
                    ls=ls,
                    lw=1.85,
                )
        ax.axvspan(2.35, 2.5, color="#f4d9bf", label="Torque pulse", zorder=-2)
        ax.set_title(["A    Reference load", "B    Combined shift"][j], loc="left")
        ax.set_xlabel("Time (s)")
        ax.set_xlim(0, 4)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Tool position error (mm)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=5
    )
    for ext in ["svg", "png"]:
        fig.savefig(out / ("disturbance." + ext), dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
