#!/usr/bin/env python3
"""
Plots the learning curve of the best hyperparameter setting in each data file.

Example:
    python plot_learning_curve.py \
        results/ShapedPendulum_SAC_SquashedGaussian_True/data.pkl \
        results/ShapedPendulum_SAC_SquashedGaussianMixture_mrp/data.pkl \
        --labels SG-RP,SGM-MRP
"""
import os

import click
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from utils import plotting  # noqa: E402


@click.command(help="Plot the learning curve of the best setting in each " +
               "combined data file")
@click.argument("data_files", nargs=-1, required=True)
@click.option("--labels", default=None, help="Comma-separated legend labels")
@click.option("--last-fraction", default=1.0, show_default=True,
              help="Select the best setting by the average return over this " +
              "last fraction of training episodes")
@click.option("--points", default=100, show_default=True,
              help="Number of bins of training steps along the x axis")
@click.option("--out", default="plots/learning_curve.png", show_default=True)
def main(data_files, labels, last_fraction, points, out):
    labels = labels.split(",") if labels else list(data_files)
    fig, ax = plt.subplots(figsize=(5, 3.5))

    for path, label in zip(data_files, labels):
        data = plotting.load(path)
        best = plotting.best_setting(data, last_fraction)
        setting = data["experiment_data"][best]
        print(f"{label}: setting {best}, {len(setting['runs'])} runs,",
              {key: setting["agent_hyperparams"][key]
               for key in plotting.swept(data)})

        curves = [plotting.learning_curve(run, points)
                  for run in setting["runs"]]
        steps = curves[0][0]
        returns = np.stack([curve[1] for curve in curves])
        low, high = plotting.bootstrap_ci(returns)

        line, = ax.plot(steps, returns.mean(axis=0), label=label)
        ax.fill_between(steps, low, high, alpha=0.2, color=line.get_color())

    ax.set_xlabel("Training steps")
    ax.set_ylabel("Average return")
    ax.legend()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print("Saved to", out)


if __name__ == "__main__":
    main()
