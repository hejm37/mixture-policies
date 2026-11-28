#!/usr/bin/env python3
"""
Plots the sensitivity to one swept hyperparameter: for each of its values, the
performance of the best setting of the other hyperparameters.

Example:
    python plot_sensitivity.py \
        results/ShapedPendulum_SAC_SquashedGaussian_True/data.pkl \
        results/ShapedPendulum_SAC_SquashedGaussianMixture_mrp/data.pkl \
        --labels SG-RP,SGM-MRP --hyper alpha
"""
import os

import click
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from utils import plotting  # noqa: E402


@click.command(help="Plot the sensitivity to a swept hyperparameter for " +
               "each combined data file")
@click.argument("data_files", nargs=-1, required=True)
@click.option("--hyper", default="alpha", show_default=True,
              help="The swept hyperparameter on the x axis")
@click.option("--labels", default=None, help="Comma-separated legend labels")
@click.option("--last-fraction", default=1.0, show_default=True,
              help="Measure performance by the average return over this " +
              "last fraction of training episodes")
@click.option("--out", default=None,
              help="Output file [default: plots/sensitivity_{hyper}.png]")
def main(data_files, hyper, labels, last_fraction, out):
    labels = labels.split(",") if labels else list(data_files)
    out = out or f"plots/sensitivity_{hyper}.png"
    fig, ax = plt.subplots(figsize=(5, 3.5))

    for path, label in zip(data_files, labels):
        data = plotting.load(path)
        swept = plotting.swept(data)
        if hyper not in swept:
            raise click.UsageError(
                f"{hyper} is not swept in {path}; choose from {list(swept)}")
        values = sorted(swept[hyper])

        means, lows, highs = [], [], []
        for value in values:
            best = plotting.best_setting(data, last_fraction, {hyper: value})
            setting = data["experiment_data"][best]
            perf = np.array([plotting.mean_return(run, last_fraction)
                             for run in setting["runs"]])
            low, high = plotting.bootstrap_ci(perf)
            means.append(perf.mean())
            lows.append(low)
            highs.append(high)
            print(f"{label}: {hyper}={value}, setting {best},",
                  {key: setting["agent_hyperparams"][key]
                   for key in swept if key != hyper},
                  f"-> {perf.mean():.3f}")

        means = np.array(means)
        ax.errorbar(values, means, marker="o", capsize=3, label=label,
                    yerr=[means - np.array(lows), np.array(highs) - means])

    if min(values) > 0:
        ax.set_xscale("log")
    ax.set_xlabel(hyper)
    ax.set_ylabel("Average return")
    ax.legend()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print("Saved to", out)


if __name__ == "__main__":
    main()
