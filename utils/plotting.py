"""Helpers for the example plotting scripts."""
import pickle

import numpy as np


def load(path):
    """Loads a combined data file written by simple_combine.py."""
    with open(path, "rb") as infile:
        return pickle.load(infile)


def _cumulative_return(run):
    """
    Returns the breakpoints of the piecewise-linear function F, where F(t) is
    the sum over the first t training steps of the return of the episode each
    step belongs to. Steps after the last finished episode use its return.
    """
    returns = np.asarray(run["train_episode_rewards"], dtype=float)
    steps = np.asarray(run["train_episode_steps"], dtype=float)
    total = float(run["total_timesteps"])

    ends = np.concatenate([[0.0], np.cumsum(steps)])
    values = np.concatenate([[0.0], np.cumsum(returns * steps)])
    if ends[-1] < total:
        values = np.append(values, values[-1] + returns[-1] * (total - ends[-1]))
        ends = np.append(ends, total)
    return ends, values


def mean_return(run, last_fraction=1.0):
    """
    Average return of a run over the last `last_fraction` of its training
    episodes.
    """
    returns = np.asarray(run["train_episode_rewards"], dtype=float)
    start = min(int(len(returns) * (1 - last_fraction)), len(returns) - 1)
    return returns[start:].mean()


def learning_curve(run, num_points=100):
    """
    Returns the training steps and the average return of a run in each of
    `num_points` equal bins of training steps.
    """
    ends, values = _cumulative_return(run)
    edges = np.linspace(0, float(run["total_timesteps"]), num_points + 1)
    cumulative = np.interp(edges, ends, values)
    return edges[1:], np.diff(cumulative) / np.diff(edges)


def best_setting(data, last_fraction=1.0, where=None):
    """
    Returns the index of the hyperparameter setting with the highest
    `mean_return` averaged over runs. `where` maps hyperparameter names to
    values and restricts the search to settings that match.
    """
    best, best_perf = None, -np.inf
    for index, setting in data["experiment_data"].items():
        hypers = setting["agent_hyperparams"]
        if where and any(hypers[key] != value for key, value in where.items()):
            continue
        perf = np.mean([mean_return(run, last_fraction)
                        for run in setting["runs"]])
        if perf > best_perf:
            best, best_perf = index, perf
    if best is None:
        raise ValueError(f"no setting matches {where}")
    return best


def bootstrap_ci(values, level=0.95, num_resamples=1000, seed=0):
    """
    Percentile bootstrap confidence interval of the mean over the first axis
    (runs). Returns the lower and upper ends.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    num_runs = values.shape[0]
    means = np.stack([
        values[rng.integers(num_runs, size=num_runs)].mean(axis=0)
        for _ in range(num_resamples)
    ])
    tail = 100 * (1 - level) / 2
    return np.percentile(means, tail, axis=0), \
        np.percentile(means, 100 - tail, axis=0)


def swept(data):
    """Returns the hyperparameters with more than one value in the config."""
    parameters = data["experiment"]["agent"]["parameters"]
    return {key: values for key, values in parameters.items()
            if len(values) > 1 and key != "batch/replay"}
