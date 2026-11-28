from collections.abc import Iterable
from functools import reduce

import numpy as np


def sweeps(parameters, index):
    """
    Gets the parameters for the hyperparameter sweep defined by the index.

    Each hyperparameter setting has a specific index number, and this function
    will get the appropriate parameters for the argument index. In addition,
    this the indices will wrap around, so if there are a total of 10 different
    hyperparameter settings, then the indices 0 and 10 will return the same
    hyperparameter settings. This is useful for performing loops.

    For example, if you had 10 hyperparameter settings and you wanted to do
    10 runs, the you could just call this for indices in range(0, 10*10). If
    you only wanted to do runs for hyperparameter setting i, then you would
    use indices in range(i, 10, 10*10)

    Parameters
    ----------
    parameters : dict
        The dictionary of parameters, as found in the agent's json
        configuration file
    index : int
        The index of the hyperparameters configuration to return

    Returns
    -------
    dict, int
        The dictionary of hyperparameters to use for the agent and the total
        number of combinations of hyperparameters (highest possible unique
        index)
    """
    # If the algorithm is a batch algorithm, ensure the batch size if less
    # than the replay buffer size
    if "batch_size" in parameters and "replay_capacity" in parameters:
        batches = np.array(parameters["batch_size"])
        replays = np.array(parameters["replay_capacity"])
        legal_settings = []

        # Calculate the legal combinations of batch sizes and replay capacities
        for batch in batches:
            legal = np.where(replays >= batch)[0]
            legal_settings.extend(list(zip([batch] *
                                           len(legal), replays[legal])))

        # Replace the configs batch/replay combos with the legal ones
        parameters["batch/replay"] = legal_settings
        replaced_hps = ["batch_size", "replay_capacity"]
    else:
        replaced_hps = []

    # Get the hyperparameters corresponding to the argument index
    out_params = {}
    accum = 1
    for key in parameters:
        if key in replaced_hps:
            # Ignore the HPs that have been sanitized and replaced by a new
            # set of HPs
            continue

        num = len(parameters[key])
        if key == "batch/replay":
            # Batch/replay must be treated differently
            batch_replay_combo = parameters[key][(index // accum) % num]
            out_params["batch_size"] = batch_replay_combo[0]
            out_params["replay_capacity"] = batch_replay_combo[1]
            accum *= num
            continue

        if accum == 0 or num == 0:
            print(f"accum: {accum}, num: {num}")
            print(parameters)
            print(key)
            raise ValueError("hyperparameter sweep must have at least one " +
                             "configuration")
        out_params[key] = parameters[key][(index // accum) % num]
        accum *= num

    return (out_params, accum)


def total(parameters):
    """
    Similar to sweeps but only returns the total number of
    hyperparameter combinations. This number is the total number of distinct
    hyperparameter settings. If this function returns k, then there are k
    distinct hyperparameter settings, and indices 0 and k refer to the same
    distinct hyperparameter setting.

    Parameters
    ----------
    parameters : dict
        The dictionary of parameters, as found in the agent's json
        configuration file

    Returns
    -------
    int
        The number of distinct hyperparameter settings
    """
    return sweeps(parameters, 0)[1]


def _combine_two(data1, data2, config):
    """
    Combine two data dictionaries into one, with hypers renumbered to satisfy
    the configuration config

    Parameters
    ----------
    data1 : dict
        The first data dictionary
    data2 : dict
        The second data dictionary
    config : dict
        The hyperparameter configuration

    Returns
    -------
    dict
        The combined data dictionary
    """
    agent1_name = data1["experiment"]["agent"]["agent_name"].lower()
    agent2_name = data2["experiment"]["agent"]["agent_name"].lower()
    config_agent_name = config["agent_name"].lower()
    if agent1_name != agent2_name or config_agent_name != agent1_name:
        raise ValueError("all data should be generate by the same agent " +
                         f"but got agents {agent1_name}, {agent2_name}, " +
                         f"and {config_agent_name}")

    # Renumber if the configuration file does not match that with which the
    # experiment was run
    if data1["experiment"]["agent"]["parameters"] != config["parameters"]:
        data1 = renumber(data1, config["parameters"])
    if data2["experiment"]["agent"]["parameters"] != config["parameters"]:
        data2 = renumber(data2, config["parameters"])

    new_data = {}
    new_data["experiment"] = data1["experiment"]
    new_data["experiment_data"] = {}

    for hyper in data1["experiment_data"]:
        new_data["experiment_data"][hyper] = data1["experiment_data"][hyper]

    for hyper in data2["experiment_data"]:
        # Before we extend the data, ensure we do not overwrite any runs
        if hyper in new_data["experiment_data"]:
            # Get a map of run number -> random seed from the already combined
            # data
            seeds = []
            for run in new_data["experiment_data"][hyper]["runs"]:
                seeds.append(run["random_seed"])

            for run in data2["experiment_data"][hyper]["runs"]:
                seed = run["random_seed"]

                # Don't add a run if it already exists in the combined data. A
                # run exists in the combined data if its seed has been used.
                if seed in seeds:
                    continue
                else:
                    # Run does not exist in the data
                    new_data["experiment_data"][hyper]["runs"].append(run)

        else:
            new_data["experiment_data"][hyper] = \
                data2["experiment_data"][hyper]

    return new_data


def combine(config, *data):
    """
    Combines a number of data dictionaries, renumbering the hyper settings to
    satisfy config.

    Parameters
    ----------
    config : dict
        The hyperparameter configuration
    *data : iterable of dict
        The data dictionaries to combine

    Returns
    -------
    dict
        The combined data dictionary
    """
    config_agent_name = config["agent_name"].lower()
    for d in data:
        agent_name = d["experiment"]["agent"]["agent_name"].lower()
        if agent_name != config_agent_name:
            raise ValueError("all data should be generate by the same agent " +
                             f"but got agents {agent_name} and " +
                             f"{config_agent_name}")

    return reduce(lambda x, y: _combine_two(x, y, config), data)


def renumber(data, hypers):
    """
    Renumbers the hyperparameters in data to reflect the hyperparameter map
    hypers. If any hyperparameter settings exist in data that do not exist in
    hypers, then those data are discarded.

    Note that each hyperparameter listed in hypers must also be listed in data
    and vice versa, but the specific hyperparameter values need not be the
    same. For example if "decay" ∈ data[hypers], then it also must be in hypers
    and vice versa. If 0.9 ∈ data[hypers][decay], then it need *not* be in
    hypers[decay].

    This function does not mutate the input data, but rather returns a copy of
    the input data, appropriately mutated.

    Parameters
    ----------
    data : dict
        The data dictionary generated from running the experiment
    hypers : dict
        The new dictionary of hyperparameter values

    Returns
    -------
    dict
        The modified data dictionary

    Examples
    --------
    >>> data = ...
    >>> contraints = {"stepsize": 0.8}
    >>> new_hypers = hold_constant(data, constraints)[1]
    >>> new_data = renumber(data, new_hypers)
    """
    if len(hypers) == 0:
        return data

    if hypers == data["experiment"]["agent"]["parameters"]:
        return data

    # Ensure each hyperparameter is in both hypers and data; hypers need not
    # list every hyperparameter *value* that is listed in data, but it needs to
    # have the same hyperparameters. E.g. if "decay" exists in data then it
    # should also exist in hypers, but if 0.9 ∈ data[hypers][decay], this value
    # need not exist in hypers.
    # 2024.01.24: added the exception for clip_stddev
    for key in data["experiment"]["agent"]["parameters"]:
        if key not in hypers and key != "batch/replay" and key != "clip_stddev":
            raise ValueError("data and hypers should have all the same " +
                             f"hyperparameters but {key} ∈ data but ∉ hypers")

    # Ensure each hyperparameter listed in hypers is also listed in data. If it
    # isn't then it isn't clear which value of this hyperparamter the data in
    # data should map to. E.g. if "decay" = [0.1, 0.2] ∈ hypers but ∉ data,
    # which value should we set for the data in data when renumbering? 0.1 or
    # 0.2?
    for key in hypers:
        if key not in data["experiment"]["agent"]["parameters"]:
            raise ValueError("data and hypers should have all the same " +
                             f"hyperparameters but {key} ∈ hypers but ∉ data")

    new_data = {}
    new_data["experiment"] = data["experiment"]
    new_data["experiment"]["agent"]["parameters"] = hypers
    new_data["experiment_data"] = {}

    total_hypers = total(hypers)

    for i in range(total_hypers):
        setting = sweeps(hypers, i)[0]

        for j in data["experiment_data"]:
            agent_hypers = data["experiment_data"][j]["agent_hyperparams"]
            setting_in_data = True

            # For each hyperparameter value in setting, ensure that the
            # corresponding agent hyperparameter is equal. If not, ignore that
            # hyperparameter setting.
            for key in setting:
                # If the hyper setting is iterable, then check each value in
                # the iterable to ensure it is equal to the corresponding
                # value in the agent hyperparameters
                if isinstance(setting[key], Iterable):
                    if len(setting[key]) != len(agent_hypers[key]):
                        setting_in_data = False
                        break
                    for k in range(len(setting[key])):
                        if setting[key][k] != agent_hypers[key][k]:
                            setting_in_data = False
                            break

                # Non-iterable data
                elif setting[key] != agent_hypers[key]:
                    setting_in_data = False
                    break

            if setting_in_data:
                new_data["experiment_data"][i] = data["experiment_data"][j]

    return new_data
