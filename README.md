# Mixture Policies in Entropy-Regularized Actor-Critic

[![Paper](https://img.shields.io/badge/TMLR-2026-blue.svg)](https://openreview.net/forum?id=sFXsQRd8v9)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.9](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/)

Reference implementation of Soft Actor-Critic (SAC) with squashed Gaussian mixture policies and the marginalized reparameterization (MRP) estimator. See [*Revisiting Mixture Policies in Entropy-Regularized Actor-Critic*](https://openreview.net/forum?id=sFXsQRd8v9), published in TMLR (2026).

Mixture policies are more flexible than Gaussian policies, but they lack a low-variance reparameterization trick. MRP reparameterizes every mixture component and takes the expectation over the mixing weights exactly. In the paper's experiments, SAC with MRP mixture policies:

- matches, and sometimes surpasses, Gaussian policies on Gym MuJoCo, DeepMind Control, MetaWorld and MyoSuite, without retuning the Gaussian-tuned hyperparameters;
- clearly outperforms Gaussian policies on classic control tasks with unshaped rewards, where exploration is critical;
- is the most reliable of the gradient estimators compared for mixture policies.

<p align="center">
  <img src="assets/classic_control_unshaped.png" alt="Learning curves of SG-RP and SGM-MRP on Pendulum, Acrobot and MountainCar with unshaped rewards" width="85%">
</p>
<p align="center">
  <em>Classic control with unshaped rewards (Figure 5 in the paper): a Gaussian policy (SG-RP) vs. the MRP mixture policy (SGM-MRP), averaged over 200 runs.</em>
</p>

## Implemented Algorithms

All methods are Soft Actor-Critic ([`agent/nonlinear/SAC.py`](agent/nonlinear/SAC.py)) with a different policy ([`agent/nonlinear/policy/MLP.py`](agent/nonlinear/policy/MLP.py)) or gradient estimator, selected in the agent config. `{method}` is the name used in the config files:

| `{method}` | Paper name | Policy | `reparam_baseline` |
|---|---|---|---|
| `sg_rp` | SG-RP | squashed Gaussian | `[true, 0]` |
| `sg_rp5` | SG-RP(5) | squashed Gaussian, 5 action samples | `[true, 0]` |
| `usgm_rp` | USGM-RP | mixture with fixed uniform weights | `["halfrp", 0]` |
| `sgm_halfrp` | SGM-HalfRP | mixture | `["halfrp", 0]` |
| `sgm_gumbelrp` | SGM-GumbelRP | mixture | `[true, 0]` |
| `sgm_mrp` | SGM-MRP | mixture | `["mrp", 0]` |
| `sgm_lr` | SGM-LR (Appendix F.1 only) | mixture | `[false, 30]` |

## Getting Started

### Prerequisites

- Python 3.9
- `pip`
- [MuJoCo 2.1 binaries](https://github.com/openai/mujoco-py#install-mujoco) in `~/.mujoco/mujoco210`, with that folder's `bin` on `LD_LIBRARY_PATH` (only for the Gym MuJoCo and MetaWorld tasks)

### Installation

`gym==0.21.0` does not install with recent versions of pip and setuptools, so pin them first:

```bash
pip install "pip<24.1" "setuptools==65.5.0" "wheel==0.38.4"
pip install -r requirements.txt
```

MetaWorld and MyoSuite are optional and install into the same environment:

```bash
pip install git+https://github.com/Farama-Foundation/Metaworld.git@04be337a12305e393c0caf0cbf5ec7755c7c8feb
pip install --no-deps myosuite==2.0.2
pip install termcolor flatten-dict h5py sk-video pink-noise-rl
```

MyoSuite is installed without its dependencies because it pins `gym==0.13`; it runs with the `gym==0.21.0` used here.

### Run Experiments

[`main.py`](main.py) runs one agent on one environment for one hyperparameter setting and one seed, both selected by `--index`. Results are saved under `results/`.

Example (SGM-MRP on ShapedPendulum):

```bash
python main.py --agent-json config/agent/classic_control/SAC_classic_sgm_mrp_best_shaped_pendulum.json --env-json config/environment/ShapedPendulum.json --index 0
```

See `python main.py --help` for all options.

<details>
<summary><b>How <code>--index</code> maps to hyperparameter settings and seeds</b></summary>

Each parameter in an agent config is a list of values, and the settings are the
product of these lists. For example,
```json
{
    "agent_name": "SAC",
    "parameters":
    {
        "alpha": [0.001, 0.01, 0.1, 1.0],
        "critic_lr": [0.01, 0.001, 0.0001],
        "actor_lr_scale": [0.1, 1.0, 10.0],
        "batch_size": [32]
    }
}
```
has `4 x 3 x 3 x 1 = 36` settings. Settings are indexed with the first
parameter in the file varying fastest, so index `1` is `alpha = 0.01`,
`critic_lr = 0.01`, `actor_lr_scale = 0.1`.

`--index` is taken modulo the number of settings, and the quotient is the run
number, which sets the seed. With 36 settings, indices `1, 37, 73, ...` are
runs `0, 1, 2, ...` of setting `1`. The same index always gives the same
setting and seed.

</details>

## Reproducing the Paper

Each run is one call to `main.py` with one `--index`. The table lists the configs behind the learning curves in the paper and the indices to run for each. Agent configs are in [`config/agent/`](config/agent), environment configs in [`config/environment/`](config/environment), and `{method}` is a name from the [table above](#implemented-algorithms).

| Experiment | Agent config | Environment config | Indices |
|---|---|---|---|
| Synthetic multimodal bandits | `bandit/SAC_bandit_{method}_sweep.json` | `MultimodalBandit.json` | `0`–`15999` (16 settings × 1000 runs) |
| Classic control, sweep | `classic_control/SAC_classic_{method}_sweep.json` | `ShapedPendulum.json`, `ShapedAcrobot.json`, `ShapedMountainCar.json`, `Pendulum.json`, `Acrobot.json`, `MountainCar.json` | `0`–`799` (80 settings × 10 runs) |
| Classic control, tuned setting | `classic_control/SAC_classic_{method}_best_{env}.json` | same as above | `0`–`29` (shaped rewards), `0`–`199` (unshaped rewards) |
| Continuous control benchmarks | `benchmark/SAC_benchmark_{method}.json` | `Hopper.json`, `Walker2d.json`, `HalfCheetah.json`, `Ant.json`, `Swimmer.json`, `Humanoid.json`, `HumanoidStandUp.json`, `DMSuite-*.json`, `MW-*.json`, `MyoSuite-*.json` | `0`–`9` |
| MRP vs. LR (Appendix F.1) | `benchmark/SAC_benchmark_sgm_lr.json`, `benchmark/SAC_benchmark_sgm_mrp.json` | the seven Gym MuJoCo configs | `0`–`29` |

For example, to run the sweep of SGM-MRP on Acrobot:

```bash
for index in $(seq 0 799); do
    python main.py --agent-json config/agent/classic_control/SAC_classic_sgm_mrp_sweep.json --env-json config/environment/Acrobot.json --index $index
done
```

Notes:

- **Bandits.** The bandit instance is chosen by the run number (the seed modulo 100), so 1000 runs per setting are 10 runs on each of the 100 bandits.
- **Classic control.** `{env}` in a tuned config name is the environment name in snake case (`shaped_pendulum`, ..., `mountaincar`).
- **Benchmarks.** One setting is used for all tasks. For MetaWorld and MyoSuite, the success rate is saved as `train_episode_success`.
- **Appendix F.1.** SGM-LR is the likelihood-ratio estimator with a baseline averaged over the action values of 30 sampled actions (the second entry of `reparam_baseline`).

### Corrections to the Paper

The published paper has three small errors in its description of the experiments
(Appendix E.1). The configs and code here are what produced the results.

1. **Critic step size in classic control.** The paper lists the initial critic
   step sizes as `10^x` for `x ∈ {-5, -4, -3, -2}`. The sweep also included
   `10^-1`, as in `SAC_classic_{method}_sweep.json`.
2. **Number of Gaussians in the bandits.** The paper says each reward function
   sums 30 Gaussian density functions. It sums 10 
   (see `misc/generate_multimodal.py` and `env/assets/multimodal.npy`).
3. **Network initialization.** The paper says networks use the default PyTorch
   initialization. All networks use Xavier-uniform weights (`"weight_init": ["xavier_uniform"]`).

## Saved Data

Each call to `main.py` saves one pickle file under `results/`, holding the configs and, for each run, the return and length of every training episode.

<details>
<summary><b>Structure of the saved dictionary</b></summary>

```
data
├── "experiment"
│     ├── "environment": the environment config
│     └── "agent": the agent config
└── "experiment_data": setting index -> 
      ├── "agent_hyperparams": the hyperparameters of this setting
      └── "runs": list of runs, each a dictionary with
            ├── "run_number", "random_seed"
            ├── "total_timesteps"
            ├── "train_episode_rewards": return of each training episode
            ├── "train_episode_steps": length of each training episode
            ├── "train_episode_success": success of each training episode
            │     (MetaWorld and MyoSuite)
            ├── "total_train_episodes", "train_time"
            └── "eval_episode_rewards", "eval_episode_steps",
                "timesteps_at_eval", "eval_time": offline evaluation (the
                paper reports training returns)
```

</details>

## Plotting

First combine the per-run files of each results folder into a single
`data.pkl`:
```bash
python simple_combine.py results/ShapedPendulum_SAC_SquashedGaussian_True
python simple_combine.py results/ShapedPendulum_SAC_SquashedGaussianMixture_mrp
```

`plot_learning_curve.py` plots the learning curve of the best hyperparameter
setting in each data file, with 95% bootstrap confidence intervals over runs:
```bash
python plot_learning_curve.py results/ShapedPendulum_SAC_SquashedGaussian_True/data.pkl results/ShapedPendulum_SAC_SquashedGaussianMixture_mrp/data.pkl --labels SG-RP,SGM-MRP
```

`plot_sensitivity.py` plots the sensitivity to one swept hyperparameter: for
each of its values, the performance of the best setting of the other
hyperparameters:
```bash
python plot_sensitivity.py results/ShapedPendulum_SAC_SquashedGaussian_True/data.pkl results/ShapedPendulum_SAC_SquashedGaussianMixture_mrp/data.pkl --labels SG-RP,SGM-MRP --hyper alpha
```

Both save to `plots/` and print the settings they select. The best setting is
the one with the highest training return averaged over episodes and runs. For
the bandits, the paper selects on the last 10% of training instead
(`--last-fraction 0.1`). These scripts are examples and not the ones that made
the paper's figures.

## Repository Structure

- [`main.py`](main.py), [`experiment.py`](experiment.py), [`environment.py`](environment.py): experiment runner
- [`agent/`](agent): SAC, policies and value functions
- [`env/`](env): bandit and classic control environments, and wrappers for the benchmarks
- [`config/`](config): agent and environment configs
- [`simple_combine.py`](simple_combine.py), [`plot_learning_curve.py`](plot_learning_curve.py), [`plot_sensitivity.py`](plot_sensitivity.py): combining and plotting results
- [`LICENSE`](LICENSE): license terms

## Citation

If you use this codebase, please cite:

```bibtex
@article{he2026revisiting,
    title   = {Revisiting Mixture Policies in Entropy-Regularized Actor-Critic},
    author  = {Jiamin He and Samuel Neumann and Jincheng Mei and Adam White and Martha White},
    journal = {Transactions on Machine Learning Research},
    year    = {2026},
    url     = {https://openreview.net/forum?id=sFXsQRd8v9}
}
```

## License

This project is licensed under the terms in [`LICENSE`](LICENSE). The classic control environments are adapted from [OpenAI Gym](https://github.com/openai/gym) (MIT), and the Gumbel-softmax sampler in [`utils/gumbel_softmax.py`](utils/gumbel_softmax.py) from [this gist](https://gist.github.com/yzh119/fd2146d2aeb329d067568a493b20172f).
