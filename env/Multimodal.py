import gym
import numpy as np
import torch
import math


class Multimodal(gym.Env):
    def __init__(self, seed, data_path=None):
        self._random = np.random.default_rng(seed)

        if data_path is None:
            data_path = './env/assets/multimodal.npy'
        self.load_data(data_path, seed)

        self._state_dim = 1
        self._state_range = np.array([0.])
        self._state_min = np.array([0.])
        self._state_max = np.array([1.])
        self._state = np.array([1.])

        self._observation_space = gym.spaces.Box(self._state_min,
                                                 self._state_max)

        self._action_dim = 1
        self._action_min = np.array([self._action_space[0]])
        self._action_max = np.array([self._action_space[1]])
        self._action_space = gym.spaces.Box(self._action_min, self._action_max)

    def load_data(self, data_path, seed):
        _data = np.load(data_path, allow_pickle=True).item()
        self._means = _data['means']
        self._stds = _data['stds']
        self._coef = _data['coef']
        self._num_components = _data['num_components']
        self._action_space = _data['action_space']

        num_reward_functions = _data.get('num_reward_functions', 1)
        if num_reward_functions > 1:
            self._means = self._means[seed % num_reward_functions]
            self._stds = self._stds[seed % num_reward_functions]

    def seed(self, seed):
        self._random = np.random.default_rng(seed)

    @property
    def action_space(self):
        return self._action_space

    @property
    def observation_space(self):
        return self._observation_space

    def step(self, action):
        self._state = self._state + action  # Terminal state
        return self._state, self.reward(action), True, {}

    def reward(self, action):
        means = self._means
        stds = self._stds
        coef = self._coef
        num_components = self._num_components
        pi = math.pi

        # use the appropriate library for the action
        if isinstance(action, torch.Tensor):
            means = torch.tensor(means)
            stds = torch.tensor(stds)
            pi = torch.tensor(pi)
            lib = torch
            rewards = torch.zeros(*action.shape, num_components)
        else:
            lib = np
            rewards = np.zeros(num_components)

        # calculate the reward for the action
        rewards = coef * lib.exp(-0.5 * ((action - means) / stds)**2) / \
            (stds * lib.sqrt(2 * pi))

        if isinstance(action, torch.Tensor):
            rewards = lib.mean(rewards, axis=1, keepdim=True)
        else:
            rewards = lib.mean(rewards)

        return rewards

    def reset(self):
        self._state = np.array([1.])
        return self._state

    def close(self):
        pass
