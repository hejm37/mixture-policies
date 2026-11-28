# Import modules
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Independent
from agent.nonlinear.nn_utils import weights_init_
from utils.gumbel_softmax import GumbelSoftmaxCategorical, MixtureModel


# Global variables
EPSILON = 1e-6
LOG_STD_MAX = 2
LOG_STD_MIN = -5

# Class definitions
class SquashedGaussian(nn.Module):
    """
    Class SquashedGaussian implements a policy following a squashed
    Gaussian distribution in each state, parameterized by an MLP.

    The MLP architecture is implemented
    as two shared hidden layers, followed by two separate output layers:
    one to predict the mean, and the other to predict the log standard
    deviation.
    """
    def __init__(self, num_inputs, num_actions, hidden_dim, activation,
                 action_space=None, clip_stddev=1000, init=None):
        """
        Constructor

        Parameters
        ----------
        num_inputs : int
            The number of elements in the state feature vector
        num_actions : int
            The dimensionality of the action vector
        hidden_dim : int
            The number of units in each hidden layer of the network
        activation : str
            The activation function to use, one of 'relu', 'tanh'
        action_space : gym.spaces.Space, optional
            The action space of the environment, by default None. This argument
            is used to ensure that the actions are within the correct scale.
        clip_stddev : float, optional
            The value at which the standard deviation is clipped in order to
            prevent numerical overflow, by default 1000. If <= 0, then
            no clipping is done.
        init : str
            The initialization scheme to use for the weights, one of
            'xavier_uniform', 'xavier_normal', 'uniform', 'normal',
            'orthogonal', by default None. If None, leaves the default
            PyTorch initialization.
        """
        super(SquashedGaussian, self).__init__()

        self.num_actions = num_actions

        # Determine standard deviation clipping
        self.clip_stddev = clip_stddev > 0
        self.clip_std_max = np.log(clip_stddev)
        self.clip_std_min = -np.log(clip_stddev)
        if clip_stddev == -1:
            self.clip_stddev = True
            self.clip_std_max = LOG_STD_MAX
            self.clip_std_min = LOG_STD_MIN

        # Set up the layers
        self.linear1 = nn.Linear(num_inputs, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_linear = nn.Linear(hidden_dim, num_actions)
        self.log_std_linear = nn.Linear(hidden_dim, num_actions)

        # Initialize weights
        self.apply(lambda module: weights_init_(module, init, activation))

        # action rescaling
        if action_space is None:
            self.action_scale = torch.tensor(1.)
            self.action_bias = torch.tensor(0.)
        else:
            self.action_scale = torch.FloatTensor(
                (action_space.high - action_space.low) / 2.)
            self.action_bias = torch.FloatTensor(
                (action_space.high + action_space.low) / 2.)

        if activation == "relu":
            self.act = F.relu
        elif activation == "tanh":
            self.act = torch.tanh
        else:
            raise ValueError(f"unknown activation function {activation}")

    def forward(self, state):
        """
        Performs the forward pass through the network, predicting the mean
        and the log standard deviation.

        Parameters
        ----------
        state : torch.Tensor of float
             The input state to predict the policy in

        Returns
        -------
        2-tuple of torch.Tensor of float
            The mean and log standard deviation of the Gaussian policy in the
            argument state
        """
        x = self.act(self.linear1(state))
        x = self.act(self.linear2(x))

        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)

        if self.clip_stddev:
            log_std = torch.clamp(log_std, min=self.clip_std_min, max=self.clip_std_max)
        return mean, log_std

    def sample(self, state, num_samples=1):
        """
        Samples the policy for an action in the argument state

        Parameters
        ----------
        state : torch.Tensor of float
             The input state to predict the policy in

        Returns
        -------
        torch.Tensor of float
            A sampled action
        """
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = Normal(mean, std)

        if self.num_actions > 1:
            normal = Independent(normal, 1)

        x_t = normal.sample((num_samples,))
        if num_samples == 1:
            x_t = x_t.squeeze(0)
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)

        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) +
                              EPSILON).sum(axis=-1).reshape(log_prob.shape)
        if self.num_actions > 1:
            log_prob = log_prob.unsqueeze(-1)

        mean = torch.tanh(mean) * self.action_scale + self.action_bias

        return action, log_prob, mean, x_t

    def rsample(self, state, num_samples=1):
        """
        Samples the policy for an action in the argument state using
        the reparameterization trick

        Parameters
        ----------
        state : torch.Tensor of float
             The input state to predict the policy in

        Returns
        -------
        torch.Tensor of float
            A sampled action
        """
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = Normal(mean, std)

        if self.num_actions > 1:
            normal = Independent(normal, 1)

        # For re-parameterization trick (mean + std * N(0,1))
        # rsample() implements the re-parameterization trick
        x_t = normal.rsample((num_samples,))
        if num_samples == 1:
            x_t = x_t.squeeze(0)

        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias

        log_prob = normal.log_prob(x_t)

        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) +
                              EPSILON).sum(axis=-1).reshape(log_prob.shape)
        if self.num_actions > 1:
            log_prob = log_prob.unsqueeze(-1)

        mean = torch.tanh(mean) * self.action_scale + self.action_bias

        return action, log_prob, mean, x_t

    def log_prob(self, state_batch, action_batch):
        mean, log_std = self.forward(state_batch)
        std = log_std.exp()
        normal = Normal(mean, std)

        if self.num_actions > 1:
            normal = Independent(normal, 1)

        action_batch -= self.action_bias
        action_batch /= self.action_scale
        if (
            torch.max(action_batch) > 1.0 or
            torch.min(action_batch) < -1.0
        ):
            raise ValueError("cannot have action ∉ (-1, 1)")

        gaussian_actions = torch.atanh(
            torch.clamp(
                action_batch, -1.0 + EPSILON, 1.0 - EPSILON
            )
        )
        y_t = action_batch

        logprob = normal.log_prob(gaussian_actions)

        shift = torch.log(self.action_scale * (1 - y_t.pow(2)) +
                          EPSILON).sum(axis=-1).reshape(logprob.shape)
        logprob -= shift

        if self.num_actions > 1:
            logprob = logprob.unsqueeze(-1)

        return logprob

    def eval_sample(self, state):
        with torch.no_grad():
            mean, _ = self.forward(state)
            mean = torch.tanh(mean) * self.action_scale + self.action_bias
            return mean

    def to(self, device):
        """
        Moves the network to a device

        Parameters
        ----------
        device : torch.device
            The device to move the network to

        Returns
        -------
        nn.Module
            The current network, moved to a new device
        """
        self.action_scale = self.action_scale.to(device)
        self.action_bias = self.action_bias.to(device)
        return super(SquashedGaussian, self).to(device)


class SquashedGaussianMixture(nn.Module):
    """
    Class SquashedGaussianMixture implements a policy following a squashed
    Gaussian mixture distribution in each state, parameterized as an MLP.

    The MLP architecture is implemented as two shared hidden layers,
    followed by three separate output layers: one to predict the mean, one to
    predict the log standard deviation, and the remaining one to predict 
    the logit of the mixing ratio.
    """
    def __init__(self, num_inputs, num_actions, hidden_dim, activation,
                 action_space=None, init=None, clip_stddev=1000,
                 num_components=2, temperature=0.1, eps=1e-20,
                 uniform_weights=False):
        super(SquashedGaussianMixture, self).__init__()

        self.num_components = num_components
        self.num_actions = num_actions
        self.temperature = temperature
        self.eps = eps
        self.uniform_weights = uniform_weights

        # Clipping strategy for numerical stability
        self.clip_stddev = clip_stddev > 0
        self.clip_std_max = np.log(clip_stddev)
        self.clip_std_min = -np.log(clip_stddev)
        if clip_stddev == -1:
            self.clip_stddev = True
            self.clip_std_max = LOG_STD_MAX
            self.clip_std_min = LOG_STD_MIN

        # Set up the layers
        self.linear1 = nn.Linear(num_inputs, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_linear = nn.Linear(hidden_dim, num_actions * num_components)
        self.log_std_linear = nn.Linear(hidden_dim, num_actions * num_components)
        if self.uniform_weights:
            pass
        else:
            self.mixing_linear = nn.Linear(hidden_dim, num_components)

        # Initialize weights
        self.apply(lambda module: weights_init_(module, init, activation))

        # Action rescaling
        if action_space is None:
            self.action_scale = torch.tensor(1.)
            self.action_bias = torch.tensor(0.)
        else:
            self.action_scale = torch.FloatTensor(
                (action_space.high - action_space.low) / 2.)
            self.action_bias = torch.FloatTensor(
                (action_space.high + action_space.low) / 2.)

        if activation == "relu":
            self.act = F.relu
        elif activation == "tanh":
            self.act = torch.tanh
        else:
            raise ValueError(f"unknown activation function {activation}")

    def forward(self, state, logit=False):
        x = self.act(self.linear1(state))
        x = self.act(self.linear2(x))
        
        mean = self.mean_linear(x)
        mean = mean.reshape(-1, self.num_components, self.num_actions)
        log_std = self.log_std_linear(x)
        log_std = log_std.reshape(-1, self.num_components, self.num_actions)
        if self.uniform_weights:
            mixing = torch.ones((mean.shape[0], self.num_components), device=mean.device) / self.num_components
        else:
            mixing = self.mixing_linear(x).reshape(-1, self.num_components)
        if not logit:
            mixing = torch.softmax(mixing, dim=-1)

        # Works better with std dev clipping to ±1000
        if self.clip_stddev:
            log_std = torch.clamp(log_std, min=self.clip_std_min, max=self.clip_std_max)

        return mean, log_std, mixing

    def halfrp_sample(self, state, num_samples=1):
        mean, log_std, mixing = self.forward(state)
        std = log_std.exp()

        # create a Gaussian mixture distribution
        mix = torch.distributions.Categorical(mixing)
        comp = Independent(Normal(mean, std), 1)
        gmm = MixtureModel(mix, comp)

        x_t, comp_idx = gmm.mix_sample((num_samples,))

        if num_samples == 1:
            x_t = x_t.squeeze(0)
            comp_idx = comp_idx.squeeze(0)
        y_t = torch.tanh(x_t)
        action = self.action_scale * y_t + self.action_bias

        log_prob = gmm.log_prob(x_t)
        shift = torch.log(self.action_scale * (1 - y_t.pow(2)) +
                          EPSILON).sum(axis=-1).reshape(log_prob.shape)
        log_prob = log_prob - shift
        log_prob = log_prob.unsqueeze(-1)

        log_prob_mix = mix.log_prob(comp_idx)

        return action, log_prob, log_prob_mix

    def mrp_sample(self, state, num_samples=1):
        mean, log_std, mixing = self.forward(state)
        std = log_std.exp()

        # create multiple Gaussian distributions
        mix = torch.distributions.Categorical(mixing)  # (batch, num_components)
        comp = Independent(Normal(mean, std), 1)
        gmm = torch.distributions.MixtureSameFamily(mix, comp)

        # use rsample() to sample from each component
        xs_t = comp.rsample((num_samples,))  # (num_samples, batch, num_components, num_actions)  
        xs_t = xs_t.transpose(1, 2)  # (num_samples, num_components, batch, num_actions)
        xs_t = xs_t.reshape(num_samples * self.num_components, -1, self.num_actions)  # -1: batch

        ys_t = torch.tanh(xs_t)
        actions = self.action_scale * ys_t + self.action_bias

        log_probs = gmm.log_prob(xs_t)  # (num_samples * num_components, batch)
        shift = torch.log(self.action_scale * (1 - ys_t.pow(2)) +
                          EPSILON).sum(axis=-1).reshape(log_probs.shape)
        log_probs = log_probs - shift
        log_probs = log_probs.unsqueeze(-1)  # (num_samples * num_components, batch, 1)

        return actions, log_probs, mixing.transpose(0, 1).unsqueeze(-1)


    def rsample(self, state, num_samples=1):
        mean, log_std, mixing = self.forward(state, logit=True)
        std = log_std.exp()

        # create a Gaussian mixture distribution
        mix = GumbelSoftmaxCategorical(logits=mixing,
                                       temperature=self.temperature,
                                       eps=self.eps)
        comp = Independent(Normal(mean, std), 1)
        gmm = MixtureModel(mix, comp)

        x_t = gmm.rsample((num_samples,))
        if num_samples == 1:
            x_t = x_t.squeeze(0)
        y_t = torch.tanh(x_t)
        action = self.action_scale * y_t + self.action_bias

        log_prob = gmm.log_prob(x_t)
        shift = torch.log(self.action_scale * (1 - y_t.pow(2)) +
                          EPSILON).sum(axis=-1).reshape(log_prob.shape)
        log_prob = log_prob - shift
        log_prob = log_prob.unsqueeze(-1)

        # CAUTION: to reduce computation, return the sampled action instead
        return action, log_prob, action

    def sample(self, state, num_samples=1):
        mean, log_std, mixing = self.forward(state)
        std = log_std.exp()

        # create a Gaussian mixture distribution
        mix = torch.distributions.Categorical(mixing)
        comp = Independent(Normal(mean, std), 1)
        gmm = torch.distributions.MixtureSameFamily(mix, comp)

        # sample from the distribution, non-differentiable
        x_t = gmm.sample((num_samples,))  # (num_samples, batch, num_actions)
        if num_samples == 1:
            x_t = x_t.squeeze(0)
        y_t = torch.tanh(x_t)
        action = self.action_scale * y_t + self.action_bias

        log_prob = gmm.log_prob(x_t)
        shift = torch.log(self.action_scale * (1 - y_t.pow(2)) +
                          EPSILON).sum(axis=-1).reshape(log_prob.shape)
        log_prob = log_prob - shift
        log_prob = log_prob.unsqueeze(-1)

        return action, log_prob, action

    def log_prob(self, states, actions):
        mean, log_std, mixing = self.forward(states)
        std = log_std.exp()

        # create a Gaussian mixture distribution
        mix = torch.distributions.Categorical(mixing)
        comp = Normal(mean, std)
        if self.num_actions > 1:
            comp = Independent(comp, 1)
        gmm = torch.distributions.MixtureSameFamily(mix, comp)

        actions -= self.action_bias
        actions /= self.action_scale
        if (
            torch.max(actions) > 1.0 or
            torch.min(actions) < -1.0
        ):
            raise ValueError("cannot have action ∉ (-1, 1)")

        gaussian_actions = torch.atanh(
            torch.clamp(actions, -1.0 + EPSILON, 1.0 - EPSILON)
        )
        y_t = actions

        # calculate the log probability of the actions
        log_prob = gmm.log_prob(gaussian_actions)
        shift = torch.log(self.action_scale * (1 - y_t.pow(2)) + 
                          EPSILON).sum(axis=-1).reshape(log_prob.shape)
        log_prob = log_prob - shift

        return log_prob

    def eval_sample(self, state):
        with torch.no_grad():
            mean, _, mixing = self.forward(state)
            mix = torch.distributions.Categorical(mixing)
            sampled_index = mix.sample((1,)).squeeze(1)
            x_t = mean[:, sampled_index, :].squeeze(1)
            y_t = torch.tanh(x_t)
            action = self.action_scale * y_t + self.action_bias
            return action

    def to(self, device):
        self.action_scale = self.action_scale.to(device)
        self.action_bias = self.action_bias.to(device)
        return super(SquashedGaussianMixture, self).to(device)
