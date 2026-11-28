# Import modules
import torch
import torch.nn as nn
import numpy as np


# Function definitions
def weights_init_(layer, init="kaiming", activation="relu"):
    """
    Initializes the weights for a fully connected layer of a neural network.

    Parameters
    ----------
    layer : torch.nn.Module
        The layer to initialize
    init : str
        The type of initialization to use, one of 'xavier_uniform',
        'xavier_normal', 'uniform', 'normal', 'orthogonal', 'kaiming_uniform',
        'default', by default 'kaiming_uniform'.
    activation : str
        The activation function in use, used to calculate the optimal gain
        value.

    """
    if "weight" in dir(layer):
        gain = torch.nn.init.calculate_gain(activation)

        if init == "xavier_uniform":
            torch.nn.init.xavier_uniform_(layer.weight, gain=gain)
        elif init == "xavier_normal":
            torch.nn.init.xavier_normal_(layer.weight, gain=gain)
        elif init == "uniform":
            torch.nn.init.uniform_(layer.weight) / layer.in_features
        elif init == "normal":
            torch.nn.init.normal_(layer.weight) / layer.in_features
        elif init == "orthogonal":
            torch.nn.init.orthogonal_(layer.weight)
        elif init == "zeros":
            torch.nn.init.zeros_(layer.weight)
        elif init == "kaiming_uniform" or init == "default" or init is None:
            # PyTorch default
            return
        else:
            raise NotImplementedError(f"init {init} not implemented yet")

    if "bias" in dir(layer):
        torch.nn.init.constant_(layer.bias, 0)


def soft_update(target, source, tau):
    """
    Updates the parameters of the target network towards the parameters of
    the source network by a weight average depending on tau. The new
    parameters for the target network are:

        ((1 - τ) * target_parameters) + (τ * source_parameters)

    Parameters
    ----------
    target : torch.nn.Module
        The target network
    source : torch.nn.Module
        The source network
    tau : float
        The weighting for the weighted average
    """
    with torch.no_grad():
        for target_param, param in zip(target.parameters(),
                                       source.parameters()):
            # Use in-place operations mul_ and add_ to avoid
            # copying tensor data
            target_param.data.mul_(1.0 - tau)
            target_param.data.add_(tau * param.data)


def hard_update(target, source):
    """
    Sets the parameters of the target network to the parameters of the
    source network. Equivalent to soft_update(target,  source, 1)

    Parameters
    ----------
    target : torch.nn.Module
        The target network
    source : torch.nn.Module
        The source network
    """
    with torch.no_grad():
        for target_param, param in zip(target.parameters(),
                                       source.parameters()):
            target_param.data.copy_(param.data)
