"""
Pendulum with a sparse reward, built on the Pendulum environment of OpenAI Gym
(https://github.com/openai/gym, MIT license).
"""
import numpy as np
from gym.envs.classic_control.pendulum import PendulumEnv, angle_normalize


class SparsePendulumEnv(PendulumEnv):
    """
    Gym's Pendulum with the dynamics of Pendulum-v0 and a reward of 1 when the
    pendulum is within `tolerance` degrees of upright, and 0 otherwise.

    Parameters
    ----------
    g : float
        The gravitational acceleration
    tolerance : float
        The angle from upright, in degrees, within which the reward is 1
    sparsity_factor : float, optional
        If given, the tolerance is multiplied by this factor
    """
    def __init__(self, g=10.0, tolerance=1.0, sparsity_factor=None):
        super().__init__(g=g)
        if sparsity_factor is not None:
            tolerance = tolerance * sparsity_factor
        self.tolerance = np.radians(tolerance)

    def step(self, u):
        th, thdot = self.state

        g = self.g
        m = 1.
        l = 1.
        dt = self.dt

        u = np.clip(u, -self.max_torque, self.max_torque)[0]
        self.last_u = u  # for rendering
        reward = int(-self.tolerance < angle_normalize(th) < self.tolerance)

        # Pendulum-v0 integrates the angle before clipping the velocity
        newthdot = thdot + (-3 * g / (2 * l) * np.sin(th + np.pi) +
                            3. / (m * l ** 2) * u) * dt
        newth = th + newthdot * dt
        newthdot = np.clip(newthdot, -self.max_speed, self.max_speed)

        self.state = np.array([newth, newthdot])
        return self._get_obs(), reward, False, {}

    def _get_obs(self):
        theta, thetadot = self.state
        return np.array([np.cos(theta), np.sin(theta), thetadot])
