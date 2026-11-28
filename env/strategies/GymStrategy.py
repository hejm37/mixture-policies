import gym
from gym.spaces import Discrete
from env.ActionSpace import ActionSpace
from env.ObservationSpace import ObservationSpace
from env.Acrobot import AcrobotEnv
from env.Multimodal import Multimodal
from env.SparsePendulumEnv import SparsePendulumEnv
from env.DenseMountainCar import DenseContinuousMountainCarEnv
from env.DenseAcrobot import DenseAcrobotEnv
from env.MyoSuiteEnvs import MYOSUITE_TASKS


# Classic control tasks that are unmodified Gym environments
GYM_IDS = {
    "ShapedPendulum": "Pendulum-v1",
    "MountainCar": "MountainCarContinuous-v0",
}


class GymStrategy:
    """
    Class GymStrategy implements the functionality of class Environment using 
    OpenAI Gym environments.
    """
    def action_space(self, context):
        """
        Gets the action space of the Gym environment

        Returns
        -------
        GymActionSpace
            The action space
        """
        action_space = context.env.action_space
        
        if isinstance(action_space, Discrete):
            return action_space

        return GymActionSpace(
            action_space.shape,
            action_space.dtype,
            action_space.low,
            action_space.high,
            context.env.action_space.sample
        )

    def observation_space(self, context):
        """
        Gets the observation space of the Gym environment

        Returns
        -------
        GymObservationSpace
            The observation space
        """
        obs_space = context.env.observation_space
        return GymObservationSpace(
            obs_space.shape,
            obs_space.dtype,
            obs_space.low,
            obs_space.high
        )

    def override_builtin_timeout(self, context, steps_per_episode):
        """
        Increases the episode steps of the wrapped OpenAI gym environment so
        that this wrapper will timeout before the OpenAI gym one does
        """
        context.env._max_episode_steps = steps_per_episode + 10

    def reset(self, context, start_state):
        """
        Resets the environment by resetting the step counter to 0 and resetting
        the wrapped environment. This function also increments the total
        episode count.

        Returns
        -------
        2-tuple of array_like, dict
            The new starting state and an info dictionary
        """
        context.steps = 0
        context.episodes += 1

        state = context.env.reset()
        if isinstance(state, tuple):
            # If the environment returns a tuple, it is likely a goal-based
            # environment, so we take the first element as the state
            state = state[0]

        # If the user has inputted a fixed start state, use that instead
        if start_state.shape[0] != 0:
            state = start_state
            context.env.state = state

        return state, {"orig_state": state}

    def render(self, context):
        """
        Renders the current frame
        """
        context.env.render()

    def step(self, action, context, monitor, overwrite_rewards, rewards, steps_per_episode):
        """
        Takes a single environmental step

        Parameters
        ----------
        action : array_like of float
            The action array. The number of elements in this array should be
            the same as the action dimension.

        Returns
        -------
        float, array_like of float, bool, dict
            The reward and next state as well as a flag specifying if the
            current episode has been completed and an info dictionary
        """
        if monitor and context.steps_until_monitor < 0:
            self.render()

        context.steps += 1
        context.steps_until_monitor -= (1 if context.steps_until_monitor >= 0 else 0)

        content = context.env.step(action)
        if len(content) == 5:
            state, reward, done, _, info = content
        else:
            state, reward, done, info = content
        # state, reward, done, info = context.env.step(action)
        info["orig_state"] = state

        # If the episode completes, return the goal reward
        if done:
            info["steps_exceeded"] = False
            if overwrite_rewards:
                reward = rewards["goal"]
            if "shift" in rewards:
                gamma = rewards["gamma"]
                reward += rewards["shift"] * \
                    (1 - gamma**(steps_per_episode - context.steps + 1)) / (1 - gamma)
            return state, reward, done, info

        # If the user has set rewards per timestep
        if overwrite_rewards:
            reward = rewards["timestep"]
        if "shift" in rewards:
            reward += rewards["shift"]

        # If the maximum time-step was reached
        if context.steps >= steps_per_episode > 0:
            # print("Steps exceeded")
            done = True
            info["steps_exceeded"] = True

        return state, reward, done, info


class GymActionSpace(ActionSpace):
    def __init__(self, shape, dtype, low, high, sample_func):
        super().__init__(shape, dtype, low, high)
        self.sample_func = sample_func

    def sample(self):
        return self.sample_func()


class GymObservationSpace(ObservationSpace):
    def __init__(self, shape, dtype, low, high):
        super().__init__(shape, dtype, low, high)


class GymEnvFactory:
    """
    Class GymEnvFactory provides a method for instantiating OpenAI Gym 
    environments.
    """
    def make_env(self, config):
        """
        Instantiates and returns an environment given an environment name.

        Parameters
        ----------
        config : dict
            The environment config

        Returns
        -------
        gym.Env
            The environment to train on
        """
        name = config["env_name"]
        seed = config["seed"]
        env = None

        if name == "Pendulum":
            g = config.get("g", 10.0)
            tolerance = config.get("tolerance", 1.0)
            sparsity_factor = config.get("sparsity_factor", None)
            env = SparsePendulumEnv(g, tolerance, sparsity_factor)
            env.seed(seed)

        elif name == "ShapedMountainCar":
            goal_velocity = config.get("goal_velocity", 0)
            episodic = config.get("episodic", False)
            env = DenseContinuousMountainCarEnv(goal_velocity, episodic)
            env.seed(seed)

        elif name == "ShapedAcrobot":
            env = DenseAcrobotEnv(seed=seed, continuous_action=config["continuous"])

        elif name == "MultimodalBandit":
            data_path = config.get("data_path", None)
            env = Multimodal(seed, data_path)

        elif name == "Acrobot":
            env = AcrobotEnv(seed=seed, continuous_action=config["continuous"])

        elif name.startswith("mw-"):
            from metaworld.envs import ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE
            env_name = f'{name[3:]}-goal-observable'  # Strip off "mw-"
            env = ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE[env_name](seed=seed)

        elif name.startswith("myo-"):
            # MyoSuite 2.0.2 was written for gym 0.13, where the entry point
            # of an environment spec was stored as `_entry_point`
            from gym.envs.registration import EnvSpec
            if not hasattr(EnvSpec("Probe-v0"), "_entry_point"):
                EnvSpec._entry_point = property(lambda spec: spec.entry_point)
            import myosuite  # noqa: F401, registers the tasks with gym
            env = gym.make(MYOSUITE_TASKS[name], seed=seed)
            env.action_space.seed(seed)

        else:
            # ShapedPendulum and MountainCar are the Gym tasks themselves
            name = GYM_IDS.get(name, name)
            ctrl_cost_weight = config.get("ctrl_cost_weight", None)
            if ctrl_cost_weight is not None:
                env = gym.make(name, ctrl_cost_weight=ctrl_cost_weight).env
            else:
                env = gym.make(name).env
            env.seed(seed)
            env.action_space.seed(seed)

        return env
