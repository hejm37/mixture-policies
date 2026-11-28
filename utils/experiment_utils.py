
def create_agent(agent, config):
    """
    Creates an agent given the agent name and configuration dictionary

    Parameters
    ----------
    agent : str
        The name of the agent; only 'SAC' is available
    config : dict
        The agent configuration dictionary

    Returns
    -------
    baseAgent.BaseAgent
        The agent to train
    """
    # Soft Actor-Critic
    if agent.lower() == "SAC".lower():
        from agent.nonlinear.SAC import SAC
        return SAC(
            baseline_actions=config["reparam_baseline"][1],
            reparameterized=config["reparam_baseline"][0],
            gamma=config["gamma"],
            tau=config["tau"],
            alpha=config["alpha"],
            policy=config["policy_type"],
            target_update_interval=config["target_update_interval"],
            critic_lr=config["critic_lr"],
            actor_lr_scale=config["actor_lr_scale"],
            alpha_lr=config["alpha_lr"],
            actor_hidden_dim=config["hidden_dim"],
            critic_hidden_dim=config["hidden_dim"],
            replay_capacity=config["replay_capacity"],
            seed=config["seed"],
            batch_size=config["batch_size"],
            automatic_entropy_tuning=config["automatic_entropy_tuning"],
            cuda=config["cuda"],
            clip_stddev=config.get("clip_stddev", 1000),
            num_components=config.get("num_components", 1),
            temperature=config.get("temperature", 0.1),
            eps=config.get("eps", 1e-20),
            uniform_weights=config.get("uniform_weights", False),
            init=config["weight_init"],
            betas=config["betas"],
            activation=config.get("activation", "relu"),
            env=config["env"],
            soft_q=config["soft_q"],
            double_q=config["double_q"],
            num_samples=config["num_samples"],
            uniform_exploration_steps=config["uniform_exploration_steps"],
            steps_before_learning=config["steps_before_learning"],
            use_true_q=config.get("use_true_q", False),
        )

    raise NotImplementedError("No agent " + agent)
