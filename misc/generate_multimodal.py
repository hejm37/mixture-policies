import numpy as np
import matplotlib.pyplot as plt

def draw_reward_function(action_space=[-3, 3], num_components=12, mask=[-1, 1], std_bound=[0.1, 0.5]):
    # draw num_components random means from the action space
    # means = np.random.choice(action_space, num_components)
    means = np.random.uniform(action_space[0], action_space[1], num_components)
    # draw num_components random standard deviations from the action space
    stds = np.random.uniform(std_bound[0], std_bound[1], num_components)

    # if the mean is inside the mask, set the standard deviation to 0.5
    for i in range(num_components):
        if means[i] > mask[0] and means[i] < mask[1]:
            stds[i] = 0.5

    return means, stds    

def reward_function(a, means, stds):
    num_components = len(means)

    # calculate the reward for the action
    rewards = np.zeros(num_components)
    for i in range(num_components):
        # the reward is calculated as the probability of the action
        # given the mean and standard deviation
        rewards[i] = np.exp(-0.5 * ((a - means[i]) / stds[i])**2) / (stds[i] * np.sqrt(2 * np.pi))

    # return the mean reward
    return np.mean(rewards)

if __name__ == '__main__':
    np.random.seed(0)
    # draw 100 reward functions
    num_reward_functions = 100
    num_components = 10
    reward_functions = []
    for i in range(num_reward_functions):
        means, stds = draw_reward_function(num_components=num_components, mask=[1, -1], std_bound=[0.1, 1.0])
        reward_functions.append((means, stds))

    # save the reward functions to a file
    means = [rf[0] for rf in reward_functions]
    stds = [rf[1] for rf in reward_functions]

    save_data = {
        'num_components': num_components,
        'action_space': [-3, 3],
        'mask': [1, -1],
        'std_bound': [0.1, 1.0],
        'coef': 1.0,
        'num_reward_functions': 100,
        'means': means,
        'stds': stds
    }
    np.save('./env/assets/multimodal.npy', save_data)

    # plot the top-left 3 x 3 reward functions
    fig, axes = plt.subplots(3, 3, figsize=(6, 4))
    actions = np.linspace(-3, 3, 1000)
    for i in range(3):
        for j in range(3):
            ax = axes[i, j]
            rewards = np.zeros(1000)
            for k in range(1000):
                rewards[k] = reward_function(actions[k], reward_functions[3*i+j][0], reward_functions[3*i+j][1])
            ax.plot(actions, rewards, linewidth=1.5)
            ax.set_ylim([-0.00, 0.75])
            ax.set_xticks([-3, 0, 3])

            # remove x and y ticks if not on the border
            if i != 2:
                ax.set_xticks([])
            if j != 0:
                ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

    fig.suptitle('Reward Function Samples')
    fig.supxlabel('Action')
    fig.supylabel('Reward')
    # set x and y labels
    fig.savefig('./env/assets/reward_function_samples.png', bbox_inches='tight', dpi=150)

    # plot each reward function in a separate subplot
    plt.figure()
    actions = np.linspace(-3, 3, 1000)
    for i in range(num_reward_functions):
        plt.subplot(10, 10, i+1)
        rewards = np.zeros(1000)
        for j in range(1000):
            rewards[j] = reward_function(actions[j], reward_functions[i][0], reward_functions[i][1])
        plt.plot(actions, rewards, linewidth=1)
        plt.ylim([-0.00, 0.75])

        # turn off ticks
        plt.xticks([])
        plt.yticks([])
        # turn off top and right spines
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        # make the spines thinner
        plt.gca().spines['left'].set_linewidth(0.5)
        plt.gca().spines['bottom'].set_linewidth(0.5)
    plt.suptitle('The Shape of All Reward Functions')
    plt.savefig('./env/assets/reward_functions.png', bbox_inches='tight', dpi=150)
