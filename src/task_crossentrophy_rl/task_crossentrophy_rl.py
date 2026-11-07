import marimo

__generated_with = "0.25.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Cross-entropy method

    Learn the cross-entropy method on discrete Taxi states, then use a neural-network policy for CartPole.

    This exercise targets Python 3.12+:

    ```bash
    python -m pip install "gymnasium[classic-control]>=1.3,<2" numpy matplotlib scikit-learn ipython
    ```
    """)
    return


@app.cell
def _():
    import gymnasium as gym
    import numpy as np
    import matplotlib.pyplot as plt

    from IPython.display import clear_output

    return clear_output, gym, np, plt


@app.cell
def _(gym):
    env = gym.make('Taxi-v4', render_mode='ansi')
    observation, _info = env.reset()
    print(env.render())
    return (env,)


@app.cell
def _(env):
    n_states = env.observation_space.n
    n_actions = env.action_space.n

    print("n_states=%i, n_actions=%i"%(n_states,n_actions))
    return n_actions, n_states


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Create stochastic policy

    This time our policy should be a probability distribution.

    ```policy[s,a] = P(take action a | in state s)```

    Since we still use integer state and action representations, you can use a 2-dimensional array to represent the policy.

    Please initialize policy __uniformly__, that is, probabililities of all actions should be equal.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Initialize policy (0.5pts)
    """)
    return


@app.cell
def _(n_actions, n_states, np):
    policy = np.ones((n_states, n_actions)) / n_actions
    assert isinstance(policy, np.ndarray)
    assert np.allclose(policy, 1.0 / n_actions)
    assert np.allclose(np.sum(policy, axis=1), 1.0)
    print("Ok!")
    return (policy,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Play the game (0.5pts)

    Just like before, but we also record all states and actions we took.
    """)
    return


@app.cell
def _(env, n_actions, np):
    def generate_session(policy, t_max=10**4):
        """Return a Taxi episode's states, actions, and total reward."""
        states, actions = [], []
        total_reward = 0.0
        state, info = env.reset()

        for _ in range(t_max):
            action = np.random.choice(n_actions, p=policy[state])
            next_state, reward, terminated, truncated, info = env.step(action)

            # TODO: record state, action, and reward.

            state = next_state
            if terminated or truncated:
                break

        return states, actions, total_reward

    return (generate_session,)


@app.cell
def _(generate_session, np, policy):
    _states, _actions, _reward = generate_session(policy)
    assert isinstance(_states, list) and isinstance(_actions, list)
    assert len(_states) == len(_actions)
    assert isinstance(_reward, (float, np.floating))
    return


@app.cell
def _(generate_session, np, plt, policy):
    #let's see the initial reward distribution
    sample_rewards = [generate_session(policy, t_max=1000)[-1] for _ in range(200)]
    # '%matplotlib inline' command supported automatically in marimo
    plt.hist(sample_rewards, bins=20)
    plt.vlines([np.percentile(sample_rewards, 50)], [0], [100], label="50'th percentile", color='green')
    plt.vlines([np.percentile(sample_rewards, 90)], [0], [100], label="90'th percentile", color='red')
    plt.legend()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Crossentropy method steps (1pts)
    """)
    return


@app.function
def select_elites(states_batch, actions_batch, rewards_batch, percentile=50):
    """Select state-action pairs from sessions at or above the reward percentile.

    Preserve session order and the order of steps within each session.
    States may be integers (Taxi) or vectors (CartPole).
    """
    reward_threshold = None  # TODO: compute with np.percentile
    elite_session_indices = []  # TODO: select sessions with reward >= threshold

    # TODO: combine states and actions from selected sessions in order.
    # For Taxi, a flat state array is sufficient. For CartPole, stack rows.
    elite_states = None
    elite_actions = None
    return elite_states, elite_actions


@app.cell
def _(np):
    _states_batch = [[1, 2, 3], [4, 2, 0, 2], [3, 1]]
    _actions_batch = [[0, 2, 4], [3, 2, 0, 1], [3, 3]]  # game 1
    _rewards_batch = np.array([3, 4, 5])  # game 2
    test_result_0 = select_elites(_states_batch, _actions_batch, _rewards_batch, percentile=0)  # game 3
    test_result_30 = select_elites(_states_batch, _actions_batch, _rewards_batch, percentile=30)
    test_result_90 = select_elites(_states_batch, _actions_batch, _rewards_batch, percentile=90)
    test_result_100 = select_elites(_states_batch, _actions_batch, _rewards_batch, percentile=100)  # game 1
    assert np.array_equal(test_result_0[0], [1, 2, 3, 4, 2, 0, 2, 3, 1])  # game 2
    assert np.array_equal(test_result_0[1], [0, 2, 4, 3, 2, 0, 1, 3, 3])  # game 3
    assert np.array_equal(test_result_30[0], [4, 2, 0, 2, 3, 1])
    assert np.array_equal(test_result_30[1], [3, 2, 0, 1, 3, 3])
    assert np.array_equal(test_result_90[0], [3, 1])
    assert np.array_equal(test_result_90[1], [3, 3])
    assert np.array_equal(test_result_100[0], [3, 1])
    assert np.array_equal(test_result_100[1], [3, 3])
    print('Ok!')
    return


@app.cell
def _(n_actions, n_states, np):
    def update_policy(elite_states,elite_actions):
        """
        Given old policy and a list of elite states/actions from select_elites,
        return new updated policy where each action probability is proportional to

        policy[s_i,a_i] ~ #[occurences of si and ai in elite states/actions]

        Don't forget to normalize policy to get valid probabilities and handle 0/0 case.
        In case you never visited a state, set probabilities for all actions to 1./n_actions

        :param elite_states: 1D list of states from elite sessions
        :param elite_actions: 1D list of actions from elite sessions

        """

        new_policy = np.zeros([n_states,n_actions])

        #<Your code here: update probabilities for actions given elite states & actions>
        #Don't forget to set 1/n_actions for all actions in unvisited states.

        return new_policy

    return (update_policy,)


@app.cell
def _(np, update_policy):
    _elite_states, _elite_actions = ([1, 2, 3, 4, 2, 0, 2, 3, 1], [0, 2, 4, 3, 2, 0, 1, 3, 3])
    _new_policy = update_policy(_elite_states, _elite_actions)
    assert np.isfinite(_new_policy).all(), "Your new policy contains NaNs or +-inf. Make sure you don't divide by zero."
    assert np.all(_new_policy >= 0), "Your new policy can't have negative action probabilities"
    assert np.allclose(_new_policy.sum(axis=-1), 1), 'Your new policy should be a valid probability distribution over actions'
    reference_answer = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.5, 0.0], [0.0, 0.33333333, 0.66666667, 0.0, 0.0], [0.0, 0.0, 0.0, 0.5, 0.5]])
    print(_new_policy[:4, :5])
    assert np.allclose(_new_policy[:4, :5], reference_answer)
    print('Ok!')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Training loop (1pts)
    Generate sessions, select N best and fit to those.
    """)
    return


@app.cell
def _(clear_output, np, plt):
    def show_progress(rewards_batch, log, percentile, reward_range=None):
        """Display the mean reward and elite threshold during training."""
        mean_reward = np.mean(rewards_batch)
        threshold = np.percentile(rewards_batch, percentile)
        log.append((mean_reward, threshold))

        clear_output(wait=True)
        print(f"mean reward = {mean_reward:.3f}, threshold = {threshold:.3f}")
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        axes[0].plot([row[0] for row in log], label="Mean reward")
        axes[0].plot([row[1] for row in log], label="Elite threshold")
        axes[0].set_xlabel("Iteration")
        axes[0].set_ylabel("Reward")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].hist(rewards_batch, bins=20, range=reward_range)
        axes[1].axvline(threshold, label="Elite threshold", color="red")
        axes[1].set_xlabel("Episode reward")
        axes[1].set_ylabel("Count")
        axes[1].legend()
        axes[1].grid(True)
        plt.tight_layout()
        plt.show()

    return (show_progress,)


@app.cell
def _(n_actions, n_states, np):
    # Start the training exercise with a uniform Taxi policy.
    policy_1 = np.full((n_states, n_actions), 1.0 / n_actions)
    return (policy_1,)


@app.cell
def _(generate_session, policy_1, show_progress, update_policy):
    _n_sessions = 250
    _percentile = 70
    _learning_rate = 0.5
    _log = []
    for _iteration in range(100):
        _sessions = [generate_session(policy_1) for _ in range(_n_sessions)]
        _states_batch, _actions_batch, _rewards_batch = zip(*_sessions)
        _elite_states, _elite_actions = select_elites(_states_batch, _actions_batch, _rewards_batch, percentile=_percentile)
        _new_policy = update_policy(_elite_states, _elite_actions)
        policy_2 = None
        show_progress(_rewards_batch, _log, _percentile)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Tabular crossentropy method

    You may have noticed that the taxi problem quickly converges from -100 to a near-optimal score and then descends back into -50/-100. This is in part because the environment has some innate randomness. Namely, the starting points of passenger/driver change from episode to episode.

    ### Tasks
    - __1.1__ (1 pts) Find out how the algorithm performance changes if you change different percentile and different n_samples. - Build graph with different percentiles on the same graph. And second one for sample size
    - __1.2__ (1 pts) Tune the algorithm to end up with positive average score.

    It's okay to modify the existing code.
    """)
    return


@app.cell
def _(env, generate_session, gym, np):
    env.close()
    env_1 = gym.make('Taxi-v4')
    state, _info = env_1.reset()
    n_states_1 = env_1.observation_space.n
    n_actions_1 = env_1.action_space.n
    policy_3 = np.full((n_states_1, n_actions_1), 1.0 / n_actions_1)
    assert isinstance(policy_3, np.ndarray)
    assert np.allclose(policy_3.sum(axis=1), 1.0)
    _states, _actions, _reward = generate_session(policy_3)
    assert isinstance(_states, list) and isinstance(_actions, list)
    assert len(_states) == len(_actions)
    assert isinstance(_reward, (float, np.floating))
    step_counter = 40
    return env_1, n_actions_1, n_states_1, step_counter


@app.cell
def _(generate_session, n_actions_1, n_states_1, np, step_counter):
    _n_sessions = 250
    percentiles = []
    _learning_rate = 0.5
    mean_rewards_by_percentile = []
    for _percentile in percentiles:
        policy_4 = np.full((n_states_1, n_actions_1), 1.0 / n_actions_1)
        _current_means = []
        for _iteration in range(step_counter):
            _sessions = [generate_session(policy_4) for _ in range(_n_sessions)]
            _states_batch, _actions_batch, _rewards_batch = zip(*_sessions)
            _elite_states, _elite_actions = select_elites(_states_batch, _actions_batch, _rewards_batch, percentile=_percentile)
        mean_rewards_by_percentile.append(_current_means)
    return


@app.cell
def _():
    # how do different percentiles affect training efficiency?
    return


@app.cell
def _(generate_session, n_actions_1, n_states_1, np, step_counter):
    session_counts = []
    _percentile = 70
    _learning_rate = 0.5
    mean_rewards_by_session_count = []
    for _n_sessions in session_counts:
        policy_5 = np.full((n_states_1, n_actions_1), 1.0 / n_actions_1)
        _current_means = []
        for _iteration in range(step_counter):
            _sessions = [generate_session(policy_5) for _ in range(_n_sessions)]
            _states_batch, _actions_batch, _rewards_batch = zip(*_sessions)
            _elite_states, _elite_actions = select_elites(_states_batch, _actions_batch, _rewards_batch, percentile=_percentile)
        mean_rewards_by_session_count.append(_current_means)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Stabilize positive rewards by averaging policy across 10 games (2 pts)
    """)
    return


@app.function
def generate_session_1(policy, t_max=10 ** 4):
    """Return a Taxi episode's states, actions, and total reward.

    TODO: extend the earlier function for the policy-averaging exercise.
    Use `state, info = env.reset()` and unpack each step as
    `next_state, reward, terminated, truncated, info = env.step(action)`.
    Stop on `terminated or truncated`.
    """
    raise NotImplementedError('Complete the policy-averaging session generator')


@app.cell
def _(n_actions_1, n_states_1, np, show_progress):
    _n_sessions = 75
    _percentile = 70
    _learning_rate = 0.2
    _log = []
    mean = []
    policy_6 = np.full((n_states_1, n_actions_1), 1.0 / n_actions_1)
    for _iteration in range(1000):
        _sessions = [generate_session_1(policy_6) for _ in range(_n_sessions)]
        _states_batch, _actions_batch, _rewards_batch = zip(*_sessions)
        _elite_states, _elite_actions = select_elites(_states_batch, _actions_batch, _rewards_batch, percentile=_percentile)
        show_progress(_rewards_batch, _log, _percentile)
        if np.mean(_rewards_batch) > 10:
            print('win!')
            break
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Количество иттераций для достжения положительного результата возросло, но модель не только достигает большей положительной награды, но и стабильно сохраняет его.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Digging deeper: approximate crossentropy with neural nets (2 pts)

    In this section we will train a neural network policy for continuous state space game
    """)
    return


@app.cell
def _(env_1, gym, plt):
    env_1.close()
    env_2 = gym.make('CartPole-v1', render_mode='rgb_array')
    _initial_observation, _info = env_2.reset()
    n_actions_2 = env_2.action_space.n
    plt.imshow(env_2.render())
    plt.axis('off')
    return env_2, n_actions_2


@app.cell
def _(env_2, n_actions_2, np):
    from sklearn.neural_network import MLPClassifier
    agent = MLPClassifier(hidden_layer_sizes=(20, 20), activation='tanh', warm_start=True, max_iter=1)
    _initial_observation, _info = env_2.reset()
    agent.fit(np.repeat(_initial_observation[None, :], n_actions_2, axis=0), np.arange(n_actions_2))
    return


@app.cell
def _(env_2, n_actions_2, np):
    def generate_session_2(t_max=1000):
        """Return a CartPole episode's states, actions, and total reward."""
        states, actions = ([], [])
        total_reward = 0.0
        state, info = env_2.reset()
        for _ in range(t_max):
            probs = None
            action = np.random.choice(n_actions_2, p=probs)  # TODO: obtain action probabilities with agent.predict_proba
            next_state, reward, terminated, truncated, info = env_2.step(action)
            state = next_state
            if terminated or truncated:  # TODO: record state, action, and reward.
                break
        return (states, actions, total_reward)

    return (generate_session_2,)


@app.cell
def _(np):
    def select_elites_1(states_batch, actions_batch, rewards_batch, percentile=50):
        """Select elite sessions without constructing ragged NumPy arrays."""
        threshold = np.percentile(rewards_batch, percentile)
        selected = [index for index, reward in enumerate(rewards_batch) if reward >= threshold]
        elite_states = np.concatenate([np.asarray(states_batch[index]) for index in selected], axis=0)
        elite_actions = np.concatenate([np.asarray(actions_batch[index]) for index in selected], axis=0)
        return (elite_states, elite_actions)

    return (select_elites_1,)


@app.cell
def _(generate_session_2, np, select_elites_1, show_progress):
    _n_sessions = 100
    _percentile = 70
    _log = []
    for _iteration in range(100):
        _sessions = [generate_session_2() for _ in range(_n_sessions)]
        _states_batch, _actions_batch, _rewards_batch = zip(*_sessions)
        _elite_states, _elite_actions = select_elites_1(_states_batch, _actions_batch, _rewards_batch, percentile=_percentile)
        show_progress(_rewards_batch, _log, _percentile, reward_range=(0, 500))
        if np.mean(_rewards_batch) > 190:
            print('You win! You may stop training now.')
            break
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Report (1 pts)
    """)
    return


@app.cell
def _():
    # Describe what you did here.  Preferably with plot/report to support it
    return


if __name__ == "__main__":
    app.run()
