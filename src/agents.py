import random
import numpy as np
from charging_env import N_STATES, N_ACTIONS


def split_days(days, split="2019-05-01"):
    """Train on days before the split date, test on days after it."""
    train = {d: c for d, c in days.items() if d < split}
    test = {d: c for d, c in days.items() if d >= split}
    return train, test


def choose(Q, s, eps, rng):
    """Epsilon-greedy: explore with probability eps, otherwise best known action."""
    if rng.random() < eps:
        return rng.randrange(N_ACTIONS)
    row = Q[s]
    best = np.flatnonzero(row == row.max())
    return int(rng.choice(list(best)))


def train(env, algo, episodes=3000, alpha=0.1, gamma=0.99,
          eps_start=1.0, eps_end=0.05, seed=0, callback=None, every=300):
    """algo is 'qlearning', 'sarsa' or 'mc'. Returns the Q-table and episode returns.
    If callback is given, it is called as callback(episode, Q) every `every` episodes."""
    rng = random.Random(seed)
    Q = np.zeros((N_STATES, N_ACTIONS))
    returns = []
    for ep in range(episodes):
        if callback is not None and ep % every == 0:
            callback(ep, Q)
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / (0.8 * episodes))
        s = env.reset(rng.choice(env.day_names))
        a = choose(Q, s, eps, rng)
        done, total, trajectory = False, 0.0, []
        while not done:
            s2, r, done, info = env.step(a)
            total += r
            a2 = choose(Q, s2, eps, rng)
            if algo == "qlearning":        # off-policy: bootstrap from the best next action
                target = r + (0.0 if done else gamma * Q[s2].max())
                Q[s, a] += alpha * (target - Q[s, a])
            elif algo == "sarsa":          # on-policy: bootstrap from the action actually taken
                target = r + (0.0 if done else gamma * Q[s2, a2])
                Q[s, a] += alpha * (target - Q[s, a])
            else:                          # monte carlo: wait for the end of the episode
                trajectory.append((s, a, r))
            s, a = s2, a2
        if algo == "mc":
            G = 0.0
            for s_, a_, r_ in reversed(trajectory):
                G = r_ + gamma * G
                Q[s_, a_] += alpha * (G - Q[s_, a_])
        returns.append(total)
    if callback is not None:
        callback(episodes, Q)
    return Q, returns