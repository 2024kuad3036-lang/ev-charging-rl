import numpy as np
import matplotlib.pyplot as plt
from env import load_days, price
from charging_env import ChargingEnv
from baselines import always_full
from agents import split_days, train

CAPACITY, BONUS = 60.0, 0.20
days = load_days()
train_days, test_days = split_days(days)
train_env = ChargingEnv(train_days, reward_mode="bonus", bonus=BONUS,
                        state_mode="forced", capacity=CAPACITY)
Q, _ = train(train_env, "sarsa", episodes=3000, seed=0)

test_env = ChargingEnv(test_days, state_mode="forced", capacity=CAPACITY)
day = max(test_days, key=lambda d: len(test_days[d]))   # the busiest test day


def run(policy):
    s, done, power, cost, unmet = test_env.reset(day), False, [], 0.0, 0.0
    while not done:
        s, r, done, info = test_env.step(policy(s))
        power.append(info["power"])
        cost += info["cost"]
        unmet += info["unmet"]
    return power, cost, unmet


p_full, c_full, u_full = run(lambda s: always_full(s, None))
p_rl, c_rl, u_rl = run(lambda s: int(np.argmax(Q[s])))

hours = np.arange(48) / 2
fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
ax[0].step(hours, p_full, where="post", label=f"always_full (${c_full:.2f}, unmet {u_full:.1f} kWh)")
ax[0].step(hours, p_rl, where="post", label=f"SARSA agent (${c_rl:.2f}, unmet {u_rl:.1f} kWh)")
ax[0].set_ylabel("Station power (kW)")
ax[0].set_title(f"One busy test day ({day}), 60 kW station")
ax[0].legend(fontsize=8)
ax[1].step(hours, [price(int(h)) for h in hours], where="post", color="gray")
ax[1].set_ylabel("Price ($/kWh)")
ax[1].set_xlabel("Hour of day")
plt.savefig("results/snapshot_day.png", dpi=500, bbox_inches="tight")
print(day, "| always_full:", round(c_full, 2), round(u_full, 2),
      "| SARSA:", round(c_rl, 2), round(u_rl, 2))