import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from env import load_days, price
from charging_env import ChargingEnv
from baselines import evaluate, always_full
from agents import split_days, train

BONUS, EPISODES = 0.20, 3000
SEEDS = [0, 1, 2, 3, 4]

days = load_days()
train_days, test_days = split_days(days)


def score(m):
    return m["cost per day ($)"] + 0.5 * m["unmet kWh per day"]


def greedy(Q):
    return lambda s, rng: int(np.argmax(Q[s]))


def summarize(df, keys):
    g = df.groupby(keys)[["cost", "unmet", "score", "peak"]].agg(["mean", "std"]).round(2)
    return g


# ---- Experiment 1: state design at 60 kW ------------------------------
rows = []
for state_mode in ["basic", "forced"]:
    train_env = ChargingEnv(train_days, reward_mode="bonus", bonus=BONUS,
                            state_mode=state_mode, capacity=60.0)
    test_env = ChargingEnv(test_days, state_mode=state_mode, capacity=60.0)
    for algo in ["qlearning", "sarsa", "mc"]:
        for seed in SEEDS:
            print("State design:", state_mode, algo, "seed", seed, flush=True)
            Q, _ = train(train_env, algo, episodes=EPISODES, seed=seed)
            m = evaluate(test_env, greedy(Q), None)
            rows.append({"state": state_mode, "algo": algo, "seed": seed,
                         "cost": m["cost per day ($)"],
                         "unmet": m["unmet kWh per day"],
                         "score": score(m),
                         "peak": m["average daily peak (kW)"]})
df1 = pd.DataFrame(rows)
df1.to_csv("results/state_design_runs.csv", index=False)
s1 = summarize(df1, ["state", "algo"])
s1.to_csv("results/state_design_summary.csv")
print("\nSTATE DESIGN (60 kW, bonus reward, 5 seeds)")
print(s1.to_string())

# ---- Experiment 2: capacity with 5 seeds -------------------------------
rows = []
for cap in [30.0, 45.0, 60.0, 90.0]:
    test_env = ChargingEnv(test_days, state_mode="forced", capacity=cap)
    m = evaluate(test_env, always_full, None)
    rows.append({"capacity": cap, "method": "always_full", "seed": 0,
                 "cost": m["cost per day ($)"], "unmet": m["unmet kWh per day"],
                 "score": score(m), "peak": m["average daily peak (kW)"]})
    train_env = ChargingEnv(train_days, reward_mode="bonus", bonus=BONUS,
                            state_mode="forced", capacity=cap)
    for algo in ["qlearning", "sarsa"]:
        for seed in SEEDS:
            print("Capacity", cap, algo, "seed", seed, flush=True)
            Q, _ = train(train_env, algo, episodes=EPISODES, seed=seed)
            m = evaluate(test_env, greedy(Q), None)
            rows.append({"capacity": cap, "method": algo, "seed": seed,
                         "cost": m["cost per day ($)"],
                         "unmet": m["unmet kWh per day"],
                         "score": score(m),
                         "peak": m["average daily peak (kW)"]})
df2 = pd.DataFrame(rows)
df2.to_csv("results/capacity_runs.csv", index=False)
s2 = summarize(df2, ["capacity", "method"])
s2.to_csv("results/capacity_summary.csv")
print("\nCAPACITY (bonus reward, forced state, 5 seeds)")
print(s2.to_string())

# ---- Experiment 3: average load by time of day, 60 kW ------------------
train_env = ChargingEnv(train_days, reward_mode="bonus", bonus=BONUS,
                        state_mode="forced", capacity=60.0)
test_env = ChargingEnv(test_days, state_mode="forced", capacity=60.0)
Q, _ = train(train_env, "sarsa", episodes=EPISODES, seed=0)


def mean_profile(policy):
    profile = np.zeros(48)
    for day in test_env.day_names:
        s, done, t = test_env.reset(day), False, 0
        while not done:
            s, r, done, info = test_env.step(policy(s, None))
            profile[t] += info["power"]
            t += 1
    return profile / len(test_env.day_names)


p_full = mean_profile(always_full)
p_rl = mean_profile(greedy(Q))
pd.DataFrame({"hour": np.arange(48) / 2, "always_full_kw": p_full,
              "sarsa_kw": p_rl}).to_csv("results/hourly_profile.csv", index=False)

hours = np.arange(48) / 2
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.step(hours, p_full, where="post", label="always full")
ax.step(hours, p_rl, where="post", label="SARSA agent")
ax.set_xlabel("Hour of day")
ax.set_ylabel("Mean station power (kW)")
ax.set_title("Average load on the 59 test days, 60 kW station")
ax2 = ax.twinx()
ax2.step(hours, [price(int(h)) for h in hours], where="post",
         color="gray", linestyle="--", label="price")
ax2.set_ylabel("Price ($/kWh)")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
plt.savefig("results/hourly_profile.png", dpi=500, bbox_inches="tight")
print("\nPeak of the mean profile (kW): always_full", round(p_full.max(), 1),
      "| SARSA", round(p_rl.max(), 1))