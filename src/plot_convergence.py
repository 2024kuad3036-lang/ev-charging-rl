import pandas as pd
import matplotlib.pyplot as plt

REF = 36.26   # always_full score at 60 kW
df = pd.read_csv("results/convergence_speed.csv")

plt.figure(figsize=(8, 4))
for algo in ["qlearning", "sarsa", "mc"]:
    g = df[df["algo"] == algo].groupby("episode")["score"].agg(["mean", "std"]).fillna(0)
    plt.plot(g.index, g["mean"], marker="o", markersize=3, label=algo)
    plt.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], alpha=0.2)
plt.axhline(REF, linestyle="--", color="gray", label="always_full")
plt.xscale("symlog", linthresh=10)
plt.xlim(0, 3500)
plt.ylim(20, 60)
plt.xlabel("Training episode (log scale)")
plt.ylabel("Test score (lower is better)")
plt.title("Convergence speed, bonus reward, 60 kW station")
plt.legend()
plt.savefig("results/convergence_speed.png", dpi=500, bbox_inches="tight")