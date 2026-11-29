import pandas as pd
import matplotlib.pyplot as plt
from env import price

d = pd.read_csv("results/hourly_profile.csv")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.step(d["hour"], d["always_full_kw"], where="post", label="always full")
ax.step(d["hour"], d["sarsa_kw"], where="post", label="SARSA agent")
ax.set_xlabel("Hour of day")
ax.set_ylabel("Mean station power (kW)")
ax.set_title("Average load on the 59 test days, 60 kW station")
ax2 = ax.twinx()
ax2.step(d["hour"], [price(int(h)) for h in d["hour"]], where="post",
         color="gray", linestyle="--", label="price (right axis)")
ax2.set_ylabel("Price ($/kWh)")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
plt.savefig("results/hourly_profile.png", dpi=500, bbox_inches="tight")