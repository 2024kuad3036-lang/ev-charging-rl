import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/sessions_clean.csv")

# Chart 1: when do cars arrive?
plt.figure(figsize=(8, 4))
plt.hist(df["arrival_hour"], bins=24, range=(0, 24), color="steelblue")
plt.xlabel("Arrival hour (local time)")
plt.ylabel("Number of sessions")
plt.title("When do EVs arrive?")
plt.savefig("results/arrival_hours.png", dpi=150, bbox_inches="tight")
plt.close()

# Chart 2: how much energy does a car take?
plt.figure(figsize=(8, 4))
plt.hist(df["kWhDelivered"], bins=40, color="seagreen")
plt.xlabel("Energy delivered (kWh)")
plt.ylabel("Number of sessions")
plt.title("Energy per session")
plt.savefig("results/energy_per_session.png", dpi=150, bbox_inches="tight")
plt.close()

# Chart 3: how long do cars stay? (stays over 24 h are rare)
plt.figure(figsize=(8, 4))
plt.hist(df["duration_h"].clip(upper=24), bins=48, color="darkorange")
plt.xlabel("Stay duration (hours, capped at 24)")
plt.ylabel("Number of sessions")
plt.title("How long do EVs stay?")
plt.savefig("results/stay_duration.png", dpi=150, bbox_inches="tight")
plt.close()

# The key idea of scheduling: slack time
# Assume each charger gives at most 6.6 kW (a simple choice we will state in the report)
MAX_KW = 6.6
df["hours_needed"] = df["kWhDelivered"] / MAX_KW
df["slack_h"] = df["duration_h"] - df["hours_needed"]

print("Average hours parked:", round(df["duration_h"].mean(), 2))
print("Average hours needed at full power:", round(df["hours_needed"].mean(), 2))
print("Sessions with more than 1 hour of slack:",
      round((df["slack_h"] > 1).mean() * 100, 1), "%")