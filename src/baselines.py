import random
from env import load_days, price
from charging_env import ChargingEnv


# Each policy looks at the state and returns an action (0, 1 or 2)
def always_full(state, rng):
    return 2                                  # charge everyone immediately


def random_policy(state, rng):
    return rng.randrange(3)


def price_aware(state, rng):
    hour = state // 16
    urgency = (state % 16) // 4
    if urgency == 3 or price(hour) <= 0.08:   # urgent, or electricity is cheap
        return 2
    return 0                                  # otherwise wait


def evaluate(env, policy, rng):
    totals = {"cost": 0.0, "unmet": 0.0, "delivered": 0.0, "peak": 0.0}
    for day in env.day_names:
        state, done, peak = env.reset(day), False, 0.0
        while not done:
            state, reward, done, info = env.step(policy(state, rng))
            totals["cost"] += info["cost"]
            totals["unmet"] += info["unmet"]
            totals["delivered"] += info["delivered"]
            peak = max(peak, info["power"])
        totals["peak"] += peak
    n = len(env.day_names)
    return {
        "cost per day ($)": totals["cost"] / n,
        "unmet kWh per day": totals["unmet"] / n,
        "unmet (% of demand)": 100 * totals["unmet"] / (totals["delivered"] + totals["unmet"]),
        "average daily peak (kW)": totals["peak"] / n,
    }


if __name__ == "__main__":
    env = ChargingEnv(load_days())
    rng = random.Random(0)
    for name, policy in [("always_full", always_full),
                         ("price_aware", price_aware),
                         ("random", random_policy)]:
        print(name)
        for key, value in evaluate(env, policy, rng).items():
            print("  ", key, "=", round(value, 2))