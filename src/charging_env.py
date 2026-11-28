from env import MAX_KW, STATION_KW, STEP_H, STEPS_PER_DAY, price

ACTION_FRACTIONS = [0.0, 0.5, 1.0]   # share of station capacity
UNMET_PENALTY = 0.50                 # cost per kWh not delivered before departure
RISK_PENALTY = 0.10                  # used by the "shaped" reward
DELIVERY_BONUS = 0.30                # used by the "bonus" reward
N_STATES = 24 * 4 * 4
N_ACTIONS = len(ACTION_FRACTIONS)
REWARD_MODES = ["sparse", "shaped", "bonus"]


class ChargingEnv:
    def __init__(self, days, reward_mode="sparse", bonus=DELIVERY_BONUS):
        self.days = days
        self.day_names = list(days)
        self.reward_mode = reward_mode
        self.bonus = bonus

    def reset(self, day_name):
        self.cars = [dict(c, left=c["need"]) for c in self.days[day_name]]
        self.t = 0
        return self._state()

    def _active(self):
        return [c for c in self.cars
                if c["arrive"] <= self.t < c["depart"] and c["left"] > 1e-9]

    def _state(self):
        active = self._active()
        n = len(active)
        if n == 0:
            urgency, count = 0, 0
        else:
            slack = min((c["depart"] - self.t) - c["left"] / (MAX_KW * STEP_H)
                        for c in active)
            urgency = 1 if slack >= 5 else (2 if slack >= 1 else 3)
            count = 1 if n <= 3 else (2 if n <= 8 else 3)
        hour = min(self.t // 2, 23)
        return hour * 16 + urgency * 4 + count

    def step(self, action):
        t = self.t
        budget = ACTION_FRACTIONS[action] * STATION_KW
        active = sorted(self._active(), key=lambda c: c["depart"])

        delivered = 0.0
        for c in active:                                    # earliest departure first
            p = min(MAX_KW, budget, c["left"] / STEP_H)
            e = p * STEP_H
            c["left"] -= e
            budget -= p
            delivered += e

        cost = delivered * price(t // 2)

        unmet = 0.0                                         # cars leaving after this step
        for c in self.cars:
            if c["depart"] == t + 1 and c["left"] > 1e-9:
                unmet += c["left"]

        # energy of cars that stay but can no longer be delivered even at full power
        risk = 0.0
        for c in self.cars:
            if c["arrive"] <= t and c["depart"] > t + 1 and c["left"] > 1e-9:
                steps_left = c["depart"] - (t + 1)
                risk += max(0.0, c["left"] - MAX_KW * STEP_H * steps_left)

        reward = -cost - UNMET_PENALTY * unmet
        if self.reward_mode == "shaped":
            reward -= RISK_PENALTY * risk
        elif self.reward_mode == "bonus":
            reward += self.bonus * delivered

        self.t += 1
        done = self.t >= STEPS_PER_DAY
        info = {"cost": cost, "unmet": unmet,
                "delivered": delivered, "power": delivered / STEP_H}
        return self._state(), reward, done, info