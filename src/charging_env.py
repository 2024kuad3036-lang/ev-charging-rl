from env import MAX_KW, STATION_KW, STEP_H, STEPS_PER_DAY, price

ACTION_FRACTIONS = [0.0, 0.5, 1.0]   # share of station capacity
UNMET_PENALTY = 0.50                 # cost per kWh not delivered before departure
N_STATES = 24 * 4 * 4
N_ACTIONS = len(ACTION_FRACTIONS)


class ChargingEnv:
    def __init__(self, days):
        self.days = days
        self.day_names = list(days)

    def reset(self, day_name):
        # copy each car and add "left" = energy it still needs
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
            # slack = steps a car can still wait before it must charge at full power
            slack = min((c["depart"] - self.t) - c["left"] / (MAX_KW * STEP_H)
                        for c in active)
            urgency = 1 if slack >= 5 else (2 if slack >= 1 else 3)
            count = 1 if n <= 3 else (2 if n <= 8 else 3)
        hour = min(self.t // 2, 23)
        return hour * 16 + urgency * 4 + count

    def step(self, action):
        t = self.t
        budget = ACTION_FRACTIONS[action] * STATION_KW      # kW we may use now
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

        reward = -cost - UNMET_PENALTY * unmet
        self.t += 1
        done = self.t >= STEPS_PER_DAY
        info = {"cost": cost, "unmet": unmet,
                "delivered": delivered, "power": delivered / STEP_H}
        return self._state(), reward, done, info