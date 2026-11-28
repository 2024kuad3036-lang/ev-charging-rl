import pandas as pd

MAX_KW = 6.6          # max power one car can receive (assumption)
STATION_KW = 30.0     # total station capacity (assumption)
STEP_H = 0.5          # one time step = 30 minutes
STEPS_PER_DAY = 48


# Electricity price per kWh by hour (assumed time-of-use tariff)
# Midday is cheap (solar surplus); morning and evening are expensive.
def price(hour):
    if 10 <= hour < 15:
        return 0.08      # midday solar surplus: cheap
    if 8 <= hour < 10 or 15 <= hour < 21:
        return 0.25      # morning ramp and evening peak: expensive
    return 0.12          # night and early morning


def load_days(path="data/sessions_clean.csv", verbose=False):
    """Split the sessions into one list of cars per day."""
    df = pd.read_csv(path)
    days = {}
    skipped_overnight = 0
    capped = 0
    total = 0
    for _, r in df.iterrows():
        total += 1
        text = r["connectionTime"]          # e.g. "2019-01-01 03:45:49-08:00"
        day = text[:10]
        hour = int(text[11:13])
        minute = int(text[14:16])
        arrive = hour * 2 + minute // 30    # which 30-minute slot of the day
        stay = max(1, int(round(r["duration_h"] / STEP_H)))

        if arrive + stay > STEPS_PER_DAY:   # car stays past midnight: skip
            skipped_overnight += 1
            continue

        need = r["kWhDelivered"]
        feasible = MAX_KW * stay * STEP_H   # most energy deliverable in the stay
        if need > feasible:
            need = feasible
            capped += 1

        days.setdefault(day, []).append(
            {"arrive": arrive, "depart": arrive + stay, "need": need}
        )

    names = sorted(days)
    days = {d: days[d] for d in names[1:-1]}    # drop first and last partial days

    if verbose:
        print("Sessions in file:", total)
        print("Skipped (stay past midnight):", skipped_overnight)
        print("Energy need capped:", capped)
        print("Days kept:", len(days))
    return days