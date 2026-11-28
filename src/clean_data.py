import json
import pandas as pd

with open("data/caltech_sessions.json") as f:
    data = json.load(f)
df = pd.DataFrame(data["_items"])

# 1. Convert times from GMT to California local time
fmt = "%a, %d %b %Y %H:%M:%S GMT"
for col in ["connectionTime", "disconnectTime", "doneChargingTime"]:
    df[col] = pd.to_datetime(df[col], format=fmt, utc=True)
    df[col] = df[col].dt.tz_convert("America/Los_Angeles")

# 2. Keep only the columns we need
df = df[["sessionID", "connectionTime", "disconnectTime", "kWhDelivered"]].copy()

# 3. Make useful new columns
df["duration_h"] = (df["disconnectTime"] - df["connectionTime"]).dt.total_seconds() / 3600
df["arrival_hour"] = df["connectionTime"].dt.hour + df["connectionTime"].dt.minute / 60

print("Before cleaning:", len(df), "sessions")
print(df[["kWhDelivered", "duration_h", "arrival_hour"]].describe())

# 4. Remove bad sessions
bad_energy = df["kWhDelivered"] <= 0.5
bad_time = (df["duration_h"] < 0.25) | (df["duration_h"] > 48)
print("\nToo little energy:", bad_energy.sum())
print("Too short or too long a stay:", bad_time.sum())

df = df[~bad_energy & ~bad_time]
print("After cleaning:", len(df), "sessions")

# 5. Save the cleaned table
df.to_csv("data/sessions_clean.csv", index=False)