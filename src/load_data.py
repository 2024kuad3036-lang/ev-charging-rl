import json
import pandas as pd

with open("data/caltech_sessions.json") as f:
    data = json.load(f)

# A DataFrame is a table, like Excel, but inside Python
df = pd.DataFrame(data["_items"])

print("Shape (rows, columns):", df.shape)
print("\nColumn names:")
print(list(df.columns))
print("\nMissing values per column:")
print(df.isnull().sum())