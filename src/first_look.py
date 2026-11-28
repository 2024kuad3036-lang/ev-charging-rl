import json

# 1. Open the file and load it into Python
with open("data/caltech_sessions.json") as f:
    data = json.load(f)

# 2. The top part describes what we downloaded
print("Info about the download:")
print(data["_meta"])

# 3. The charging sessions are in the list called _items
sessions = data["_items"]
print("\nNumber of sessions:", len(sessions))

# 4. Look at one session in full
print("\nFirst session:")
for key, value in sessions[0].items():
    print(" ", key, "->", value)