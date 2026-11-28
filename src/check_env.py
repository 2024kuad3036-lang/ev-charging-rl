from env import load_days

days = load_days(verbose=True)
print("Number of days:", len(days))
first = list(days)[0]
print("Day:", first, "| cars:", len(days[first]))
print("First 3 cars:", days[first][:3])