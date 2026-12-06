import csv, os

if not os.path.exists("my_usage.csv"):
    print("No usage logged yet. Run the agent first.")
    raise SystemExit

rows = list(csv.DictReader(open("my_usage.csv")))
print("LLM calls:", len(rows))
print("prompt:", sum(int(r["prompt"]) for r in rows))
print("completion:", sum(int(r["completion"]) for r in rows))
print("total:", sum(int(r["total"]) for r in rows))