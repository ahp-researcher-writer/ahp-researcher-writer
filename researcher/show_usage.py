import csv, os
from collections import defaultdict

LOG = os.getenv("USAGE_LOG", "my_usage.csv")
if not os.path.exists(LOG):
    print("No usage logged yet. Run the agent first.")
    raise SystemExit

rows = list(csv.DictReader(open(LOG)))
for r in rows:
    for k in ("prompt", "completion", "total"):
        r[k] = int(r[k])

print(f"LLM calls: {len(rows)}  prompt: {sum(r['prompt'] for r in rows)}  "
      f"completion: {sum(r['completion'] for r in rows)}  total: {sum(r['total'] for r in rows)}")


def table(title, key):
    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        k = key(r)
        agg[k][0] += 1
        agg[k][1] += r["total"]
    print(f"\n{title}")
    for k, (n, t) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        print(f"  {k:<40} {n:>4} calls {t:>9} tokens")


table("Per run", lambda r: f"{r['run_id'] or '(no run id)'} ({r['agent']})")
table("Per node (which step)", lambda r: f"{r['agent']}/{r['node'] or '?'}")
table("Per phase (research, gaps)", lambda r: f"{r['run_id'] or '-'} | {r['phase'] or '-'}")