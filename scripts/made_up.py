"""Writes the made-up log for the demo. uv run python scripts/made_up.py > src/jobguess/data/made_up.csv"""

import random

from jobguess.logs import stamp

r = random.Random(4)
rows, t = [], 1_767_600_000  # 2026-01-05
for day in range(20):
    base = t + day * 86400
    rows.append(("night-trainer", 8, 64, base + 72000, r.gauss(6.2, 0.35) * 3600, "COMPLETED" if r.random() < 0.95 else "FAILED"))
    for _ in range(r.randint(2, 6)):
        rows.append(("quick-tester", 1, 8, base + r.randint(32000, 60000), r.lognormvariate(4.9, 0.6), "COMPLETED" if r.random() < 0.45 else "FAILED"))
    if day % 2:
        rows.append(("quick-tester", 4, 32, base + 63000, r.gauss(14, 2) * 3600, "COMPLETED" if r.random() < 0.8 else "CANCELLED"))
    for _ in range(r.randint(1, 3)):
        rows.append(("explorer", r.choice([1, 2, 4]), 16, base + r.randint(30000, 70000), r.lognormvariate(8.4, 1.7), r.choice(["COMPLETED", "CANCELLED", "FAILED"])))
print("user,gpu_num,cpu_num,node_num,state,submit_time,start_time,end_time")
for who, g, c, at, ran, state in sorted(rows, key=lambda x: x[3]):
    start = at + r.randint(0, 900)
    print(f"{who},{g},{c},1,{state},{stamp(at)},{stamp(start)},{stamp(start + max(int(ran), 5))}")
