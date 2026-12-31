"""Scores jobguess and simple guesses on the last 20% of a cluster's log. Everybody sees only jobs that had already ended.

uv run python scripts/study.py data/helios.zip Venus [Earth ...] [--from 0.4 --to 0.8] [--save FILE]
"""

import argparse
import json
import random
import statistics
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from helios import gpu_jobs

from jobguess.guess import Past, settings, size


def simple(past, job, common):
    """name: (likely, limit, trouble) in sizes, from the same person's ended jobs."""
    old = past.ended.get(job.user) or ()
    if not old:
        return {"last job": (common, common + 3.33, False), "middle of 20": (common, common + 3.33, False), "one number": (common, common + 3.33, False), "last like this": (common, common + 3.33, False)}
    twin = next((o for o in old if o[2:] == (job.gpus, job.cpus, job.nodes)), old[0])
    ten = max(o[0] for o in list(old)[:10])
    return {"one number": (common, common + 3.33, False), "last job": (old[0][0], ten, not old[0][1]), "middle of 20": (statistics.median(o[0] for o in list(old)[:20]), ten, sum(o[1] for o in list(old)[:20]) * 2 < min(len(old), 20)),
            "last like this": (twin[0], ten, not twin[1])}  # fmt: skip


def run(jobs, a, b, s=None):
    n = len(jobs)
    first, last = int(n * a), int(n * b)
    common = size(statistics.median(j.ran for j in jobs[:first]))
    past, rows = Past(s), []
    for i, j in enumerate(jobs[:last]):
        past.move_to(j.submit)
        if i >= first:
            x, bad, g = size(j.ran), not j.fine, past.guess(j)
            row = {"jobguess": (abs(size(g.likely) - x), size(g.limit) - x, (g.trouble > 0.5) == bad, (g.trouble - bad) ** 2)}
            for k, (likely, limit, trouble) in simple(past, j, common).items():
                row[k] = (abs(likely - x), limit - x, trouble == bad, 0.0)
            rows.append((j.user, bad, g.trouble, row))
        past.send(j)
    return rows


def table(rows):
    out = {"jobs": len(rows), "not completed": sum(r[1] for r in rows) / len(rows)}
    for k in rows[0][3]:
        v = [r[3][k] for r in rows]
        out[k] = {"within 2x": sum(x[0] <= 1 for x in v) / len(v), "over 10x off": sum(x[0] > 3.3219 for x in v) / len(v), "under limit": sum(x[1] >= -1e-9 for x in v) / len(v),
                  "limit over run time, median": 2 ** statistics.median(x[1] for x in v), "outcome right": sum(x[2] for x in v) / len(v)}  # fmt: skip
    out["jobguess"]["squared error of the chance"] = sum(r[3]["jobguess"][3] for r in rows) / len(rows)
    bins = defaultdict(list)
    for _, bad, p, _ in rows:
        bins[min(int(p * 5), 4)].append((p, bad))
    out["chance said and seen"] = [[len(v), sum(p for p, _ in v) / len(v), sum(b for _, b in v) / len(v)] for _, v in sorted(bins.items())]
    # people send jobs in bursts, so the interval draws whole people
    by = defaultdict(lambda: [0, 0, 0])
    for user, _, _, row in rows:
        t = by[user]
        t[0] += 1
        t[1] += (row["jobguess"][0] <= 1) - (row["last like this"][0] <= 1)
        t[2] += row["jobguess"][2] - row["last like this"][2]
    people, r = list(by.values()), random.Random(0)
    for name, at in (("lead within 2x", 1), ("lead outcome", 2)):
        draws = []
        for _ in range(1000):
            some = r.choices(people, k=len(people))
            draws.append(sum(p[at] for p in some) / sum(p[0] for p in some))
        draws.sort()
        out[name] = [sum(p[at] for p in people) / len(rows), draws[25], draws[974]]
    out["people"] = len(people)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("zip")
    p.add_argument("cluster", nargs="+")
    p.add_argument("--from", dest="a", type=float, default=0.8)
    p.add_argument("--to", dest="b", type=float, default=1.0)
    p.add_argument("--limits", action="store_true")
    p.add_argument("--save", type=Path)
    o = p.parse_args()
    for c in o.cluster:
        jobs, left = gpu_jobs(o.zip, c)
        if o.limits:
            for lim in (0.9, 0.92, 0.94, 0.96):
                t = table(run(jobs, o.a, o.b, replace(settings(), limit=lim)))["jobguess"]
                print(lim, t["under limit"], t["limit over run time, median"])
            continue
        t = table(run(jobs, o.a, o.b)) | {"rows left out": left}
        print(c, json.dumps(t, indent=1))
        if o.save:
            old = json.loads(o.save.read_text()) if o.save.exists() else {}
            o.save.write_text(json.dumps(old | {c: t}, indent=1) + "\n")
