"""Chooses the settings on the Venus cluster: learning from the start, scored on jobs from 40% to 80% of the log.

uv run python scripts/tune.py data/helios.zip
"""

import json
import random
import sys
from dataclasses import asdict, replace
from multiprocessing import Pool

from helios import gpu_jobs

from jobguess.guess import Settings, replay, size

JOBS = None


def loss(s):
    n = len(JOBS)
    near = far = under = brier = k = 0
    for j, g in replay(JOBS[int(n * 0.35) : int(n * 0.8)], int(n * 0.05), s):
        k += 1
        d = abs(size(j.ran) - size(g.likely))
        near += d <= 1
        far += d > 3.33
        under += j.ran <= g.limit
        brier += (g.trouble - (not j.fine)) ** 2
    return {"near": near / k, "far": far / k, "under": under / k, "brier": brier / k}


def value(r):
    return r["near"] - 0.5 * r["far"] - r["brier"]


if __name__ == "__main__":
    JOBS, _ = gpu_jobs(sys.argv[1], "Venus")
    r = random.Random(0)
    best = Settings()
    with Pool(6) as pool:
        top = loss(best)
        print("start", top)
        for turn in range(12):
            tries = []
            for _ in range(12):
                s = best
                for k in r.sample(["age", "gpus", "cpus", "nodes", "crowd", "width"], 2):
                    v = getattr(s, k) * r.choice([0.5, 0.7, 0.85, 1.2, 1.4, 2])
                    s = replace(s, **{k: round(min(v, 1.0) if k in ("gpus", "cpus", "nodes") else v, 3)})
                tries.append(s)
            for s, res in zip(tries, pool.map(loss, tries)):
                if value(res) > value(top):
                    best, top = s, res
            print(turn, round(value(top), 4), top, best, flush=True)
    print(json.dumps(asdict(best)))
