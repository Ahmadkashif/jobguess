import json
from importlib.resources import files

from .cli import describe, known, words
from .guess import size
from .logs import Job, read

DATA = files("jobguess") / "data"
ASKS = [
    ("The same big job every night", "night-trainer", 8, 64),
    ("A quick test", "quick-tester", 1, 8),
    ("The same person, a long run", "quick-tester", 4, 32),
    ("Somebody who tries everything", "explorer", 2, 16),
    ("Somebody new", "newcomer", 1, 8),
]


def run(out):
    results = json.loads((DATA / "results.json").read_text())
    jobs, _ = read((DATA / "made_up.csv").read_text().splitlines())
    now = max(j.end for j in jobs)
    past, asks = known(jobs, now), []
    for title, user, gpus, cpus in ASKS:
        job = Job(user, gpus, cpus, 1, now)
        g = past.guess(job)
        print(f"{title}: {user}, {gpus} GPUs, {cpus} CPUs (made up)")
        print("  " + "\n  ".join(describe(g)))
        votes, seen, _ = past.votes(job)
        total = sum(w for _, w, _ in votes)
        asks.append({"title": title, "who": user, "gpus": gpus, "cpus": cpus, "likely": words(g.likely), "limit": words(g.limit), "x": round(size(g.likely), 3), "y": round(size(g.limit), 3), "trouble": round(g.trouble, 3), "seen": seen, "same": g.same,
                     "votes": [[round(x, 3), round(w / total, 5), fine, i < seen] for i, (x, w, fine) in enumerate(votes)]})  # fmt: skip
    print("\nRecorded test, last 20% of three real computer clusters. Guess within a factor of two of the real run time:")
    for c in ("Earth", "Saturn", "Uranus"):
        t = results[c]
        print(f"  {c:<7} {t['jobs']:>7,} jobs   last job like it {t['last like this']['within 2x']:.1%}   jobguess {t['jobguess']['within 2x']:.1%}")
    page = (DATA / "page.html").read_text()
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page.replace("/*DATA*/null", json.dumps({"asks": asks, "results": results}).replace("</", "<\\/")))
    print(f"\nWrote {out / 'index.html'}")
