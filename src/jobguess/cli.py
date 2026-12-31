import argparse
import sys
from pathlib import Path

from .guess import Past, replay, size
from .logs import BadLog, Job, moment, read


def words(seconds):
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes"
    if seconds < 172800:
        return f"{seconds / 3600:.1f} hours"
    return f"{seconds / 86400:.1f} days"


def known(jobs, at):
    past = Past()
    for j in jobs:
        if j.submit > at:
            break
        past.send(j)
    past.move_to(at)
    return past


def describe(g):
    base = f"from {g.seen} earlier job{'s' * (g.seen != 1)} of this person, {g.same} with the same request" if g.seen else "this person has no ended jobs yet, so this is what jobs by everybody look like"
    return [f"likely run time:         {words(g.likely)}", f"safe limit:              {words(g.limit)}", f"chance of not completing: {g.trouble:.0%}", f"({base})"]


def backtest(jobs, share=0.8):
    """How the guesses would have done on the last part of a log, next to 'as long as the last job like this'."""
    first = int(len(jobs) * share)
    last, near, plain, under, right, n = Past(), 0, 0, 0, 0, 0
    for i, j in enumerate(jobs[:first]):
        last.send(j)
    for j, g in replay(jobs, first):
        last.move_to(j.submit)
        old = last.ended.get(j.user) or ()
        twin = next((o for o in old if o[2:] == (j.gpus, j.cpus, j.nodes)), old[0] if old else None)
        last.send(j)
        if g is None:
            continue
        n += 1
        x = size(j.ran)
        near += abs(size(g.likely) - x) <= 1
        plain += twin is not None and abs(twin[0] - x) <= 1
        under += x <= size(g.limit) + 1e-9
        right += (g.trouble > 0.5) != j.fine
    return n, near, plain, under, right


def main(argv=None):
    top = argparse.ArgumentParser(prog="jobguess", description="Guess how long a job on a shared computer will run, from what the same person ran before.")
    sub = top.add_subparsers(dest="do", required=True)
    s = sub.add_parser("guess", help="guess one new job")
    s.add_argument("log", help="a CSV log, or the output of sacct -P (- reads standard input)")
    s.add_argument("--user", required=True)
    s.add_argument("--gpus", type=int, default=0)
    s.add_argument("--cpus", type=int, default=1)
    s.add_argument("--nodes", type=int, default=1)
    s.add_argument("--at", help="pretend it is this time, such as '2026-01-20 09:00:00' (default: the end of the log)")
    s = sub.add_parser("test", help="see how the guesses would have done on the last fifth of your own log")
    s.add_argument("log")
    s = sub.add_parser("demo", help="run on a made-up log and write a page")
    s.add_argument("--out", type=Path, default=Path("demo"))
    a = top.parse_args(argv)
    if a.do == "demo":
        from .demo import run

        run(a.out)
        return 0
    try:
        if a.log == "-":
            jobs, left = read(sys.stdin)
        else:
            with open(a.log, encoding="utf-8", newline="") as f:
                jobs, left = read(f)
        if not jobs:
            raise BadLog("The log has no ended jobs.")
        if a.do == "guess":
            at = moment(a.at) if a.at else max(j.end for j in jobs)
            if at is None:
                raise BadLog("Write the time as 2026-01-20 09:00:00.")
            g = known(jobs, at).guess(Job(a.user, a.gpus, a.cpus, a.nodes, at))
            if g is None:
                raise BadLog("No job had ended by that time.")
            print("\n".join(describe(g)))
            return 0
    except (OSError, UnicodeDecodeError, BadLog) as e:
        print(e, file=sys.stderr)
        return 2
    n, near, plain, under, right = backtest(jobs)
    print(f"{len(jobs):,} ended jobs read" + (f", {left:,} rows left out because they never started or ended" if left else ""))
    if not n:
        print("Too few jobs to test.")
        return 0
    print(f"Tested on the last {n:,}, each time using only jobs that had already ended:")
    print(f"  within a factor of two:             {near / n:.1%}")
    print(f"  the same, by the last job like it:  {plain / n:.1%}")
    print(f"  finished under the safe limit:      {under / n:.1%}")
    print(f"  completed or not, guessed right:    {right / n:.1%}")
    return 0
