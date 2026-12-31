"""Guesses a job's run time from the jobs the same person ran before.

Every earlier job that has ended casts a vote for its own run time. Newer jobs and jobs with the same request count more.
A few jobs by everybody stand in for people without a past.
"""

import heapq
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

MINUTE = 60.0  # added to both sides when run times are compared, so that a few seconds don't matter
ROOM = 1.2  # a limit leaves at least this much room above the guess
KEEP = 60  # earlier jobs of one person that are looked at


@dataclass(frozen=True)
class Settings:
    age: float = 1.0  # how fast the vote of an older job fades: (place in line) ** -age
    gpus: float = 0.3  # the vote is multiplied by this if the number of GPUs differs
    cpus: float = 0.5
    nodes: float = 0.5
    crowd: float = 0.3  # the total vote of everybody's jobs
    width: float = 1.0  # the guess is the middle of the busiest window, this many doublings to each side
    limit: float = 0.9  # share of votes below the safe limit


@cache
def settings():
    return Settings(**json.loads((files("jobguess") / "data/settings.json").read_text()))


@dataclass
class Guess:
    likely: float  # seconds
    limit: float  # seconds
    trouble: float  # chance that it doesn't complete, 0 to 1
    seen: int  # earlier jobs of this person that were used
    same: int  # those with the same request


def size(seconds):
    return math.log2(seconds + MINUTE)


def seconds(x):
    return max(2**x - MINUTE, 0.0)


class Past:
    """All that is known at one moment. Jobs become visible only once they have ended."""

    def __init__(self, s=None):
        self.s = s or settings()
        self.waiting = []  # jobs that have not ended yet
        self.ended = defaultdict(lambda: deque(maxlen=KEEP))
        self.crowd = defaultdict(lambda: deque(maxlen=200))
        self.n = 0

    def send(self, job):
        self.n += 1
        heapq.heappush(self.waiting, (job.end, self.n, job))

    def move_to(self, now):
        while self.waiting and self.waiting[0][0] <= now:
            _, n, j = heapq.heappop(self.waiting)
            self.ended[j.user].appendleft((size(j.ran), j.fine, j.gpus, j.cpus, j.nodes))
            if n % 5 == 0:  # a sample is enough
                self.crowd[min(j.gpus, 9)].append((size(j.ran), j.fine))

    def votes(self, job):
        """[(size, weight, went fine)] for one job, and how many come from the same person and the same request."""
        s, out, same = self.s, [], 0
        past = self.ended.get(job.user, ())
        for i, (x, fine, g, c, m) in enumerate(past, 1):
            w = i**-s.age
            w *= (1 if g == job.gpus else s.gpus) * (1 if c == job.cpus else s.cpus) * (1 if m == job.nodes else s.nodes)
            same += g == job.gpus and c == job.cpus and m == job.nodes
            out.append((x, w, fine))
        crowd = self.crowd.get(min(job.gpus, 9)) or next((c for c in self.crowd.values() if c), ())
        if crowd:
            part = s.crowd / len(crowd)
            out += [(x, part, fine) for x, fine in crowd]
        return out, len(past), same

    def guess(self, job):
        votes, seen, same = self.votes(job)
        if not votes:
            return None
        votes.sort()
        total = sum(w for _, w, _ in votes)
        likely = seconds(busiest(votes, self.s.width))
        limit = max(seconds(level(votes, total * self.s.limit)), likely * ROOM)
        return Guess(likely, limit, sum(w for _, w, fine in votes if not fine) / total, seen, same)


def level(votes, want):
    run = 0
    for x, w, _ in votes:
        run += w
        if run >= want - 1e-12:
            return x
    return votes[-1][0]


def busiest(votes, width):
    """The middle of the votes in the window that holds the most. Votes must be sorted."""
    best, most, lo, inside = (0, 0), -1.0, 0, 0.0
    for hi, (x, w, _) in enumerate(votes):
        inside += w
        while x - votes[lo][0] > 2 * width:
            inside -= votes[lo][1]
            lo += 1
        if inside > most + 1e-12:
            most, best = inside, (lo, hi)
    lo, hi = best
    middle = level(votes[lo : hi + 1], most / 2)
    # keep the whole window within reach
    return min(max(middle, votes[hi][0] - width), votes[lo][0] + width)


def replay(jobs, first=0, s=None):
    """Goes through a log in time order. Yields (job, guess) from `first` on, using only what had ended by then."""
    past = Past(s)
    for i, j in enumerate(jobs):
        past.move_to(j.submit)
        if i >= first:
            yield j, past.guess(j)
        past.send(j)
