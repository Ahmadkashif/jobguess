"""Reads a log of finished jobs: a CSV file, or what Slurm's sacct prints with -P."""

import csv
import re
import time
from calendar import timegm
from dataclasses import dataclass

NAMES = {
    "user": ["user"], "gpus": ["gpu_num", "gpus", "reqgres", "reqtres", "alloctres"], "cpus": ["cpu_num", "cpus", "reqcpus", "ncpus"], "nodes": ["node_num", "nodes", "reqnodes", "nnodes"],
    "state": ["state"], "submit": ["submit_time", "submit"], "start": ["start_time", "start"], "end": ["end_time", "end"], "ran": ["duration", "elapsedraw", "seconds"],
}  # fmt: skip
NEEDED = ("user", "state", "submit", "start", "end")


class BadLog(ValueError):
    pass


@dataclass(slots=True)
class Job:
    user: str
    gpus: int
    cpus: int
    nodes: int
    submit: float
    start: float = 0.0
    end: float = 0.0
    ran: float = 0.0  # seconds
    state: str = ""

    @property
    def fine(self):
        return self.state == "COMPLETED"


def moment(text):
    """Seconds, from 2020-06-09 18:41:01 or 2020-06-09T18:41:01. None when there is none."""
    text = (text or "").strip()
    if len(text) < 19 or not text[0].isdigit():
        return None
    try:
        return timegm((int(text[:4]), int(text[5:7]), int(text[8:10]), int(text[11:13]), int(text[14:16]), int(text[17:19])))
    except ValueError:
        return None


def stamp(seconds):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(seconds))


def count(text, gpu=False):
    text = (text or "").strip()
    if gpu and "=" in text:
        m = re.search(r"gres/gpu=(\d+)", text)
        return int(m[1]) if m else 0
    m = re.match(r"\d+", text)
    return int(m[0]) if m else 0


def read(lines):
    """(jobs that ended, in the order they were sent, how many rows were left out)."""
    lines = iter(lines)
    head = next(lines, "").lstrip("\ufeff")
    mark = "|" if head.count("|") > head.count(",") else ","
    columns = [c.strip().lower() for c in next(csv.reader([head], delimiter=mark), [])]
    at = {k: next((columns.index(n) for n in names if n in columns), None) for k, names in NAMES.items()}
    lost = [k for k in NEEDED if at[k] is None]
    if lost:
        raise BadLog(f"The log has no column for: {', '.join(lost)}. The first line must name the columns.")
    out, left = [], 0
    for row in csv.reader(lines, delimiter=mark):
        if not row:
            continue
        get = lambda k: row[at[k]] if at[k] is not None and at[k] < len(row) else ""  # noqa: E731, B023
        submit, start, end = moment(get("submit")), moment(get("start")), moment(get("end"))
        if submit is None or start is None or end is None or end < start or not get("user"):
            left += 1
            continue
        out.append(Job(get("user"), count(get("gpus"), True), count(get("cpus")), max(count(get("nodes")), 1), submit, start, end, end - start, (get("state").split() or [""])[0].rstrip("+").upper()))
    out.sort(key=lambda j: j.submit)
    return out, left
