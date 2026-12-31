import json
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

from jobguess.cli import backtest, known, main, words
from jobguess.guess import MINUTE, Past, busiest, level, replay, size
from jobguess.logs import BadLog, Job, count, moment, read, stamp

ROOT = Path(__file__).parents[1]
DATA = ROOT / "src/jobguess/data"
LOG = str(DATA / "made_up.csv")


def job(submit, ran, user="a", gpus=1, cpus=4, state="COMPLETED", wait=0):
    return Job(user, gpus, cpus, 1, submit, submit + wait, submit + wait + ran, ran, state)


def after(jobs, now, user="a", gpus=1, cpus=4):
    return known(jobs, now).guess(Job(user, gpus, cpus, 1, now))


# reading


def test_reads_csv_and_sacct():
    a, left = read(["user,gpu_num,cpu_num,node_num,state,submit_time,start_time,end_time", "u1,2,8,1,COMPLETED,2020-06-09 18:41:01,2020-06-09 18:42:01,2020-06-09 18:52:01", "u1,1,1,1,CANCELLED,2020-06-09 18:41:01,None,None"])
    b, _ = read(["JobID|User|ReqCPUS|NNodes|State|Submit|Start|End|ReqTRES", "7|u1|8|1|COMPLETED|2020-06-09T18:41:01|2020-06-09T18:42:01|2020-06-09T18:52:01|billing=8,cpu=8,gres/gpu=2,mem=4G,node=1"])
    assert a == b and left == 1
    assert (a[0].ran, a[0].gpus, a[0].cpus) == (600, 2, 8)
    c, _ = read(["User|State|Submit|Start|End", "u|CANCELLED by 1001|2020-06-09T18:41:01|2020-06-09T18:41:01|2020-06-09T18:41:09", "u|FAILED|x|Unknown|Unknown"])
    assert c[0].state == "CANCELLED" and not c[0].fine


def test_refuses_a_log_without_the_needed_columns():
    for lines in ([], ["a,b,c", "1,2,3"]):
        with pytest.raises(BadLog, match="no column for: user"):
            read(lines)


def test_time_and_counts():
    assert stamp(moment("2024-02-29T23:59:58")) == "2024-02-29 23:59:58"
    assert moment("Unknown") is None and moment("") is None
    assert (count("gres/gpu:a100=2,cpu=3", True), count("cpu=3,gres/gpu=4", True), count("16")) == (0, 4, 16)


# guessing


def test_a_steady_person_gets_a_steady_guess():
    g = after([job(i * 1000, 600 + i) for i in range(20)], 10**6)
    assert 600 <= g.likely <= 620 and g.limit >= 1.2 * g.likely and g.trouble == 0 and (g.seen, g.same) == (20, 20)


def test_the_request_matters():
    jobs = [job(i * 1000, 120, gpus=1) for i in range(20)] + [job(i * 1000 + 5, 36000, gpus=8, cpus=64) for i in range(5)]
    assert after(jobs, 10**6, gpus=1).likely < 200
    assert after(jobs, 10**6, gpus=8, cpus=64).likely > 30000


def test_newer_jobs_count_more():
    jobs = [job(i * 1000, 60) for i in range(5)] + [job(10**5 + i * 40000, 20000) for i in range(5)]
    assert after(jobs, 10**6).likely > 15000


def test_only_ended_jobs_are_known():
    """The hard one: a job sent earlier that is still running must not give away its run time."""
    past = Past()
    past.send(job(0, 100))
    past.send(job(10, 50000))
    past.move_to(200)
    assert past.guess(Job("a", 1, 4, 1, 200)).seen == 1
    past.move_to(50010)
    assert past.guess(Job("a", 1, 4, 1, 50010)).seen == 2


def test_the_future_does_not_change_a_guess():
    r = random.Random(1)
    jobs = sorted((job(r.randint(0, 10**5), r.randint(1, 10**5), r.choice("abc"), r.choice([1, 2]), state=r.choice(["COMPLETED", "FAILED"])) for _ in range(300)), key=lambda j: j.submit)
    whole = [g for _, g in replay(jobs)]
    cut = [g for _, g in replay(jobs[:200])]
    assert whole[:200] == cut
    now = jobs[200].submit
    blind = [j if j.end <= now else job(j.submit, 10**7, j.user, j.gpus, state="FAILED") for j in jobs[:200]]
    assert known(blind, now).guess(jobs[200]) == known(jobs[:200], now).guess(jobs[200])


def test_chance_of_trouble_follows_the_past():
    bad = [job(i * 1000, 60, state="FAILED") for i in range(20)]
    assert after(bad, 10**6).trouble > 0.95


def test_a_new_person_gets_everybodys_jobs():
    g = after([job(i * 1000, 300, user="b") for i in range(50)], 10**6)
    assert g.seen == 0 and 250 < g.likely < 350
    assert Past().guess(Job("a", 1, 1, 1, 0)) is None


def test_busiest_window_beats_the_middle():
    votes = sorted((size(x), 1.0, True) for x in (10, 12, 14, 3000, 3100, 3200, 3300))
    assert size(3000) <= busiest(votes, 1.0) <= size(3300)
    r = random.Random(0)
    for _ in range(200):
        v = sorted((r.uniform(5, 20), r.random(), True) for _ in range(r.randint(1, 12)))
        c = busiest(v, 1.0)
        most = max(sum(w for y, w, _ in v if x <= y <= x + 2) for x, _, _ in v)
        assert sum(w for y, w, _ in v if abs(y - c) <= 1 + 1e-9) == pytest.approx(most)
    assert level([(1, 1, True), (2, 1, True)], 1) == 1
    assert 2 ** size(0) == pytest.approx(MINUTE)


# using it


def test_commands(capsys):
    assert main(["guess", LOG, "--user", "night-trainer", "--gpus", "8", "--cpus", "64"]) == 0
    assert "6.4 hours" in capsys.readouterr().out
    assert main(["guess", LOG, "--user", "x", "--at", "2020-01-01 00:00:00"]) == 2
    assert main(["guess", LOG, "--user", "x", "--at", "soon"]) == 2
    assert main(["test", LOG]) == 0
    assert "within a factor of two" in capsys.readouterr().out
    assert main(["test", LOG + "x"]) == 2


def test_backtest_counts():
    n, near, plain, under, right = backtest([job(i * 1000, 600) for i in range(100)])
    assert (n, near, plain, under, right) == (20, 20, 20, 20, 20)


def test_words():
    assert [words(x) for x in (5, 600, 7200, 200000)] == ["5 seconds", "10 minutes", "2.0 hours", "2.3 days"]


def test_demo_page_is_self_contained(tmp_path):
    p = subprocess.run([sys.executable, "-c", f"from jobguess.cli import main; main(['demo','--out',{str(tmp_path)!r}])"], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    page = (tmp_path / "index.html").read_text().replace("http://www.w3.org/2000/svg", "")
    assert not re.search(r"https?://|src=|@import|url\(", page) and "made up" in page


def test_no_real_person_code_is_in_the_package():
    text = "".join(p.read_text() for p in DATA.iterdir()) + (ROOT / "README.md").read_text()
    assert not re.search(r"\bu[A-Za-z0-9]{4}\b", re.sub(r"\b(usual|usage|under|users|using|until)\b", "", text))


def test_readme_numbers_match_the_results():
    readme = (ROOT / "README.md").read_text()
    r = json.loads((DATA / "results.json").read_text())
    for c in ("Earth", "Saturn", "Uranus"):
        t = r[c]
        row = next(x for x in readme.splitlines() if x.startswith(f"| {c}"))
        for x in (t["one number"], t["last like this"], t["jobguess"]):
            assert f"{x['within 2x']:.1%}" in row
        assert f"{t['jobs']:,}" in row and "{:.1f} ({:.1f} to {:.1f})".format(*(100 * x for x in t["lead within 2x"])) in row
        for k in ("over 10x off", "under limit", "outcome right"):
            assert f"{t['jobguess'][k]:.1%}" in readme
