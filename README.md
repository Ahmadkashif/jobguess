# jobguess

Teams share expensive computers, and when nobody knows how long a job will run, it is hard to plan what comes next. jobguess reads the log of earlier jobs and gives each new job a likely run time, a safe limit, and the chance that it won't complete.

![The demo page](demo/screenshot.png)

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```sh
uv run jobguess demo                                        # writes demo/index.html
uv run jobguess test  my-log.csv                            # how it would have done on your own log
uv run jobguess guess my-log.csv --user anna --gpus 4 --cpus 32
```

The log is a CSV file with the columns `user, state, submit_time, start_time, end_time` and, if you have them, `gpu_num, cpu_num, node_num`. On a Slurm cluster this makes one:

```sh
sacct -a -X -P --format=User,State,Submit,Start,End,ReqCPUS,NNodes,ReqTRES > my-log.txt
```

## How it works

Every earlier job of the same person that has already ended casts a vote for its own run time.

- Newer jobs count more, and jobs with another number of GPUs, CPUs or machines count less.
- A few jobs by everybody get a small vote, which is all there is for somebody new.
- The guess is the middle of the busiest stretch of votes. It is not an average, because a person who runs 2-minute tests and 14-hour trainings has no use for 7 hours.
- The safe limit has 93.5% of the votes below it, and is at least 1.2 times the guess.
- The chance of not completing is the share of votes from jobs that failed or were cancelled.

Six settings, such as how fast old jobs fade, were chosen on one cluster. There is no other training, no language model, and no dependency.

## Results

Measured on [Helios](https://github.com/S-Lab-System-Group/HeliosData), real logs of GPU clusters from 2020. The settings were chosen on the cluster Venus. The other three were not used while building, and the last fifth of each log is the test. Every guess uses only jobs that had ended when the new job was sent in.

How often the guess is within a factor of two of the real run time:

| Cluster | Jobs | One number for all | Last job like it | jobguess | Lead in points (95% interval) |
|---|---|---|---|---|---|
| Earth | 85,430 | 17.1% | 83.0% | **85.9%** | 2.9 (2.5 to 5.4) |
| Saturn | 139,780 | 27.6% | 72.5% | **76.7%** | 4.2 (2.1 to 8.0) |
| Uranus | 65,824 | 30.1% | 52.8% | **59.3%** | 6.5 (4.9 to 8.3) |

"Last job like it" takes the run time of the person's last ended job with the same request. It was the strongest simple guess while tuning. On Earth the middle of the last 20 jobs did a little better, with 83.5%. Such guesses are hard to beat: most of the skill is in knowing who sent the job. The intervals come from drawing whole people, since one person can send thousands of jobs.

| Cluster | More than 10 times off | Finished under the safe limit | Outcome guessed right | Outcome, last job like it |
|---|---|---|---|---|
| Earth | 7.3% | 92.0% | 90.5% | 89.3% |
| Saturn | 10.5% | 92.1% | 86.1% | 85.2% |
| Uranus | 19.7% | 88.1% | 74.9% | 73.0% |

The lead in outcomes is small, and on Earth it could be luck (1.2 points, from 0.0 below to 1.4 above). The chances themselves are mostly honest: where jobguess says about 95% in Saturn, 94% don't complete. In Uranus it is too gloomy at the top, saying 88% where 76% don't.

The safe limit had no minimum at first. After the test I saw that it could equal the guess, and added the factor of 1.2. Before that it covered 90.3%, 91.0% and 87.9%. The other numbers did not change.

## Limits

- **It does not schedule anything.** I didn't measure how much waiting or idle time the guesses would save.
- In Uranus one guess in five is more than ten times off. Don't end jobs at the limit without a warning: about one in ten would be stopped too early.
- "Not completing" includes jobs that people cancelled themselves.
- It doesn't know what a job does, only who sent it and what was asked for. A job's name or script would help, and the public data has neither.
- Four clusters of one company in 2020. Run `jobguess test` on your own log first.
- To compare run times, 60 seconds are added to both sides, so that 5 and 15 seconds count as close.

## Tests

```sh
uv run pytest
uv run python scripts/study.py data/helios.zip Earth Saturn Uranus    # after downloading data.zip
```

## Data

Helios is under CC BY 4.0 and is not in this repo. See [DATA_LICENSES.md](DATA_LICENSES.md). The people and jobs in the demo are made up. The code is MIT.
