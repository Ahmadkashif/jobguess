# Status

**State:** done.

**Tests:** `uv run pytest` from a clean copy: 17 passed.

**Demo:** `uv run jobguess demo`, offline, under a second, writes `demo/index.html`.

| Criterion | Evidence |
|---|---|
| 1. Reads logs | `test_reads_csv_and_sacct`, `test_refuses_a_log_without_the_needed_columns` |
| 2. Three answers and their basis | `test_a_steady_person_gets_a_steady_guess`, `test_commands` |
| 3. Nothing from the future | `test_only_ended_jobs_are_known`, `test_the_future_does_not_change_a_guess` |
| 4. Short and long jobs | `test_the_request_matters` |
| 5. Beats the last job like it | `scripts/study.py`: by 2.9, 4.2 and 6.5 points on Earth, Saturn and Uranus, `test_readme_numbers_match_the_results` |
| 6. Safe limit | 92.0%, 92.1% and 88.1% |
| 7. Own log | `test_commands`, `test_backtest_counts` |

The page was viewed at 1000 and 500 pixels wide.

**Known gaps**

- No scheduling was tried, so time saved is not measured.
- The factor of 1.2 in the safe limit was added after the test. The README gives the numbers before and after.
- The last fifth of Venus had been looked at for simple guesses before the build. It is not in the headline.
- `sacct` output was tested with made-up lines, not on a real Slurm cluster.
