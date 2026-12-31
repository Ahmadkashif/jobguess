# Spec

**User:** someone who runs a shared computer, or who waits for a place on it.

## Acceptance criteria

1. Reads a CSV log or the output of Slurm's `sacct -P`, and leaves out jobs that never ran.
2. For a new job, gives a likely run time, a safe limit and the chance of not completing, and says how many earlier jobs that rests on.
3. Uses only jobs that had ended at that moment. Nothing later can change a guess.
4. Tells apart one person's short and long jobs by what they ask for.
5. Beats the strongest simple guess, the last job like it, on clusters not used while building.
6. About nine in ten jobs finish under the safe limit.
7. `test` shows how it would have done on the user's own log.

## Out of scope

Scheduling, ending jobs, guessing waiting times, and reading a job's script.
