# Data sources

## Helios cluster traces

- Source: https://github.com/S-Lab-System-Group/HeliosData, file `data.zip` (36.4 MB), four clusters, April to September 2020.
- Made by: S-Lab System Group and SenseTime. Paper: Hu and others, "Characterization and Prediction of Deep Learning Workloads in Large-Scale GPU Datacenters", SC '21, https://doi.org/10.1145/3458817.3476223
- Licence, first line of `LICENSE.txt` there: "Attribution 4.0 International" (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).
- **Also to know:** the README there says "We encourage anyone to use the traces for academic purposes". The licence itself doesn't limit the use to that. If you plan a commercial use, read both.
- Fetched: 2026-12-31, as one download.
- In this repo: no rows of the data. Only scores for whole clusters (`src/jobguess/data/results.json`) and six settings chosen on the cluster Venus (`settings.json`).
- People appear in the data only as codes. The codes were used to group jobs. None is shown or kept here.
- Changes made: only jobs that asked for at least one GPU were used.

## Made-up data

`src/jobguess/data/made_up.csv` comes from `scripts/made_up.py`. The people and jobs in it are invented.
