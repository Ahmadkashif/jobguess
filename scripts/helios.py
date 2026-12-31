import io
import zipfile

from jobguess.logs import read


def gpu_jobs(path, cluster):
    with zipfile.ZipFile(path) as z, z.open(f"data/{cluster}/cluster_log.csv") as f:
        jobs, left = read(io.TextIOWrapper(f, "utf-8"))
    return [j for j in jobs if j.gpus > 0], left
