"""Run the complete model for the ten population parts of both districts, with a fixed seed.

    python run_paper.py --thresholds survey --results paper_v3_survey --workers 2
The schedules depend only on the seed, so runs with different thresholds use the same daily activities.
"""
import argparse, os, time, traceback
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ["Oog in Al", "Kanaleneiland"]
PARTS = [f"s0{i}" for i in range(1, 11)]
SEED = 20261227


def job(args):
    case, part, out, thresholds, seed = args
    from CogniCity import CogniCity
    t = time.time(); log = ROOT / "results" / out / "logs"; os.makedirs(log, exist_ok=True); ok = "ok"
    with open(log / f"{case}_{part}.log", "w", encoding="utf-8") as fh, redirect_stdout(fh), redirect_stderr(fh):
        try:
            CogniCity(0, case, False, part, n_jobs=1, seed=seed + CASES.index(case) * 100 + PARTS.index(part),
                      results_folder=str(ROOT / "results" / out / part), thresholds=thresholds)
        except BaseException:
            traceback.print_exc(); ok = "ERROR"
    return case, part, ok, round(time.time() - t)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--thresholds", default="survey"); a.add_argument("--results", required=True)
    a.add_argument("--workers", type=int, default=2); a.add_argument("--seed", type=int, default=SEED)
    a = a.parse_args()
    J = [(c, p, a.results, a.thresholds, a.seed) for c in CASES for p in PARTS
         if not (ROOT / "results" / a.results / p / f"{c}_daily_total_stats_inferred_24.xlsx").exists()]
    for c, p, out, *_ in J:  # interrupted parts start again from scratch
        for f in (ROOT / "results" / out / p).glob(f"{c}_*"): f.unlink()
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for r in ex.map(job, J): print(*r, flush=True)
