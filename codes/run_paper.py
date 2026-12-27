"""Run the complete CogniCity model for the ten population parts of both districts.

Calls CogniCity() unchanged. The per-family process pools are replaced by an in-process
executor so that every run is seeded and reproducible; parts run in parallel instead.

    PYTHONHASHSEED=0 python run_paper.py --results paper_v2 --workers 2
"""
import argparse, os, random, sys, time, traceback
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

CASES = ["Oog in Al", "Kanaleneiland"]
PARTS = [f"s0{i}" for i in range(1, 11)]
SEED = 20261227


class SerialExecutor:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def submit(self, fn, *a, **k):
        f = Future()
        try: f.set_result(fn(*a, **k))
        except Exception as e: f.set_exception(e)
        return f


def add_caches(VC):
    """Speed only: same functions, called with the few buildings each trip needs, results memoised."""
    find, dist = VC.find_p2, VC.distime_calculation
    near, coord = {}, {}
    def find_p2(poi_B, p2s, pop_building):
        if (poi_B, p2s) not in near: near[poi_B, p2s] = find(poi_B, p2s, pop_building)
        return near[poi_B, p2s]
    def distime_calculation(networks_map, complete_trip, pop_building, *a, **k):
        if not coord:
            d = pop_building[["osm_id", "lon", "lat"]].dropna(subset=["lon", "lat"]).drop_duplicates("osm_id")
            coord.update(zip(d.osm_id, zip(d.lon, d.lat)))
        ids = {i for step in complete_trip for i in step if i in coord}
        few = pd.DataFrame([(i, *coord[i]) for i in ids], columns=["osm_id", "lon", "lat"])
        return dist(networks_map, complete_trip, few, *a, **k)
    VC.find_p2, VC.distime_calculation = find_p2, distime_calculation


def job(args):
    case, part, out = args
    import CogniCity as C
    from subcodes import Documents_initialisation as DI, Daily_schedule_definition as DS
    from subcodes import todo_list as TL, vehicle_choice_model as VC
    TL.ProcessPoolExecutor = VC.ProcessPoolExecutor = SerialExecutor
    add_caches(VC)
    original = DI.paths_initialization
    def paths_initialization(study_area, scenario):  # read data/<part>, write results/<out>/<part>
        paths, sm = original(study_area, scenario)
        paths["results"] = paths["main"] / "results" / out / part
        os.makedirs(paths["results"], exist_ok=True)
        return paths, sm
    DI.paths_initialization = paths_initialization
    k = CASES.index(case) * 100 + PARTS.index(part)
    random.seed(SEED + k); np.random.seed(SEED + k)
    t = time.time(); log = Path(C.__file__).resolve().parent.parent / "results" / out / "logs"
    os.makedirs(log, exist_ok=True)
    with open(log / f"{case}_{part}.log", "w", encoding="utf-8") as fh, redirect_stdout(fh), redirect_stderr(fh):
        try: C.CogniCity(0, case, False, part, ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]); ok = "ok"
        except BaseException: traceback.print_exc(); ok = "ERROR"
    return case, part, ok, round(time.time() - t)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--results", default="paper_v2"); a.add_argument("--workers", type=int, default=2)
    a.add_argument("--only", nargs="*", help="e.g. 'Oog in Al:s01'")
    a = a.parse_args()
    J = [(c, p, a.results) for c in CASES for p in PARTS]
    res = Path(__file__).resolve().parent.parent / "results" / a.results
    for c, p, _ in list(J):  # keep finished parts, restart interrupted ones from scratch
        if (res / p / f"{c}_daily_total_stats_inferred_24.xlsx").exists(): J.remove((c, p, a.results))
        else: [f.unlink() for f in (res / p).glob(f"{c}_*.xlsx")]
    if a.only: J = [j for j in J if f"{j[0]}:{j[1]}" in a.only]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for r in ex.map(job, J): print(*r, flush=True)
