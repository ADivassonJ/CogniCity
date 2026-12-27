"""
Family-by-family distribution of the work.

The shared data (the 'context': buildings, citizens, maps) are sent only once
to each process, and each task carries only the data of its own family.

"""
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

from tqdm import tqdm

# Below this number of families, starting processes costs more than it saves
MIN_ITEMS_FOR_POOL = 5000

_CONTEXT = None
_FUNCTION = None


def _init_worker(function, context):
    global _CONTEXT, _FUNCTION
    _FUNCTION, _CONTEXT = function, context
    # Each process needs its own random state: on Linux they all inherit the same one
    import random
    import numpy as np
    random.seed()
    np.random.seed()


def _run_one(item):
    return _safe_call(_FUNCTION, _CONTEXT, item)


def _safe_call(function, context, item):
    """Return (result, None) or (None, error text)."""
    try:
        return function(context, item), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def run_by_family(function, context, items, desc, n_jobs=None, strict=False):
    """
    Run function(context, item) for each item = (family_name, data).
    Return the results in the same order as 'items'.
    n_jobs: None = automatic; 1 = no processes; N = N processes.
    strict: True = stop everything if a family fails; False = warn and skip it.
    """
    if n_jobs is None:
        n_jobs = 1 if len(items) < MIN_ITEMS_FOR_POOL else max(1, (os.cpu_count() or 2) - 1)

    if n_jobs == 1:
        outcomes = [_safe_call(function, context, item) for item in tqdm(items, desc=desc)]
    else:
        chunk = max(1, len(items) // (n_jobs * 8))
        # 'spawn' works the same on Windows, Mac and Linux
        with ProcessPoolExecutor(n_jobs, multiprocessing.get_context('spawn'), initializer=_init_worker, initargs=(function, context)) as pool:
            outcomes = list(tqdm(pool.map(_run_one, items, chunksize=chunk), total=len(items), desc=desc))

    results = []
    for (name, _), (result, error) in zip(items, outcomes):
        if error and strict:
            raise RuntimeError(f"Failure in family '{name}': {error}")
        elif error:
            print(f"[ERROR] family '{name}': {error}")
        else:
            results.append(result)
    return results
