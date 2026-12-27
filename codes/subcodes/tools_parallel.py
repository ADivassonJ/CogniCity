"""
Reparto del trabajo familia a familia.

Antes, cada familia enviaba a los procesos una copia completa de todos los
edificios, ciudadanos y mapas. Ahora los datos comunes (el 'context') se envían
una sola vez por proceso, y cada tarea lleva solo los datos de su familia.
"""
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

from tqdm import tqdm

# Por debajo de este número de familias arrancar procesos cuesta más de lo que ahorra
MIN_ITEMS_FOR_POOL = 5000

_CONTEXT = None
_FUNCTION = None


def _init_worker(function, context):
    global _CONTEXT, _FUNCTION
    _FUNCTION, _CONTEXT = function, context
    # Cada proceso necesita su propio azar: en Linux heredan todos el mismo estado
    import random
    import numpy as np
    random.seed()
    np.random.seed()


def _run_one(item):
    return _safe_call(_FUNCTION, _CONTEXT, item)


def _safe_call(function, context, item):
    """Devuelve (resultado, None) o (None, texto del error)."""
    try:
        return function(context, item), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def run_by_family(function, context, items, desc, n_jobs=None, strict=False):
    """
    Ejecuta function(context, item) para cada item = (nombre_familia, datos).
    Devuelve los resultados en el mismo orden que 'items'.
    n_jobs: None = decidir solo; 1 = sin procesos; N = N procesos.
    strict: True = si una familia falla se detiene todo; False = se avisa y se omite.
    """
    if n_jobs is None:
        n_jobs = 1 if len(items) < MIN_ITEMS_FOR_POOL else max(1, (os.cpu_count() or 2) - 1)

    if n_jobs == 1:
        outcomes = [_safe_call(function, context, item) for item in tqdm(items, desc=desc)]
    else:
        chunk = max(1, len(items) // (n_jobs * 8))
        # 'spawn' funciona igual en Windows, Mac y Linux
        with ProcessPoolExecutor(n_jobs, multiprocessing.get_context('spawn'), initializer=_init_worker, initargs=(function, context)) as pool:
            outcomes = list(tqdm(pool.map(_run_one, items, chunksize=chunk), total=len(items), desc=desc))

    results = []
    for (name, _), (result, error) in zip(items, outcomes):
        if error and strict:
            raise RuntimeError(f"Fallo en la familia '{name}': {error}")
        elif error:
            print(f"[ERROR] familia '{name}': {error}")
        else:
            results.append(result)
    return results
