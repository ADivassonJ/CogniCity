"""
Lo que comparten todos los scripts de esta carpeta: rutas, dónde están los
resultados y cálculos que antes estaban copiados en varios archivos.

Las rutas se calculan a partir de dónde está este archivo, así que funcionan en
cualquier ordenador. Uso:   from comun import DATA, RESULTS, PARTS
"""
import sys
from importlib.util import find_spec
from pathlib import Path

import pandas as pd

# pd.read_excel usa el lector rápido (unas 5 veces más) en todos los scripts
if find_spec("python_calamine"):
    pd.options.io.excel.xlsx.reader = "calamine"

REPO = Path(__file__).resolve().parents[3]      # carpeta CogniCity
DATA = REPO / "data"
RESULTS = REPO / "results"

DOWNLOADS = Path.home() / "Downloads"
DESKTOP = Path.home() / "Desktop"

# Mapa de población europeo (JRC). Está fuera del repositorio, junto a él
CENSUS_TIF = REPO.parent / "SUMODO" / "planet_data" / "JRC-ESTAT_Census_Population_2021_100m.tif"

# Las 10 partes en que se divide la población de un barrio. Cada persona está en
# una sola parte: el barrio es la SUMA de todas. Ojo, la última es s010, no s10.
PARTS = [f"s0{i}" for i in range(1, 11)]

# Resultados por parte: results/sXX si existen; si no, los archivados en results/paper_v3_survey/sXX
SIM_RESULTS = RESULTS
if not any(any((RESULTS / p).glob("*_schedule_vehicle.xlsx")) for p in PARTS) and (RESULTS / "paper_v3_survey").is_dir():
    SIM_RESULTS = RESULTS / "paper_v3_survey"

sys.path.insert(0, str(REPO / "codes"))         # para poder usar los módulos del modelo


def _first_existing(candidates, what):
    for path in candidates:
        if path.exists():
            return path
    tried = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"No encuentro {what}. He buscado en:\n  {tried}")


def find_result(filename, part=None, area=None, base=None):
    """
    Ruta de un Excel de resultados. Admite las dos estructuras que se han usado:
    results/<parte>/<archivo> y results/<parte>/<barrio>/<archivo>.
    """
    base = Path(base) if base else None
    if part is None:
        folders = [base or RESULTS, SIM_RESULTS / PARTS[0]]
    else:
        folders = [(base or SIM_RESULTS) / part]
    if area:
        folders += [f / area for f in folders]
    return _first_existing([f / filename for f in folders], filename)


def population_dir(area, scenario=None):
    """Carpeta de población de un barrio, con o sin carpeta de escenario."""
    scenarios = [scenario] if scenario else [None, "s0", PARTS[0]]
    folders = [(DATA / s if s else DATA) / area / "population" for s in scenarios]
    return _first_existing([f / "pop_building.parquet" for f in folders], f"la población de {area}").parent


def first_trip(df):
    """
    Primera fila de cada usuario EN CADA DÍA. Los horarios son semanales: agrupar
    solo por usuario se quedaba con un único día y descartaba los otros seis.
    """
    keys = ["user", "day"] if "day" in df.columns else ["user"]
    df = df[df["user"].notna()]
    return df.loc[df.groupby(keys)["in"].idxmin()].reset_index(drop=True)


def home_departures(df, keys):
    """Minuto en que el vehículo sale de casa (el 'out' de Home_out)."""
    out = df[df["todo"] == "Home_out"]
    return out.groupby(keys, as_index=False)["out"].min().rename(columns={"out": "dep_minute"})


def boundary_latlon(area):
    """Límite del barrio, el mismo que usa el modelo: lista de (lat, lon)."""
    from subcodes.study_areas import SPECIAL_AREAS_COORDS
    return SPECIAL_AREAS_COORDS[area]
