"""
Shared by all the scripts in this folder: paths, location of the results and
computations that several scripts need.

The paths are derived from the location of this file, so they work on
any computer. Usage:   from comun import DATA, RESULTS, PARTS
"""
import sys
from importlib.util import find_spec
from pathlib import Path

import pandas as pd

# pd.read_excel uses the fast reader (about 5 times faster) in all the scripts
if find_spec("python_calamine"):
    pd.options.io.excel.xlsx.reader = "calamine"

REPO = Path(__file__).resolve().parents[3]      # CogniCity folder
DATA = REPO / "data"
RESULTS = REPO / "results"

DOWNLOADS = Path.home() / "Downloads"
DESKTOP = Path.home() / "Desktop"

# European population grid (JRC). It is outside the repository, next to it
CENSUS_TIF = REPO.parent / "SUMODO" / "planet_data" / "JRC-ESTAT_Census_Population_2021_100m.tif"

# The 10 parts into which the population of a district is divided. Each person is
# in only one part: the district is the SUM of all. Note: the last one is s010, not s10.
PARTS = [f"s0{i}" for i in range(1, 11)]

# Results per part: results/sXX if they exist; otherwise those archived in results/100/sXX
SIM_RESULTS = RESULTS
if not any(any((RESULTS / p).glob("*_schedule_vehicle.xlsx")) for p in PARTS) and (RESULTS / "100").is_dir():
    SIM_RESULTS = RESULTS / "100"

sys.path.insert(0, str(REPO / "codes"))         # to be able to use the modules of the model


def _first_existing(candidates, what):
    for path in candidates:
        if path.exists():
            return path
    tried = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find {what}. Places searched:\n  {tried}")


def find_result(filename, part=None, area=None, base=None):
    """
    Path of a results Excel file. Accepts the two layouts that have been used:
    results/<part>/<file> and results/<part>/<district>/<file>.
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
    """Population folder of a district, with or without a scenario folder."""
    scenarios = [scenario] if scenario else [None, "s0", PARTS[0]]
    folders = [(DATA / s if s else DATA) / area / "population" for s in scenarios]
    return _first_existing([f / "pop_building.parquet" for f in folders], f"the population of {area}").parent


def first_trip(df):
    """
    First row of each user ON EACH DAY. The schedules are weekly, so grouping only
    by user would keep a single day and drop the other six.
    """
    keys = ["user", "day"] if "day" in df.columns else ["user"]
    df = df[df["user"].notna()]
    return df.loc[df.groupby(keys)["in"].idxmin()].reset_index(drop=True)


def home_departures(df, keys):
    """Minute at which the vehicle leaves home (the 'out' of Home_out)."""
    out = df[df["todo"] == "Home_out"]
    return out.groupby(keys, as_index=False)["out"].min().rename(columns={"out": "dep_minute"})


def boundary_latlon(area):
    """Boundary of the district, the same one the model uses: list of (lat, lon)."""
    from subcodes.study_areas import SPECIAL_AREAS_COORDS
    return SPECIAL_AREAS_COORDS[area]
