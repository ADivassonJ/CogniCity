"""
Shared by all the scripts of this folder: options, results, colours and maps.

Every script works with any study area:
    python mode_share.py --area "Oog in Al"
    python mode_share.py --area "Oog in Al" Kanaleneiland --results results/100

--results can be the folder of one simulation, or a folder with the parts of a
population in subfolders (s01, s02...). In that case the parts are added up.
"""
import argparse
import re
import sys
from importlib.util import find_spec
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"
RESULTS = REPO / "results"
sys.path.insert(0, str(REPO / "codes"))         # to use the modules of the model

from subcodes.study_area import StudyArea, to_metres  # noqa: E402
from subcodes.tools_excel import read_table  # noqa: E402
from subcodes.tools_spatial import local_crs  # noqa: E402

# pd.read_excel uses the fast reader (about 5 times faster) in all the scripts
if find_spec("python_calamine"):
    pd.options.io.excel.xlsx.reader = "calamine"

DAYS = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]

CITIZENS = {"c_arch_0": "Adult male", "c_arch_1": "Adult female", "c_arch_2": "Children",
            "c_arch_3": "Elderly", "c_arch_4": "Youth"}
FAMILIES = {"f_arch_0": "Single person", "f_arch_1": "Nuclear family", "f_arch_2": "Single father",
            "f_arch_3": "Single mother", "f_arch_4": "Shared home", "f_arch_5": "Ageing family",
            "f_arch_6": "Large family", "f_arch_7": "Couple (DINK)"}
MODES = {"walk": "Walk", "UB_diesel": "Public transport", "PC_petrol": "Combustion car",
         "PC_electric": "Electric car", "CS_electric": "Carsharing"}

# One family of colours per study area: main colour first, then lighter ones
PALETTES = [("#134f5c", "#45818e", "#a2c4c9", "#d0e0e3"), ("#741b47", "#a64d79", "#d5a6bd", "#ead1dc"),
            ("#bf9000", "#f1c232", "#ffe599", "#fff2cc"), ("#38761d", "#6aa84f", "#b6d7a8", "#d9ead3")]
FIXED_PALETTES = {"Kanaleneiland": PALETTES[0], "Oog in Al": PALETTES[1]}


def palette(area, areas):
    """Colours of a study area. They do not change when other areas are added."""
    if area in FIXED_PALETTES:
        return FIXED_PALETTES[area]
    free = [p for p in PALETTES if p not in [FIXED_PALETTES.get(a) for a in areas]]
    others = [a for a in areas if a not in FIXED_PALETTES]
    return free[others.index(area) % len(free)]


def mode_colours(area, areas):
    dark, medium, light, _ = palette(area, areas)
    return {"walk": light, "UB_diesel": medium, "PC_petrol": dark,
            "PC_electric": tuple(0.45 * c for c in mpl.colors.to_rgb(dark)), "CS_electric": "black"}


# =============================================================================
# OPTIONS AND FILES
# =============================================================================
def natural(text):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(text))]


def result_files(results, area, kind):
    """[(part, file)] of one type of result. The part is '' if the population is not divided."""
    name = f"{area}_{kind}.xlsx"
    if (results / name).is_file():
        return [("", results / name)]
    return [(f.parent.name, f) for f in sorted(results.glob(f"*/{name}"), key=lambda f: natural(f.parent.name))]


def options(description, one_area=False, **extra):
    """
    Read the options of the command line. Each 'extra' is an option of the script:
    name=dict(...) with the arguments of argparse.
    """
    parser = argparse.ArgumentParser(description=description.strip().split("\n\n")[0])
    parser.add_argument("--area", nargs=1 if one_area else "+", required=True, help="study area")
    parser.add_argument("--results", type=Path, help="folder with the results (default: results/<area>)")
    parser.add_argument("--out", type=Path, default=RESULTS / "figures", help="where to save the figures and tables")
    parser.add_argument("--show", action="store_true", help="open the figures as well as saving them")
    for name, arguments in extra.items():
        parser.add_argument("--" + name.replace("_", "-"), **arguments)
    args = parser.parse_args()
    if not args.show:
        mpl.use("Agg")
    args.out.mkdir(parents=True, exist_ok=True)
    set_style()
    return args


def files_of(args, area, kind):
    """Files of the area, or a clear message if there are none."""
    results = args.results or RESULTS / area
    files = result_files(results, area, kind)
    if not files:
        sys.exit(f"[ERROR] There is no {area}_{kind}.xlsx in {results}. Run the simulation first "
                 "or say where the results are with --results.")
    return files


def load(args, area, kind, **read_options):
    """All the parts of one type of result, in one table. Agents get the name of their part."""
    tables = []
    for part, file in files_of(args, area, kind):
        table = pd.read_excel(file, **read_options) if read_options else read_table(file)
        table["part"] = part
        for column in ("agent", "user", "family"):
            if column in table and part:
                table[column] = part + "_" + table[column].astype(str)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def data_folder(args, area):
    """Folder of the area in data/. If the population has several parts, that of the first one."""
    part = files_of(args, area, "schedule_citizen")[0][0]
    for folder in (DATA / part / area, DATA / area, *sorted(DATA.glob(f"*/{area}"))):
        if (folder / "population" / "pop_building.parquet").is_file():
            return folder
    sys.exit(f"[ERROR] There is no data for {area} in {DATA}.")


def population(args, area, kind):
    """pop_citizen, pop_family... of all the parts together."""
    tables = []
    for part, _ in files_of(args, area, "schedule_citizen"):
        folder = DATA / part / area
        folder = folder if (folder / "population").is_dir() else data_folder(args, area)
        tables.append(pd.read_parquet(folder / "population" / f"pop_{kind}.parquet"))
    return pd.concat(tables, ignore_index=True)


def buildings(args, area):
    return pd.read_parquet(data_folder(args, area) / "population" / "pop_building.parquet")


def study_area(args, area):
    return StudyArea.load(data_folder(args, area) / "maps" / "area.geojson")


def save(fig, args, name, area=None):
    """Save the figure as PDF and PNG."""
    import matplotlib.pyplot as plt

    stem = args.out / (f"{name}_{area.replace(' ', '_')}" if area else name)
    for extension in (".pdf", ".png"):
        fig.savefig(f"{stem}{extension}")
    print(f"[OK] {stem}.pdf and .png")
    if args.show:
        plt.show()
    plt.close(fig)


def set_style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 11, "axes.grid": True, "axes.axisbelow": True,
        "grid.linestyle": "--", "grid.alpha": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
    })


# =============================================================================
# MAPS
# =============================================================================
def grid_cells(boundary, size=100):
    """
    Square cells that cover the district, as a GeoDataFrame (cell_id, ix, iy). In Europe
    they are those of the official 100 m grid (EPSG:3035), used by the JRC population maps.
    """
    import geopandas as gpd
    from shapely.geometry import box

    lon, lat = boundary.centroid.x, boundary.centroid.y
    crs = "EPSG:3035" if -25 <= lon <= 45 and 34 <= lat <= 72 else local_crs(lat, lon)
    district = gpd.GeoSeries([boundary], crs="EPSG:4326").to_crs(crs).iloc[0]
    x0, y0, x1, y1 = (int(v // size) for v in district.bounds)
    cells = [(f"cell_{y1 - iy}_{ix - x0}", ix - x0, iy - y0, box(ix * size, iy * size, (ix + 1) * size, (iy + 1) * size))
             for iy in range(y1, y0 - 1, -1) for ix in range(x0, x1 + 1)]
    grid = gpd.GeoDataFrame(cells, columns=["cell_id", "ix", "iy", "geometry"], crs=crs)
    return grid[grid.intersects(district)].reset_index(drop=True)


def cell_of_buildings(pop_building, grid):
    """{osm_id: cell_id} of the buildings inside the grid."""
    import geopandas as gpd

    unique = pop_building.dropna(subset=["lat", "lon"]).drop_duplicates("osm_id")
    points = gpd.GeoDataFrame(unique[["osm_id"]], geometry=gpd.points_from_xy(unique["lon"], unique["lat"]),
                              crs="EPSG:4326").to_crs(grid.crs)
    inside = gpd.sjoin(points, grid[["cell_id", "geometry"]], how="inner")
    return inside.groupby("osm_id")["cell_id"].first().to_dict()


# =============================================================================
# CARS
# =============================================================================
def home_departures(df, keys):
    """Minute at which the vehicle leaves home (the 'out' of Home_out)."""
    out = df[df["todo"] == "Home_out"]
    return out.groupby(keys, as_index=False)["out"].min().rename(columns={"out": "dep_minute"})


def electric_cars(args, area):
    """
    Everything the charging scripts need from the private electric cars:
    schedule: rows of their schedule, with the day as a number and the cell of each place.
    daily:    arrival at home, energy of the day and cell where the car is parked.
    departures: minute of the first departure of the day.
    """
    schedule = load(args, area, "schedule_vehicle")
    households = schedule["family"].nunique()
    missing = [d for d in DAYS if d not in set(schedule["day"])]
    if missing:
        sys.exit(f"[ERROR] The charging scripts need the whole week, and {area} has no results for {', '.join(missing)}.")
    grid = grid_cells(study_area(args, area).boundary)

    df = schedule[schedule["archetype"] == "PC_electric"].copy()
    if not (df["todo"] == "Home_in").any():
        sys.exit(f"[ERROR] No electric car was used in {area}: there is no charging to study.")
    df["minute_in"] = df["in"].astype(int)
    df["day_idx"] = df["day"].map({d: i for i, d in enumerate(DAYS)})
    df["cell_id"] = df["osm_id"].map(cell_of_buildings(buildings(args, area), grid))

    keys = ["part", "agent", "day_idx"]
    df = df.sort_values(keys + ["minute_in"])
    arrivals = df[df["todo"] == "Home_in"].drop_duplicates(subset=keys, keep="first")
    daily = arrivals.rename(columns={"minute_in": "start_minute", "TEA [kWh]": "e_daily_kwh"})[
        ["agent", "part", "day_idx", "start_minute", "e_daily_kwh", "cell_id"]].reset_index(drop=True)
    daily["cell_id"] = daily["cell_id"].fillna("unassigned")
    return df, daily, home_departures(df, keys), grid, households


def district_metres(boundary):
    """The district in metres, to draw it."""
    return to_metres(boundary, boundary)


def to_python(value):
    """Convert to types that JSON accepts (NaN -> None, 4 decimals)."""
    if isinstance(value, dict):
        return {str(k): to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [to_python(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return round(float(value), 4) if np.isfinite(value) else None
    return value
