"""
CogniCity: simulation of the daily mobility of the inhabitants of a district.

Usage: set the values in main() and run
    python CogniCity.py
"""
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

# pip name -> import name
PACKAGES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "shapely": "shapely",
    "pyproj": "pyproj",
    "haversine": "haversine",
    "tqdm": "tqdm",
    "pyarrow": "pyarrow",
    "openpyxl": "openpyxl",
    "xlsxwriter": "xlsxwriter",              # fast Excel writer
    "python-calamine": "python_calamine",    # fast Excel reader
    "geopandas": "geopandas",                # only to download new data
    "osmnx": "osmnx",                        # only to download new data
    "matplotlib": "matplotlib",              # only to draw maps
}


def ensure_packages():
    """Install whatever is missing. find_spec only checks existence: it does not load the library."""
    missing = [pip_name for pip_name, module in PACKAGES.items() if find_spec(module) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


def CogniCity(population: int, study_area: str, WP3_active: bool, scenario: str = None,
              days=('Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su'), n_jobs: int = None, seed: int = None,
              results_folder: str = None):
    """
    Complete simulation of a district, from the input data to the statistics.

    population:  number of citizens (only used when the population has to be created)
    study_area:  district (see subcodes/study_areas.py)
    WP3_active:  enables the module on switching to V2G
    scenario:    folder inside data/ and results/
    days:        days to simulate
    n_jobs:      parallel processes (None = decided by the program)
    seed:        integer that makes the simulation repeatable (None = random)
    results_folder: output folder (None = results/<scenario>)
    """
    # Imported here so that the worker processes do not load everything again
    from subcodes.Daily_schedule_definition import Daily_schedule_definition
    from subcodes.Documents_initialisation import Documents_initialisation
    from subcodes.results_clean import build_quantified_outputs_per_excel
    from subcodes.results_scenario import build_daily_total_stats_from_constructed_outputs
    from subcodes.tools_stats import seed_everything

    if seed is not None:
        seed_everything(seed, study_area, 'population')

    # 1. Paths, archetypes, buildings and population
    paths, system_management, pop_archetypes, agent_populations, _ = Documents_initialisation(
        population, study_area, scenario)
    if results_folder is not None:
        paths['results'] = Path(results_folder)
        paths['results'].mkdir(parents=True, exist_ok=True)

    # 2. Simulation of each day
    already_done = Daily_schedule_definition(study_area, paths, system_management, pop_archetypes,
                                             agent_populations, WP3_active, days, n_jobs, seed)

    # 3. Hourly results and statistics
    if not already_done:
        build_quantified_outputs_per_excel(paths=paths, study_area=study_area)
        build_daily_total_stats_from_constructed_outputs(paths=paths, study_area=study_area)


def main():
    WP3_active = False
    scenarios = ["test"]
    days = ['Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su']
    reduction = 10

    areas = {'Oog in Al': 4108, 'Kanaleneiland': 17649}

    for study_area, inhabitants in areas.items():
        for scenario in scenarios:
            CogniCity(inhabitants // reduction, study_area, WP3_active, scenario, days)


if __name__ == '__main__':
    ensure_packages()
    main()
