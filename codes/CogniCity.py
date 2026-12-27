"""
CogniCity: simulation of the daily mobility of the inhabitants of a district.

    python CogniCity.py                                          (asks for the district)
    python CogniCity.py "Kanaleneiland" --city Utrecht --population 1000
    python CogniCity.py --help                                   (all the options)
"""
import argparse
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

WEEK = ('Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su')

# pip name -> import name
PACKAGES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "shapely": "shapely",
    "pyproj": "pyproj",
    "haversine": "haversine",
    "requests": "requests",
    "tqdm": "tqdm",
    "pyarrow": "pyarrow",
    "openpyxl": "openpyxl",
    "xlsxwriter": "xlsxwriter",              # fast Excel writer
    "python-calamine": "python_calamine",    # fast Excel reader
    "geopandas": "geopandas",                # only to download new data
    "osmnx": "osmnx",                        # only to download new data
}


BASE_CASE_NOTICE = """
------------------------------------------------------------------------------
USING THE BASE CASE
The map will be that of {area}, but its people will not: their ages, families,
vehicles, habits and travel distances will be those of the case study of
Kanaleneiland (Utrecht, the Netherlands). The results show how the model works.
They do not represent {area} until those tables are replaced with local data.

More information about the case study: [DOI TO BE ADDED HERE]
------------------------------------------------------------------------------"""


def ensure_packages():
    """Install whatever is missing. find_spec only checks existence: it does not load the library."""
    missing = [pip_name for pip_name, module in PACKAGES.items() if find_spec(module) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


def CogniCity(population: int, study_area: str, WP3_active: bool = False, scenario: str = None,
              days=WEEK, n_jobs: int = None, seed: int = None, results_folder: str = None,
              city: str = None, boundary: str = None, radius_m: float = None, map_server: str = None, base_case=False):
    """
    Complete simulation of a district, from the input data to the statistics.
    The first time, the district is looked up and downloaded from OpenStreetMap.

    population:  number of inhabitants to create (ignored if the area already has a population)
    study_area:  name of the district, as in OpenStreetMap
    WP3_active:  enables the module on switching to V2G
    scenario:    folder inside data/ and results/, to keep several versions of an area
    days:        days to simulate
    n_jobs:      parallel processes (None = decided by the program)
    seed:        integer that makes the simulation repeatable (None = random)
    results_folder: output folder (None = results/<scenario or study_area>)
    city:        city of the district, to choose between places with the same name
    boundary:    GeoJSON file with the limits of the district, if OpenStreetMap does not have them
    radius_m:    use a circle of this radius around the place instead of its limits
    map_server:  address of your own Overpass server, instead of the public ones
    base_case:   True to use the data of the base case (Kanaleneiland, Utrecht) for the
                 tables that this area does not have

    Return the folder with the results.
    """
    # Imported here so that the worker processes do not load everything again
    from subcodes.Daily_schedule_definition import Daily_schedule_definition
    from subcodes.Documents_initialisation import Documents_initialisation
    from subcodes.results_clean import build_quantified_outputs_per_excel
    from subcodes.results_scenario import build_daily_total_stats_from_constructed_outputs
    from subcodes.study_area import folder_name
    from subcodes.tools_stats import seed_everything

    study_area = folder_name(study_area)
    if seed is not None:
        seed_everything(seed, study_area, 'population')

    # 1. Paths, archetypes, buildings and population
    paths, system_management, pop_archetypes, agent_populations = Documents_initialisation(
        population, study_area, scenario, city, boundary, radius_m, map_server, base_case)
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
    return paths['results']


def read_options(arguments=None):
    parser = argparse.ArgumentParser(description="Simulate a week of the mobility of a district.")
    parser.add_argument('study_area', nargs='?', help="name of the district, as in OpenStreetMap")
    parser.add_argument('--city', help="city of the district, to choose between places with the same name")
    parser.add_argument('--population', type=int, default=1000, help="inhabitants to create (default: 1000)")
    parser.add_argument('--days', nargs='+', choices=WEEK, default=list(WEEK), help="days to simulate (default: all)")
    parser.add_argument('--seed', type=int, help="integer to get the same results every time")
    parser.add_argument('--scenario', help="folder inside data/ and results/, to keep several versions of an area")
    parser.add_argument('--results-folder', help="where to save the results")
    parser.add_argument('--boundary', help="GeoJSON file with the limits, if OpenStreetMap does not have them")
    parser.add_argument('--radius', type=float, metavar='METRES', help="use a circle around the place instead")
    parser.add_argument('--map-server', metavar='URL', help="your own Overpass server, instead of the public ones")
    parser.add_argument('--base-case', action='store_true',
                        help="accept the data of the base case without being asked, if the district has none")
    parser.add_argument('--v2g', action='store_true', help="enable the module on switching to V2G")
    parser.add_argument('--jobs', type=int, help="parallel processes (default: decided by the program)")
    options = parser.parse_args(arguments)
    if options.study_area is None:
        options.study_area = input("District to simulate (as in OpenStreetMap): ").strip()
        options.city = options.city or input("City (Enter to skip): ").strip() or None
        options.population = int(input(f"Inhabitants (Enter for {options.population}): ").strip() or options.population)
    if not options.study_area:
        parser.error("the name of the district is needed")
    if options.population < 1:
        parser.error("the population must be at least 1")
    return options


def ask_base_case(study_area, missing):
    """Ask whether to use the data of the base case, and make sure that its meaning is clear."""
    print(f"\nNo data has been found for {study_area}. Missing tables: {', '.join(missing)}.")
    answer = ""
    while answer not in ("y", "yes", "n", "no"):
        answer = input("Do you want to use the base case? (yes/no): ").strip().lower()
    if answer in ("n", "no"):
        return False
    print(BASE_CASE_NOTICE.format(area=study_area))
    while input("Type OK if you have understood this: ").strip().upper() != "OK":
        pass
    print()
    return True


def main():
    options = read_options()
    ensure_packages()
    from subcodes.study_area import StudyAreaError
    try:
        folder = CogniCity(options.population, options.study_area, options.v2g, options.scenario, options.days,
                           options.jobs, options.seed, options.results_folder, options.city, options.boundary,
                           options.radius, options.map_server, options.base_case or ask_base_case)
    except StudyAreaError as error:
        sys.exit(f"\n[ERROR] {error}")
    except EOFError:
        sys.exit("\n[ERROR] The program needs an answer. To run it without questions, give the name of the district "
                 "and add --base-case.")
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to continue: the downloads and the finished days are kept.")
    print(f"\nFinished. Results in {folder}")


if __name__ == '__main__':
    main()
