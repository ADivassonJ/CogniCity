"""
CogniCity: simulación de movilidad diaria de los habitantes de un barrio.

Uso: ajustar los valores de main() y ejecutar
    python CogniCity.py
"""
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

# nombre para pip -> nombre para import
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
    "xlsxwriter": "xlsxwriter",              # escribir Excel rápido
    "python-calamine": "python_calamine",    # leer Excel rápido
    "geopandas": "geopandas",                # solo al descargar datos nuevos
    "osmnx": "osmnx",                        # solo al descargar datos nuevos
    "matplotlib": "matplotlib",              # solo al dibujar mapas
}


def ensure_packages():
    """Instala lo que falte. find_spec solo mira si existe: no carga la librería."""
    missing = [pip_name for pip_name, module in PACKAGES.items() if find_spec(module) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


def CogniCity(population: int, study_area: str, WP3_active: bool, scenario: str = None,
              days=('Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su'), n_jobs: int = None, seed: int = None,
              results_folder: str = None, thresholds: str = 'survey'):
    """
    Simulación completa de un barrio, desde los datos hasta los estadísticos.

    population:  número de ciudadanos (solo se usa si hay que crear la población)
    study_area:  barrio (ver subcodes/study_areas.py)
    WP3_active:  activa el módulo de cambio a V2G
    scenario:    carpeta dentro de data/ y results/
    days:        días que se simulan
    n_jobs:      procesos en paralelo (None = lo decide el programa)
    seed:        número entero para que la simulación sea repetible (None = al azar)
    results_folder: carpeta de resultados (None = results/<scenario>)
    thresholds:  umbrales de elección de modo ('survey' o 'calibrated')
    """
    # Aquí dentro para que los procesos paralelos no carguen todo de nuevo
    from subcodes.Daily_schedule_definition import Daily_schedule_definition
    from subcodes.Documents_initialisation import Documents_initialisation
    from subcodes.results_clean import build_quantified_outputs_per_excel
    from subcodes.results_scenario import build_daily_total_stats_from_constructed_outputs
    from subcodes.tools_stats import seed_everything

    if seed is not None:
        seed_everything(seed, study_area, 'population')

    # 1. Rutas, arquetipos, edificios y población
    paths, system_management, pop_archetypes, agent_populations, _ = Documents_initialisation(
        population, study_area, scenario)
    if results_folder is not None:
        paths['results'] = Path(results_folder)
        paths['results'].mkdir(parents=True, exist_ok=True)

    # 2. Simulación de cada día
    already_done = Daily_schedule_definition(study_area, paths, system_management, pop_archetypes,
                                             agent_populations, WP3_active, days, n_jobs, seed, thresholds)

    # 3. Resultados por hora y estadísticos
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
