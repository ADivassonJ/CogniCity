"""
Simulación día a día: lista de tareas -> elección de transporte -> Excel semanal.

Cada día terminado se guarda en un archivo intermedio (.pkl). Si la simulación
se interrumpe, al relanzarla solo se calculan los días que faltan.
"""
from pathlib import Path

import pandas as pd

try:
    from subcodes.todo_list import todolist_family_creation
    from subcodes.tools_excel import write_excel
    from subcodes.tools_spatial import BuildingIndex
    from subcodes.vehicle_choice_model import vehicle_choice_model
except ImportError:
    from todo_list import todolist_family_creation
    from tools_excel import write_excel
    from tools_spatial import BuildingIndex
    from vehicle_choice_model import vehicle_choice_model

WEEK = ['Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su']
OUTPUTS = ['todolist', 'schedule_vehicle', 'schedule_citizen']


def simulate_day(day, buildings, study_area, paths, system_management, pop_archetypes, agent_populations,
                 WP3_active, n_jobs, seed, thresholds='survey'):
    """Devuelve {'todolist': df, 'schedule_vehicle': df, 'schedule_citizen': df}."""
    todolist = todolist_family_creation(agent_populations['citizen'], buildings, system_management, day,
                                        pop_archetypes['citizen'], pop_archetypes['building'], n_jobs, seed)
    vehicles, citizens = vehicle_choice_model(todolist, agent_populations, paths, study_area, pop_archetypes, day,
                                              WP3_active, buildings, n_jobs, seed, thresholds)
    return {'todolist': todolist, 'schedule_vehicle': vehicles, 'schedule_citizen': citizens}


def Daily_schedule_definition(study_area, paths, system_management, pop_archetypes, agent_populations,
                              WP3_active, days, n_jobs=None, seed=None, thresholds='survey'):
    """
    Simula los días pedidos y escribe un Excel semanal por tipo de resultado.
    Devuelve True si los resultados ya existían y no se ha calculado nada.
    """
    print('#'*20, ' System running ', '#'*20)
    results = Path(paths['results'])
    final_files = {kind: results / f"{study_area}_{kind}.xlsx" for kind in OUTPUTS}

    if all(f.exists() for f in final_files.values()):
        print(f"    [NOTE] Data related to {study_area} was already created. Please, if you want to generate new data, delete the current one from:")
        print(f"    {results}")
        print('#'*20, ' Simulation Completed ', '#'*20)
        return True

    buildings = BuildingIndex(agent_populations['building'])      # una vez para toda la semana
    day_files = {day: results / f"{study_area}_{day}_partial.pkl" for day in WEEK if day in days}

    week = {}
    for day, file in day_files.items():
        if file.exists():
            print(f"    {day}: recovered from an interrupted run.")
            week[day] = pd.read_pickle(file)
        else:
            week[day] = simulate_day(day, buildings, study_area, paths, system_management, pop_archetypes,
                                     agent_populations, WP3_active, n_jobs, seed, thresholds)
            unfinished = file.with_suffix('.tmp')
            pd.to_pickle(week[day], unfinished)
            unfinished.replace(file)          # así nunca queda un archivo a medias

    print('#'*20, ' Simulation Completed ', '#'*20)
    for kind, final_file in final_files.items():
        print(f"All weekdays modelated: Generating {final_file.name} ...")
        write_excel(pd.concat([week[day][kind].assign(day=day) for day in week], ignore_index=True), final_file)
    for file in day_files.values():
        file.unlink()
    return False
