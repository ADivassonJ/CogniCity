"""
Lista de tareas diaria (nivel 1): qué hace cada ciudadano, dónde y con qué horario.

Entrada:  población de ciudadanos y de edificios, y tablas de arquetipos.
Salida:   una fila por ciudadano y actividad (Home_out, WoS, Dutties, Home_in).
"""
import random
from pathlib import Path

import pandas as pd
from haversine import Unit, haversine

try:
    from subcodes.tools_parallel import run_by_family
    from subcodes.tools_spatial import ROUTE_FACTOR, BuildingIndex, pick_in_ring
    from subcodes.tools_stats import ArchetypeSampler, own_random_stream, random_count, seed_everything, to_log_scale
except ImportError:
    from tools_parallel import run_by_family
    from tools_spatial import ROUTE_FACTOR, BuildingIndex, pick_in_ring
    from tools_stats import ArchetypeSampler, own_random_stream, random_count, seed_everything, to_log_scale

DAY_MINUTES = 24 * 60
WEEKEND = ('Sa', 'Su')
# Parte de los ocupados que trabaja siempre o casi siempre en sábado, por clase
# (CBS 86254NED, 2023; la clase se aproxima por el nivel de estudios)
SATURDAY_WORK = pd.read_csv(Path(__file__).resolve().parents[2] / 'system' / 'saturday_work.csv'
                            ).set_index('s_class')['share'].to_dict()


class DayRules:
    """Qué actividades tocan un día concreto, según system_management.xlsx."""

    def __init__(self, day, system_management, seed=None):
        def is_off(part):
            column = f'{day}_{part}'
            return column in system_management and system_management[column].iloc[0] == False  # noqa: E712

        self.day = day
        self.seed = seed
        self.is_weekend = day in WEEKEND
        # Con la tarde libre se trabaja media jornada
        self.half_day = day in ('Fr', *WEEKEND) and is_off('afternoon')
        nobody_works = self.is_weekend and is_off('morning') and is_off('afternoon')
        self.activities = ['Dutties'] if nobody_works else ['WoS', 'Dutties']

    def works_today(self, citizen):
        if citizen['WoS_subgroup'] == 'Home':
            return False                      # no trabaja, o lo hace desde casa
        if not self.is_weekend:
            return True
        if citizen['WoS_fixed'] == 1:
            return False                      # los centros de estudio cierran en fin de semana
        with own_random_stream(self.seed, self.day, citizen['name']):
            return random.random() < SATURDAY_WORK[citizen['s_class']]


class TodoContext:
    """Datos comunes a todas las familias. Se preparan una sola vez por día."""

    def __init__(self, day, system_management, buildings, citizen_archetypes, building_archetypes, seed=None):
        self.rules = DayRules(day, system_management, seed)
        self.buildings = buildings
        self.citizen_stats = ArchetypeSampler(citizen_archetypes)
        self.building_stats = ArchetypeSampler(building_archetypes)
        self.seed = seed


def round_to_30(x):
    return int(round(x / 30) * 30)


def virtual_hours(building_stats, kind):
    """Horario de apertura y cierre de un sitio 'virtual' (fuera del mapa)."""
    v = building_stats.sample(kind)
    opening, closing = v.get('WoS_opening', 0), v.get('WoS_closing', 0)
    if kind != 'work':
        opening += v.get('Service_opening', 0)
        closing += v.get('Service_closing', 0)
    return round_to_30(opening), round_to_30(closing)


def build_row(citizen, activity, osm_id, node, opening, closing, fixed, time2spend, trip, dist):
    return {
        'agent': citizen['name'],
        'archetype': citizen['archetype'],
        'independent': citizen['independent_type'],
        'todo': activity,
        'osm_id': osm_id,
        'node': node,
        'opening': opening,
        'closing': closing,
        'fixed': fixed,
        'time2spend': time2spend,
        'family': citizen['family'],
        'family_archetype': citizen['family_archetype'],
        's_class': citizen['s_class'],
        'trip': trip,
        'dist': dist,
    }


def create_family_todolist(ctx, item):
    """
    Nivel 1 de una familia: cada miembro hace sus actividades cuando quiere,
    sin mirar si puede hacerlo sin ayuda.

    item: (nombre de la familia, lista de dicts con sus ciudadanos)
    """
    family_name, citizens = item
    if ctx.seed is not None:
        seed_everything(ctx.seed, ctx.rules.day, family_name)

    buildings = ctx.buildings
    rows = []
    for citizen in citizens:
        agent_rows = []

        if 'WoS' in ctx.rules.activities and ctx.rules.works_today(citizen):
            agent_rows.append(work_row(ctx, citizen))

        agent_rows += duty_rows(ctx, citizen, agent_rows)

        home = citizen['Home']
        home_args = (home, buildings.node[home], 0, DAY_MINUTES, False, 0)
        if agent_rows:
            agent_rows.append(build_row(citizen, 'Home_in', *home_args, trip=3, dist=0))
        agent_rows.append(build_row(citizen, 'Home_out', *home_args, trip=0, dist=0))
        rows += agent_rows

    return rows


def work_row(ctx, citizen):
    """Fila de trabajo o estudio (WoS)."""
    osm_id = citizen['WoS']
    fixed = citizen['WoS_fixed'] == 1

    if citizen['Home'] == osm_id:
        opening, closing = 0, DAY_MINUTES
    elif osm_id.startswith('virtual'):
        opening, closing = virtual_hours(ctx.building_stats, 'work')
    else:
        wos_open, wos_close, service_open, service_close = ctx.buildings.hours[osm_id, 'work']
        opening, closing = (service_open, service_close) if fixed else (wos_open, wos_close)

    time2spend = int(citizen['WoS_time'])
    if ctx.rules.half_day:
        time2spend = time2spend / 2

    return build_row(citizen, 'WoS', osm_id, ctx.buildings.node.get(osm_id, 'unknown'), opening, closing,
                     fixed, time2spend, trip=1, dist=straight_distance(ctx.buildings, citizen['Home'], osm_id))


def duty_rows(ctx, citizen, previous_rows):
    """Filas de recados (Dutties). Cada uno se busca desde el sitio anterior."""
    # Número de recados del día: entero al azar con la media de la tabla
    amount = random_count(ctx.citizen_stats.mean(citizen['archetype'], 'Dutties_amount'))
    time2spend = int(round(ctx.citizen_stats.sample(citizen['archetype'], ['Dutties_time'])['Dutties_time']))

    buildings = ctx.buildings
    here = previous_rows[-1]['osm_id'] if previous_rows else citizen['Home']
    rows = []

    for n in range(amount):
        osm_id = None
        if not here.startswith('virtual'):       # desde un sitio virtual no hay coordenadas
            mu_log, sigma_log = to_log_scale(float(citizen['dist_poi_mu']) / ROUTE_FACTOR,
                                             float(citizen['dist_poi_sigma']) / ROUTE_FACTOR)
            osm_id = pick_in_ring(buildings.poi_set('Dutties'), *buildings.coords[here],
                                  citizen['dist_poi'], mu_log, sigma_log, exclude=here)
        if osm_id is None:
            osm_id = f"virtual_Dutties_{citizen['name']}_{n}"

        if osm_id.startswith('virtual'):
            opening, closing = virtual_hours(ctx.building_stats, 'Dutties')
        else:
            opening, closing = buildings.hours[osm_id, 'Dutties'][:2]

        rows.append(build_row(citizen, 'Dutties', osm_id, buildings.node.get(osm_id, 'unknown'), opening, closing,
                              False, time2spend, trip=2, dist=straight_distance(buildings, here, osm_id)))
        here = osm_id

    return rows


def straight_distance(buildings, start, end):
    """Metros en línea recta; 'virtual' si algún sitio está fuera del mapa."""
    if start.startswith('virtual') or end.startswith('virtual'):
        return 'virtual'
    return haversine(buildings.coords[start], buildings.coords[end], unit=Unit.METERS)


def todolist_family_creation(df_citizens, pop_building, system_management, day,
                             citizen_archetypes, building_archetypes, n_jobs=None, seed=None):
    """
    Crea la lista de tareas de un día para toda la población (DataFrame).
    'pop_building' puede ser el DataFrame o un BuildingIndex ya creado.
    """
    buildings = pop_building if isinstance(pop_building, BuildingIndex) else BuildingIndex(pop_building)
    context = TodoContext(day, system_management, buildings, citizen_archetypes, building_archetypes, seed)

    families = [(name, df.to_dict('records')) for name, df in df_citizens.groupby('family')]
    results = run_by_family(create_family_todolist, context, families,
                            desc=f"Families todo list creation ({day})", n_jobs=n_jobs)

    rows = [row for family_rows in results for row in family_rows]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(by=['family', 'agent', 'trip'], ignore_index=True)
