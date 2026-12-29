"""
Elección de transporte: con qué se mueve cada ciudadano y qué hace cada vehículo.

Entrada:  lista de tareas del día (todo_list.py) y poblaciones.
Salida:   horario de los ciudadanos y horario de los vehículos.

La parte de vehículos V2G compartidos (WP3) está en wp3_model.py.
"""
import random
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import pandas as pd

try:
    from subcodes.tools_parallel import run_by_family
    from subcodes.tools_spatial import ROUTE_FACTOR, BuildingIndex, haversine_m
    from subcodes.tools_stats import ArchetypeSampler, assign_data, seed_everything
    from subcodes.wp3_model import WP3Model
except ImportError:
    from tools_parallel import run_by_family
    from tools_spatial import ROUTE_FACTOR, BuildingIndex, haversine_m
    from tools_stats import ArchetypeSampler, assign_data, seed_everything
    from wp3_model import WP3Model

DAY_MINUTES = 24 * 60
SHARED_MODES = ('walk', 'Public_transport')     # no se "gastan" al usarlos

# Umbrales de distancia en km (D1, D2, D3) para elegir modo de transporte
AREA_THRESHOLDS = {
    'Aradas':   (0.342, 0.501, 0.661),
    'Annelinn': (3.920, 4.210, 4.485),
}
# Por arquetipo: system/mode_choice_thresholds.csv, con dos juegos de valores,
# 'survey' (medias de la encuesta) y 'calibrated' (ver codes/calibration)
THRESHOLDS_FILE = Path(__file__).resolve().parents[2] / 'system' / 'mode_choice_thresholds.csv'
DEFAULT_THRESHOLDS = (1.65, 8.48, 17.46)

# Lo que se copia de cada trayecto al horario del ciudadano
TRIP_METRICS = ('walk_time', 'travel_time', 'wait_time', 'cost', 'mjkm', 'benefits', 'emissions')


# =============================================================================
# TRAYECTOS
# =============================================================================
class TripCalculator:
    """
    Calcula distancia, tiempo, coste y emisiones de un trayecto.
    Guarda las distancias ya calculadas para no repetirlas.
    """

    def __init__(self, buildings, transport_archetypes):
        self.buildings = buildings
        # Por tipo de vehículo: ¿hay que ir a un aparcamiento/parada, y de qué tipo?
        self.access = {
            r['name']: (r['P1'], r['P2'], r['P1s'], r['P2s'])
            for r in reversed(transport_archetypes.to_dict('records'))
        }
        self._km = {}

    def legs(self, trip, vehicle_archetype):
        """Tramos reales: origen -> aparcamiento -> aparcamiento -> destino."""
        origin, destination = trip
        if origin.startswith('virtual') or destination.startswith('virtual'):
            return [trip]
        p1, p2, p1_kind, p2_kind = self.access[vehicle_archetype]
        stops = [origin]
        if p1 != 0:
            stops.append(self.buildings.nearest(origin, p1_kind))
        if p2 != 0:
            stops.append(self.buildings.nearest(destination, p2_kind))
        stops.append(destination)
        return list(zip(stops, stops[1:]))

    def km(self, start, end):
        if start == end:
            return 0.0
        if (start, end) not in self._km:
            lat0, lon0 = self.buildings.coords[start]
            lat1, lon1 = self.buildings.coords[end]
            self._km[start, end] = float(haversine_m(lat0, lon0, lat1, lon1)) / 1000.0 * ROUTE_FACTOR
        return self._km[start, end]

    def evaluate(self, trip, vehicle, citizen):
        """Totales del trayecto 'trip' = (origen, destino) con ese vehículo."""
        legs = self.legs(trip, vehicle['archetype'])
        only_walk = vehicle['archetype'] == 'walk'

        is_virtual = any('virtual' in place for leg in legs for place in leg)
        if is_virtual:      # sin coordenadas: se usa la distancia media del ciudadano
            # Vale tanto para ir a un recado como para volver de él
            is_duty = any('Dutties' in place for leg in legs for place in leg)
            virtual_km = citizen['dist_poi' if is_duty else 'dist_wos'] / 1000

        total = dict.fromkeys(('distance', *TRIP_METRICS), 0.0)
        for i, (start, end) in enumerate(legs):
            if is_virtual and start != end:
                km = virtual_km
            else:
                km = self.km(start, end)
            total['distance'] += km
            if km <= 0:
                continue
            # Con vehículo: a pie hasta él, conducir, y a pie hasta el destino
            driving = not only_walk and (len(legs) == 1 or i % 2 == 1)
            if driving:
                total['travel_time'] += km / vehicle['v']
                total['mjkm'] += vehicle['mjkm'] * km
                total['emissions'] += vehicle['CO2km'] * km
                if vehicle['name'] == 'Public_transport':
                    total['cost'] += vehicle['price']             # billete: precio fijo
                else:
                    total['cost'] += vehicle['price'] * (vehicle['mjkm'] * km)
            else:
                total['walk_time'] += km / citizen['walk_speed']

        total['conmu_time'] = total['walk_time'] + total['travel_time'] + total['wait_time']
        total['citizen'] = citizen['name']
        total['vehicle'] = vehicle['name']
        total['archetype'] = vehicle['archetype']
        total['trip'] = (legs[0][0], legs[-1][-1])
        total['complete_trip'] = legs
        return total


# =============================================================================
# ELECCIÓN DE MODO
# =============================================================================
def mode_probabilities(d, thresholds):
    """(P_andar, P_público, P_privado) para una distancia media de d km."""
    d1, d2, d3 = thresholds
    if d <= d1:
        return 1.0, 0.0, 0.0
    if d < d2:
        t = (d - d1) / (d2 - d1)
        return 1.0 - t, t, 0.0
    if d < d3:
        t = (d - d2) / (d3 - d2)
        return 0.0, 1.0 - t, t
    return 0.0, 0.0, 1.0


def load_thresholds(name='survey'):
    """{arquetipo: (D1, D2, D3)} del juego de umbrales pedido."""
    table = pd.read_csv(THRESHOLDS_FILE)
    table = table[table['set'] == name]
    if table.empty:
        raise ValueError(f"No hay umbrales '{name}' en {THRESHOLDS_FILE}")
    return {r.archetype: (r.D1, r.D2, r.D3) for r in table.itertuples()}


def choose_vehicle(options, citizen_archetype, study_area, archetype_thresholds):
    """
    options: {nombre del vehículo: [trayectos evaluados]}
    Devuelve los trayectos del vehículo elegido.
    """
    thresholds = AREA_THRESHOLDS.get(study_area) or archetype_thresholds.get(citizen_archetype, DEFAULT_THRESHOLDS)
    distances = [t['distance'] for trips in options.values() for t in trips]
    p_walk, p_public, _ = mode_probabilities(sum(distances) / len(distances), thresholds)

    u = random.random()
    if u < p_walk:
        return options.get('walk', [])
    private = [name for name in options if 'priv' in name]
    if u < p_walk + p_public or not private:
        return options.get('Public_transport', [])
    return options[min(private)]


def add_walk(vehicles, citizen, transport_stats):
    """Añade 'walk' a los vehículos de la familia (una vez por familia)."""
    walk = {'name': 'walk', 'archetype': 'walk', 'family': citizen['family'], 'ubication': citizen['Home']}
    walk = assign_data(transport_stats.variables, transport_stats.sample('walk'), walk)
    walk['v'] = citizen['walk_speed']
    vehicles.append(walk)


# =============================================================================
# HORARIOS
# =============================================================================
def create_citizen_schedule(trips, todolist):
    """Pone hora de llegada y salida a cada actividad. 'todolist' va ordenada por trip."""
    schedule = []
    out_time = None
    for i, task in enumerate(todolist):
        row = dict(task)
        if row['todo'] == 'Home_out':
            # Sale de casa con el tiempo justo para llegar a la apertura
            in_time = row['opening']
            out_time = todolist[i + 1]['opening'] - trips[i]['conmu_time']
            row.update({'in': int(in_time), 'out': int(out_time), 'dist_real': 0.0})
            row.update(dict.fromkeys(TRIP_METRICS, 0.0))
        else:
            trip = trips[i - 1]
            if out_time is None:
                out_time = row['opening']
            in_time = out_time + trip['conmu_time']
            out_time = in_time + row['time2spend'] if row['time2spend'] != 0 else row['closing']
            row.update({'in': int(in_time), 'out': int(out_time), 'dist_real': float(trip['distance'])})
            row.update({m: float(trip[m]) for m in TRIP_METRICS})
        schedule.append(row)
    return schedule


def merge_consecutive_stays(schedule):
    """Une actividades seguidas en el mismo edificio y quita las de duración 0."""
    by_place = defaultdict(list)
    for row in schedule:
        if row['in'] != row['out']:
            by_place[row['osm_id']].append(dict(row))

    merged = []
    for group in by_place.values():
        span = None
        for current, following in zip(group, group[1:]):
            if current['out'] == following['in']:
                span = current['in'], following['out']
        if span is None:
            merged += group
        else:
            group[0]['in'], group[0]['out'] = span
            merged.append(group[0])
    return sorted(merged, key=lambda r: r['trip'])


def create_vehicle_schedule(citizen_schedule, trips, plugged):
    """Horario del vehículo elegido, a partir del horario de su usuario."""
    rows = merge_consecutive_stays(citizen_schedule)
    first = trips[0]
    has_place = 'virtual' not in first['trip'][1] and first['archetype'] != 'walk'

    mj = kwh = 0
    for i, row in enumerate(rows):
        if i > 0:
            mj = trips[i - 1]['mjkm'] + mj
            kwh = trips[i - 1]['mjkm'] / 3.6 + kwh
        row.update({'user': row['agent'], 'agent': first['vehicle'], 'archetype': first['archetype'],
                    'TEA [MJ]': mj, 'TEA [kWh]': kwh})
        if has_place:
            # El vehículo no está donde la persona, sino donde se aparcó
            if i < len(rows) - 1:
                row['osm_id'] = trips[i]['complete_trip'][0][1]
            elif len(trips[i - 1]['complete_trip']) > 2:
                row['osm_id'] = trips[i - 1]['complete_trip'][2][0]
            else:
                row['osm_id'] = first['complete_trip'][0][1]
        row['plugged'] = plugged
    return rows


def unused_vehicle_row(vehicle, family_name, home_row):
    """Vehículo que se queda todo el día en casa."""
    return {
        'agent': vehicle['name'],
        'archetype': vehicle['archetype'],
        'independent': 0,
        'osm_id': home_row['osm_id'],
        'node': home_row['node'],
        'family': family_name,
        'family_archetype': home_row['family_archetype'],
        'trip': 0,
        'in': 0,
        'out': DAY_MINUTES,
        'user': None,
        'TEA [MJ]': 0,
        'TEA [kWh]': 0,
        'dist_real': None,
        'plugged': False,
    }


# =============================================================================
# PROCESO POR FAMILIA
# =============================================================================
class ChoiceContext:
    """Datos comunes a todas las familias. Se preparan una sola vez por día."""

    def __init__(self, agent_populations, pop_archetypes, buildings, study_area, day, wp3=None, seed=None,
                 thresholds='survey'):
        self.study_area = study_area
        self.day = day
        self.seed = seed
        self.wp3 = wp3
        self.thresholds = load_thresholds(thresholds)
        self.citizens = {c['name']: c for c in agent_populations['citizen'].to_dict('records')}
        self.transport_stats = ArchetypeSampler(pop_archetypes['transport'])
        self.calculator = TripCalculator(buildings, pop_archetypes['transport'])
        self.vehicles = defaultdict(list)
        for vehicle in agent_populations['transport'].to_dict('records'):
            self.vehicles[vehicle['family']].append(vehicle)


def process_family(ctx, item):
    """item: (nombre de la familia, sus filas de la lista de tareas)."""
    family_name, tasks = item
    if ctx.seed is not None:
        # 'mode': números propios, distintos de los que sortean los recados en todo_list.py
        seed_everything(ctx.seed, ctx.day, family_name, 'mode')

    vehicles = list(ctx.vehicles.get(family_name, []))
    by_member = defaultdict(list)
    for task in tasks:
        by_member[task['agent']].append(task)

    # Orden al azar: quien va primero elige coche antes
    members = list(by_member)
    random.shuffle(members)

    citizen_rows, vehicle_rows = [], []
    for name in members:
        todolist = sorted(by_member[name], key=lambda t: t['trip'])
        if len(todolist) == 1:
            continue                                   # no sale de casa
        citizen = ctx.citizens[name]
        places = [t['osm_id'] for t in todolist]
        route = list(zip(places, places[1:]))

        if not any(v['name'] == 'walk' for v in vehicles):
            add_walk(vehicles, citizen, ctx.transport_stats)
        dependent = citizen['independent_type'] == 0
        usable = [v for v in vehicles if not dependent or v['name'] in SHARED_MODES]

        options = {v['name']: [ctx.calculator.evaluate(trip, v, citizen) for trip in route] for v in usable}
        trips = choose_vehicle(options, citizen['archetype'], ctx.study_area, ctx.thresholds)
        schedule = create_citizen_schedule(trips, todolist)
        plugged = True

        if ctx.wp3 is not None and not dependent:
            # WP3: ¿cambiaría su transporte actual por uno eléctrico con V2G?
            new_vehicle, plugged = ctx.wp3.decide(citizen, vehicles, trips, schedule)
            if new_vehicle is not None:
                ctx.transport_stats.sample('walk')     # solo para no alterar la secuencia de azar
                trips = [ctx.calculator.evaluate(trip, new_vehicle, citizen) for trip in route]
                schedule = create_citizen_schedule(trips, todolist)

        citizen_rows += schedule
        vehicle_rows += create_vehicle_schedule(schedule, trips, plugged)

        used = trips[0]['vehicle']
        if used not in SHARED_MODES:
            vehicles = [v for v in vehicles if v['name'] != used]

    home_row = next(t for t in tasks if 'Home' in t['todo'])
    vehicle_rows += [unused_vehicle_row(v, family_name, home_row) for v in vehicles if v['name'] not in SHARED_MODES]
    return citizen_rows, vehicle_rows


def vehicle_choice_model(todolist, agent_populations, paths, study_area, pop_archetypes, day, WP3_active,
                         buildings=None, n_jobs=None, seed=None, thresholds='survey'):
    """
    Modela el transporte de un día.
    Devuelve (horario de vehículos, horario de ciudadanos) como DataFrames.
    """
    if buildings is None:
        buildings = BuildingIndex(agent_populations['building'])
    wp3 = WP3Model(paths, pop_archetypes['transport'], buildings) if WP3_active else None
    context = ChoiceContext(agent_populations, pop_archetypes, buildings, study_area, day, wp3, seed, thresholds)

    rows = todolist.sort_values('family', kind='stable').to_dict('records')
    families = [(name, list(group)) for name, group in groupby(rows, key=lambda r: r['family'])]
    results = run_by_family(process_family, context, families,
                            desc=f"Transport Choice Modelling ({day})", n_jobs=n_jobs, strict=True)

    citizen_schedule = pd.DataFrame([row for citizen_rows, _ in results for row in citizen_rows])
    vehicle_schedule = pd.DataFrame([row for _, vehicle_rows in results for row in vehicle_rows])
    return vehicle_schedule, citizen_schedule
