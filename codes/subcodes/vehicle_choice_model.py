"""
Transport choice: how each citizen travels and what each vehicle does.

Input:  to-do list of the day (todo_list.py) and populations.
Output: citizen schedule and vehicle schedule.

The part on shared V2G vehicles (WP3) is in wp3_model.py.
"""
import random
from collections import defaultdict
from itertools import groupby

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
SHARED_MODES = ('walk', 'Public_transport')     # using them does not make them unavailable

# Distance thresholds in km (D1, D2, D3) for the choice of transport mode
AREA_THRESHOLDS = {
    'Aradas':   (0.342, 0.501, 0.661),
    'Annelinn': (3.920, 4.210, 4.485),
}
ARCHETYPE_THRESHOLDS = {
    'c_arch_0': (1.893, 6.323, 21.313),
    'c_arch_1': (1.75, 4.688, 13.938),
    'c_arch_2': (1.255, 5.995, 0.00),
    'c_arch_3': (1.965, 2.730, 15.48),
    'c_arch_4': (1.345, 9.410, 18.865),
}
DEFAULT_THRESHOLDS = (1.65, 8.48, 17.46)

# Values copied from each trip to the citizen schedule
TRIP_METRICS = ('walk_time', 'travel_time', 'wait_time', 'cost', 'mjkm', 'benefits', 'emissions')


# =============================================================================
# TRIPS
# =============================================================================
class TripCalculator:
    """
    Compute the distance, time, cost and emissions of a trip.
    Distances already computed are kept, so they are not repeated.
    """

    def __init__(self, buildings, transport_archetypes):
        self.buildings = buildings
        # By vehicle type: is a car park/stop needed, and of what type?
        self.access = {
            r['name']: (r['P1'], r['P2'], r['P1s'], r['P2s'])
            for r in reversed(transport_archetypes.to_dict('records'))
        }
        self._km = {}

    def legs(self, trip, vehicle_archetype):
        """Actual legs: origin -> car park -> car park -> destination."""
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
        """Totals of the trip 'trip' = (origin, destination) with that vehicle."""
        legs = self.legs(trip, vehicle['archetype'])
        only_walk = vehicle['archetype'] == 'walk'

        is_virtual = any('virtual' in place for leg in legs for place in leg)
        if is_virtual:      # no coordinates: use the average distance of the citizen
            # Valid both to go to an errand and to come back from it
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
            # With a vehicle: walk to it, drive, and walk to the destination
            driving = not only_walk and (len(legs) == 1 or i % 2 == 1)
            if driving:
                total['travel_time'] += km / vehicle['v']
                total['mjkm'] += vehicle['mjkm'] * km
                total['emissions'] += vehicle['CO2km'] * km
                if vehicle['name'] == 'Public_transport':
                    total['cost'] += vehicle['price']             # ticket: fixed price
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
# MODE CHOICE
# =============================================================================
def mode_probabilities(d, thresholds):
    """(P_walk, P_public, P_private) for an average distance of d km."""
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


def choose_vehicle(options, citizen_archetype, study_area):
    """
    options: {vehicle name: [evaluated trips]}
    Return the trips of the chosen vehicle.
    """
    thresholds = AREA_THRESHOLDS.get(study_area) or ARCHETYPE_THRESHOLDS.get(citizen_archetype, DEFAULT_THRESHOLDS)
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
    """Add 'walk' to the vehicles of the family (once per family)."""
    walk = {'name': 'walk', 'archetype': 'walk', 'family': citizen['family'], 'ubication': citizen['Home']}
    walk = assign_data(transport_stats.variables, transport_stats.sample('walk'), walk)
    walk['v'] = citizen['walk_speed']
    vehicles.append(walk)


# =============================================================================
# SCHEDULES
# =============================================================================
def create_citizen_schedule(trips, todolist):
    """Set the arrival and departure time of each activity. 'todolist' is sorted by trip."""
    schedule = []
    out_time = None
    for i, task in enumerate(todolist):
        row = dict(task)
        if row['todo'] == 'Home_out':
            # Leaves home just in time to arrive at opening time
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
    """Merge consecutive activities in the same building and remove those of duration 0."""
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
    """Schedule of the chosen vehicle, from the schedule of its user."""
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
            # The vehicle is not where the person is, but where it was parked
            if i < len(rows) - 1:
                row['osm_id'] = trips[i]['complete_trip'][0][1]
            elif len(trips[i - 1]['complete_trip']) > 2:
                row['osm_id'] = trips[i - 1]['complete_trip'][2][0]
            else:
                row['osm_id'] = first['complete_trip'][0][1]
        row['plugged'] = plugged
    return rows


def unused_vehicle_row(vehicle, family_name, home_row):
    """Vehicle that stays at home all day."""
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
# PROCESSING PER FAMILY
# =============================================================================
class ChoiceContext:
    """Data shared by all the families. Prepared once per day."""

    def __init__(self, agent_populations, pop_archetypes, buildings, study_area, day, wp3=None, seed=None):
        self.study_area = study_area
        self.day = day
        self.seed = seed
        self.wp3 = wp3
        self.citizens = {c['name']: c for c in agent_populations['citizen'].to_dict('records')}
        self.transport_stats = ArchetypeSampler(pop_archetypes['transport'])
        self.calculator = TripCalculator(buildings, pop_archetypes['transport'])
        self.vehicles = defaultdict(list)
        for vehicle in agent_populations['transport'].to_dict('records'):
            self.vehicles[vehicle['family']].append(vehicle)


def process_family(ctx, item):
    """item: (family name, its rows of the to-do list)."""
    family_name, tasks = item
    if ctx.seed is not None:
        seed_everything(ctx.seed, ctx.day, family_name)

    vehicles = list(ctx.vehicles.get(family_name, []))
    by_member = defaultdict(list)
    for task in tasks:
        by_member[task['agent']].append(task)

    # Random order: whoever goes first gets the car first
    members = list(by_member)
    random.shuffle(members)

    citizen_rows, vehicle_rows = [], []
    for name in members:
        todolist = sorted(by_member[name], key=lambda t: t['trip'])
        if len(todolist) == 1:
            continue                                   # does not leave home
        citizen = ctx.citizens[name]
        places = [t['osm_id'] for t in todolist]
        route = list(zip(places, places[1:]))

        if not any(v['name'] == 'walk' for v in vehicles):
            add_walk(vehicles, citizen, ctx.transport_stats)
        dependent = citizen['independent_type'] == 0
        usable = [v for v in vehicles if not dependent or v['name'] in SHARED_MODES]

        options = {v['name']: [ctx.calculator.evaluate(trip, v, citizen) for trip in route] for v in usable}
        trips = choose_vehicle(options, citizen['archetype'], ctx.study_area)
        schedule = create_citizen_schedule(trips, todolist)
        plugged = True

        if ctx.wp3 is not None and not dependent:
            # WP3: would they switch their current transport for an electric one with V2G?
            new_vehicle, plugged = ctx.wp3.decide(citizen, vehicles, trips, schedule)
            if new_vehicle is not None:
                ctx.transport_stats.sample('walk')     # only to keep the random sequence unchanged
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
                         buildings=None, n_jobs=None, seed=None):
    """
    Model the transport of one day.
    Return (vehicle schedule, citizen schedule) as DataFrames.
    """
    if buildings is None:
        buildings = BuildingIndex(agent_populations['building'])
    wp3 = WP3Model(paths, pop_archetypes['transport'], buildings) if WP3_active else None
    context = ChoiceContext(agent_populations, pop_archetypes, buildings, study_area, day, wp3, seed)

    rows = todolist.sort_values('family', kind='stable').to_dict('records')
    families = [(name, list(group)) for name, group in groupby(rows, key=lambda r: r['family'])]
    results = run_by_family(process_family, context, families,
                            desc=f"Transport Choice Modelling ({day})", n_jobs=n_jobs, strict=True)

    citizen_schedule = pd.DataFrame([row for citizen_rows, _ in results for row in citizen_rows])
    vehicle_schedule = pd.DataFrame([row for _, vehicle_rows in results for row in vehicle_rows])
    return vehicle_schedule, citizen_schedule
