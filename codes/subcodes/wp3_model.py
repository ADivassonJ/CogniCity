"""
WP3: ¿cambia el ciudadano su transporte por uno eléctrico con V2G, y lo enchufa?

Los coeficientes están en archetypes/v2g_behaviour.xlsx. Antes se leía ese Excel
una o dos veces POR CIUDADANO; ahora se lee una vez al empezar.
"""
import math
import random

import numpy as np

try:
    from subcodes.tools_excel import read_excel
    from subcodes.tools_stats import ArchetypeSampler, assign_data
except ImportError:
    from tools_excel import read_excel
    from tools_stats import ArchetypeSampler, assign_data

FAMILIES_WITH_KIDS = ('f_arch_1', 'f_arch_2', 'f_arch_3', 'f_arch_6')
YOUNG_ARCHETYPES = ('c_arch_2', 'c_arch_4')      # 35 años o menos
CARSHARING_PRICE_PER_HOUR = 2.41

# Valores por defecto de la decisión de enchufar
PLUG_DEFAULTS = {'B_BATTERY_GUARANTEE': 50, 'B_CYCLE': 1, 'B_SOC': 70}


class Coefficients(dict):
    """Coeficientes de una hoja; los que no aparecen valen 0."""

    def __init__(self, path, sheet):
        table = read_excel(path, sheet_name=sheet)
        super().__init__(zip(table['Parameter'], table['Value']))

    def __missing__(self, key):
        return 0


class WP3Model:

    def __init__(self, paths, transport_archetypes, buildings):
        try:
            from subcodes.vehicle_choice_model import TripCalculator
        except ImportError:
            from vehicle_choice_model import TripCalculator

        behaviour = f"{paths['archetypes']}/v2g_behaviour.xlsx"
        self.mode3 = Coefficients(behaviour, 'ModeChoice_3modes')
        self.mode2 = Coefficients(behaviour, 'ModeChoice_2modes')
        self.plug = Coefficients(behaviour, 'Plug-in choices')

        self.buildings = buildings
        self.calculator = TripCalculator(buildings, transport_archetypes)
        self.stats = ArchetypeSampler(transport_archetypes, bernoulli=True)
        self.hubs = {kind: read_excel(f"{paths['new_POIs']}/{file}")[['osm_id', 'lat', 'lon']]
                     for kind, file in (('CSEV', 'share_mob_hubs.xlsx'), ('EV2G', 'charging_station.xlsx'))}

    # --- vehículo eléctrico hipotético ---------------------------------------
    def virtual_ev(self, kind, citizen):
        archetype = 'CS_electric' if kind == 'CSEV' else 'PC_electric'
        lat, lon = self.buildings.coords[citizen['Home']]
        hubs = self.hubs[kind]
        nearest = int(np.argmin((hubs['lat'].to_numpy() - lat)**2 + (hubs['lon'].to_numpy() - lon)**2))
        vehicle = {
            'name': f"virtual_vehicle_({kind})_{citizen['name']}",
            'archetype': archetype,
            'family': '-',
            'ubication': hubs['osm_id'].iat[nearest],
        }
        return assign_data(self.stats.variables, self.stats.sample(archetype), vehicle)

    def offer(self, kind, trip, citizen):
        """(vehículo, tiempo de viaje, tiempo a pie, coste) del primer trayecto."""
        vehicle = self.virtual_ev(kind, citizen)
        result = self.calculator.evaluate(trip, vehicle, citizen)
        cost = result['cost']
        if kind == 'CSEV':       # alquiler por horas completas
            cost += math.ceil(result['travel_time'] / 60) * CARSHARING_PRICE_PER_HOUR
        return vehicle, result['travel_time'], result['walk_time'], cost

    # --- decisión -------------------------------------------------------------
    def decide(self, citizen, vehicles, trips, schedule):
        """
        Devuelve (vehículo nuevo o None si no cambia, enchufado True/False).
        """
        current, home, activity = trips[0], schedule[0], schedule[1]
        n_evs = sum(v['archetype'] == 'PC_electric' for v in vehicles)
        # Para ofrecer V2G privado necesita un eléctrico que no sea el que ya usa
        three_modes = n_evs >= (2 if current['archetype'] == 'PC_electric' else 1)

        # Esta variable (género) hoy no entra en las fórmulas, pero gasta un número aleatorio
        if home['archetype'] not in ('c_arch_0', 'c_arch_1'):
            random.randint(0, 1)

        shared = self.offer('CSEV', current['trip'], citizen)
        private = self.offer('EV2G', current['trip'], citizen) if three_modes else (None, 0, 0, 0)

        profile = {
            'pt': current['vehicle'] == 'Public_transport',
            'ev': current['vehicle'] != 'Public_transport' and current['archetype'] == 'PC_electric',
            'gaso': current['vehicle'] != 'Public_transport' and current['archetype'] == 'PC_petrol',
            'has_ev': n_evs > 0,
            'kids': home['family_archetype'] in FAMILIES_WITH_KIDS,
            'older': 0 if home['archetype'] in YOUNG_ARCHETYPES else 1,
            'income': home['s_class'],
        }

        mode = self.choose_mode(three_modes, profile, current, private, shared)
        if mode == 'current':
            return None, False
        vehicle, _, _, cost = private if mode == 'private' else shared
        return vehicle, self.choose_plug(profile, activity, cost)

    def choose_mode(self, three_modes, p, current, private, shared):
        b = self.mode3 if three_modes else self.mode2
        _, private_time, private_walk, private_cost = private
        _, shared_time, shared_walk, shared_cost = shared

        v_current = (
            b['B_Cost_all'] * current['cost']
            + b['B_TravelTime_PTBike'] * current['conmu_time'] * p['pt']
            + b['B_WalkTime_all'] * current['walk_time']
        )
        v_private = 0
        if three_modes:
            v_private = (
                b['ASC_EV2G_PTUser'] * p['pt'] + b['ASC_EV2G_EVUser'] * p['ev'] + b['ASC_EV2G_GasoUser'] * p['gaso']
                + b['B_Cost_all'] * private_cost
                + b['B_TravelTime_V2G_PTBikeUser'] * private_time * p['pt']
                + b['B_WalkTime_all'] * private_walk
                + b['B_AGE_EV2G'] * p['older']
                + b['B_EV_OWNERSHIP_EV2G'] * p['has_ev']
                + b['B_HAVING_KIDS_V2G'] * p['kids']
            )
        v_shared = (
            b['ASC_CSV2G_PTUser'] * p['pt'] + b['ASC_CSV2G_GasoUser'] * p['gaso'] + b['ASC_CSV2G_EVUser'] * p['ev']
            + b['B_Cost_all'] * shared_cost
            + b['B_TravelTime_V2G_PTBikeUser'] * shared_time * p['pt']
            + b['B_WalkTime_all'] * shared_walk
        )
        # OJO (informe, B2): por un paréntesis que falta en el original, tener
        # eléctrico o hijos solo cuenta si la clase es 'Working'. Se mantiene.
        if p['income'] == 'Working':
            v_shared += (b['B_EV_OWNERSHIP_CSV2G'] * p['has_ev'] + b['B_HAVING_KIDS_V2G'] * p['kids']
                         + b['B_INCOME_LOW_CSV2G'])

        weights = [math.exp(v_current), math.exp(v_private) if three_modes else 0, math.exp(v_shared)]
        total = sum(weights)
        return random.choices(['current', 'private', 'shared'], weights=[w / total for w in weights])[0]

    def choose_plug(self, p, activity, cost):
        b = self.plug
        at_work = activity['todo'] == 'WoS'
        # OJO (informe, B2): mismo paréntesis. Solo 'Working' usa la fórmula completa.
        if p['income'] == 'Working':
            v = (
                b['ASC_PLUGIN']
                + b['B_LOCATION_WORK'] * at_work
                + b['B_LOCATION_SHOPPING'] * (not at_work)
                + b['B_PARK_TIME'] * ((activity['out'] - activity['in']) / 60)
                + b['B_COST_SAVING'] * cost
                + sum(b[name] * value for name, value in PLUG_DEFAULTS.items())
                + b['B_AGE'] * p['older']
                + b['B_INCOME_LOW']
            )
        elif p['income'] == 'Salariat':
            v = b['B_INCOME_HIGH']
        else:
            v = 0
        p_plug = math.exp(v) / (math.exp(v) + 1.0)
        return random.choices([True, False], weights=[p_plug, 1 - p_plug])[0]
