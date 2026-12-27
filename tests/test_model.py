"""
Quick checks of the model (less than a minute). Run with:
    python -m unittest discover tests
They use a small imaginary town and the tables of the base case. They need no internet
and write nothing to data/ or results/.
"""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import requests
import shapely
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'codes'))

import CogniCity as program  # noqa: E402
from subcodes import Documents_initialisation as initialisation  # noqa: E402
from subcodes import osm_buildings, osm_server, study_area, tools_excel  # noqa: E402
from subcodes.results_clean import quantify_schedule_keep_all_columns  # noqa: E402
from subcodes.todo_list import todolist_family_creation  # noqa: E402
from subcodes.tools_excel import read_excel  # noqa: E402
from subcodes.tools_spatial import BuildingIndex, haversine_m  # noqa: E402
from subcodes.tools_stats import ArchetypeSampler, seed_everything  # noqa: E402
from subcodes.vehicle_choice_model import TripCalculator, vehicle_choice_model  # noqa: E402
from subcodes.wp3_model import WP3Model  # noqa: E402

BASE_CASE = ROOT / 'system' / 'base_case'
CITY = shapely.box(5.00, 52.03, 5.20, 52.13)
DISTRICT_LIMITS = shapely.box(5.09, 52.07, 5.11, 52.08)


def imaginary_town(archetypes, population=300):
    """Buildings scattered at random over a city, and the population of one of its districts."""
    rng = np.random.default_rng(0)
    amounts = {'Home': 400, 'study': 40, 'Dutties': 300, 'private_transportation': 200, 'public_transportation': 300,
               'charging_station': 30, 'Salariat': 200, 'Intermediate': 200, 'Working': 200}
    tables = []
    for kind, n in amounts.items():
        west, south, east, north = (DISTRICT_LIMITS if kind == 'Home' else CITY).bounds
        table = pd.DataFrame({'building_type': f'building_{kind}', 'osm_id': [f'W{kind}{i}' for i in range(n)],
                              'lat': rng.uniform(south, north, n), 'lon': rng.uniform(west, east, n)})
        kinds = [kind, 'work'] if kind in ('study', 'Dutties', 'Salariat', 'Intermediate', 'Working') else [kind]
        tables += [table.assign(archetype=k) for k in kinds]
    buildings = osm_buildings.add_opening_hours(pd.concat(tables, ignore_index=True), archetypes['building'])
    buildings['node'] = 'unknown'

    stats = {k: read_excel(BASE_CASE / 'archetypes' / f'stats_{k}.xlsx') for k in ('synpop', 'class', 'trans')}
    people = initialisation.Citizen_inventory_creation(archetypes['citizen'].copy(), population)
    _, citizens, families = initialisation.Citizen_distribution_in_families(
        archetypes['family'], people, stats['synpop'], archetypes)
    families = initialisation.social_class_assingment(families, stats['class'])
    _, citizens, vehicles = initialisation.Utilities_assignment(
        citizens, families, archetypes, buildings, stats['trans'], DISTRICT_LIMITS)
    return {'building': buildings, 'citizen': citizens, 'transport': vehicles}


class TestModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.arch = {k: read_excel(BASE_CASE / 'archetypes' / f'pop_archetypes_{k}.xlsx').query("state != 'inactive'")
                    for k in ('citizen', 'building', 'transport', 'family')}
        seed_everything(1, 'imaginary town')
        cls.pops = imaginary_town(cls.arch)
        cls.system = read_excel(ROOT / 'system' / 'system_management.xlsx')
        cls.buildings = BuildingIndex(cls.pops['building'])

        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        stations = cls.pops['building'].query("archetype == 'charging_station'")
        for file in ('charging_station.xlsx', 'share_mob_hubs.xlsx'):
            tools_excel.write_excel(stations, Path(folder.name) / file)
        cls.paths = {'archetypes': BASE_CASE / 'archetypes', 'new_POIs': Path(folder.name)}

    def run_day(self, day='Tu', wp3=False, n_jobs=1, seed=7):
        todo = todolist_family_creation(self.pops['citizen'], self.buildings, self.system, day,
                                        self.arch['citizen'], self.arch['building'], n_jobs, seed)
        vehicles, citizens = vehicle_choice_model(todo, self.pops, self.paths, 'Imaginary', self.arch, day, wp3,
                                                  self.buildings, n_jobs, seed)
        return todo, vehicles, citizens

    def assert_same(self, a, b):
        for x, y in zip(a, b):
            pd.testing.assert_frame_equal(x, y)

    def test_same_seed_same_result(self):
        self.assert_same(self.run_day(), self.run_day())

    def test_parallel_equals_serial(self):
        self.assert_same(self.run_day(wp3=True), self.run_day(wp3=True, n_jobs=2))

    def test_different_seeds_differ(self):
        self.assertFalse(self.run_day(seed=1)[2].equals(self.run_day(seed=2)[2]))

    def test_every_citizen_appears(self):
        for day in ('Mo', 'Fr', 'Sa', 'Su'):
            todo, _, _ = self.run_day(day)
            self.assertEqual(set(todo['agent']), set(self.pops['citizen']['name']))

    def test_nearest_building(self):
        b = self.pops['building']
        parking = b[b['archetype'] == 'private_transportation']
        for home in self.pops['citizen']['Home'].head(20):
            lat, lon = self.buildings.coords[home]
            found = self.buildings.coords[self.buildings.nearest(home, 'private_transportation')]
            best = haversine_m(lat, lon, parking['lat'].to_numpy(), parking['lon'].to_numpy()).min()
            self.assertAlmostEqual(haversine_m(lat, lon, *found), best, places=6)

    def test_hourly_slots(self):
        df = pd.DataFrame({'agent': 'a', 'day': 'Mo', 'in': [0, 90], 'out': [120, 200], 'todo': ['x', 'y']})
        out = quantify_schedule_keep_all_columns(df, 24)
        self.assertEqual(out['time_slot'].tolist(), ['00:00', '01:00', '02:00', '03:00'])
        self.assertEqual(out['todo'].tolist(), ['x', 'x', 'y', 'y'])

    # --- One test for each corrected bug ---
    def test_B1_east_west_distances(self):
        """0.01 degrees of longitude in Utrecht are about 683 m, not 1,112."""
        b = pd.DataFrame({'osm_id': ['a', 'b', 'c'], 'archetype': 'x', 'node': 0,
                          'lat': [52.08, 52.08, 52.09], 'lon': [5.10, 5.11, 5.10]})
        calc = TripCalculator(BuildingIndex(b), self.arch['transport'])
        self.assertAlmostEqual(calc.km('a', 'b') / 1.293, 0.683, places=3)    # east-west
        self.assertAlmostEqual(calc.km('a', 'c') / 1.293, 1.112, places=3)    # north-south

    def test_B1_matches_the_haversine_library(self):
        from haversine import haversine
        calc = TripCalculator(self.buildings, self.arch['transport'])
        homes = self.pops['citizen']['Home'].drop_duplicates().tolist()[:40]
        for a, b in zip(homes, homes[1:]):
            real = haversine(self.buildings.coords[a], self.buildings.coords[b]) * 1.293
            self.assertAlmostEqual(calc.km(a, b), real, places=4)

    def wp3_probabilities(self, method, *args):
        """Call a WP3 decision and return the weights used for the draw."""
        wp3 = WP3Model(self.paths, self.arch['transport'], self.buildings)
        with mock.patch.object(random, 'choices', side_effect=lambda options, weights: [weights]):
            return getattr(wp3, method)(*args)

    def test_B2_owning_an_ev_counts_for_all_classes(self):
        trip = {'cost': 1, 'conmu_time': 20, 'walk_time': 5}
        offer = (None, 15, 5, 1)
        for income in ('Salariat', 'Intermediate', 'Working'):
            for three_modes in (True, False):
                base = dict(pt=True, ev=False, gaso=False, kids=False, older=1, income=income)
                without = self.wp3_probabilities('choose_mode', three_modes, {**base, 'has_ev': False}, trip, offer, offer)
                with_ev = self.wp3_probabilities('choose_mode', three_modes, {**base, 'has_ev': True}, trip, offer, offer)
                # shared/current ratio: exp(coefficient of owning an EV)
                b = 0.481 if three_modes else 0.594
                self.assertAlmostEqual(with_ev[2] / with_ev[0] / (without[2] / without[0]), np.exp(b), places=6)

    def test_B2_plugging_in_uses_the_whole_formula(self):
        activity = {'todo': 'WoS', 'in': 480, 'out': 960}
        common = 0.7327 - 0.2127 + 0.0731 * 8 + 0.1287 * 2 + 0.004 * 50 - 0.048 - 0.0076 * 70
        for income, extra in (('Working', 0.1735), ('Intermediate', 0), ('Salariat', 0.2687)):
            plug, _ = self.wp3_probabilities('choose_plug', {'older': 1, 'income': income}, activity, 2)
            self.assertAlmostEqual(plug, 1 / (1 + np.exp(-(common + extra))), places=9)

    def test_B4_errands_at_the_errand_distance(self):
        """The distance of errands follows dist_poi and does not change with dist_wos."""
        def duties(**changes):
            citizens = self.pops['citizen'].assign(**changes)
            todo = todolist_family_creation(citizens, self.buildings, self.system, 'Su', self.arch['citizen'],
                                            self.arch['building'], 1, 7)
            return todo[todo['todo'] == 'Dutties'].reset_index(drop=True)
        base = duties()
        pd.testing.assert_frame_equal(base, duties(dist_wos=1000.0))
        near = pd.to_numeric(duties(dist_poi=3000.0)['dist'], errors='coerce').mean()
        far = pd.to_numeric(base['dist'], errors='coerce').mean()
        self.assertLess(near, far)

    def test_B6_work_distance_from_home(self):
        from haversine import Unit, haversine
        todo, _, _ = self.run_day('Tu')
        self.assertFalse((todo['dist'].astype(str) == 'Error').any())
        work = todo[(todo['todo'] == 'WoS') & (todo['dist'].astype(str) != 'virtual')]
        homes = self.pops['citizen'].set_index('name')['Home']
        for agent, place, dist in zip(work['agent'], work['osm_id'], work['dist']):
            self.assertAlmostEqual(
                dist, haversine(self.buildings.coords[homes[agent]], self.buildings.coords[place], unit=Unit.METERS))

    def test_B7_virtual_errand_same_distance_both_ways(self):
        calc = TripCalculator(self.buildings, self.arch['transport'])
        citizen = self.pops['citizen'].iloc[0].to_dict()
        walk = {'name': 'walk', 'archetype': 'walk', 'v': 80}
        home, duty = citizen['Home'], 'virtual_Dutties_citizen_0_0'
        there = calc.evaluate((home, duty), walk, citizen)['distance']
        back = calc.evaluate((duty, home), walk, citizen)['distance']
        self.assertEqual(there, back)
        self.assertAlmostEqual(there, citizen['dist_poi'] / 1000)

    def test_B10_a_fixed_time_is_not_a_probability(self):
        table = pd.DataFrame([{'name': 'x', 'cierre_mu': 1440, 'cierre_sigma': 0, 'cierre_max': 1440, 'cierre_min': 0,
                               'si_no_mu': 1, 'si_no_sigma': 0, 'si_no_max': 1, 'si_no_min': 0}])
        self.assertEqual(ArchetypeSampler(table, bernoulli=True).sample('x'), {'cierre': 1440, 'si_no': 1})

    def test_charging_in_the_cell_where_the_car_is_parked(self):
        try:
            sys.path.insert(0, str(ROOT / 'codes' / 'subcodes' / 'Tests'))
            import charging_optimization as charging
        except ImportError as error:
            self.skipTest(str(error))
        car = {'agent': 'a', 'cells': ['A', 'B'] + [None] * 5, 'batt': 60.0, 'soc0': 0.8,
               'arr': np.array([1080, 1080] + [-1] * 5), 'e': np.array([3.7, 7.4] + [0.0] * 5),
               'dep': np.array([480, 480] + [-1] * 5)}
        r = charging.run_fleet([car], charging.RULES, 0, 0, 1, collect=True)
        kwh = {c: p.sum() / 60 for c, p in r['cell_power'].items()}
        self.assertAlmostEqual(kwh['A'], 3.7, places=6)
        self.assertAlmostEqual(kwh['B'], 7.4, places=6)
        np.testing.assert_allclose(sum(r['cell_power'].values()), r['fleet'], atol=1e-9)


# --- Study areas ---------------------------------------------------------------
def place(name, category, kind, address_type, geometry, city='Utrecht', **more):
    """A result with the format of Nominatim."""
    return {'name': name, 'display_name': f'{name}, {city}, Netherlands', 'category': category, 'type': kind,
            'addresstype': address_type, 'lat': '52.074', 'lon': '5.097', 'geojson': geometry,
            'address': {'city': city, 'country': 'Netherlands'}, **more}


def square(west, south, east, north):
    return {'type': 'Polygon', 'coordinates': [[[west, south], [east, south], [east, north], [west, north],
                                                [west, south]]]}


POINT = {'type': 'Point', 'coordinates': [5.097, 52.074]}
UTRECHT = place('Utrecht', 'boundary', 'administrative', 'city', square(4.97, 52.02, 5.20, 52.15))
STATION = place('Kanaleneiland', 'railway', 'station', 'railway', POINT)
DISTRICT = place('Kanaleneiland', 'boundary', 'administrative', 'quarter', square(5.087, 52.067, 5.107, 52.081))
OTHER = place('Kanaleneiland', 'boundary', 'administrative', 'quarter', square(6, 53, 6.01, 53.01), city='Elsewhere')


class TestStudyArea(unittest.TestCase):

    def find(self, answers, *args, **options):
        """Look for a place with the given answers of Nominatim, one per request."""
        self.asked = []

        def search(query):
            self.asked.append(query)
            return answers[len(self.asked) - 1]

        with mock.patch.object(study_area, 'search', search), mock.patch('builtins.print') as self.printed:
            return study_area.find_study_area(*args, **options)

    def assert_message(self, text, *args, **options):
        with self.assertRaises(study_area.StudyAreaError) as caught:
            self.find(*args, **options)
        self.assertIn(text, str(caught.exception))

    def test_the_district_is_chosen_not_the_station(self):
        area = self.find([[STATION, DISTRICT], [UTRECHT]], 'Kanaleneiland')
        self.assertTrue(area.boundary.equals(shape(DISTRICT['geojson'])))
        self.assertEqual(self.asked, ['Kanaleneiland', 'Utrecht, Netherlands'])
        self.assertTrue(area.surroundings.covers(area.boundary))

    def test_other_places_with_the_same_name_are_reported(self):
        self.find([[DISTRICT, OTHER], [UTRECHT]], 'Kanaleneiland')
        self.assertIn('Elsewhere', str(self.printed.call_args_list))

    def test_clear_messages(self):
        self.assert_message('was not found', [[]], 'Canal Island')
        self.assert_message('without a district boundary', [[STATION]], 'Kanaleneiland')
        huge = place('Netherlands', 'boundary', 'administrative', 'country', square(3.3, 50.7, 7.2, 53.6))
        self.assert_message('too large', [[huge]], 'Netherlands')

    def test_circle_around_a_place_without_boundary(self):
        area = self.find([[STATION], [UTRECHT]], 'Kanaleneiland', radius_m=500)
        self.assertAlmostEqual(area.km2, 0.785, places=1)

    def test_without_municipality_a_distance_is_used(self):
        area = self.find([[DISTRICT], []], 'Kanaleneiland')
        self.assertGreater(study_area.to_metres(area.surroundings, area.boundary).area / 1e6, 300)

    def test_boundary_file_and_saved_area(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'limits.geojson'
            file.write_text(json.dumps(DISTRICT['geojson']))
            area = self.find([[UTRECHT]], 'My area', city='Utrecht, Netherlands', boundary=file)
            area.save(Path(folder) / 'area.geojson')
            saved = study_area.StudyArea.load(Path(folder) / 'area.geojson')
            self.assertTrue(saved.boundary.equals(area.boundary))
            self.assertTrue(saved.surroundings.equals(area.surroundings))
            file.write_text('not a map')
            self.assert_message('could not be read', [], 'My area', city='Utrecht', boundary=file)

    def test_folder_name(self):
        self.assertEqual(study_area.folder_name('Centre/North: "old" '), 'Centre_North_ _old_')

    def test_unclassified_buildings_become_homes_when_they_are_the_majority(self):
        elements = pd.DataFrame({'osm_id': ['W1', 'W2', 'W3', 'W4', 'W5'], 'lat': 52.074, 'lon': 5.097,
                                 'building': ['yes', 'yes', 'yes', 'apartments', 'yes'],
                                 'shop': [None, None, None, None, 'bakery'], 'm2': [200, 150, 10, 300, 90]})
        tags = {'Home': {'building': ['apartments']}, 'work': {'shop': ['bakery']}}
        boundary = shape(DISTRICT['geojson'])
        with mock.patch('builtins.print'):
            classified = osm_buildings.classify(elements, tags)
            result = osm_buildings.add_unclassified_homes(classified, elements, boundary)
        homes = result.loc[result['archetype'] == 'Home', 'osm_id']
        self.assertEqual(sorted(homes), ['W1', 'W2', 'W4'])       # W3 is a shed and W5 a shop

    def test_a_bay_that_touches_the_city_is_left_out(self):
        elements = pd.DataFrame({'osm_id': ['W1', 'R7156290'], 'lat': [52.09, 54.06], 'lon': [5.12, 4.08]})
        kept = osm_buildings.near(elements, shape(UTRECHT['geojson']))
        self.assertEqual(kept['osm_id'].tolist(), ['W1'])

    def test_a_table_too_long_for_excel_is_split_and_joined(self):
        table = pd.DataFrame({'a': range(25), 'b': 'x'})
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(tools_excel, 'MAX_EXCEL_ROWS', 11):
            file = Path(folder) / 'long.xlsx'
            tools_excel.write_sheets(file, {'quantified': table, 'other': table.head(3)})
            with pd.ExcelFile(file) as book:
                self.assertEqual(book.sheet_names, ['quantified', 'quantified_part2', 'quantified_part3', 'other'])
            pd.testing.assert_frame_equal(tools_excel.read_table(file, 'quantified'), table)

    def test_a_town_without_car_parks_does_not_stop_the_model(self):
        places = pd.DataFrame({'osm_id': ['W1'], 'lat': [52.074], 'lon': [5.097], 'archetype': ['Home']})
        index = BuildingIndex(places)
        self.assertEqual(index.nearest('W1', 'private_transportation'), 'W1')
        self.assertEqual(len(index.poi_set('Dutties')), 0)


class TestBaseCase(unittest.TestCase):
    """A district without data uses those of the base case, but only if the user accepts it."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        area = Path(folder.name) / 'data' / 'Oog in Al'
        self.paths = {'base_case': BASE_CASE, 'archetypes': area / 'archetypes', 'population': area / 'population',
                      'maps': area / 'maps', 'new_POIs': area / 'maps' / 'new_POIs'}

    def prepare(self, base_case):
        with mock.patch('builtins.print') as printed:
            initialisation.prepare_area_folder(self.paths, 'Oog in Al', base_case)
        return str(printed.call_args_list)

    def ask(self, *answers):
        with mock.patch('builtins.input', side_effect=answers) as asked, mock.patch('builtins.print') as printed:
            return program.ask_base_case('Oog in Al', ['stats_class']), asked.call_count, str(printed.call_args_list)

    def test_without_permission_nothing_is_copied(self):
        for refuse in (False, lambda *_: False):
            with self.assertRaises(study_area.StudyAreaError):
                self.prepare(refuse)
        self.assertFalse(self.paths['archetypes'].exists())

    def test_with_permission_the_tables_are_copied_and_it_is_said_every_time(self):
        self.assertIn('Kanaleneiland', self.prepare(True))
        self.assertEqual(len(list(self.paths['archetypes'].glob('*.xlsx'))), 8)
        self.assertIn('Kanaleneiland', self.prepare(False))          # there are tables now: nothing to ask

    def test_only_the_missing_tables_are_asked_for_and_own_ones_are_kept(self):
        self.paths['archetypes'].mkdir(parents=True)
        own = self.paths['archetypes'] / 'stats_class.xlsx'
        own.write_text('mine')
        asked = []
        printed = self.prepare(lambda area, missing: asked.extend(missing) or True)
        self.assertEqual((len(asked), own.read_text()), (7, 'mine'))
        self.assertNotIn('stats_class', printed)

    def test_questions(self):
        self.assertEqual(self.ask('no')[:2], (False, 1))
        accepted, questions, printed = self.ask('what?', 'yes', 'no', 'ok')
        self.assertEqual((accepted, questions), (True, 4))           # it insists until it reads OK
        self.assertIn('DOI', printed)


class TestDownloads(unittest.TestCase):

    def test_downloads_are_deleted_only_when_the_map_is_saved(self):
        town = pd.DataFrame({'building_type': 'x', 'osm_id': ['W1', 'W2'], 'lat': 52.074, 'lon': 5.097,
                             'archetype': ['Home', 'charging_station'], 'node': 'unknown'})
        with tempfile.TemporaryDirectory() as folder, mock.patch('builtins.print'):
            maps = Path(folder) / 'maps'
            paths = {'maps': maps, 'new_POIs': maps / 'new_POIs', 'population': Path(folder)}
            for name in ('cache', 'new_POIs'):
                (maps / name).mkdir(parents=True)
            (maps / 'cache' / 'shop.pkl').write_text('download')

            def run(result):
                with mock.patch.object(initialisation, 'load_or_download_buildings', side_effect=[result]):
                    initialisation.Geodata_initialization('Kanaleneiland', paths, {'building': None}, {})

            with self.assertRaises(study_area.StudyAreaError):
                run(study_area.StudyAreaError('the servers do not answer'))
            self.assertTrue((maps / 'cache' / 'shop.pkl').exists())
            run(town)
            self.assertFalse((maps / 'cache').exists())
            self.assertEqual(len(pd.read_parquet(Path(folder) / 'pop_building.parquet')), 2)


class TestServers(unittest.TestCase):
    """Overloaded servers: the program waits, tries the other one and never keeps partial data."""

    def ask(self, plan, waits=(30, 60)):
        """plan: {server: [exception or answer, ...]}. Return the answer, the waits and the final order."""
        servers, slept = list(plan), []

        def request(server):
            result = plan[server].pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        with mock.patch('builtins.print'):
            return osm_server.ask(servers, request, 'shop', waits, slept.append), slept, servers

    def test_the_other_server_is_used_without_waiting(self):
        answer, slept, servers = self.ask({'a': [requests.ConnectTimeout()], 'b': ['data']})
        self.assertEqual((answer, slept, servers), ('data', [], ['b', 'a']))

    def test_waits_and_asks_again(self):
        busy = osm_server.ServerBusy
        answer, slept, _ = self.ask({'a': [busy('504'), busy('429', wait=90), 'data']})
        self.assertEqual((answer, slept), ('data', [30, 90]))         # 90 s were asked by the server

    def test_gives_up_in_the_end(self):
        with self.assertRaises(requests.ConnectionError):
            self.ask({'a': [requests.ConnectionError()] * 3})

    def test_a_server_that_refuses_is_not_asked_again(self):
        busy = osm_server.ServerBusy('504')
        answer, _, servers = self.ask({'a': [osm_server.ServerRefused('403')], 'b': [busy, 'data']})
        self.assertEqual((answer, servers), ('data', ['b']))

    def test_partial_answers_are_rejected(self):
        def answer(status, body, **headers):
            response = requests.Response()
            response.status_code, response._content = status, body.encode()
            response.headers.update(headers)
            return response

        for bad in (answer(200, '{"elements": [], "remark": "runtime error: Query timed out"}'),
                    answer(200, '<html>'), answer(504, '')):
            with self.assertRaises(osm_server.ServerBusy):
                osm_server.check_answer(bad)
        with self.assertRaises(osm_server.ServerBusy) as caught:
            osm_server.check_answer(answer(429, '', **{'Retry-After': '40'}))
        self.assertEqual(caught.exception.wait, 40)
        with self.assertRaises(osm_server.ServerRefused):
            osm_server.check_answer(answer(403, ''))
        osm_server.check_answer(answer(200, '{"elements": []}'))


if __name__ == '__main__':
    unittest.main()
