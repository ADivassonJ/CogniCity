"""
Comprobaciones rápidas del modelo (menos de un minuto). Ejecutar con:
    python -m unittest discover tests
Usan los datos de data/s01 y no escriben nada en results/.
"""
import random
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'codes'))

from subcodes.results_clean import quantify_schedule_keep_all_columns  # noqa: E402
from subcodes.todo_list import todolist_family_creation  # noqa: E402
from subcodes.tools_excel import read_excel  # noqa: E402
from subcodes.tools_spatial import BuildingIndex, haversine_m  # noqa: E402
from subcodes.tools_stats import ArchetypeSampler  # noqa: E402
from subcodes.vehicle_choice_model import TripCalculator, vehicle_choice_model  # noqa: E402
from subcodes.wp3_model import WP3Model  # noqa: E402

AREA = 'Oog in Al'
DATA = ROOT / 'data' / 's01' / AREA


class TestModelo(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.pops = {k: pd.read_parquet(DATA / 'population' / f'pop_{k}.parquet')
                    for k in ('citizen', 'building', 'transport')}
        cls.arch = {k: read_excel(DATA / 'archetypes' / f'pop_archetypes_{k}.xlsx').query("state != 'inactive'")
                    for k in ('citizen', 'building', 'transport')}
        cls.system = read_excel(ROOT / 'system' / 'system_management.xlsx')
        cls.paths = {'archetypes': DATA / 'archetypes', 'new_POIs': DATA / 'maps' / 'new_POIs'}
        cls.buildings = BuildingIndex(cls.pops['building'])

    def run_day(self, day='Tu', wp3=False, n_jobs=1, seed=7):
        todo = todolist_family_creation(self.pops['citizen'], self.buildings, self.system, day,
                                        self.arch['citizen'], self.arch['building'], n_jobs, seed)
        vehicles, citizens = vehicle_choice_model(todo, self.pops, self.paths, AREA, self.arch, day, wp3,
                                                  self.buildings, n_jobs, seed)
        return todo, vehicles, citizens

    def assert_same(self, a, b):
        for x, y in zip(a, b):
            pd.testing.assert_frame_equal(x, y)

    def test_misma_semilla_mismo_resultado(self):
        self.assert_same(self.run_day(), self.run_day())

    def test_paralelo_igual_que_secuencial(self):
        self.assert_same(self.run_day(wp3=True), self.run_day(wp3=True, n_jobs=2))

    def test_semillas_distintas_cambian(self):
        self.assertFalse(self.run_day(seed=1)[2].equals(self.run_day(seed=2)[2]))

    def test_todas_las_familias_aparecen(self):
        for day in ('Mo', 'Fr', 'Sa', 'Su'):
            todo, _, _ = self.run_day(day)
            self.assertEqual(set(todo['agent']), set(self.pops['citizen']['name']))

    def test_edificio_mas_cercano(self):
        b = self.pops['building']
        parking = b[b['archetype'] == 'private_transportation']
        for home in self.pops['citizen']['Home'].head(20):
            lat, lon = self.buildings.coords[home]
            found = self.buildings.coords[self.buildings.nearest(home, 'private_transportation')]
            best = haversine_m(lat, lon, parking['lat'].to_numpy(), parking['lon'].to_numpy()).min()
            self.assertAlmostEqual(haversine_m(lat, lon, *found), best, places=6)

    def test_franjas_horarias(self):
        df = pd.DataFrame({'agent': 'a', 'day': 'Mo', 'in': [0, 90], 'out': [120, 200], 'todo': ['x', 'y']})
        out = quantify_schedule_keep_all_columns(df, 24)
        self.assertEqual(out['time_slot'].tolist(), ['00:00', '01:00', '02:00', '03:00'])
        self.assertEqual(out['todo'].tolist(), ['x', 'x', 'y', 'y'])

    # --- Una prueba por cada fallo corregido (ver docs/INFORME_OPTIMIZACION.md) ---
    def test_B1_distancias_este_oeste(self):
        """0,01 grados de longitud en Utrecht son unos 683 m, no 1.112."""
        b = pd.DataFrame({'osm_id': ['a', 'b', 'c'], 'archetype': 'x', 'node': 0,
                          'lat': [52.08, 52.08, 52.09], 'lon': [5.10, 5.11, 5.10]})
        calc = TripCalculator(BuildingIndex(b), self.arch['transport'])
        self.assertAlmostEqual(calc.km('a', 'b') / 1.293, 0.683, places=3)    # este-oeste
        self.assertAlmostEqual(calc.km('a', 'c') / 1.293, 1.112, places=3)    # norte-sur

    def test_B1_coincide_con_la_libreria_haversine(self):
        from haversine import haversine
        calc = TripCalculator(self.buildings, self.arch['transport'])
        homes = self.pops['citizen']['Home'].drop_duplicates().tolist()[:40]
        for a, b in zip(homes, homes[1:]):
            real = haversine(self.buildings.coords[a], self.buildings.coords[b]) * 1.293
            self.assertAlmostEqual(calc.km(a, b), real, places=4)

    def wp3_probabilities(self, method, *args):
        """Llama a una decisión de WP3 y devuelve los pesos con los que sortea."""
        wp3 = WP3Model(self.paths, self.arch['transport'], self.buildings)
        with mock.patch.object(random, 'choices', side_effect=lambda options, weights: [weights]):
            return getattr(wp3, method)(*args)

    def test_B2_tener_electrico_cuenta_para_todas_las_clases(self):
        trip = {'cost': 1, 'conmu_time': 20, 'walk_time': 5}
        offer = (None, 15, 5, 1)
        for income in ('Salariat', 'Intermediate', 'Working'):
            for three_modes in (True, False):
                base = dict(pt=True, ev=False, gaso=False, kids=False, older=1, income=income)
                without = self.wp3_probabilities('choose_mode', three_modes, {**base, 'has_ev': False}, trip, offer, offer)
                with_ev = self.wp3_probabilities('choose_mode', three_modes, {**base, 'has_ev': True}, trip, offer, offer)
                # cociente compartido/actual: exp(coeficiente de tener eléctrico)
                b = 0.481 if three_modes else 0.594
                self.assertAlmostEqual(with_ev[2] / with_ev[0] / (without[2] / without[0]), np.exp(b), places=6)

    def test_B2_enchufar_usa_la_formula_completa(self):
        activity = {'todo': 'WoS', 'in': 480, 'out': 960}
        common = 0.7327 - 0.2127 + 0.0731 * 8 + 0.1287 * 2 + 0.004 * 50 - 0.048 - 0.0076 * 70
        for income, extra in (('Working', 0.1735), ('Intermediate', 0), ('Salariat', 0.2687)):
            plug, _ = self.wp3_probabilities('choose_plug', {'older': 1, 'income': income}, activity, 2)
            self.assertAlmostEqual(plug, 1 / (1 + np.exp(-(common + extra))), places=9)

    def test_B4_recados_a_la_distancia_de_recados(self):
        """La distancia de los recados sigue a dist_poi y no cambia con dist_wos."""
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

    def test_B5_se_descarga_la_zona_pedida(self):
        from subcodes import Documents_initialisation as D
        for area in D.SPECIAL_AREAS_COORDS:
            self.assertIn(area, D.CITY_DISTRICT)
        asked = []

        class Stop(Exception):
            pass

        def geocode(place):
            asked.append(place)
            raise Stop

        with mock.patch.dict(sys.modules, {'osmnx': types.SimpleNamespace(geocode_to_gdf=geocode),
                                           'geopandas': types.SimpleNamespace()}):
            with self.assertRaises(Stop):
                D.load_or_download_networks('Aradas', '/no/existe', ['walk'], D.CITY_DISTRICT)
        self.assertEqual(asked, ['Aradas, Aveiro'])

    def test_B6_distancia_al_trabajo_desde_casa(self):
        from haversine import Unit, haversine
        todo, _, _ = self.run_day('Tu')
        self.assertFalse((todo['dist'].astype(str) == 'Error').any())
        work = todo[(todo['todo'] == 'WoS') & (todo['dist'].astype(str) != 'virtual')]
        homes = self.pops['citizen'].set_index('name')['Home']
        for agent, place, dist in zip(work['agent'], work['osm_id'], work['dist']):
            self.assertAlmostEqual(
                dist, haversine(self.buildings.coords[homes[agent]], self.buildings.coords[place], unit=Unit.METERS))

    def test_B7_ida_y_vuelta_de_un_recado_virtual_miden_igual(self):
        calc = TripCalculator(self.buildings, self.arch['transport'])
        citizen = self.pops['citizen'].iloc[0].to_dict()
        walk = {'name': 'walk', 'archetype': 'walk', 'v': 80}
        home, duty = citizen['Home'], 'virtual_Dutties_citizen_0_0'
        there = calc.evaluate((home, duty), walk, citizen)['distance']
        back = calc.evaluate((duty, home), walk, citizen)['distance']
        self.assertEqual(there, back)
        self.assertAlmostEqual(there, citizen['dist_poi'] / 1000)

    def test_B10_una_hora_fija_no_es_una_probabilidad(self):
        table = pd.DataFrame([{'name': 'x', 'cierre_mu': 1440, 'cierre_sigma': 0, 'cierre_max': 1440, 'cierre_min': 0,
                               'si_no_mu': 1, 'si_no_sigma': 0, 'si_no_max': 1, 'si_no_min': 0}])
        self.assertEqual(ArchetypeSampler(table, bernoulli=True).sample('x'), {'cierre': 1440, 'si_no': 1})

    def test_semana_laboral(self):
        """Todos van de lunes a viernes; en sábado solo parte de los trabajadores, y nadie en domingo."""
        citizens = self.pops['citizen'].set_index('name')
        outside = citizens[citizens['WoS_subgroup'] != 'Home']
        hours = {}
        for day in ('Tu', 'Fr', 'Sa', 'Su'):
            todo, _, _ = self.run_day(day)
            hours[day] = todo[todo['todo'] == 'WoS'].set_index('agent')['time2spend'].to_dict()
        self.assertEqual(set(hours['Tu']), set(outside.index))
        self.assertTrue((citizens.loc[citizens['WoS_fixed'] == 1, 'WoS_subgroup'] != 'Home').all())
        self.assertEqual(hours['Fr'], hours['Tu'])
        self.assertEqual(hours['Su'], {})
        workers = outside[outside['WoS_fixed'] == 0]
        self.assertTrue(set(hours['Sa']) <= set(workers.index))
        self.assertTrue(0 < len(hours['Sa']) < 0.3 * len(workers))
        self.assertTrue(all(h == hours['Tu'][a] for a, h in hours['Sa'].items()))

    def test_coches_segun_su_probabilidad(self):
        """La parte de hogares con coche es la de stats_trans, sin redondear, y los coches están en su casa."""
        for area in ('Kanaleneiland', 'Oog in Al'):
            folders = [ROOT / 'data' / f's0{i}' / area for i in range(1, 11)]
            get = lambda k: pd.concat([pd.read_parquet(f / 'population' / f'pop_{k}.parquet').assign(part=f.parts[-2]) for f in folders])
            homes, cars = get('family'), get('transport')
            cars = cars[cars['archetype'].str.startswith('PC_')]
            mu = read_excel(folders[0] / 'archetypes' / 'stats_trans.xlsx').set_index(['item_1', 'item_2'])['mu'].astype(float)
            expected = homes['archetype'].map(lambda k: mu[k, 'PC_petrol']).mean()
            self.assertAlmostEqual(len(cars) / len(homes), expected, delta=0.03)
            electric = (cars['archetype'] == 'PC_electric').sum() / sum(mu[k, 'PC_petrol'] * mu[k, 'PC_electric'] for k in homes['archetype'])
            self.assertAlmostEqual(electric, 1, delta=0.15)
            place = homes.set_index(['part', 'name'])['Home']
            self.assertTrue((pd.MultiIndex.from_frame(cars[['part', 'family']]).map(place) == cars['ubication'].values).all())

    def test_recados_con_la_media_de_la_tabla(self):
        """El número de recados es entero y su media es la de la tabla."""
        todo = pd.concat([todolist_family_creation(self.pops['citizen'], self.buildings, self.system, day, self.arch['citizen'],
                                                   self.arch['building'], 1, 7) for day in ('Mo', 'Tu', 'We', 'Th', 'Fr')])
        people = self.pops['citizen'].groupby('archetype').size()
        done = todo[todo['todo'] == 'Dutties'].groupby('archetype').size() / people / 5
        target = self.arch['citizen'].set_index('name')['Dutties_amount_mu']
        for archetype in people.index:
            error = 4 * np.sqrt(0.25 / (5 * people[archetype]))
            self.assertAlmostEqual(done[archetype], target[archetype], delta=error)

    def test_el_modo_no_depende_del_sorteo_de_recados(self):
        """Los recados y el modo usan números al azar distintos, también para el primer miembro del hogar."""
        import random
        from subcodes.tools_stats import seed_everything
        errands, mode = [], []
        for i in range(3000):
            seed_everything(1, 'Mo', f'family_{i}'); errands.append(random.random())
            seed_everything(1, 'Mo', f'family_{i}', 'mode'); mode.append(random.random())
        self.assertLess(abs(np.corrcoef(errands, mode)[0, 1]), 0.08)
        self.assertIn("family_name, 'mode')", (ROOT / 'codes/subcodes/vehicle_choice_model.py').read_text(encoding='utf-8'))

    def test_carnet_segun_la_tabla(self):
        """La parte de cada grupo que puede conducir es la de la tabla."""
        people = pd.concat([pd.read_parquet(ROOT / 'data' / f's0{i}' / AREA / 'population/pop_citizen.parquet') for i in range(1, 11)])
        share = people.groupby('archetype')['independent_type'].mean()
        for name, target in self.arch['citizen'].set_index('name')['independent_type_mu'].items():
            self.assertAlmostEqual(share[name], target, delta=0.01)

    def charging_module(self):
        import importlib.util
        for lib in ('geopandas', 'rasterio', 'matplotlib', 'scipy'):
            if importlib.util.find_spec(lib) is None:
                self.skipTest(f'falta {lib}')
        tests = ROOT / 'codes' / 'subcodes' / 'Tests'
        sys.path.insert(0, str(tests))
        spec = importlib.util.spec_from_file_location('carga', tests / 'no rules charging optimization_v3.py')
        v3 = importlib.util.module_from_spec(spec)
        with mock.patch.object(Path, 'mkdir'):      # no crear carpetas en results/
            spec.loader.exec_module(v3)
        return v3

    def test_carga_en_la_celda_donde_aparca_cada_dia(self):
        v3 = self.charging_module()
        car = {'agent': 'a', 'cells': ['A', 'B'] + [None] * 5, 'batt': 60.0, 'soc0': 0.8,
               'arr': np.array([1080, 1080] + [-1] * 5), 'e': np.array([3.7, 7.4] + [0.0] * 5),
               'dep': np.array([480, 480] + [-1] * 5)}
        r = v3.run_fleet([car], v3.MODES['corrected'], 0, 0, 1, collect=True)
        kwh = {c: p.sum() / 60 / v3.N_WEEKS for c, p in r['cell_power'].items()}      # la semana se simula varias veces
        self.assertAlmostEqual(kwh['A'], 3.7, places=6)
        self.assertAlmostEqual(kwh['B'], 7.4, places=6)
        np.testing.assert_allclose(sum(r['cell_power'].values())[:v3.TOTAL_MINUTES], r['fleet'], atol=1e-9)

    def test_despues_del_domingo_viene_el_lunes(self):
        """Una carga del domingo que se retrasa pasada la medianoche no se pierde: se hace el lunes."""
        v3 = self.charging_module()
        car = {'agent': 'a', 'cells': [None] * 6 + ['A'], 'batt': 60.0, 'soc0': 0.8,
               'arr': np.array([-1] * 6 + [1380]), 'e': np.array([0.0] * 6 + [7.4]), 'dep': np.array([-1] * 6 + [600])}
        self.assertEqual(v3.next_departure(car, 6), 13 * 1440 + 600)        # la salida del domingo siguiente
        r = v3.run_fleet([car], v3.MODES['corrected'], 180, 1e-9, 1)
        week = r['fleet'][v3.WARMUP_MINUTES:]
        self.assertEqual(r['cnt'][3], 0)
        self.assertAlmostEqual(week.sum() / 60, 7.4, places=6)
        self.assertGreater(week[:1440].sum(), 0)                            # lunes


if __name__ == '__main__':
    unittest.main()
