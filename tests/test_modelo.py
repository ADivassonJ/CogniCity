"""
Comprobaciones rápidas del modelo (menos de un minuto). Ejecutar con:
    python -m unittest discover tests
Usan los datos de data/s01 y no escriben nada en results/.
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'codes'))

from subcodes.results_clean import quantify_schedule_keep_all_columns  # noqa: E402
from subcodes.todo_list import todolist_family_creation  # noqa: E402
from subcodes.tools_excel import read_excel  # noqa: E402
from subcodes.tools_spatial import BuildingIndex, haversine_m  # noqa: E402
from subcodes.vehicle_choice_model import vehicle_choice_model  # noqa: E402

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


if __name__ == '__main__':
    unittest.main()
