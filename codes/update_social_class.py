"""
Asigna de nuevo la clase social de las poblaciones ya creadas, sin cambiar nada más.

    python codes/update_social_class.py

La clase se aproxima por el nivel de estudios de los vecinos de 15 a 75 años
(CBS 85618NED, 2023; Kanaleneiland = Noord + Zuid). Escribe stats_class.xlsx,
sortea la clase de cada familia y vuelve a buscar el lugar de trabajo solo de los
trabajadores cuya clase ha cambiado. Casas, vehículos y horarios no se tocan.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from haversine import Unit, haversine

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'codes'))
from subcodes.Documents_initialisation import BuildingTypes, social_class_assingment  # noqa: E402
from subcodes.tools_excel import read_excel, write_excel  # noqa: E402
from subcodes.tools_spatial import ROUTE_FACTOR, PoiSet, pick_in_ring  # noqa: E402
from subcodes.tools_stats import seed_everything, to_log_scale  # noqa: E402

SEED = 20261227
# Personas: hbo/wo, havo/vwo/mbo2-4, basisonderwijs/vmbo/mbo1
RESIDENTS = {'Kanaleneiland': (1910 + 2750, 2580 + 2160, 2590 + 2240), 'Oog in Al': (2280, 440, 250)}
CLASSES = ['Salariat', 'Intermediate', 'Working']


def main():
    for area, residents in RESIDENTS.items():
        shares = np.round(100 * np.array(residents) / sum(residents), 1)
        for folder in sorted((ROOT / 'data').glob(f'*/{area}')):
            path = folder / 'archetypes' / 'stats_class.xlsx'
            stats = read_excel(path)
            stats[CLASSES] = stats[CLASSES].astype(float)
            stats.loc[:, CLASSES] = shares
            write_excel(stats, path)
            if folder.parent.name.startswith('s0') and folder.parent.name != 's0':
                update_population(folder, stats, folder.parent.name, area)


def update_population(folder, stats, part, area):
    pop = {k: pd.read_parquet(folder / 'population' / f'pop_{k}.parquet') for k in ('family', 'citizen', 'building')}
    seed_everything(SEED, part, area)
    families = social_class_assingment(pop['family'], stats)
    citizens, buildings = pop['citizen'], pop['building']
    new_class = citizens['family'].map(families.set_index('name')['s_class'])
    move = (new_class != citizens['s_class']) & (citizens['WoS_fixed'] == 0) & (citizens['WoS_subgroup'] != 'Home')
    citizens['s_class'] = new_class

    types = BuildingTypes(buildings)
    places = {c: PoiSet(buildings[buildings['archetype'] == c]) for c in CLASSES}
    unique = buildings.drop_duplicates('osm_id')
    coords = dict(zip(unique['osm_id'], zip(unique['lat'].tolist(), unique['lon'].tolist())))
    archetypes = read_excel(folder / 'archetypes' / 'pop_archetypes_citizen.xlsx').drop_duplicates('name').set_index('name')

    for i in citizens.index[move]:
        c = citizens.loc[i]
        ring = to_log_scale(float(archetypes.at[c['archetype'], 'dist_wos_mu']) / ROUTE_FACTOR,
                            float(archetypes.at[c['archetype'], 'dist_wos_sigma']) / ROUTE_FACTOR)
        wos = pick_in_ring(places[c['s_class']], *coords[c['Home']], c['dist_wos'], *ring)
        found = wos is not None
        citizens.at[i, 'WoS'] = wos if found else f"virtual_WoS_{c['name']}"
        citizens.at[i, 'WoS_subgroup'] = types[wos] if found else 'unknown'
        citizens.at[i, 'dist_wos_real'] = (haversine(coords[c['Home']], coords[wos], unit=Unit.METERS) * ROUTE_FACTOR
                                           if found else c['dist_wos'])
    families.to_parquet(folder / 'population' / 'pop_family.parquet')
    citizens.to_parquet(folder / 'population' / 'pop_citizen.parquet')
    print(part, area, families['s_class'].value_counts(normalize=True).round(3).to_dict(), 'workplaces', int(move.sum()))


if __name__ == '__main__':
    main()
