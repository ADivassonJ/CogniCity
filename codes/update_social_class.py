"""
Escribe en stats_class.xlsx el reparto de clases sociales de cada barrio.

    python codes/update_social_class.py

La clase se aproxima por el nivel de estudios de los vecinos de 15 a 75 años
(CBS 85618NED, 2023; Kanaleneiland = Noord + Zuid). La usa build_population.py.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'codes'))
from subcodes.tools_excel import read_excel, write_excel  # noqa: E402

# Personas: hbo/wo, havo/vwo/mbo2-4, basisonderwijs/vmbo/mbo1
RESIDENTS = {'Kanaleneiland': (1910 + 2750, 2580 + 2160, 2590 + 2240), 'Oog in Al': (2280, 440, 250)}
CLASSES = ['Salariat', 'Intermediate', 'Working']

if __name__ == '__main__':
    for area, residents in RESIDENTS.items():
        shares = np.round(100 * np.array(residents) / sum(residents), 1)
        for folder in sorted((ROOT / 'data').glob(f'*/{area}')):
            path = folder / 'archetypes' / 'stats_class.xlsx'
            stats = read_excel(path)
            stats[CLASSES] = stats[CLASSES].astype(float)
            stats.loc[:, CLASSES] = shares
            write_excel(stats, path)
