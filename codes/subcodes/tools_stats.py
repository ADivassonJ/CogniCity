"""
Sorteo de valores estadísticos de los arquetipos (hojas pop_archetypes_*.xlsx).

En el código original había cuatro copias de get_vehicle_stats con DOS reglas
distintas. Aquí hay una sola clase y la regla se elige al crearla:

- bernoulli=False: siempre normal(mu, sigma) recortada a [min, max].
  (la usaban todo_list.py y la parte general de vehicle_choice_model.py)
- bernoulli=True: si sigma no existe o es 0 y mu está entre 0 y 1, mu es una
  probabilidad y sale 0/1. Si mu es otro número (p. ej. una hora), sale mu.
  (la usaban Documents_initialisation.py y el bloque de WP3)
"""
import math
import random
import zlib
from contextlib import contextmanager

import numpy as np


class ArchetypeSampler:
    """
    Lee la tabla de arquetipos UNA vez y guarda (mu, sigma, max, min) en
    diccionarios. Sortear deja de filtrar el DataFrame en cada llamada.
    """

    def __init__(self, table, bernoulli=False):
        self.bernoulli = bernoulli
        # Todas las variables estadísticas de la tabla, en el orden de las columnas
        self.variables = [c.rsplit('_', 1)[0] for c in table.columns if c.endswith('_mu')]
        self._params = {}
        for row in table.to_dict('records'):
            # Si un nombre está repetido manda el primero, como hacía .iloc[0]
            self._params.setdefault(row['name'], {
                var: (
                    float(row[f'{var}_mu']),
                    float(row[f'{var}_sigma']) if f'{var}_sigma' in row else None,
                    float(row[f'{var}_max']) if f'{var}_max' in row else math.inf,
                    float(row[f'{var}_min']) if f'{var}_min' in row else 0.0,
                )
                for var in self.variables
            })

    def mean(self, archetype, variable):
        """Valor medio (mu) de una variable."""
        return self._params[archetype][variable][0]

    def sample(self, archetype, variables=None):
        """Devuelve {variable: valor sorteado} para un arquetipo."""
        if archetype not in self._params:
            raise KeyError(f"El arquetipo '{archetype}' no está en la tabla de arquetipos (¿inactivo o mal escrito?)")
        params = self._params[archetype]
        variables = self.variables if variables is None else variables

        out = {}
        for var in variables:
            mu, sigma, vmax, vmin = params[var]
            if self.bernoulli and not sigma:      # sigma es None o 0
                if 0 <= mu <= 1:
                    out[var] = 1 if random.random() < mu else 0
                else:
                    out[var] = max(min(mu, vmax), vmin)
                continue
            out[var] = max(min(np.random.normal(mu, sigma), vmax), vmin)
        return out


def assign_data(variables, values, row_old):
    """
    Copia 'values' sobre una fila (dict o Series):
      - *_type, *_amount y *_fixed -> entero
      - *_time -> múltiplo de 30
      - resto  -> tal cual
    """
    row = row_old.copy()
    for var in variables:
        val = values.get(var)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        if var.endswith(('_type', '_amount', '_fixed')):
            val = int(round(val))
        elif var.endswith('_time'):
            val = int(round(val / 30.0) * 30)
        row[var] = val
    return row


def random_count(mean):
    """
    Número entero al azar cuya media es 'mean': la parte entera, más uno con
    probabilidad igual a los decimales. Con 2.58 sale 3 el 58 % de las veces y 2 el resto.
    """
    whole = int(mean)
    return whole + int(random.random() < mean - whole)


def to_log_scale(mu, sigma):
    """Pasa media y desviación reales a los parámetros de la lognormal."""
    sigma_log = math.sqrt(math.log(1 + (sigma**2) / (mu**2)))
    mu_log = math.log(mu) - 0.5 * sigma_log**2
    return mu_log, sigma_log


def seed_everything(seed, *keys):
    """
    Fija las semillas de random y numpy a partir de una semilla y unas claves
    (día y familia) para que el resultado sea repetible y no dependa del número
    de procesos ni del orden en que terminen.
    """
    key = zlib.crc32('|'.join(map(str, keys)).encode())
    state = int(np.random.SeedSequence([seed, key]).generate_state(1)[0])
    random.seed(state)
    np.random.seed(state)


@contextmanager
def own_random_stream(seed, *keys):
    """
    Sortea con números propios y deja el azar global como estaba, para que un
    cambio en un ciudadano no altere las actividades de los demás.
    """
    state = random.getstate(), np.random.get_state()
    if seed is not None:
        seed_everything(seed, *keys)
    try:
        yield
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
