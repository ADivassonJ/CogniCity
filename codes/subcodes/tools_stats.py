"""
Random draws of the archetype statistics (pop_archetypes_*.xlsx sheets).

There are two rules for values without a standard deviation, and the rule is
chosen when the class is created:

- bernoulli=False: always normal(mu, sigma) clipped to [min, max].
  (used by todo_list.py and by the general part of vehicle_choice_model.py)
- bernoulli=True: if sigma is missing or 0 and mu is between 0 and 1, mu is a
  probability and the result is 0/1. If mu is another number (e.g. a time), mu.
  (used by Documents_initialisation.py and by the WP3 module)
"""
import math
import random
import zlib

import numpy as np


class ArchetypeSampler:
    """
    Read the archetype table ONCE and keep (mu, sigma, max, min) in dictionaries,
    so that the DataFrame is not filtered on every draw.
    """

    def __init__(self, table, bernoulli=False):
        self.bernoulli = bernoulli
        # All the statistical variables of the table, in column order
        self.variables = [c.rsplit('_', 1)[0] for c in table.columns if c.endswith('_mu')]
        self._params = {}
        for row in table.to_dict('records'):
            # If a name is repeated, the first one is used
            self._params.setdefault(row['name'], {
                var: (
                    float(row[f'{var}_mu']),
                    float(row[f'{var}_sigma']) if f'{var}_sigma' in row else None,
                    float(row[f'{var}_max']) if f'{var}_max' in row else math.inf,
                    float(row[f'{var}_min']) if f'{var}_min' in row else 0.0,
                )
                for var in self.variables
            })

    def sample(self, archetype, variables=None):
        """Return {variable: drawn value} for one archetype."""
        if archetype not in self._params:
            raise KeyError(f"Archetype '{archetype}' is not in the archetype table (inactive or misspelled?)")
        params = self._params[archetype]
        variables = self.variables if variables is None else variables

        out = {}
        for var in variables:
            mu, sigma, vmax, vmin = params[var]
            if self.bernoulli and not sigma:      # sigma is None or 0
                if 0 <= mu <= 1:
                    out[var] = 1 if random.random() < mu else 0
                else:
                    out[var] = max(min(mu, vmax), vmin)
                continue
            out[var] = max(min(np.random.normal(mu, sigma), vmax), vmin)
        return out


def assign_data(variables, values, row_old):
    """
    Copy 'values' onto a row (dict or Series):
      - *_type, *_amount and *_fixed -> integer
      - *_time -> multiple of 30
      - others -> unchanged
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


def to_log_scale(mu, sigma):
    """Convert a real mean and standard deviation to the lognormal parameters."""
    sigma_log = math.sqrt(math.log(1 + (sigma**2) / (mu**2)))
    mu_log = math.log(mu) - 0.5 * sigma_log**2
    return mu_log, sigma_log


def seed_everything(seed, *keys):
    """
    Set the seeds of random and numpy from a seed and some keys (day and family),
    so that the result is repeatable and does not depend on the number of
    processes or on the order in which they finish.
    """
    key = zlib.crc32('|'.join(map(str, keys)).encode())
    state = int(np.random.SeedSequence([seed, key]).generate_state(1)[0])
    random.seed(state)
    np.random.seed(state)
