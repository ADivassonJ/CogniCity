"""
All the spatial operations of the model in one place.

- BuildingIndex: directory of buildings. It is built once and then answers
  "where is X?" or "which is the nearest car park to X?" immediately,
  without going through the 112,000 buildings for every question.
- pick_in_ring: picks a building in a ring of distances around a point.
  It is used both for workplaces and for errands.
"""
import math

import numpy as np
import shapely
from pyproj import Transformer
from scipy.special import ndtr, ndtri

EARTH_RADIUS_M = 6371000
ROUTE_FACTOR = 1.293          # street distance / straight-line distance


def local_crs(lat, lon):
    """Metric coordinate system suitable for the area."""
    if 50.7 <= lat <= 53.7 and 3.2 <= lon <= 7.3:
        return "EPSG:28992"   # Netherlands
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{'326' if lat >= 0 else '327'}{zone:02d}"


def haversine_m(lat1, lon1, lat2, lon2):
    """Distance in metres from a point to another point, or to an array of points."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi, dlambda = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


class PoiSet:
    """A group of candidates (e.g. all the 'Dutties'), as arrays."""

    def __init__(self, df):
        self.ids = df['osm_id'].tolist()
        self.lat = df['lat'].to_numpy(dtype=float)
        self.lon = df['lon'].to_numpy(dtype=float)
        self._xy = {}
        self._positions = {}
        for i, osm_id in enumerate(self.ids):
            self._positions.setdefault(osm_id, []).append(i)

    def __len__(self):
        return len(self.ids)

    def xy(self, crs):
        """Coordinates in metres. Projected once per coordinate system."""
        if crs not in self._xy:
            self._xy[crs] = _to_local(crs).transform(self.lon, self.lat)
        return self._xy[crs]

    def positions(self, osm_id):
        return self._positions.get(osm_id, [])


class BuildingIndex:
    """Immediate access to the building population (pop_building)."""

    def __init__(self, pop_building):
        unique = pop_building.drop_duplicates('osm_id')     # the first record is used
        self.coords = dict(zip(unique['osm_id'], zip(unique['lat'].tolist(), unique['lon'].tolist())))
        self.node = dict(zip(unique['osm_id'], unique['node'])) if 'node' in unique else {}

        # Opening hours by (building, type): a building can have several uses
        self.hours = {}
        hour_cols = ['WoS_opening', 'WoS_closing', 'Service_opening', 'Service_closing']
        if set(hour_cols) <= set(pop_building.columns):
            by_use = pop_building.drop_duplicates(['osm_id', 'archetype'])
            self.hours = dict(zip(
                zip(by_use['osm_id'], by_use['archetype']),
                zip(*(by_use[c].tolist() for c in hour_cols)),
            ))

        self._groups = {name: df[['osm_id', 'lat', 'lon']] for name, df in pop_building.groupby('archetype')}
        self._none = pop_building.iloc[:0][['osm_id', 'lat', 'lon']]
        self._poi_sets = {}
        self._nearest = {}

    def poi_set(self, archetype):
        """All the buildings of one type (it can be empty)."""
        if archetype not in self._poi_sets:
            self._poi_sets[archetype] = PoiSet(self._groups.get(archetype, self._none))
        return self._poi_sets[archetype]

    def nearest(self, osm_id, archetype):
        """
        osm_id of the nearest building of type 'archetype'. The answer is remembered.
        If the map has none (no car parks, for example), the place itself.
        """
        if archetype not in self._groups:
            return osm_id
        key = (osm_id, archetype)
        if key not in self._nearest:
            lat, lon = self.coords[osm_id]
            pois = self.poi_set(archetype)
            self._nearest[key] = pois.ids[int(np.argmin(haversine_m(lat, lon, pois.lat, pois.lon)))]
        return self._nearest[key]


# --- Coordinate transformers: expensive to create, cheap to use -------------
_TRANSFORMERS = {}


def transformer(source, target):
    if (source, target) not in _TRANSFORMERS:
        _TRANSFORMERS[source, target] = Transformer.from_crs(source, target, always_xy=True)
    return _TRANSFORMERS[source, target]


def _to_local(crs):
    return transformer("EPSG:4326", crs)


# --- Rings -------------------------------------------------------------------
def ring_radii(distance, mu_log, sigma_log):
    """
    (Inner, outer) radii in metres of the sigma band of the lognormal that
    contains 'distance'. None if the distance is not valid.
    """
    if distance is None or distance < 0:
        return None
    z = (math.log(distance or 1e-9) - mu_log) / sigma_log
    band = min(max(math.ceil(abs(z)), 1), 4)
    z_low, z_high = (band - 1, band) if z > 0 else (-band, -(band - 1))

    scale = np.exp(mu_log)
    low, high = (
        np.exp(sigma_log * ndtri(np.clip(ndtr(q), 1e-6, 1 - 1e-6))) * scale
        for q in (z_low, z_high)
    )
    if np.isnan(low) or np.isnan(high) or np.isclose(low, high):
        return None
    return low, high


def pick_in_ring(pois, lat, lon, routed_distance, mu_log, sigma_log, exclude=None):
    """
    1) Compute the ring of distances around (lat, lon).
    2) Draw a point inside it (truncated lognormal radius, uniform angle).
    3) Return the osm_id of the candidate nearest to that point that is
       inside the ring, or None if there is none.

    'routed_distance' is a street distance; it is converted to a straight line.
    'exclude' is an osm_id that cannot be chosen (the current place).
    """
    radii = ring_radii(None if routed_distance is None else routed_distance / ROUTE_FACTOR, mu_log, sigma_log)
    if radii is None:
        raise ValueError(f"The ring cannot be computed (distance = {routed_distance})")
    low, high = radii

    crs = local_crs(lat, lon)
    x0, y0 = _to_local(crs).transform(lon, lat)

    # Radius: lognormal truncated to [low, high]
    scale, eps = np.exp(mu_log), 1e-9
    f_low, f_high = (np.clip(ndtr(np.log(r / scale) / sigma_log), eps, 1 - eps) for r in (low, high))
    radius = np.exp(sigma_log * ndtri(np.random.uniform(f_low, f_high))) * scale
    theta = np.random.uniform(0, 2 * np.pi)
    px, py = x0 + radius * np.cos(theta), y0 + radius * np.sin(theta)

    if len(pois) == 0:
        return None

    xs, ys = pois.xy(crs)
    dist2 = (xs - px)**2 + (ys - py)**2
    if exclude is not None:
        dist2[pois.positions(exclude)] = np.inf

    center = shapely.Point(x0, y0)
    outer, inner = shapely.buffer(center, [max(low, high), min(low, high)], quad_segs=16)

    # The nearest one is almost always valid; the rest are checked only if it is not
    best = int(np.argmin(dist2))
    if np.isfinite(dist2[best]) and _in_ring(outer, inner, xs[best], ys[best]):
        return pois.ids[best]
    inside = _in_ring(outer, inner, xs, ys) & np.isfinite(dist2)
    if not inside.any():
        return None
    return pois.ids[int(np.argmin(np.where(inside, dist2, np.inf)))]


def _in_ring(outer, inner, x, y):
    return shapely.intersects_xy(outer, x, y) & ~shapely.contains_xy(inner, x, y)
