"""
Todo lo espacial del modelo en un solo sitio.

- BuildingIndex: el "listín" de edificios. Se construye una vez y después
  responde al instante a "¿dónde está X?" o "¿cuál es el aparcamiento más
  cercano a X?", en lugar de recorrer los 112.000 edificios en cada pregunta.
- pick_in_ring: elige un edificio en un anillo de distancias alrededor de un
  punto. Sustituye a ring_from_poi + choose_closest_to_point_in_ring, que
  estaban duplicadas en dos archivos.
"""
import math

import numpy as np
import shapely
from pyproj import Transformer
from scipy.special import ndtr, ndtri

EARTH_RADIUS_M = 6371000
ROUTE_FACTOR = 1.293          # distancia por calle / distancia en línea recta


def local_crs(lat, lon):
    """Sistema de coordenadas en metros adecuado para la zona."""
    if 50 <= lat <= 54 and -1 <= lon <= 8:
        return "EPSG:28992"   # Países Bajos y alrededores
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{'326' if lat >= 0 else '327'}{zone:02d}"


def haversine_m(lat1, lon1, lat2, lon2):
    """Distancia en metros de un punto a otro, o a un array de puntos."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi, dlambda = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


class PoiSet:
    """Un grupo de candidatos (p. ej. todos los 'Dutties'), como arrays."""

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
        """Coordenadas en metros. Se proyectan una vez por sistema."""
        if crs not in self._xy:
            self._xy[crs] = _to_local(crs).transform(self.lon, self.lat)
        return self._xy[crs]

    def positions(self, osm_id):
        return self._positions.get(osm_id, [])


class BuildingIndex:
    """Acceso inmediato a la población de edificios (pop_building)."""

    def __init__(self, pop_building):
        unique = pop_building.drop_duplicates('osm_id')     # manda la primera ficha
        self.coords = dict(zip(unique['osm_id'], zip(unique['lat'].tolist(), unique['lon'].tolist())))
        self.node = dict(zip(unique['osm_id'], unique['node'])) if 'node' in unique else {}

        # Horarios por (edificio, tipo): un edificio puede tener varios usos
        self.hours = {}
        hour_cols = ['WoS_opening', 'WoS_closing', 'Service_opening', 'Service_closing']
        if set(hour_cols) <= set(pop_building.columns):
            by_use = pop_building.drop_duplicates(['osm_id', 'archetype'])
            self.hours = dict(zip(
                zip(by_use['osm_id'], by_use['archetype']),
                zip(*(by_use[c].tolist() for c in hour_cols)),
            ))

        self._groups = {name: df[['osm_id', 'lat', 'lon']] for name, df in pop_building.groupby('archetype')}
        self._poi_sets = {}
        self._nearest = {}

    def poi_set(self, archetype):
        if archetype not in self._poi_sets:
            if archetype not in self._groups:
                raise ValueError(f"No hay edificios de tipo '{archetype}'")
            self._poi_sets[archetype] = PoiSet(self._groups[archetype])
        return self._poi_sets[archetype]

    def nearest(self, osm_id, archetype):
        """osm_id del edificio de tipo 'archetype' más cercano. Recuerda la respuesta."""
        key = (osm_id, archetype)
        if key not in self._nearest:
            lat, lon = self.coords[osm_id]
            pois = self.poi_set(archetype)
            self._nearest[key] = pois.ids[int(np.argmin(haversine_m(lat, lon, pois.lat, pois.lon)))]
        return self._nearest[key]


# --- Transformadores de coordenadas: crearlos es caro, usarlos es barato -----
_TRANSFORMERS = {}


def _to_local(crs):
    if crs not in _TRANSFORMERS:
        _TRANSFORMERS[crs] = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return _TRANSFORMERS[crs]


# --- Anillos -----------------------------------------------------------------
def ring_radii(distance, mu_log, sigma_log):
    """
    Radios (interior, exterior) en metros de la banda sigma de la lognormal
    en la que cae 'distance'. None si la distancia no es válida.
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


def pick_in_ring(pois, lat, lon, routed_distance, mu_log, sigma_log, exclude=None, closed=None):
    """
    1) Calcula el anillo de distancias alrededor de (lat, lon).
    2) Sortea un punto dentro (radio lognormal truncado, ángulo uniforme).
    3) Devuelve el osm_id del candidato más cercano a ese punto que esté
       dentro del anillo, o None si no hay ninguno.

    'routed_distance' es distancia por calle; se pasa a línea recta.
    'exclude' es un osm_id que no se puede elegir (el sitio donde ya está).
    'closed' marca los candidatos que ya están completos.
    """
    radii = ring_radii(None if routed_distance is None else routed_distance / ROUTE_FACTOR, mu_log, sigma_log)
    if radii is None:
        raise ValueError(f"No se puede calcular el anillo (distancia = {routed_distance})")
    low, high = radii

    crs = local_crs(lat, lon)
    x0, y0 = _to_local(crs).transform(lon, lat)

    # Radio: lognormal truncada a [low, high]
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

    if closed is not None:
        dist2[closed] = np.inf

    center = shapely.Point(x0, y0)
    outer, inner = shapely.buffer(center, [max(low, high), min(low, high)], quad_segs=16)

    # Casi siempre vale el más cercano; solo si no, se mira el resto
    best = int(np.argmin(dist2))
    if np.isfinite(dist2[best]) and _in_ring(outer, inner, xs[best], ys[best]):
        return pois.ids[best]
    inside = _in_ring(outer, inner, xs, ys) & np.isfinite(dist2)
    if not inside.any():
        return None
    return pois.ids[int(np.argmin(np.where(inside, dist2, np.inf)))]


def _in_ring(outer, inner, x, y):
    return shapely.intersects_xy(outer, x, y) & ~shapely.contains_xy(inner, x, y)
