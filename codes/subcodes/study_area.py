"""
Study area: from the name of a district to its boundary.

The name is looked up in OpenStreetMap (Nominatim). The result is saved in
data/<area>/maps/area.geojson, so the look-up is done only once.

Two polygons are needed:
- boundary:     the district, where the simulated people live.
- surroundings: the rest of the municipality (up to MAX_DISTANCE_KM), where they work,
                study and shop.
"""
import difflib
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape

try:
    from subcodes import osm_server
    from subcodes.tools_spatial import local_crs, transformer
except ImportError:
    import osm_server
    from tools_spatial import local_crs, transformer

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_WAITS = [5, 15, 30, 60]
MAX_DISTANCE_KM = 15              # places further away are not downloaded
FALLBACK_DISTANCE_KM = 10         # when the municipality has no boundary in OpenStreetMap
MAX_AREA_KM2 = 1000               # larger than this is not a district
MUNICIPALITY = ('city', 'town', 'village', 'municipality')
SMALLER_PLACES = ['borough', 'suburb', 'quarter', 'neighbourhood', 'village', 'hamlet']
BOUNDARY_TYPES = ('administrative', 'political', 'statistical', 'census')


class StudyAreaError(ValueError):
    """The study area cannot be used. The message is written for the user."""


@dataclass
class StudyArea:
    name: str
    place: str                    # full name in OpenStreetMap
    city: str
    boundary: object              # shapely geometry, (lon, lat)
    surroundings: object = None

    @property
    def km2(self):
        return to_metres(self.boundary, self.boundary).area / 1e6

    def save(self, file):
        features = [{"type": "Feature", "properties": {"role": role, "name": self.name, "place": self.place,
                                                       "city": self.city}, "geometry": mapping(geometry)}
                    for role, geometry in (("boundary", self.boundary), ("surroundings", self.surroundings))
                    if geometry is not None]
        file = Path(file)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False),
                        encoding="utf-8")

    @classmethod
    def load(cls, file):
        features = json.loads(Path(file).read_text(encoding="utf-8"))["features"]
        by_role = {f["properties"]["role"]: f for f in features}
        p = by_role["boundary"]["properties"]
        around = by_role.get("surroundings")
        return cls(p["name"], p["place"], p["city"], shape(by_role["boundary"]["geometry"]),
                   shape(around["geometry"]) if around else None)


def folder_name(name):
    """Name of the study area without the characters that Windows does not allow in files."""
    return re.sub(r'[\\/:*?"<>|]+', '_', str(name)).strip(' .')


# =============================================================================
# GEOMETRY
# =============================================================================
def project(geometry, source, target):
    convert = transformer(source, target).transform
    return shapely.transform(geometry, lambda xy: np.column_stack(convert(xy[:, 0], xy[:, 1])))


def to_metres(geometry, reference):
    return project(geometry, "EPSG:4326", local_crs(reference.centroid.y, reference.centroid.x))


def buffer_km(geometry, km):
    crs = local_crs(geometry.centroid.y, geometry.centroid.x)
    return project(project(geometry, "EPSG:4326", crs).buffer(km * 1000), crs, "EPSG:4326")


def read_boundary(file):
    """Polygon of a GeoJSON file in degrees (lon, lat)."""
    try:
        data = json.loads(Path(file).read_text(encoding="utf-8"))
        geometries = [f["geometry"] for f in data["features"]] if "features" in data else [data.get("geometry", data)]
        polygon = shapely.union_all([shape(g) for g in geometries])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise StudyAreaError(f"The boundary file {file} could not be read as GeoJSON ({error}).") from error
    west, south, east, north = polygon.bounds if not polygon.is_empty else (999,) * 4
    if not isinstance(polygon, (Polygon, MultiPolygon)) or not (-180 <= west <= east <= 180
                                                                and -90 <= south <= north <= 90):
        raise StudyAreaError(f"{file} must contain a polygon in degrees (longitude, latitude; EPSG:4326).")
    return polygon


# =============================================================================
# SEARCH IN OPENSTREETMAP
# =============================================================================
def search(query):
    """Results of Nominatim for a text, best first."""
    import requests

    params = {"q": query, "format": "jsonv2", "addressdetails": 1, "polygon_geojson": 1, "limit": 20,
              "accept-language": "en"}

    def request(url):
        response = requests.get(url, params=params, headers={"User-Agent": osm_server.USER_AGENT}, timeout=(15, 60))
        if response.status_code == 429 or response.status_code >= 500:
            raise osm_server.ServerBusy(f"error {response.status_code}")
        if response.status_code >= 400:
            raise osm_server.ServerRefused(f"error {response.status_code}")
        return response.json()

    try:
        results = osm_server.ask([NOMINATIM_URL], request, "Search", waits=NOMINATIM_WAITS)
    except (requests.RequestException, osm_server.ServerBusy, osm_server.ServerRefused, ValueError) as error:
        raise StudyAreaError("OpenStreetMap (Nominatim) did not answer. Check the internet connection "
                             f"and try again in a few minutes.\n    Details: {error}") from error
    time.sleep(1)                 # Nominatim allows one request per second
    return results


def has_polygon(result):
    return result.get("geojson", {}).get("type") in ("Polygon", "MultiPolygon")


def is_area(result):
    """True for districts, towns...; False for stations, schools or shops with the same name."""
    category = result.get("category")
    return category == "place" or (category == "boundary" and result.get("type") in BOUNDARY_TYPES)


def municipality_query(address):
    town = next((address[k] for k in MUNICIPALITY if k in address), None)
    if town is None:
        return None
    parts = [town, address.get("state"), address.get("country")]
    return ", ".join(dict.fromkeys(p for p in parts if p))


def find_municipality(query, inside):
    """Polygon of the municipality that contains the point 'inside'. None if there is none."""
    for result in search(query):
        if has_polygon(result) and is_area(result) and result.get("addresstype") in MUNICIPALITY:
            polygon = shape(result["geojson"])
            if polygon.covers(inside):
                return polygon
    return None


def find_surroundings(boundary, query, km=MAX_DISTANCE_KM):
    """
    Municipality around the district, without what is too far away to be visited.

    FUTURE WORK: use a buffer around the district instead of the municipality, whose limits
    have little to do with where people go. Its radius would come from the input tables:
    (mean + 2 standard deviations of dist_wos and dist_poi) / ROUTE_FACTOR, the longest of
    all the citizens. 'virtual' places would then be only for exceptionally long trips.
    Errands are searched from the previous place, not from home, so some margin is needed.
    """
    town = find_municipality(query, boundary.representative_point()) if query else None
    if town is None:
        print(f"    [WARNING] No municipality boundary found. Places up to {FALLBACK_DISTANCE_KM} km away will be used.")
        return buffer_km(boundary, FALLBACK_DISTANCE_KM)
    return shapely.union_all([town.intersection(buffer_km(boundary, km)), boundary])


def plain(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def similar_names(name, city):
    """Districts of the city with a name similar to 'name'. Empty if it cannot be checked."""
    import osmnx as ox

    try:
        town = next(r for r in search(city) if has_polygon(r) and is_area(r))
        osm_server.configure(osm_server.SERVERS[0])
        found = ox.features_from_polygon(shape(town["geojson"]), {"place": SMALLER_PLACES,
                                                                 "boundary": "administrative"})
    except Exception:             # this is only a hint: any problem means no suggestions
        return []
    names = {plain(n): n for n in found["name"].dropna().unique()} if "name" in found else {}
    return [names[n] for n in difflib.get_close_matches(plain(name), names, n=3, cutoff=0.55)]


def not_found(name, city):
    lines = [f"'{name}'{f' in {city}' if city else ''} was not found in OpenStreetMap."]
    similar = similar_names(name, city) if city else []
    if similar:
        lines.append(f"Did you mean: {', '.join(similar)}?")
    else:
        lines.append("Check the spelling: the local spelling usually works best (Kanaleneiland, not Canal Island).")
        if not city:
            lines.append("Add the city as well: with it, similar names can be suggested.")
    lines.append("You can look for the name at https://www.openstreetmap.org")
    return StudyAreaError("\n    ".join(lines))


def find_study_area(name, city=None, boundary=None, radius_m=None):
    """
    name:     district as it appears in OpenStreetMap.
    city:     to choose between districts with the same name.
    boundary: GeoJSON file with the polygon, instead of the one in OpenStreetMap.
    radius_m: use a circle around the place, for places without a boundary.
    """
    if boundary is not None:
        polygon = read_boundary(boundary)
        if city is None:
            raise StudyAreaError("With a boundary file, the city is needed too.")
        area = StudyArea(name, f"{name}, {city} (boundary from {Path(boundary).name})", city, polygon)
        query = city
    else:
        results = search(f"{name}, {city}" if city else name)
        if not results:
            raise not_found(name, city)
        areas = [r for r in results if is_area(r)]
        if radius_m:
            chosen = (areas or results)[0]
            polygon = buffer_km(Point(float(chosen["lon"]), float(chosen["lat"])), radius_m / 1000)
        else:
            with_polygon = [r for r in areas if has_polygon(r)]
            if not with_polygon:
                found = (areas or results)[0]
                raise StudyAreaError(
                    f"'{name}' exists in OpenStreetMap ({found['display_name']}), but without a district boundary.\n"
                    "    Options:\n"
                    "    - Use a larger district that contains it.\n"
                    "    - Give the boundary as a GeoJSON file, together with the city (--boundary limits.geojson --city Name).\n"
                    "      You can draw it at https://geojson.io\n"
                    "    - Use a circle around it (--radius 500, for example).")
            chosen = with_polygon[0]
            polygon = shape(chosen["geojson"])
            others = list(dict.fromkeys(r["display_name"] for r in with_polygon[1:]
                                        if municipality_query(r["address"]) != municipality_query(chosen["address"])))
            if others:
                print(f"    [NOTE] There are other places called '{name}'. Add the city if this is not the right one:")
                for other in others[:5]:
                    print(f"        {other}")
        query = municipality_query(chosen["address"])
        area = StudyArea(name, chosen["display_name"], query or chosen["display_name"], polygon)

    print(f"    Study area: {area.place} ({area.km2:.2f} km2)")
    if area.km2 > MAX_AREA_KM2:
        raise StudyAreaError(f"'{name}' has {area.km2:,.0f} km2, too large for a district. Choose a smaller area.")
    area.surroundings = find_surroundings(area.boundary, query)
    return area
