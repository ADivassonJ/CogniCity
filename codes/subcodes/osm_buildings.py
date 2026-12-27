"""
Buildings and services of the study area, downloaded from OpenStreetMap.

'Class matrix for ESeC 2008 rev.xlsx' says which OpenStreetMap tags belong to each
type of building (Home, study, work, Dutties, ...). A building can have several types
and then has one row for each of them.
"""
import hashlib
from pathlib import Path

import pandas as pd
import shapely

try:
    from subcodes import osm_server
    from subcodes.study_area import StudyAreaError, buffer_km
    from subcodes.tools_spatial import local_crs
    from subcodes.tools_stats import ArchetypeSampler
except ImportError:
    import osm_server
    from study_area import StudyAreaError, buffer_km
    from tools_spatial import local_crs
    from tools_stats import ArchetypeSampler

COLUMNS = ['building_type', 'osm_id', 'lat', 'lon', 'archetype']
MIN_HOME_M2 = 40                  # smaller unclassified buildings are sheds, not homes
MAX_VALUES = 8                    # keys with more useful values are downloaded whole
MARGIN_KM = 0.5


def tags_by_type(matrix, building_types):
    """{type: {OpenStreetMap key: [values]}} from the 'x' marks of the matrix."""
    tags = {}
    for kind in building_types:
        marked = matrix.loc[matrix[kind] == 'x', ['name', 'surname']].dropna()
        tags[kind] = {key: list(dict.fromkeys(values)) for key, values in marked.groupby('name', sort=False)['surname']}
    return tags


def download_key(polygon, key, values, columns, cache_folder, servers):
    """Elements with one OpenStreetMap key, from the disk if they are already downloaded."""
    import osmnx as ox
    from osmnx._errors import InsufficientResponseError

    zone = hashlib.sha1(polygon.wkb).hexdigest()[:10]
    file = Path(cache_folder) / f"{key}_{zone}.pkl"
    if file.exists():
        return pd.read_pickle(file), True

    # Keys with few useful values are asked for one by one: there may be thousands of trees
    wanted = values if len(values) <= MAX_VALUES else True

    def request(server):
        osm_server.configure(server, cache_folder)
        try:
            return ox.features_from_polygon(polygon, {key: wanted})
        except InsufficientResponseError:
            return pd.DataFrame()             # the answer is complete: there is nothing

    table = osm_server.ask(servers, request, key)
    table = table[[c for c in ('geometry', *columns) if c in table.columns]]
    file.parent.mkdir(parents=True, exist_ok=True)
    unfinished = file.with_suffix('.tmp')
    table.to_pickle(unfinished)
    unfinished.replace(file)
    return table, False


def download_elements(polygon, wanted, cache_folder, servers):
    """Every OpenStreetMap element inside the polygon with any of the keys. One row each."""
    polygon = polygon.simplify(0.0002)        # about 20 m: shorter requests
    tables = []
    for key, values in wanted.items():
        try:
            table, saved = download_key(polygon, key, values, list(wanted), cache_folder, servers)
        except Exception as error:
            raise StudyAreaError(
                f"The OpenStreetMap servers do not answer, and '{key}' could not be downloaded.\n"
                "    Run the same command later: it continues from here, because the rest is already saved.\n"
                f"    Details: {osm_server.reason(error)}") from error
        print(f"            {key}: {len(table)} elements" + (" (already downloaded)" if saved else ""))
        if len(table):
            tables.append(table)
    if not tables:
        raise StudyAreaError("OpenStreetMap has no buildings or services in this area.")

    elements = pd.concat(tables)
    elements = elements[~elements.index.duplicated()]
    kinds, numbers = (elements.index.get_level_values(i) for i in (0, 1))
    elements['osm_id'] = [f"{kind[0].upper()}{number}" for kind, number in zip(kinds, numbers)]

    # The centre is computed in metres
    centre = polygon.centroid
    projected = elements.geometry.to_crs(local_crs(centre.y, centre.x))
    centres = projected.centroid.to_crs("EPSG:4326")
    elements['lat'], elements['lon'], elements['m2'] = centres.y, centres.x, projected.area
    return near(elements, polygon).reset_index(drop=True)


def near(elements, polygon):
    """Without the elements that only touch the area, such as a bay whose centre is far away at sea."""
    zone = buffer_km(polygon, MARGIN_KM)
    return elements[shapely.contains_xy(zone, elements['lon'], elements['lat'])]


def classify(elements, tags):
    """One row per element and type of building."""
    tables = []
    for kind, wanted in tags.items():
        label = pd.Series(None, index=elements.index, dtype=object)
        for key, values in wanted.items():    # the first key of the matrix that matches gives the name
            if key in elements:
                match = label.isna() & elements[key].isin(values)
                label[match] = key + '_' + elements.loc[match, key].astype(str)
        rows = elements.loc[label.notna(), ['osm_id', 'lat', 'lon']]
        tables.append(rows.assign(building_type=label.dropna(), archetype=kind))
    return pd.concat(tables, ignore_index=True)[COLUMNS]


def add_unclassified_homes(buildings, elements, boundary):
    """
    In many cities most homes are only tagged as building=yes. If these outnumber the
    homes inside the district, they are used as homes too (when they have no other use).
    """
    inside = shapely.contains_xy(boundary, elements['lon'], elements['lat'])
    used = set(buildings['osm_id'])
    unclassified = elements[inside & (elements.get('building') == 'yes') & (elements['m2'] >= MIN_HOME_M2)
                            & ~elements['osm_id'].isin(used)]
    homes = buildings[buildings['archetype'] == 'Home']
    n_homes = int(shapely.contains_xy(boundary, homes['lon'], homes['lat']).sum())

    if len(unclassified) > n_homes:
        print(f"    [NOTE] OpenStreetMap has {n_homes} buildings marked as homes in the district and {len(unclassified)} "
              "without a use.\n           The latter are treated as homes too.")
        extra = unclassified[['osm_id', 'lat', 'lon']].assign(building_type='building_yes', archetype='Home')
        buildings = pd.concat([buildings, extra], ignore_index=True)[COLUMNS]
    elif n_homes == 0:
        raise StudyAreaError("OpenStreetMap has no buildings in this district where people could live.")
    return buildings


def add_opening_hours(buildings, building_archetypes, round_to=30):
    """Draw the opening hours of each building according to its type, in multiples of 'round_to' minutes."""
    sampler = ArchetypeSampler(building_archetypes, bernoulli=True)
    rows = []
    for archetype in buildings['archetype']:
        values = sampler.sample(archetype)
        values['Service_opening'] = values.get('WoS_opening', 0) + values.get('Service_opening', 0)
        values['Service_closing'] = values.get('WoS_closing', 0) + values.get('Service_closing', 0)
        rows.append({k: max(0, min(24 * 60, int(round(v / round_to) * round_to))) for k, v in values.items()})
    return buildings.join(pd.DataFrame(rows, columns=sampler.variables, index=buildings.index))


def download_buildings(area, matrix, building_archetypes, cache_folder, map_server=None):
    """Buildings of the municipality, with their type, coordinates and opening hours."""
    print("    [NOTE] Downloading the buildings from OpenStreetMap (it may take several minutes, or longer if its servers are busy) ...")
    building_types = building_archetypes['name'].dropna().astype(str).str.strip().unique().tolist()
    tags = tags_by_type(matrix, building_types)
    wanted = {}                               # {key: every value that is useful for some type}
    for by_key in tags.values():
        for key, values in by_key.items():
            wanted[key] = list(dict.fromkeys(wanted.get(key, []) + values))

    elements = download_elements(area.surroundings, wanted, cache_folder, osm_server.server_list(map_server))
    buildings = add_unclassified_homes(classify(elements, tags), elements, area.boundary)

    counts = buildings['archetype'].value_counts()
    print("        Buildings by type: " + ", ".join(f"{kind} {counts.get(kind, 0)}" for kind in building_types))
    missing = [kind for kind in building_types if kind not in counts]
    if missing:
        print(f"    [WARNING] OpenStreetMap has none of these here: {', '.join(missing)}. People will work, study or shop "
              "outside the map,\n              and vehicles will park at the door.")
    return add_opening_hours(buildings, building_archetypes)
