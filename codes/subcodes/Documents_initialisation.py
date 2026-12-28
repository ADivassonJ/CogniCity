"""
Inicialización: rutas, arquetipos, edificios, redes y población sintética.

Si los archivos de población ya existen solo se cargan; si no, se crean.
Las librerías pesadas (osmnx, geopandas, matplotlib) se importan dentro de las
funciones que las usan: solo hacen falta al descargar datos o dibujar mapas.
"""
from __future__ import annotations

import itertools
import os
import random
import sys
from itertools import cycle
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from haversine import Unit, haversine
from shapely.geometry import MultiPolygon, Polygon
from tqdm import tqdm

try:
    from subcodes.study_areas import CITY_DISTRICT, SPECIAL_AREAS_COORDS
    from subcodes.tools_excel import read_excel, write_excel
    from subcodes.tools_spatial import ROUTE_FACTOR, PoiSet, pick_in_ring
    from subcodes.tools_stats import ArchetypeSampler, assign_data, to_log_scale
except ImportError:
    from study_areas import CITY_DISTRICT, SPECIAL_AREAS_COORDS
    from tools_excel import read_excel, write_excel
    from tools_spatial import ROUTE_FACTOR, PoiSet, pick_in_ring
    from tools_stats import ArchetypeSampler, assign_data, to_log_scale


MAX_OCCUPANCY = 14          # personas por lugar de trabajo


# =============================================================================
# RUTAS
# =============================================================================
def paths_initialization(study_area, scenario):
    # Paths initialization
    paths = {}

    paths['main'] = Path(__file__).resolve().parent.parent.parent
    paths['system'] = paths['main'] / 'system'
    paths['desktop'] = Path.home() / "Desktop"
    paths['codes'] = paths['main'] / 'codes'

    # Carpetas base
    paths['data'] = paths['main'] / 'data'
    paths['results'] = paths['main'] / 'results'
    paths['base_scenario'] =  paths['data'] / 'base_scenario'

    # Si scenario existe, actualizamos data y results
    if scenario is not None:
        paths['data'] =     paths['data'] / scenario
        paths['results'] =  paths['results'] / scenario

    os.makedirs(paths['results'], exist_ok=True)

    paths[study_area] =   paths['data'] / study_area

    paths["archetypes"] = paths[study_area] / "archetypes"
    paths["population"] = paths[study_area] / "population"
    paths["maps"] =       paths[study_area] / "maps"

    paths["new_POIs"] =   paths['maps'] / "new_POIs"

    paths["subcodes"] =   paths["codes"] / "subcodes"

    system_management = read_excel(paths['system'] / 'system_management.xlsx')
    return paths, system_management


# =============================================================================
# ARQUETIPOS
# =============================================================================
def Archetype_documentation_initialization(paths):
    """
    Summary:
       Loads all the dataframes related to archetype description. Also creates/loads (depending on the state of the files)
       the dataframes with all archetypes' statistical values.
    Args:
       paths (dict): Dictionary containing paths like 'archetypes'
    Returns:
       pop_archetypes (dict): Dictionary with pop archetypes DataFrames
       stats_synpop (DataFrame)
       stats_trans (DataFrame)
    """
    
    system_management = read_excel(paths['system']/'system_management.xlsx')
    
    try:
        print(f'Loading archetypes data ...')
        
        archetypes_folder = Path(paths['archetypes'])
        file_names = system_management['archetypes'].dropna().tolist()
        
        files = [
            archetypes_folder / f"pop_archetypes_{name}.xlsx"
            for name in file_names
            if (archetypes_folder / f"pop_archetypes_{name}.xlsx").is_file()
        ]
        
        pop_archetypes = {
            f.stem.replace("pop_archetypes_", ""): load_filter_sort_reset(f)
            for f in files
        }
        
    except Exception as e:
        raise FileNotFoundError(f"[ERROR] Archetype files are not found in {paths['archetypes']}. Please fix and restart.") from e
    
    # Validar y cargar stats_synpop
    stats_configs = [
        ("stats_synpop.xlsx", create_stats_synpop, ["citizen", "family"]),
        ("stats_trans.xlsx", create_stats_trans, ["transport", "family"]),
        ("stats_class.xlsx", create_stats_class, ["transport", "family"]),
    ]

    stats = {}

    for filename, create_func, archetype_keys in stats_configs:
        inputs = [pop_archetypes.get(k) for k in archetype_keys]
        stats[Path(filename).stem] = load_or_create_stats(
            paths['archetypes'],
            filename,
            create_func,
            inputs
        )

    return pop_archetypes, stats


def load_filter_sort_reset(filepath):
    """
    Summary: 
       Load an Excel file, filter the rows where 'stat' is 'inactive' and return the DataFrame.
    Args:
       filepath (Path): path to the file that wants to be readed
    Returns:
       df: Readed dfs
    """
    df = read_excel(filepath)
    df = df[df['state'] != 'inactive']
    return df


def load_or_create_stats(archetypes_path, filename, creation_func, creation_args):
    filepath = archetypes_path / filename
    try:
        print(f'Loading statistical data from {filename} ...')
        df_stats = read_excel(filepath)
        if df_stats.isnull().sum().sum() != 0:
            print(f"    [ERROR] {filename} is incomplete.\n    Please fill μ,  sigma, max, min values on this file on the following path and rerun:\n{filepath}")
            sys.exit()
    except Exception:
        # Si falla, crear archivo vacío y lanzar error para que el usuario lo rellene
        creation_func(archetypes_path, *creation_args)
        print(f"    [ERROR] {filename} is incomplete.\n    Please fill μ,  sigma, max, min values on this file on the following path and rerun:\n{filepath}")
        sys.exit()
    return df_stats


def add_matches_to_stats_synpop(stats_synpop, df, name_column='name'):
    """
    Summary:
       Search for any '*' in the DataFrame 'df' and add the row and column namen into 'stats_synpop', so all statistical
      dependant situations are mapped on 'stats_synpop'.
    Args:
       stats_synpop (DataFrame): df with some archetypes' statistical values
       df (DataFrame): DataFrame to analyse
       name_column (str, optional): describes how the column on which names of the archetypes are saved. In case of 
      any difference with the standar value, add the new str here.
    Returns:
       stats_synpop (DataFrame): updated df with more archetypes' statistical values
    """
    
    for col in df.columns:
        # Saltar la columna 'name' ya que no es relevante para la búsqueda del '*'
        if col == name_column:
            continue
        # Iterar por cada celda de la columna
        for index, value in df[col].items():
            # Convertir el valor a string
            value_str = str(value)
            # Verificar si la celda contiene un '*'
            if '*' in value_str:
                # Obtener el valor de 'name' y la columna actual, manejando posibles valores NaN
                name_value = df.loc[index, name_column] if pd.notna(df.loc[index, name_column]) else "Unknown"
                # Añadir al DataFrame stats_synpop
                stats_synpop.loc[len(stats_synpop)] = [name_value, col, None, None, None, None]
    return stats_synpop


def create_stats_synpop(archetypes_path, citizen_archetypes, family_archetypes): # Most probably, we should adapt this for getting all df needed, not just the specific two
    """
    Summary:
       It detects all the statistical dependence values and makes a table with two columns (item_1 and item_2) that
      relate the two variables in their archetype tables, and the columns mu, sigma, min and max, which describe the 
      characteristics of the normal curve to derive the statistical values.
    Args:
        archetypes_path (Path): Path to archetypes
        citizen_archetypes (DataFrame): df with all citizens' archetype data
        family_archetypes (DataFrame): df with all families' archetype data
    """
    
    stats_synpop = pd.DataFrame(columns=['item_1', 'item_2', 'mu', 'sigma', 'min', 'max'])
    stats_synpop = add_matches_to_stats_synpop(stats_synpop, citizen_archetypes)
    stats_synpop = add_matches_to_stats_synpop(stats_synpop, family_archetypes)
    write_excel(stats_synpop, archetypes_path/'stats_synpop.xlsx')


def create_stats_trans(archetypes_path, transport_archetypes, family_archetypes):
    # Obtener listas de 'name' de ambos DataFrames
    transport_names = transport_archetypes['name'].dropna().unique()
    family_names = family_archetypes['name'].dropna().unique()
    # Crear combinaciones entre todos los elementos (producto cartesiano)
    combinations = list(itertools.product(family_names, transport_names))
    # Crear DataFrame con las combinaciones
    stats_trans = pd.DataFrame(combinations, columns=['item_1', 'item_2'])
    stats_trans = stats_trans[~stats_trans['item_2'].isin(['walk', 'public'])] #estos no se requiere de asignacion a las familias
    # Agregar columnas vacías para los valores estadísticos
    stats_trans['mu'] = ''
    stats_trans['sigma'] = ''
    stats_trans['min'] = ''
    stats_trans['max'] = ''

    write_excel(stats_trans, archetypes_path/'stats_trans.xlsx')

    return stats_trans


def create_stats_class(archetypes_path, _, family_archetypes):
    
    # Obtener listas de 'name' de ambos DataFrames
    family_names = family_archetypes['name'].dropna().unique()
    # Crear DataFrame con las combinaciones
    stats_class = pd.DataFrame(family_names, columns=['name'])
    # Agregar columnas vacías para los valores estadísticos
    stats_class['Salariat'] = ''
    stats_class['Intermediate'] = ''
    stats_class['Working'] = ''

    write_excel(stats_class, archetypes_path/'stats_class.xlsx')

    return stats_class


# =============================================================================
# EDIFICIOS Y REDES
# =============================================================================
def Geodata_initialization(study_area, paths, pop_archetypes, special_areas_coords, city_district):
    agent_populations = {}
    # Obtener redes activas desde transport_archetypes
    networks = get_active_networks(pop_archetypes['transport'])

    # Paso 1: Cargar o descargar POIs
    agent_populations['building'] = load_or_download_pois(study_area, paths, pop_archetypes['building'], special_areas_coords, city_district)
    pop_building = agent_populations['building']
    
    paths['new_POIs'] = os.path.join(paths['maps'], 'new_POIs')
    
    ## Guardamos los charging points (si hay) en paths['maps']
    # Crear si no existe
    if not os.path.isdir(paths['new_POIs']):
        os.makedirs(paths['new_POIs'], exist_ok=True)
        
    if not os.path.isfile(f"{paths['new_POIs']}/charging_station.xlsx"):
        charging_station = pop_building[pop_building['archetype'] == 'charging_station'].reset_index(drop=True)
        write_excel(charging_station, f"{paths['new_POIs']}/charging_station.xlsx")
        print(f"    [WARNING] No document relating to “charging_station” has been detected in the “new_POIs” folder.")
        print(f"    Unless the user modifies this file, the system will only consider the current quantity and")
        print(f"    distribution of “charging_station”, with a total of {len(charging_station)} for the current case.")
    else:
        pop_building_simp = pop_building[pop_building['archetype'] != 'charging_station']
        charging_station = read_excel(f"{paths['new_POIs']}/charging_station.xlsx")
        agent_populations['building'] = pd.concat([pop_building_simp, charging_station], ignore_index=True).reset_index(drop=True)
        print(f"    [NOTE] Document relating to “charging_station” detected [Data copied].")
    
    if not os.path.isfile(f"{paths['new_POIs']}/share_mob_hubs.xlsx"):
        charging_station = pop_building[pop_building['archetype'] == 'charging_station'].reset_index(drop=True)
        write_excel(charging_station, f"{paths['new_POIs']}/share_mob_hubs.xlsx")

        print(f"    [WARNING] No document relating to “share_mob_hubs” has been detected in the “new_POIs” folder.")
        print(f"    Unless the user modifies this file, the system will only consider the current quantity and")
        print(f"    distribution of “charging_station” as mobility hubs, with a total of {len(charging_station)}")
        print(f"    for the current case.")
       
    # Guardar resultados
    agent_populations['building'].to_parquet(f"{paths['population']}/pop_building.parquet", index=False)
    
    # Paso 2: Cargar o descargar redes
    networks_map = load_or_download_networks(study_area, paths['maps'], networks, city_district)

    return agent_populations, networks_map


def get_active_networks(transport_archetypes_df):
    active_maps = transport_archetypes_df.loc[
        transport_archetypes_df['state'] == 'active', 'map'
    ].dropna().unique().tolist()
    
    # Asegurar que 'walk' esté incluido
    if 'walk' not in active_maps:
        active_maps.append('walk')
    
    return active_maps


def load_or_download_pois(study_area, paths, pop_archetypes_building, special_areas_coords, city_district):
    print(f'Loading POIs data ...')
    
    pop_path = paths['population']
    # Creamos una lista con los servicios que deveriamos tener en el documento
    building_types = (pop_archetypes_building['name']
        .dropna()
        .astype(str).str.strip()
        .unique().tolist()
    )
    try:
        # Intentamos leer el doc
        pop_building = pd.read_parquet(os.path.join(pop_path, 'pop_building.parquet'))
    except Exception:
        # Ya que no se ha podido leer, creamos el df
        pop_building = download_pois(study_area, paths, pop_archetypes_building, special_areas_coords, city_district, building_types)
    # Devolvemos el df completo
    return pop_building


def download_pois(study_area, paths, building_archetypes_df, special_areas_coords, city_district, building_types):
    import geopandas as gpd
    import osmnx as ox

    # User Interface
    print(f'    [WARNING] Data is missing, it needs to be downloaded.')
    
    # Sacamos los datos de paths
    study_area_path = paths[study_area]
    cache_path = os.path.join(paths['maps'], "cache")
    
    # Nos aseguramos de que contamos con documentos criticos
    try:
        print(f"        Reading 'Class matrix for ESeC 2008 rev.xlsx' ...")
        Services_Group_relationship = read_excel(f'{study_area_path}/Class matrix for ESeC 2008 rev.xlsx')
    except Exception:
        print(f"    [ERROR] File 'Class matrix for ESeC 2008 rev.xlsx' is not found in the data folder ({study_area_path}).")
        sys.exit()
        
    # User Interface
    print(f'        Processing data (it might take a while)...')
    # Se descarga la ciudad entera: la gente trabaja y compra fuera del barrio
    gdf = ox.geocode_to_gdf(city_district[study_area])

    polygon = gdf.iloc[0].geometry
    # Crear si no existe
    if not os.path.isdir(cache_path):
        os.makedirs(cache_path, exist_ok=True)
    # Listar archivos .geojson
    geojson_files = [f.replace(".geojson", "") for f in os.listdir(cache_path) if f.endswith(".geojson")]
    missing_files = [b for b in building_types if b not in geojson_files]
    not_missing_files = [b for b in building_types if b in geojson_files]
    
    # User Interface
    for not_miss in not_missing_files:
        print(f"            {not_miss}: retrieved from cache.")
    
    # Creamos el diccionario con los datos de etiquetas a considerar
    services_groups = services_groups_creation(Services_Group_relationship, missing_files)

    for group_name, group_ref in services_groups.items():
        
        if not group_name in ['work', 'Entertainment', 'Salariat', 'Intermediate', 'Working', 'Home']:
            try:
                # Descargamos datos
                df_group = get_osm_elements(polygon, group_ref)
                df_group['archetype'] = group_name
                # Guardamos resultados
                df_group.to_file(f"{cache_path}/{group_name}.geojson", driver="GeoJSON")
                # UserInterface
                print(f"            {group_name}: {len(df_group)} elements found")
            except Exception as e:
                print(f"            [ERROR] Failed to get data for {group_name}: {e}")
        else:
            
            if not os.path.isdir(f"{cache_path}/{group_name}"):
                    os.makedirs(f"{cache_path}/{group_name}", exist_ok=True)
                
            # Listar archivos .geojson
            geojson_files_2 = [f.replace(".geojson", "") for f in os.listdir(f"{cache_path}/{group_name}") if f.endswith(".geojson")]
            missing_files_2 = [b for b in group_ref if b not in geojson_files_2]
            not_missing_files_2 = [b for b in group_ref if b in geojson_files_2]
            
            # User Interface
            for not_miss in not_missing_files_2:
                print(f"            {group_name}_{not_miss}: retrieved from cache.")
            
            for key in missing_files_2:
                
                smaller = {key: group_ref[key]}
                
                try:
                    # Descargamos datos
                    df_group = get_osm_elements(polygon, smaller)
                    df_group['archetype'] = group_name
                    # Guardamos resultados
                    df_group.to_file(f"{cache_path}/{group_name}/{key}.geojson", driver="GeoJSON")
                    # UserInterface
                    print(f"            {group_name}_{key}: {len(df_group)} elements found")
                except Exception as e:
                    print(f"            [ERROR] Failed to get data for {group_name}_{key}: {e}")
            # Concatenar todos los DataFrames
            # Leer todos los .geojson del path
            geojson_files_2 = [os.path.join(f"{cache_path}/{group_name}", f) for f in os.listdir(f"{cache_path}/{group_name}") if f.endswith(".geojson")]
            
            # Cargar y unir en un solo GeoDataFrame
            gdfs_2 = [gpd.read_file(f) for f in geojson_files_2]
            osm_elements_df_2 = gpd.GeoDataFrame(pd.concat(gdfs_2, ignore_index=True), crs=gdfs_2[0].crs)
            osm_elements_df_2.to_file(f"{cache_path}/{group_name}.geojson", driver="GeoJSON")
            
    # Concatenar todos los DataFrames
    # Leer todos los .geojson del path
    geojson_files = [os.path.join(cache_path, f) for f in os.listdir(cache_path) if f.endswith(".geojson")]

    # Cargar y unir en un solo GeoDataFrame
    gdfs = [gpd.read_file(f) for f in geojson_files]
    osm_elements_df = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=gdfs[0].crs)
    
    SG_relationship = building_schedule_adding(osm_elements_df, building_archetypes_df)
    
    coords = special_areas_coords[study_area]
    # Intercambiar lat y lon a lon, lat
    coords_corrected = [(lon, lat) for lat, lon in coords]
    distric_polygon = Polygon(coords_corrected)
    
    # Añadir datos de buses eléctricos aquí
    buildings_populations = add_ebus(paths, distric_polygon, SG_relationship, study_area)
    
    return buildings_populations


def services_groups_creation(df, to_keep):

    # Diccionarios de salida, uno por grupo
    group_dicts = {}
    
    # Para cada grupo, filtramos filas con 'x' y construimos el diccionario correspondiente
    for group in to_keep:
        group_df = df[df[group] == 'x'][['name', 'surname']].dropna()
        group_ref = {}
        
        for _, row in group_df.iterrows():
            name = row['name']
            surname = row['surname']
            
            if name not in group_ref:
                group_ref[name] = []
            
            if surname not in group_ref[name]:
                group_ref[name].append(surname)
        
        group_dicts[group] = group_ref
    
    return group_dicts


def get_osm_elements(polygon, poss_ref):
    """
    Descarga y filtra elementos de OSM dentro de un polígono dado para UN servicio (poss_ref).
    Calcula centroides en un CRS proyectado y retorna columnas estandarizadas.

    Retorna:
    - GeoDataFrame con columnas: ['building_type','osm_id','geometry','lat','lon'] (CRS EPSG:4326).
    """

    import geopandas as gpd
    import osmnx as ox

    if not poss_ref or not isinstance(poss_ref, dict):
        return gpd.GeoDataFrame(columns=['building_type','osm_id','geometry','lat','lon'], crs="EPSG:4326")

    tags = {key: True for key in poss_ref.keys()}

    try:
        gdf = ox.features_from_polygon(polygon, tags)
    except Exception:
        return gpd.GeoDataFrame(columns=['building_type','osm_id','geometry','lat','lon'], crs="EPSG:4326")

    if gdf.empty:
        return gpd.GeoDataFrame(columns=['building_type','osm_id','geometry','lat','lon'], crs="EPSG:4326")

    # --- CLAVE: recuperar OSM ID desde el índice ---
    # En OSMnx suele ser MultiIndex: (element_type, osmid)
    gdf = gdf.reset_index()  # NO uses drop=True

    # Normalizar columnas de id
    if "osmid" in gdf.columns:
        gdf["osm_id"] = pd.to_numeric(gdf["osmid"], errors="coerce")
    elif "id" in gdf.columns:
        gdf["osm_id"] = pd.to_numeric(gdf["id"], errors="coerce")
    else:
        # último recurso: si viene como segundo nivel del índice ya reseteado
        # (normalmente se llamará 'osmid' tras reset_index, pero por robustez)
        possible = [c for c in gdf.columns if str(c).lower() in ("osm_id", "osmid", "osmids")]
        if possible:
            gdf["osm_id"] = pd.to_numeric(gdf[possible[0]], errors="coerce")
        else:
            gdf["osm_id"] = pd.NA

    # opcional: guardar tipo (node/way/relation) si existe
    if "element_type" in gdf.columns:
        gdf["osm_type"] = gdf["element_type"]

    # 3) Filtrar según poss_ref (OR entre keys/values)
    mask = pd.Series(False, index=gdf.index)
    for key, values in poss_ref.items():
        if key not in gdf.columns:
            continue
        if isinstance(values, list):
            mask |= gdf[key].isin(values)
        else:
            mask |= (gdf[key] == values)

    filtered = gdf.loc[mask].copy()
    if filtered.empty:
        return gpd.GeoDataFrame(columns=['building_type','osm_id','geometry','lat','lon'], crs="EPSG:4326")

    # 4) Centroides correctos (proyectado)
    gdf_geo = gpd.GeoDataFrame(filtered, geometry='geometry', crs="EPSG:4326")
    try:
        target_crs = gpd.GeoSeries([polygon], crs="EPSG:4326").estimate_utm_crs()
    except Exception:
        target_crs = gdf_geo.estimate_utm_crs()

    gdf_proj = gdf_geo.to_crs(target_crs)
    centroids_proj = gdf_proj.geometry.centroid
    centroids_geo = gpd.GeoSeries(centroids_proj, crs=target_crs).to_crs(epsg=4326)

    gdf_geo['lat'] = centroids_geo.y
    gdf_geo['lon'] = centroids_geo.x

    # 5) Campos derivados
    gdf_geo['building_type'] = gdf_geo.apply(lambda row: building_type(row, poss_ref), axis=1)

    # esto mejor no?
    gdf_geo["osm_id"] = gdf_geo.apply(osmid_reform, axis=1)

    # 6) Salida estándar
    out = gdf_geo[['building_type', 'osm_id', 'geometry', 'lat', 'lon']].copy()

    return out


def building_type(row, poss_ref):
    # Revisar cada categoría en orden de prioridad
    for category, values in poss_ref.items():
        actor = row[category] if category in row and pd.notna(row[category]) else False
        
        # Verificar si el valor de la categoría está en las prioridades definidas
        if actor:
            if isinstance(values, list):  # Si las prioridades son una lista
                if actor in values:
                    return f'{category}_{actor}'
            elif actor == values:  # Si la prioridad es un valor único
                return f'{category}_{actor}'

    # Si no se encuentra ninguna coincidencia
    return 'unknown'


def osmid_reform(row):

    osmid = row.get('id')
    element_type = row.get('element')
    
    if pd.isna(osmid) or pd.isna(element_type):
        return None  # Si faltan datos, devolver None
    
    # Determinar el prefijo basado en el tipo del elemento
    if element_type.lower() == 'node':
        return f'N{osmid}'
    elif element_type.lower() == 'relation':
        return f'R{osmid}'
    elif element_type.lower() == 'way':
        return f'W{osmid}'

    # Si no es un tipo válido, devolver None
    return None


def building_schedule_adding(osm_elements_df, building_archetypes_df, round_to=30, clamp_minutes=(0, 24*60)):
    """
    Sortea el horario de cada edificio según su tipo, redondeado a múltiplos
    de 'round_to' minutos. Los edificios sin tipo se descartan.
    """
    sampler = ArchetypeSampler(building_archetypes_df, bernoulli=True)
    out = osm_elements_df[osm_elements_df['archetype'].notna()].reset_index(drop=True)
    low, high = clamp_minutes

    rows = []
    for archetype in out['archetype']:
        values = sampler.sample(archetype)
        values['Service_opening'] = values.get('WoS_opening', 0) + values.get('Service_opening', 0)
        values['Service_closing'] = values.get('WoS_closing', 0) + values.get('Service_closing', 0)
        rows.append({k: max(low, min(high, int(round(v / float(round_to)) * round_to))) for k, v in values.items()})

    hours = pd.DataFrame(rows, columns=sampler.variables)
    for column in sampler.variables:
        out[column] = hours[column]
    return out


class LazyNetworks(dict):
    """
    Mapas de calles que se cargan solo si alguien los pide.
    Hoy el modelo calcula las distancias en línea recta y no los usa, pero antes
    se cargaban siempre y se copiaban a los procesos con cada familia.
    """

    def __init__(self, files):
        super().__init__()
        self.files = files

    def __missing__(self, key):
        import osmnx as ox
        self[key] = ox.load_graphml(self.files[key])
        return self[key]


def load_or_download_networks(study_area, maps_path, networks, city_district):
    print('Loading maps ...')
    files = {f"{net}_map": Path(maps_path) / f"{net}.graphml" for net in networks}
    for net in networks:
        if not files[f"{net}_map"].is_file():
            print(f'    [WARNING] {net} map is missing. Downloading ...')
            download_network(net, files[f"{net}_map"], f"{study_area}, {city_district[study_area]}")
    return LazyNetworks(files)


def download_network(net_type, filepath, place):
    import geopandas as gpd
    import osmnx as ox

    area = ox.geocode_to_gdf(place).geometry.iloc[0]
    margin = 300 if net_type == 'walk' else 1000
    buffered = gpd.GeoSeries([area], crs="EPSG:4326").to_crs(3857).buffer(margin).to_crs(4326).iloc[0]
    ox.save_graphml(ox.graph_from_polygon(buffered, network_type=net_type), filepath)


# =============================================================================
# RED ELÉCTRICA
# =============================================================================
def add_ebus(paths, polygon, building_populations, study_area, buffer_m=500, proj_epsg=3857):
    """
    Asigna e-buses a edificios usando Voronoi recortados a un polígono buffered.
    
    - paths: dict con rutas de archivos, incluyendo 'population' para guardar resultados
    - polygon: shapely Polygon o MultiPolygon que define el área de estudio (EPSG:4326)
    - building_populations: DataFrame con edificios y columnas de lon/lat
    - study_area: parámetro para carga del sistema eléctrico
    - buffer_m: buffer en metros alrededor del polígono
    - proj_epsg: CRS métrico para cálculos en metros
    """
    
    # Cargar sistema eléctrico
    electric_system = e_sys_loading(paths, study_area)

    # Asignar edificios a los nodos usando los Voronoi
    building_populations_with_node = assign_buildings_to_nodes(building_populations, electric_system, polygon)
    
    return building_populations_with_node


def e_sys_loading(paths, study_area):
    try:
        electric_system = read_excel(paths['maps'] / 'electric_system.xlsx')
    except Exception:
        try:
            electric_system = read_excel(paths['desktop'] / f'electric_system_{study_area}.xlsx')
            electric_system.to_parquet(f"{paths['maps']}/electric_system.parquet", index=False)
        except Exception:
            print(f"    [WARNING] The file relating to the electrical network for the “{study_area}” case has not been found.\n       Please locate the .xlsx file on your computer desktop with the following name:")
            print(f"            electric_system_{study_area}.xlsx")
            code = 'NOT_DONE'
            while code != 'DONE':
                code = input(f"        Once you have completed the requested action, enter “DONE”.\n")
                if code != 'DONE':
                    print(f'        Incorrect continuation code.')
                else:
                    try:
                        electric_system = read_excel(paths['desktop'] / f'electric_system_{study_area}.xlsx')
                        electric_system.to_parquet(f"{paths['maps']}/electric_system.parquet", index=False)
                    except Exception:
                        print(f'        [ERROR] Archivo no encontrado en la ubiccion solicitada.')
                        print(f"        ({paths['desktop'] / f'electric_system_{study_area}.xlsx'})")
                        code = 'NOT_DONE'
    return electric_system


def nearest_point(x, y, px, py, block=20000):
    """Para cada (x, y), posición del punto (px, py) más cercano. Por bloques, para no llenar la memoria."""
    out = np.empty(len(x), dtype=int)
    for i in range(0, len(x), block):
        s = slice(i, i + block)
        out[s] = ((x[s, None] - px)**2 + (y[s, None] - py)**2).argmin(axis=1)
    return out


def assign_buildings_to_nodes(building_populations, electric_system, boundary_polygon):
    import geopandas as gpd

    # GeoDataFrame edificios
    buildings_gdf = gpd.GeoDataFrame(
        building_populations.copy(),
        geometry=gpd.points_from_xy(building_populations['lon'], building_populations['lat']),
        crs="EPSG:4326"
    )

    # Voronoi para visualización
    nodes_gdf_proj, vor_gdf, boundary_proj = voronoi_from_nodes(electric_system, boundary_polygon)
    buildings_proj = buildings_gdf.to_crs(vor_gdf.crs)

    # Nodos como GDF
    nodes_gdf = nodes_gdf_proj[['node', 'geometry']].copy()

    # Para cada edificio, elegir nodo más cercano
    nearest = nearest_point(buildings_proj.geometry.x.to_numpy(), buildings_proj.geometry.y.to_numpy(),
                            nodes_gdf.geometry.x.to_numpy(), nodes_gdf.geometry.y.to_numpy())
    buildings_proj['node'] = nodes_gdf['node'].to_numpy()[nearest]
    buildings_proj = buildings_proj.to_crs("EPSG:4326")

    # Plot
    plot_voronoi_with_buildings(nodes_gdf_proj, vor_gdf, boundary_proj, building_populations)

    return pd.DataFrame(buildings_proj.drop(columns='geometry'))


def voronoi_from_nodes(electric_system: pd.DataFrame, boundary_polygon: Polygon):
    """
    Genera un diagrama de Voronoi recortado por un polígono límite.

    Parámetros:
    -----------
    electric_system : pd.DataFrame
        DataFrame con nodos. La primera columna (sin nombre) contiene los nombres.
        Debe tener columnas 'long' y 'lat'.
    boundary_polygon : shapely.geometry.Polygon
        Polígono límite.

    Retorna:
    --------
    nodes_gdf_proj : gpd.GeoDataFrame
        GeoDataFrame de nodos proyectados.
    vor_gdf : gpd.GeoDataFrame
        Polígonos de Voronoi recortados al límite.
    boundary_proj : shapely.geometry.Polygon
        Polígono límite proyectado y unificado.
    """
    
    import geopandas as gpd
    from shapely.ops import voronoi_diagram

    # Renombrar la primera columna como 'node'
    df = electric_system.rename(columns={electric_system.columns[0]: "node"}).copy()

    # Crear GeoDataFrame de nodos
    nodes_gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["long"], df["lat"]),
        crs="EPSG:4326"
    )

    # Proyectar a un CRS métrico (UTM automático)
    utm_crs = nodes_gdf.estimate_utm_crs()
    nodes_gdf_proj = nodes_gdf.to_crs(utm_crs)
    boundary_proj = (
        gpd.GeoSeries([boundary_polygon], crs="EPSG:4326")
        .to_crs(utm_crs)
        .union_all()
    )

    # Generar Voronoi
    multipoint = nodes_gdf_proj.union_all()
    voronoi = voronoi_diagram(multipoint, envelope=boundary_proj)

    # Convertir polígonos Voronoi a GeoDataFrame
    vor_polys = []
    node_ids = []
    for idx, point in enumerate(nodes_gdf_proj.geometry):
        poly = [cell for cell in voronoi.geoms if cell.contains(point)]
        if poly:
            clipped = poly[0].intersection(boundary_proj)
            vor_polys.append(clipped)
            node_ids.append(nodes_gdf_proj.iloc[idx]["node"])

    vor_gdf = gpd.GeoDataFrame({"node": node_ids, "geometry": vor_polys}, crs=utm_crs)
    
    return nodes_gdf_proj, vor_gdf, boundary_proj


def plot_voronoi_with_buildings(nodes_gdf_proj, vor_gdf, boundary_proj, buildings_df, lon_col='lon', lat_col='lat'):
    """
    Dibuja los nodos, el polígono límite, las celdas de Voronoi y los edificios.
    
    nodes_gdf_proj : GeoDataFrame de nodos (ya proyectado)
    vor_gdf : GeoDataFrame de polígonos Voronoi
    boundary_proj : Polygon o MultiPolygon límite (ya proyectado)
    buildings_df : DataFrame con edificios, debe tener columnas de lon/lat
    """
    import geopandas as gpd
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Polígono límite
    if isinstance(boundary_proj, (Polygon, MultiPolygon)):
        boundary_gs = gpd.GeoSeries([boundary_proj], crs=nodes_gdf_proj.crs)
    else:
        boundary_gs = boundary_proj
    boundary_gs.boundary.plot(ax=ax, color="black", linewidth=2, label="Boundary")
    
    # Voronoi
    vor_gdf.plot(ax=ax, alpha=0.3, edgecolor="blue", facecolor="lightblue", label="Voronoi")
    
    # Nodos
    nodes_gdf_proj.plot(ax=ax, color="red", markersize=50, label="Nodes")
    
    # Edificios: convertir a GeoDataFrame en mismo CRS
    buildings_gdf = gpd.GeoDataFrame(
        buildings_df,
        geometry=gpd.points_from_xy(buildings_df[lon_col], buildings_df[lat_col]),
        crs="EPSG:4326"
    ).to_crs(nodes_gdf_proj.crs)
    buildings_gdf.plot(ax=ax, color="green", markersize=20, alpha=0.6, label="Buildings")
    
    plt.legend()
    plt.title("Voronoi Diagram con Nodos y Edificios")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.show()


# =============================================================================
# POBLACIÓN SINTÉTICA
# =============================================================================
def Synthetic_population_initialization(agent_populations, pop_archetypes, population, stats, paths, study_area, special_areas_coords, city_district):
    system_management = read_excel(paths['system'] / 'system_management.xlsx')
    stats_synpop = stats['stats_synpop']
    stats_trans = stats['stats_trans']
    stats_class =stats['stats_class']
    SG_relationship = agent_populations['building']
    
    try:
        print(f"Loading synthetic population data ...") 
        
        for type_population in system_management['archetypes'].dropna():
            agent_populations[type_population] = pd.read_parquet(f"{paths['population']}/pop_{type_population}.parquet")
            
    except FileNotFoundError:
        print('    [WARNING] Data is missing.') 
        print(f'        Creating synthetic population (it might take a while) ...')

        ## Synthetic population generation
        # Section added just in case in the future we want to optimize the error of the synthetic population
        archetype_to_analyze = pop_archetypes['citizen']
        archetype_to_fill = pop_archetypes['family']
        
        print("            Citizen inventory creation ...")
        agent_populations['distribution'] = Citizen_inventory_creation(archetype_to_analyze, population)
        
        print("            Distributing citizens among families ...")
        agent_populations['distribution'], agent_populations['citizen'], agent_populations['family'] = Citizen_distribution_in_families(archetype_to_fill, agent_populations['distribution'], stats_synpop, pop_archetypes)
        
        print("            Social class assingment ...")
        agent_populations['family'] = social_class_assingment(agent_populations['family'], stats_class)
        
        print("            Utilities assignment ...")
        agent_populations['family'], agent_populations['citizen'], agent_populations['transport'] = Utilities_assignment(agent_populations['citizen'], agent_populations['family'], pop_archetypes, SG_relationship, stats_trans, special_areas_coords[study_area])

        print(f"        Saving data ...")

        for type_population in system_management['archetypes'].dropna():
            agent_populations[type_population].to_parquet(
                paths['population'] / f"pop_{type_population}.parquet",
                index=False
            )
            
    return agent_populations


def Citizen_inventory_creation(df, population):
    """
    Summary:
       Calculates the percentage of 'presence' and assigns to each row the population (rounded) proportional to that percentage.
    Args:
       df (DataFrame): df with archetype's data
       population (int): amount of citizens to evaluate
    Returns:
      - _ (DataFrame): df with info of citizens archetypes and each's population
    """

    # Check if any presence exists
    if df['presence'].sum() > 0:
        # Calculate presence percentage
        df['presence_percentage'] = df['presence'] / df['presence'].sum()
    else:
        # If no presence is detectet rise and error for the user
        print("        [Error] No available presences has been detected on citicens_archetype's file.")
        sys.exit()
    # Adds new row with population of each agent
    df['population'] = (df['presence_percentage'] * population).round().astype(int)

    return df[['name', 'population']].copy()


class HouseholdBuilder:
    """
    Reparte a todos los ciudadanos en hogares.

    Los hogares salen de los datos del barrio ('presence') y se crean todos antes de
    llenarlos, así que su número no depende de cómo se vaya agotando la población. Se
    respetan los tres grupos que publica el CBS: una persona, con hijos y varias personas
    sin hijos. Dentro de cada hogar:
      1. Los progenitores y las parejas, según la composición del arquetipo.
      2. Los hijos: primero niños (al menos uno por hogar), luego jóvenes y, si faltan,
         adultos (hijos mayores que viven en casa).
      3. Los mayores se reparten entre hogares de una persona, en la misma proporción que
         el resto de la población, y parejas. El número de parejas sin hijos completa el grupo.
      4. Quien sobra se añade a los hogares con hijos, como hijo mayor u otro familiar.
    """
    MAN, WOMAN, CHILD, ELDERLY, YOUTH = (f'c_arch_{i}' for i in range(5))

    def __init__(self, family_archetypes, distribution, stats_synpop, pop_archetypes, single):
        self.single = single
        self.left = {k: int(v) for k, v in zip(distribution['name'], distribution['population'])}
        citizens = pop_archetypes['citizen']
        self.citizen_text = dict(zip(citizens['name'], citizens['description']))
        self.family_text = dict(zip(family_archetypes['name'], family_archetypes['description']))
        scale = sum(self.left.values()) / citizens['presence'].sum()
        self.target = {r['name']: self.whole(r['presence'] * scale) for r in family_archetypes.to_dict('records')}
        mean = {(r['item_1'], r['item_2']): r['mu'] for r in stats_synpop.to_dict('records')}
        self.needs = {}
        for r in family_archetypes.to_dict('records'):
            if r['name'] != single:
                self.needs[r['name']] = {c: int(round(mean.get((r['name'], c), 1))) if r[c] == '*' else int(r[c])
                                         for c in self.citizen_text if pd.notna(r.get(c)) and r[c] != 0}
        self.households = []

    @staticmethod
    def whole(x):
        """Redondeo al azar que conserva la media."""
        return int(x) + int(np.random.random() < x - int(x))

    def take(self, options, n=1):
        """Saca n personas de los tipos indicados, por orden de preferencia."""
        out = []
        for c in options:
            k = min(n - len(out), self.left.get(c, 0))
            self.left[c] = self.left.get(c, 0) - k
            out += [c] * k
        return out

    def draw(self, options, n):
        """Saca n personas al azar entre todas las que quedan de esos tipos."""
        pool = [c for c in options for _ in range(self.left.get(c, 0))]
        out = [str(c) for c in np.random.permutation(pool)[:n]]
        for c in out:
            self.left[c] -= 1
        return out

    def run(self):
        M, W, C, E, Y = self.MAN, self.WOMAN, self.CHILD, self.ELDERLY, self.YOUTH
        kinds = self.needs
        with_children = [k for k in kinds if C in kinds[k]]
        elderly = next((k for k in kinds if set(kinds[k]) == {E}), None)
        couple = next((k for k in kinds if set(kinds[k]) == {M, W}), None)
        shared = [k for k in kinds if set(kinds[k]) == {Y}]

        # Mayores: solos o en pareja; las parejas sin hijos completan el grupo
        singles = self.target.get(self.single, 0)
        grown = sum(n for c, n in self.left.items() if c != C)
        alone = min(self.whole(singles * self.left[E] / grown), self.left[E]) if grown else 0
        if elderly and couple:
            group = self.target[elderly] + self.target[couple]
            self.target[elderly] = min((self.left[E] - alone) // 2, group)
            self.target[couple] = group - self.target[elderly]

        families = [{'archetype': k, 'members': self.take([M], kinds[k].get(M, 0)) + self.take([W], kinds[k].get(W, 0)),
                     'slots': kinds[k][C]} for k in with_children for _ in range(self.target[k])]
        others = [{'archetype': k, 'members': [m for c, n in kinds[k].items() for m in self.take([c], n)]}
                  for k in [couple, elderly, *shared] if k for _ in range(self.target[k])]
        lone = [{'archetype': self.single, 'members': [m]} for m in self.take([E], alone)]

        order = [families[i] for i in np.random.permutation(len(families))]
        for kind in (C, Y):                             # una plaza por vuelta: todos reciben un niño antes que un segundo
            while self.left[kind] and any(f['slots'] for f in order):
                for f in order:
                    if f['slots'] and self.left[kind]:
                        f['members'] += self.take([kind]); f['slots'] -= 1
        lone += [{'archetype': self.single, 'members': [m]} for m in self.draw([M, W, Y, E], singles - len(lone))]

        rest = self.draw([M, W, Y, E, C], sum(self.left.values()))
        order.sort(key=lambda f: -f['slots'])           # primero, los hogares a los que les falta algún hijo
        if rest and not order:
            raise ValueError('No hay hogares con hijos a los que añadir la población restante')
        for i, m in enumerate(rest):
            order[i % len(order)]['members'].append(m)
        self.households = [h for h in lone + families + others if h['members']]
        self.households = [self.households[i] for i in np.random.permutation(len(self.households))]


def Citizen_distribution_in_families(archetype_to_fill, df_distribution, stats_synpop, pop_archetypes, ind_arch='f_arch_0'):
    """
    Crea las familias y sus ciudadanos.
    'ind_arch' es el tipo de familia de una sola persona.

    Devuelve: ciudadanos que han quedado sin familia (ninguno), ciudadanos y familias.
    """
    builder = HouseholdBuilder(archetype_to_fill, df_distribution, stats_synpop, pop_archetypes, ind_arch)
    builder.run()
    citizens, families = [], []
    for i, h in enumerate(builder.households):
        names = [f'citizen_{len(citizens) + k}' for k in range(len(h['members']))]
        citizens += [{'name': n, 'archetype': m, 'description': builder.citizen_text[m]} for n, m in zip(names, h['members'])]
        families.append({'name': f'family_{i}', 'archetype': h['archetype'],
                         'description': builder.family_text[h['archetype']], 'members': names})
    left = df_distribution.assign(population=[builder.left[c] for c in df_distribution['name']])
    return left, pd.DataFrame(citizens), pd.DataFrame(families)


def social_class_assingment(families, stats_class):
    """Sortea la clase social de cada familia con los pesos de stats_class."""
    labels = ['Salariat', 'Intermediate', 'Working']
    weights = stats_class.set_index('name')[labels].apply(pd.to_numeric, errors='coerce').fillna(0).clip(lower=0)
    probs = {}
    for name, w in weights.iterrows():
        probs.setdefault(name, (w / w.sum()).to_numpy(float) if w.sum() > 0 else None)
    families['s_class'] = [
        str(np.random.choice(labels, p=probs[a])) if a in probs else np.nan for a in families['archetype']
    ]
    return families


def only_inside_district(home_ids, geometry_latlon, pop_building):
    """osm_id de los edificios de 'home_ids' estrictamente dentro del distrito."""
    district = Polygon([(lon, lat) for lat, lon in geometry_latlon])
    homes = pop_building[pop_building['osm_id'].isin(home_ids)].dropna(subset=['lat', 'lon'])
    return homes.loc[shapely.contains_xy(district, homes['lon'], homes['lat']), 'osm_id'].tolist()


class BuildingTypes:
    """Tipo de edificio a partir de su osm_id."""

    def __init__(self, buildings):
        unique = buildings.drop_duplicates('osm_id')
        self._types = dict(zip(unique['osm_id'], unique['building_type']))

    def __getitem__(self, osm_id):
        return 'outside' if '_' in osm_id else self._types.get(osm_id, np.nan)


def generate_private_vehicles(df_families, transport_archetypes, stats_trans, buildings, building_types, district):
    """Asigna casa a cada familia y crea sus vehículos (y su transporte público)."""
    homes = only_inside_district(buildings.loc[buildings['archetype'] == 'Home', 'osm_id'], district, buildings)
    if not homes:
        raise ValueError("No se encontraron edificios tipo 'Home' dentro del área de estudio.")
    homes_cycle = cycle(random.sample(homes, len(homes)))

    sampler = ArchetypeSampler(transport_archetypes, bernoulli=True)
    stats = {(r['item_1'], r['item_2']): r for r in reversed(stats_trans.to_dict('records'))}

    vehicles, family_homes = [], []
    for name, archetype in zip(df_families['name'], df_families['archetype']):
        home = next(homes_cycle)
        family_homes.append(home)

        def add_vehicle(vehicle_name, kind):
            vehicles.append({'name': vehicle_name, 'archetype': kind, 'family': name, 'ubication': home,
                             **sampler.sample(kind)})

        petrol = stats[archetype, 'PC_petrol']
        electric_share = float(stats[archetype, 'PC_electric']['mu'])
        # 'PC_petrol' es la media de coches por hogar y 'PC_electric', la parte de ellos que es eléctrica.
        # Se sortea con esa media: con 0.85, el 85 % de los hogares tiene coche.
        cars = float(petrol['mu'])
        for _ in range(int(cars) + int(random.random() < cars - int(cars))):
            kind = 'PC_electric' if random.random() < electric_share else 'PC_petrol'
            add_vehicle(f"priv_vehicle_{len(vehicles)}", kind)
        add_vehicle('Public_transport', 'UB_diesel')

    df_families['Home'] = family_homes
    df_families['Home_type'] = [building_types[h] for h in family_homes]
    columns = ['name', 'archetype', 'family', 'ubication'] + sampler.variables
    return pd.DataFrame(vehicles, columns=columns), df_families


def assign_family_attributes(df_citizens, df_families):
    """Copia a cada ciudadano la familia, la casa y la clase social."""
    members = df_families[['name', 'archetype', 'Home', 's_class', 'members']].explode('members')
    members = members.rename(columns={'name': 'family', 'archetype': 'family_archetype', 'members': 'name'})
    return df_citizens.merge(members[['name', 'family', 'family_archetype', 'Home', 's_class']], on='name', how='left')


def assign_workplaces(df_citizens, citizen_archetypes, buildings, building_types, occupancy=None):
    """
    Sortea las características de cada ciudadano y su lugar de trabajo o
    estudio (WoS). Si nadie encaja en el anillo de distancia, el WoS es 'virtual'
    (fuera del mapa).

    Cada lugar de trabajo admite MAX_OCCUPANCY personas; los centros de estudio no tienen
    límite. 'occupancy' (lugar -> personas) permite contar juntas varias partes de la población.
    """
    sampler = ArchetypeSampler(citizen_archetypes, bernoulli=True)
    distances = citizen_archetypes.drop_duplicates('name').set_index('name')[
        ['dist_poi_mu', 'dist_poi_sigma', 'dist_wos_mu', 'dist_wos_sigma']].astype(float).to_dict('index')

    def poi_set(kind):
        return PoiSet(buildings[buildings['archetype'] == kind])

    workplaces = {kind: poi_set(kind) for kind in ('Salariat', 'Intermediate', 'Working')}
    schools = poi_set('study')
    occupancy = {} if occupancy is None else occupancy
    full = {k: np.array([occupancy.get(i, 0) >= MAX_OCCUPANCY for i in p.ids], bool) for k, p in workplaces.items()}
    homes = poi_set('Home')
    unique = buildings.drop_duplicates('osm_id')
    coords = dict(zip(unique['osm_id'], zip(unique['lat'].tolist(), unique['lon'].tolist())))

    def coords_in(pois, osm_id):
        position = pois.positions(osm_id)
        return (pois.lat[position[0]], pois.lon[position[0]]) if position else None

    family_school = {}       # los hijos con WoS fijo van al mismo centro
    rows = []
    for citizen in tqdm(df_citizens.to_dict('records'), desc="                Utilities assignation"):
        citizen = assign_data(sampler.variables, sampler.sample(citizen['archetype']), citizen)
        rows.append(citizen)

        home = citizen['Home']
        if home not in coords or np.isnan(coords[home]).any():
            continue

        dist = distances[citizen['archetype']]
        citizen['dist_poi_mu'], citizen['dist_poi_sigma'] = dist['dist_poi_mu'], dist['dist_poi_sigma']

        fixed = citizen['WoS_fixed'] == 1
        candidates = schools if fixed else workplaces[citizen['s_class']]

        stays_home = random.random() < citizen['homestay']
        wos = home if stays_home else (family_school.get((citizen['family'], citizen['archetype'])) if fixed else None)
        if wos is None:
            mu_log, sigma_log = to_log_scale(dist['dist_wos_mu'] / ROUTE_FACTOR, dist['dist_wos_sigma'] / ROUTE_FACTOR)
            wos = pick_in_ring(candidates, *coords[home], citizen['dist_wos'], mu_log, sigma_log,
                               closed=None if fixed else full[citizen['s_class']])

        found = wos is not None
        if not found:
            wos = f"virtual_WoS_{citizen['name']}"
        citizen['WoS'] = wos
        if fixed:
            family_school.setdefault((citizen['family'], citizen['archetype']), wos)

        elif found and wos != home:
            occupancy[wos] = occupancy.get(wos, 0) + 1
            if occupancy[wos] >= MAX_OCCUPANCY:
                for k, pois in workplaces.items():
                    full[k][pois.positions(wos)] = True

        # Distancia real y tipo de lugar
        if wos.startswith('virtual'):
            citizen['dist_wos_real'] = citizen['dist_wos']
        else:
            place = coords_in(candidates, wos)       # None: el WoS es la propia casa
            citizen['dist_wos_real'] = 0 if place is None else (
                haversine(coords_in(homes, home), place, unit=Unit.METERS) * ROUTE_FACTOR)

        if wos == home:
            citizen['WoS_subgroup'] = 'Home'
        else:
            citizen['WoS_subgroup'] = building_types[wos] if found else 'unknown'

    return pd.DataFrame(rows)


def Utilities_assignment(df_citizens, df_families, pop_archetypes, buildings, stats_trans, district, occupancy=None):
    """Casas, vehículos, y lugar de trabajo o estudio de toda la población."""
    building_types = BuildingTypes(buildings)
    df_vehicles, df_families = generate_private_vehicles(
        df_families, pop_archetypes['transport'], stats_trans, buildings, building_types, district)
    df_citizens = assign_family_attributes(df_citizens, df_families)
    df_citizens = assign_workplaces(df_citizens, pop_archetypes['citizen'], buildings, building_types, occupancy)
    return df_families, df_citizens, df_vehicles


# =============================================================================
# ENTRADA PRINCIPAL
# =============================================================================
def Documents_initialisation(population: int, study_area: str, scenario: str = None):
    """
    Coordinates the initialization of all required data structures, 
    geodata, and synthetic populations for the simulation.
    """

    print(f"{'#'*20} System Initialization {'#'*20}")
    
    # 1. Path & System Management Setup
    # Initializes directory structures and configuration handlers
    paths, system_management = paths_initialization(study_area, scenario)
    
    # 2. Archetype Documentation
    # Loads and structures demographic and behavioral archetypes
    pop_archetypes, stats = Archetype_documentation_initialization(paths)
    
    # 3. Geodata & Network Infrastructure
    # Processes spatial data and builds the physical network maps
    agent_populations, networks_map = Geodata_initialization(study_area, paths, pop_archetypes, SPECIAL_AREAS_COORDS, CITY_DISTRICT)
    
    # 4. Synthetic Population Generation
    # Generates the virtual agents based on statistical distributions and geodata
    agent_populations = Synthetic_population_initialization(agent_populations, pop_archetypes, population, stats, paths, study_area, SPECIAL_AREAS_COORDS, CITY_DISTRICT)
    
    print('#'*20, ' Initialization finalized ','#'*20)
    
    # Return generated or loaded data
    return paths, system_management, pop_archetypes, agent_populations, networks_map


if __name__ == '__main__':
    Documents_initialisation(500, 'Kanaleneiland')
