"""
Initialisation: paths, archetypes, buildings and synthetic population.

Existing files are loaded; missing ones are created. For a new study area, the
boundary (study_area.py) and the buildings (osm_buildings.py) are downloaded.
"""
from __future__ import annotations

import filecmp
import itertools
import random
import shutil
import sys
from itertools import cycle
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from haversine import Unit, haversine
from scipy.spatial import cKDTree
from scipy.special import ndtr, ndtri
from tqdm import tqdm

try:
    from subcodes.osm_buildings import download_buildings
    from subcodes.study_area import StudyArea, StudyAreaError, find_study_area, find_surroundings, plain
    from subcodes.tools_excel import read_excel, write_excel
    from subcodes.tools_spatial import ROUTE_FACTOR, PoiSet, local_crs, pick_in_ring, transformer
    from subcodes.tools_stats import ArchetypeSampler, assign_data, to_log_scale
except ImportError:
    from osm_buildings import download_buildings
    from study_area import StudyArea, StudyAreaError, find_study_area, find_surroundings, plain
    from tools_excel import read_excel, write_excel
    from tools_spatial import ROUTE_FACTOR, PoiSet, local_crs, pick_in_ring, transformer
    from tools_stats import ArchetypeSampler, assign_data, to_log_scale

CLASS_MATRIX = 'Class matrix for ESeC 2008 rev.xlsx'
BASE_CASE = 'the base case (Kanaleneiland, Utrecht, the Netherlands)'

# =============================================================================
# PATHS
# =============================================================================
def paths_initialization(study_area, scenario):
    # Paths initialization
    paths = {}

    paths['main'] = Path(__file__).resolve().parent.parent.parent
    paths['system'] = paths['main'] / 'system'
    paths['base_case'] = paths['system'] / 'base_case'      # tables for areas without their own
    paths['codes'] = paths['main'] / 'codes'

    # Base folders
    paths['data'] = paths['main'] / 'data'
    paths['results'] = paths['main'] / 'results'

    # With a scenario, data and results get their own subfolder
    if scenario is not None:
        paths['data'] =     paths['data'] / scenario
        paths['results'] =  paths['results'] / scenario
    else:
        paths['results'] =  paths['results'] / study_area

    paths[study_area] =   paths['data'] / study_area

    paths["archetypes"] = paths[study_area] / "archetypes"
    paths["population"] = paths[study_area] / "population"
    paths["maps"] =       paths[study_area] / "maps"

    paths["new_POIs"] =   paths['maps'] / "new_POIs"

    system_management = read_excel(paths['system'] / 'system_management.xlsx')
    return paths, system_management


# =============================================================================
# ARCHETYPES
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
        print('Loading archetypes data ...')
        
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
    
    # Validate and load stats_synpop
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
       filepath (Path): path to the file to read
    Returns:
       df: DataFrame that was read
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
        # If it fails, create an empty file and raise an error so that the user fills it in
        creation_func(archetypes_path, *creation_args)
        print(f"    [ERROR] {filename} is incomplete.\n    Please fill μ,  sigma, max, min values on this file on the following path and rerun:\n{filepath}")
        sys.exit()
    return df_stats


def add_matches_to_stats_synpop(stats_synpop, df, name_column='name'):
    """
    Summary:
       Search for any '*' in the DataFrame 'df' and add the row and column names into 'stats_synpop', so all statistical
      dependant situations are mapped on 'stats_synpop'.
    Args:
       stats_synpop (DataFrame): df with some archetypes' statistical values
       df (DataFrame): DataFrame to analyse
       name_column (str, optional): describes how the column on which names of the archetypes are saved. In case of 
      any difference with the standard value, add the new str here.
    Returns:
       stats_synpop (DataFrame): updated df with more archetypes' statistical values
    """
    
    for col in df.columns:
        # Skip the 'name' column: it is not relevant when looking for '*'
        if col == name_column:
            continue
        # Go through every cell of the column
        for index, value in df[col].items():
            # Convert the value to string
            value_str = str(value)
            # Check whether the cell contains a '*'
            if '*' in value_str:
                # Get the value of 'name' and the current column, handling possible NaN values
                name_value = df.loc[index, name_column] if pd.notna(df.loc[index, name_column]) else "Unknown"
                # Append to the stats_synpop DataFrame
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
    # Get the 'name' lists of both DataFrames
    transport_names = transport_archetypes['name'].dropna().unique()
    family_names = family_archetypes['name'].dropna().unique()
    # Combine all the elements (Cartesian product)
    combinations = list(itertools.product(family_names, transport_names))
    # Create a DataFrame with the combinations
    stats_trans = pd.DataFrame(combinations, columns=['item_1', 'item_2'])
    stats_trans = stats_trans[~stats_trans['item_2'].isin(['walk', 'public'])] # these need no assignment to families
    # Add empty columns for the statistical values
    stats_trans['mu'] = ''
    stats_trans['sigma'] = ''
    stats_trans['min'] = ''
    stats_trans['max'] = ''

    write_excel(stats_trans, archetypes_path/'stats_trans.xlsx')

    return stats_trans


def create_stats_class(archetypes_path, _, family_archetypes):
    
    # Get the 'name' lists of both DataFrames
    family_names = family_archetypes['name'].dropna().unique()
    # Create a DataFrame with the combinations
    stats_class = pd.DataFrame(family_names, columns=['name'])
    # Add empty columns for the statistical values
    stats_class['Salariat'] = ''
    stats_class['Intermediate'] = ''
    stats_class['Working'] = ''

    write_excel(stats_class, archetypes_path/'stats_class.xlsx')

    return stats_class


# =============================================================================
# STUDY AREA AND BUILDINGS
# =============================================================================
def prepare_area_folder(paths, study_area, base_case):
    """
    Create the folders of the area. If it has no tables of its own, copy those of the base case.

    base_case: True to accept them, False to refuse, or a function that asks the user:
               base_case(study_area, names of the missing tables) -> True or False.
    """
    tables = sorted((paths['base_case'] / 'archetypes').glob('*.xlsx'))
    missing = [t for t in tables if not (paths['archetypes'] / t.name).exists()]
    if missing:
        accepted = base_case(study_area, [t.stem for t in missing]) if callable(base_case) else base_case
        if not accepted:
            raise StudyAreaError(
                f"{study_area} has no data yet, and the base case was not accepted.\n"
                f"    To use your own data, save these tables in {paths['archetypes']}:\n        "
                + "\n        ".join(t.name for t in missing)
                + f"\n    The ones in {paths['base_case'] / 'archetypes'} show the format.")

    for key in ('archetypes', 'population', 'maps', 'new_POIs'):
        paths[key].mkdir(parents=True, exist_ok=True)
    for table in missing:
        shutil.copy(table, paths['archetypes'] / table.name)

    # Said in every run, until the user edits the tables
    unchanged = [t.stem for t in tables if filecmp.cmp(t, paths['archetypes'] / t.name, shallow=False)]
    if unchanged:
        print(f"    [NOTE] {study_area} uses the data of {BASE_CASE} for: {', '.join(unchanged)}.")
        print(f"           Edit them in {paths['archetypes']}")


def load_or_find_area(paths, study_area, city=None, boundary=None, radius_m=None):
    """Boundary of the study area: the saved one or, the first time, the one in OpenStreetMap."""
    file = paths['maps'] / 'area.geojson'
    if not file.exists():
        print(f"Looking for {study_area} ...")
        area = find_study_area(study_area, city, boundary, radius_m)
        area.save(file)
        return area
    area = StudyArea.load(file)
    if city and plain(city.split(',')[0]) not in plain(f"{area.place} {area.city}"):
        raise StudyAreaError(f"{paths['maps'].parent} already holds another place: {area.place}.\n"
                             "    Use a different scenario name to keep both.")
    return area


def load_or_download_buildings(paths, study_area, building_archetypes, area_options, map_server=None):
    print('Loading buildings ...')
    file = paths['population'] / 'pop_building.parquet'
    if file.exists():
        return pd.read_parquet(file)
    area = load_or_find_area(paths, study_area, **area_options)
    if area.surroundings is None:
        area.surroundings = find_surroundings(area.boundary, area.city)
        area.save(paths['maps'] / 'area.geojson')
    own_matrix = paths[study_area] / CLASS_MATRIX
    matrix = read_excel(own_matrix if own_matrix.exists() else paths['base_case'] / CLASS_MATRIX)
    buildings = download_buildings(area, matrix, building_archetypes, paths['maps'] / 'cache', map_server)
    return add_electrical_nodes(buildings, paths['maps'] / 'electric_system.xlsx')


def add_electrical_nodes(buildings, grid_file):
    """
    Optional: node of the electrical grid nearest to each building. grid_file is an Excel
    file with the name of the node in the first column, and the columns 'lat' and 'long'.
    """
    if not grid_file.exists():
        return buildings.assign(node='unknown')
    nodes = read_excel(grid_file)
    to_local = transformer("EPSG:4326", local_crs(nodes['lat'].mean(), nodes['long'].mean()))
    x, y = to_local.transform(buildings['lon'].to_numpy(), buildings['lat'].to_numpy())
    px, py = to_local.transform(nodes['long'].to_numpy(), nodes['lat'].to_numpy())
    _, nearest = cKDTree(np.column_stack([px, py])).query(np.column_stack([x, y]))
    return buildings.assign(node=nodes.iloc[:, 0].to_numpy()[nearest])


def Geodata_initialization(study_area, paths, pop_archetypes, area_options, map_server=None):
    """Buildings of the area, with the charging stations and hubs that the user has edited."""
    buildings = load_or_download_buildings(paths, study_area, pop_archetypes['building'], area_options, map_server)

    # The charging stations can be edited by the user in this file
    stations_file = paths['new_POIs'] / 'charging_station.xlsx'
    is_station = buildings['archetype'] == 'charging_station'
    if stations_file.is_file():
        stations = read_excel(stations_file)
        buildings = pd.concat([d for d in (buildings[~is_station], stations) if len(d)], ignore_index=True)
        print(f"    [NOTE] {len(stations)} charging stations read from {stations_file.name}.")
    else:
        write_excel(buildings[is_station].reset_index(drop=True), stations_file)
        print(f"    [NOTE] {is_station.sum()} charging stations saved in {stations_file}. Edit that file to change them.")

    # By default, the shared mobility hubs are at the charging stations
    hubs_file = paths['new_POIs'] / 'share_mob_hubs.xlsx'
    if not hubs_file.is_file():
        write_excel(buildings[buildings['archetype'] == 'charging_station'].reset_index(drop=True), hubs_file)

    buildings.to_parquet(paths['population'] / 'pop_building.parquet', index=False)
    # The map is complete and saved: the downloads that allowed to continue are not needed
    shutil.rmtree(paths['maps'] / 'cache', ignore_errors=True)
    return {'building': buildings}


# =============================================================================
# SYNTHETIC POPULATION
# =============================================================================
def Synthetic_population_initialization(agent_populations, pop_archetypes, population, stats, paths, study_area, area_options):
    system_management = read_excel(paths['system'] / 'system_management.xlsx')
    stats_synpop = stats['stats_synpop']
    stats_trans = stats['stats_trans']
    stats_class =stats['stats_class']
    SG_relationship = agent_populations['building']
    
    try:
        print("Loading synthetic population data ...") 
        
        for type_population in system_management['archetypes'].dropna():
            agent_populations[type_population] = pd.read_parquet(f"{paths['population']}/pop_{type_population}.parquet")
            
    except FileNotFoundError:
        if population < 1:
            raise StudyAreaError(f"{study_area} has no population yet: say how many inhabitants to create.")
        print(f'    [NOTE] Creating a synthetic population of {population} inhabitants (it might take a while) ...')
        district = load_or_find_area(paths, study_area, **area_options).boundary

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
        agent_populations['family'], agent_populations['citizen'], agent_populations['transport'] = Utilities_assignment(agent_populations['citizen'], agent_populations['family'], pop_archetypes, SG_relationship, stats_trans, district)

        print("        Saving data ...")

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
        # If no presence is detected, raise an error for the user
        print("        [Error] No available presences has been detected on citicens_archetype's file.")
        sys.exit()
    # Adds new row with population of each agent
    df['population'] = (df['presence_percentage'] * population).round().astype(int)

    return df[['name', 'population']].copy()


def get_stats_value(value, stats_synpop, family_arch, citizen_arch):
    """
    Number of citizens of one type in a family. If the value is '*', use the
    mean of stats_synpop (or the minimum, or 1 if there are no data).
    """
    if not (isinstance(value, str) and value.strip() == '*'):
        try:
            return max(int(value), 0)
        except (TypeError, ValueError):
            return 0
    subset = stats_synpop[(stats_synpop['item_1'] == family_arch) & (stats_synpop['item_2'] == citizen_arch)]
    for column, convert in (('mu', round), ('min', int)):
        known = subset[column].dropna()
        if not known.empty:
            return max(int(convert(known.iloc[0])), 0)
    return 1


class FamilyBuilder:
    """
    Distribute the citizens among families.

    Each iteration picks the family type furthest from its target percentage
    and creates one family, as long as there are citizens left to fill it.

    Plain lists and dictionaries are used because appending rows to a DataFrame
    copies it entirely every time.

    FUTURE WORK: more flexible family archetypes. The number of people of each age and
    the shares of family types come from different tables, and with the current archetypes
    they cannot both be met: young people never live with their parents, and there are no
    families with one child. When the children run out, the remaining adults end up alone
    or as couples, so there are more one-person households than in the table (71 % instead
    of 54 % in Kanaleneiland) and more households in total. Letting young people count as
    children and allowing one-child families would make both tables compatible there.
    """

    def __init__(self, family_archetypes, distribution, stats_synpop, pop_archetypes, ind_arch):
        self.ind_arch = ind_arch
        self.stats = stats_synpop
        self.population = dict(zip(distribution['name'], distribution['population'].astype(float)))

        needs_cols = family_archetypes.columns[4:]
        arch_cols = [c for c in family_archetypes.columns if 'arch' in c.lower()]
        total = family_archetypes['presence'].sum()
        self.available = {}
        for r in family_archetypes.to_dict('records'):
            self.available[r['name']] = {
                'presence': r['presence'],
                'percentage': r['presence'] / total * 100,
                'needs': {c for c in needs_cols if pd.notna(r[c]) and r[c] != 0},
                'members': {c: r[c] for c in arch_cols},
                'has_star': any(v == '*' for v in r.values()),
            }

        # Values already resolved, to avoid filtering stats_synpop for every family
        self.resolved = {
            (family, citizen): get_stats_value(value, stats_synpop, family, citizen)
            for family, info in self.available.items()
            for citizen, value in info['members'].items() if pd.notna(value)
        }
        alone = stats_synpop[stats_synpop['item_1'] == ind_arch]
        self.alone_mu = dict(zip(alone['item_2'], alone['mu']))

        self.citizen_text = dict(zip(pop_archetypes['citizen']['name'], pop_archetypes['citizen']['description']))
        self.family_text = dict(zip(pop_archetypes['family']['name'], pop_archetypes['family']['description']))
        self.citizens, self.families, self.counts = [], [], {}
        self.pending = []           # members of the family being created

    def run(self):
        while True:
            self.discard_impossible()
            if not self.available:
                break
            name = self.next_archetype()
            members = self.single_person() if name == self.ind_arch else self.collective(name)
            if members is None:
                continue
            self.commit(name, members)
            if sum(v for v in self.population.values() if pd.notna(v)) == 0:
                break

    def discard_impossible(self):
        """Remove the family types that need citizens who have run out."""
        exhausted = {c for c, n in self.population.items() if pd.isna(n) or n == 0}
        if exhausted:
            self.available = {k: v for k, v in self.available.items()
                              if k == self.ind_arch or not (v['needs'] & exhausted)}

    def next_archetype(self):
        counts = {k: self.counts.get(k, 0) for k in self.available}
        total = sum(counts.values())
        if total == 0:
            return max(self.available, key=lambda k: self.available[k]['presence'])

        def error(k):
            target = self.available[k]['percentage']
            return (counts[k] / total * 100 - target) / target if target != 0 else 0
        return min(self.available, key=error)

    def add_pending(self, archetype, amount):
        for _ in range(int(amount)):
            self.pending.append({'name': f'citizen_{len(self.pending) + len(self.citizens)}',
                                 'archetype': archetype, 'description': self.citizen_text[archetype]})

    def drop_archetype(self, name):
        self.available = {k: v for k, v in self.available.items() if k != name}

    def single_person(self):
        """One-person household: the citizen type is drawn at random."""
        members = self.available[self.ind_arch]['members']
        options = [c for c, n in self.population.items()
                   if isinstance(members.get(c), str) and '*' in members[c]
                   and c in self.alone_mu and pd.notna(n) and n != 0]
        if not options:
            self.drop_archetype(self.ind_arch)
            return None
        weights = pd.Series([self.alone_mu[c] for c in options])
        chosen = str(np.random.choice(options, p=weights / weights.sum()))
        self.add_pending(chosen, 1)
        return {chosen: 1}

    def collective(self, name):
        """Family of several people. None if it could not be completed."""
        info = self.available[name]
        members = {c: info['members'][c] for c in self.population if pd.notna(info['members'].get(c))}
        minimum = {}                # '*' values lowered to the minimum
        failed = False

        for citizen in members:
            left = self.population[citizen]
            amount = minimum.get(citizen, self.resolved[name, citizen])
            members[citizen] = amount
            if amount <= left:
                self.add_pending(citizen, amount)
                continue
            if failed or not info['has_star']:
                self.drop_archetype(name)
                self.pending = []
                return None

            # They do not fit: try the minimum values of the '*' columns
            starred = [c for c, v in info['members'].items() if v == '*']
            options = self.stats[(self.stats['item_1'] == name) & self.stats['item_2'].isin(starred)]
            for other, low in zip(options['item_2'], options['min']):
                if low <= left:
                    if other in members:
                        members[other] = minimum[other] = get_stats_value(low, self.stats, name, other)
                    self.add_pending(citizen, members[citizen])
                else:
                    self.drop_archetype(name)
                    self.pending = []
                    failed = True
                    break
        return None if failed else members

    def commit(self, name, members):
        for citizen, amount in members.items():
            self.population[citizen] -= amount
        self.families.append({'name': f'family_{len(self.families)}', 'archetype': name,
                              'description': self.family_text[name], 'members': [c['name'] for c in self.pending]})
        self.counts[name] = self.counts.get(name, 0) + 1
        self.citizens += self.pending
        self.pending = []


def Citizen_distribution_in_families(archetype_to_fill, df_distribution, stats_synpop, pop_archetypes, ind_arch='f_arch_0'):
    """
    Create the families and their citizens.
    'ind_arch' is the family type for a single person.

    Return: citizens left without a family, citizens and families.
    """
    builder = FamilyBuilder(archetype_to_fill, df_distribution, stats_synpop, pop_archetypes, ind_arch)
    builder.run()
    left = df_distribution.assign(population=list(builder.population.values()))
    citizens = pd.DataFrame(builder.citizens, columns=['name', 'archetype', 'description'])
    families = pd.DataFrame(builder.families, columns=['name', 'archetype', 'description', 'members'])
    return left, citizens, families


def social_class_assingment(families, stats_class):
    """Draw the social class of each family with the weights of stats_class."""
    labels = ['Salariat', 'Intermediate', 'Working']
    weights = stats_class.set_index('name')[labels].apply(pd.to_numeric, errors='coerce').fillna(0).clip(lower=0)
    probs = {}
    for name, w in weights.iterrows():
        probs.setdefault(name, (w / w.sum()).to_numpy(float) if w.sum() > 0 else None)
    families['s_class'] = [
        str(np.random.choice(labels, p=probs[a])) if a in probs else np.nan for a in families['archetype']
    ]
    return families


def only_inside_district(home_ids, district, pop_building):
    """osm_id of the buildings in 'home_ids' strictly inside the district (polygon)."""
    homes = pop_building[pop_building['osm_id'].isin(home_ids)].dropna(subset=['lat', 'lon'])
    return homes.loc[shapely.contains_xy(district, homes['lon'], homes['lat']), 'osm_id'].tolist()


class BuildingTypes:
    """Building type for a given osm_id."""

    def __init__(self, buildings):
        unique = buildings.drop_duplicates('osm_id')
        self._types = dict(zip(unique['osm_id'], unique['building_type']))

    def __getitem__(self, osm_id):
        return 'outside' if '_' in osm_id else self._types.get(osm_id, np.nan)


def generate_private_vehicles(df_families, transport_archetypes, stats_trans, buildings, building_types, district):
    """Assign a home to each family and create its vehicles (and its public transport)."""
    homes = only_inside_district(buildings.loc[buildings['archetype'] == 'Home', 'osm_id'], district, buildings)
    if not homes:
        raise ValueError("No buildings of type 'Home' were found inside the study area.")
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
        for _ in range(int(round(truncated_normal(petrol['mu'], petrol['sigma'], petrol['min'], petrol['max'])))):
            kind = 'PC_electric' if random.random() < electric_share else 'PC_petrol'
            add_vehicle(f"priv_vehicle_{len(vehicles)}", kind)
        add_vehicle('Public_transport', 'UB_diesel')

    df_families['Home'] = family_homes
    df_families['Home_type'] = [building_types[h] for h in family_homes]
    columns = ['name', 'archetype', 'family', 'ubication'] + sampler.variables
    return pd.DataFrame(vehicles, columns=columns), df_families


def truncated_normal(mu, sigma, low, high):
    """One value of a normal(mu, sigma) limited to [low, high]."""
    p_low, p_high = ndtr((low - mu) / sigma), ndtr((high - mu) / sigma)
    return mu + sigma * ndtri(p_low + np.random.uniform() * (p_high - p_low))


def assign_family_attributes(df_citizens, df_families):
    """Copy the family, the home and the social class to each citizen."""
    members = df_families[['name', 'archetype', 'Home', 's_class', 'members']].explode('members')
    members = members.rename(columns={'name': 'family', 'archetype': 'family_archetype', 'members': 'name'})
    return df_citizens.merge(members[['name', 'family', 'family_archetype', 'Home', 's_class']], on='name', how='left')


def assign_workplaces(df_citizens, citizen_archetypes, buildings, building_types):
    """
    Draw the characteristics of each citizen and their place of work or study
    (WoS). If no place fits in the distance ring, the WoS is 'virtual'
    (outside the map).

    There is no limit of workers per building.
    """
    sampler = ArchetypeSampler(citizen_archetypes, bernoulli=True)
    distances = citizen_archetypes.drop_duplicates('name').set_index('name')[
        ['dist_poi_mu', 'dist_poi_sigma', 'dist_wos_mu', 'dist_wos_sigma']].astype(float).to_dict('index')

    def poi_set(kind):
        return PoiSet(buildings[buildings['archetype'] == kind])

    workplaces = {kind: poi_set(kind) for kind in ('Salariat', 'Intermediate', 'Working')}
    schools = poi_set('study')
    homes = poi_set('Home')
    unique = buildings.drop_duplicates('osm_id')
    coords = dict(zip(unique['osm_id'], zip(unique['lat'].tolist(), unique['lon'].tolist())))

    def coords_in(pois, osm_id):
        position = pois.positions(osm_id)
        return (pois.lat[position[0]], pois.lon[position[0]]) if position else None

    family_school = {}       # children with a fixed WoS go to the same school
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
        wos = home if stays_home else (family_school.get(citizen['family']) if fixed else None)
        if wos is None:
            mu_log, sigma_log = to_log_scale(dist['dist_wos_mu'] / ROUTE_FACTOR, dist['dist_wos_sigma'] / ROUTE_FACTOR)
            wos = pick_in_ring(candidates, *coords[home], citizen['dist_wos'], mu_log, sigma_log)

        found = wos is not None
        if not found:
            wos = f"virtual_WoS_{citizen['name']}"
        citizen['WoS'] = wos
        if fixed:
            family_school.setdefault(citizen['family'], wos)

        # Actual distance and type of place
        if wos.startswith('virtual'):
            citizen['dist_wos_real'] = citizen['dist_wos']
        else:
            place = coords_in(candidates, wos)       # None: the WoS is their own home
            citizen['dist_wos_real'] = 0 if place is None else (
                haversine(coords_in(homes, home), place, unit=Unit.METERS) * ROUTE_FACTOR)

        if wos == home:
            citizen['WoS_subgroup'] = 'Home'
        else:
            citizen['WoS_subgroup'] = building_types[wos] if found else 'unknown'

    return pd.DataFrame(rows)


def Utilities_assignment(df_citizens, df_families, pop_archetypes, buildings, stats_trans, district):
    """Homes, vehicles, and place of work or study of the whole population."""
    building_types = BuildingTypes(buildings)
    df_vehicles, df_families = generate_private_vehicles(
        df_families, pop_archetypes['transport'], stats_trans, buildings, building_types, district)
    df_citizens = assign_family_attributes(df_citizens, df_families)
    df_citizens = assign_workplaces(df_citizens, pop_archetypes['citizen'], buildings, building_types)
    return df_families, df_citizens, df_vehicles


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def Documents_initialisation(population: int, study_area: str, scenario: str = None, city: str = None,
                             boundary: str = None, radius_m: float = None, map_server: str = None, base_case=False):
    """
    Load the data of the study area or, the first time, create them.
    Return the paths, the weekly activity rules, the archetypes and the populations.
    """
    print(f"{'#'*20} System Initialization {'#'*20}")
    area_options = {'city': city, 'boundary': boundary, 'radius_m': radius_m}

    paths, system_management = paths_initialization(study_area, scenario)
    is_new = not (paths['population'] / 'pop_building.parquet').exists()
    if is_new:
        # The place is checked before creating any folder
        load_or_find_area(paths, study_area, **area_options)
    prepare_area_folder(paths, study_area, base_case)

    pop_archetypes, stats = Archetype_documentation_initialization(paths)
    agent_populations = Geodata_initialization(study_area, paths, pop_archetypes, area_options, map_server)
    agent_populations = Synthetic_population_initialization(agent_populations, pop_archetypes, population, stats,
                                                            paths, study_area, area_options)

    created = len(agent_populations['citizen'])
    if population and abs(created - population) > max(10, 0.05 * population):
        print(f"    [NOTE] The saved population of {study_area} has {created} inhabitants, not {population}. To create")
        print(f"           another one, delete the pop_*.parquet files (except pop_building) in {paths['population']}")

    print('#'*20, ' Initialization finalized ', '#'*20)
    return paths, system_management, pop_archetypes, agent_populations
