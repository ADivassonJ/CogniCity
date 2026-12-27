import os
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, Point
import osmnx as ox
from comun import DATA

# -----------------------------
# 0. Settings and paths
# -----------------------------
base_dir = str(DATA / "s01/Kanaleneiland/population")

citizen_parquet_path = os.path.join(base_dir, "pop_citizen.parquet")
building_parquet_path = os.path.join(base_dir, "pop_building.parquet")

# Name of the coordinate columns in pop_building
LAT_COL = "lat"
LON_COL = "lon"

target_crs = "EPSG:28992"  # RD New (Netherlands)

# -----------------------------
# 1. Read the parquet files
# -----------------------------
df_citizen = pd.read_parquet(citizen_parquet_path)
df_building = pd.read_parquet(building_parquet_path)

print(f"Citizens: {df_citizen.shape[0]} rows")
print(f"Buildings: {df_building.shape[0]} rows")

# -----------------------------
# 2. Normalise the WoS / osm_id keys to string
# -----------------------------
if "WoS" not in df_citizen.columns:
    raise KeyError("Column 'WoS' does not exist in pop_citizen.parquet")

if "osm_id" not in df_building.columns:
    raise KeyError("Column 'osm_id' does not exist in pop_building.parquet")

df_citizen["WoS_str"] = df_citizen["WoS"].astype(str)
df_building["osm_id_str"] = df_building["osm_id"].astype(str)

# Buildings with osm_id and coordinates, without duplicates
cols_building = ["osm_id_str", LAT_COL, LON_COL]
for c in cols_building:
    if c not in df_building.columns:
        raise KeyError(f"Column '{c}' does not exist in pop_building.parquet")

df_building_sub = df_building[cols_building].drop_duplicates("osm_id_str")

# -----------------------------
# 3. Match WoS (citizens) -> osm_id (buildings)
# -----------------------------
df_citizen_wos = df_citizen[["WoS", "WoS_str"]].copy()

df_merge = df_citizen_wos.merge(
    df_building_sub,
    how="left",
    left_on="WoS_str",
    right_on="osm_id_str"
)

# Citizen rows whose WoS has NO matching building
mask_missing = df_merge[LAT_COL].isna() | df_merge[LON_COL].isna()
missing_count = mask_missing.sum()

# How many of those contain 'virtual' in the WoS?
missing_rows = df_merge[mask_missing].copy()
virtual_missing_count = missing_rows["WoS_str"].str.contains("virtual", case=False, na=False).sum()

print(f"Rows of pop_citizen whose WoS is NOT in pop_building: {missing_count}")
print(f"Of those, WoS that contain 'virtual': {virtual_missing_count}")

# Rows with a correct match
df_match = df_merge[~mask_missing].copy()

# -----------------------------
# 3b. Count citizens per WoS and assign the intensity
# -----------------------------
# Number of citizens per WoS
wos_counts = df_match.groupby("WoS_str").size().rename("n_citizens")

# -----------------------------
# 4. GeoDataFrame WITHOUT removing duplicates
# -----------------------------
gdf_wos = gpd.GeoDataFrame(
    df_match,
    geometry=[
        Point(xy) for xy in zip(df_match[LON_COL], df_match[LAT_COL])
    ],
    crs="EPSG:4326"
)

gdf_wos_proj = gdf_wos.to_crs(target_crs)

# -----------------------------
# 5. Utrecht (R1433619) y Kanaleneiland
# -----------------------------
# Utrecht by OSM ID
gdf_utrecht = ox.geocode_to_gdf("R1433619", by_osmid=True)
if gdf_utrecht.crs is None:
    gdf_utrecht.set_crs(epsg=4326, inplace=True)
else:
    gdf_utrecht = gdf_utrecht.to_crs(epsg=4326)

# Kanaleneiland polygon (WGS84)
coords_kanaleneiland_latlon = [(52.07904398,	5.081736117),
                (52.07624318,	5.08308264),
                (52.06046958,	5.09756737),
                (52.06021839,	5.097758556),
                (52.06008988,	5.11164107),
                (52.06328398,	5.113065093),
                (52.06860149,	5.111588679),
                (52.07642504,	5.109425399),
                (52.07861645,	5.108711591),
                (52.08034774,	5.107271173),
                (52.08592257,	5.097037869),
                (52.08498639,	5.096460351),
                (52.08309467,	5.094751129),
                (52.0803543, 	5.087985518),
                (52.07904398,	5.081736117),
                ]
 

coords_kanaleneiland = [(lon, lat) for (lat, lon) in coords_kanaleneiland_latlon]
kanaleneiland_geom = Polygon(coords_kanaleneiland)

gdf_kanaleneiland = gpd.GeoDataFrame(
    {"name": ["Kanaleneiland"]},
    geometry=[kanaleneiland_geom],
    crs="EPSG:4326"
)

# Reproject to a metric CRS
gdf_utrecht_proj = gdf_utrecht.to_crs(target_crs)
gdf_kanaleneiland_proj = gdf_kanaleneiland.to_crs(target_crs)

# -----------------------------
# 6. Draw the map (no frame, greyscale, darker points = more citizens)
# -----------------------------
fig, ax = plt.subplots(figsize=(8, 8))

# Utrecht boundary (medium grey)
gdf_utrecht_proj.boundary.plot(
    ax=ax,
    linewidth=1,
    edgecolor="0.6"  # grey
)

# Kanaleneiland boundary (dark grey, dashed line)
gdf_kanaleneiland_proj.boundary.plot(
    ax=ax,
    linewidth=2,
    linestyle="--",
    edgecolor="0.2"  # darker grey
)

# WoS points: all black, semi-transparent
ax.scatter(
    gdf_wos_proj.geometry.x,
    gdf_wos_proj.geometry.y,
    s=50,
    color="#134f5c",
    alpha=0.35,   # transparency
    linewidths=0
)

# Fit the limits to the Utrecht boundary
minx, miny, maxx, maxy = gdf_utrecht_proj.total_bounds
dx = (maxx - minx) * 0.05
dy = (maxy - miny) * 0.05

ax.set_xlim(minx - dx, maxx + dx)
ax.set_ylim(miny - dy, maxy + dy)

# 1) No frame/coordinates
ax.set_axis_off()

ax.set_aspect("equal", adjustable="box")

plt.tight_layout()
plt.show()
