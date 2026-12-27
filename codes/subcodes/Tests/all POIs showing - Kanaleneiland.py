import os
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, Point
import osmnx as ox
from comun import population_dir

# -----------------------------
# 0. Settings and paths
# -----------------------------
base_dir = str(population_dir("Kanaleneiland"))
building_parquet_path = os.path.join(base_dir, "pop_building.parquet")

# Name of the coordinate columns in pop_building
LAT_COL = "lat"
LON_COL = "lon"

target_crs = "EPSG:28992"  # RD New (metric)

# -----------------------------
# 1. Read pop_building
# -----------------------------
df_building = pd.read_parquet(building_parquet_path)
print(f"Buildings: {df_building.shape[0]} rows")

# Check the columns
for c in [LAT_COL, LON_COL]:
    if c not in df_building.columns:
        raise KeyError(f"Column '{c}' does not exist in pop_building.parquet")

# Remove rows without coordinates
df_building = df_building.dropna(subset=[LAT_COL, LON_COL]).copy()

# (Optional) remove duplicated osm_id with priority: Working > Intermediate > Salariat
if "osm_id" in df_building.columns and "archetype" in df_building.columns:
    df_building["archetype"] = df_building["archetype"].astype("string").str.strip()

    priority = ["Working", "Intermediate", "Salariat"]

    def dedup_group(g: pd.DataFrame) -> pd.DataFrame:
        # Take the first available category by priority
        for cat in priority:
            m = g["archetype"].eq(cat)
            if m.any():
                return g.loc[m].iloc[[0]]  # a single row
        # If none of the 3 is present, reduce to one row
        return g.iloc[[0]]

    df_building = (
        df_building
        .groupby("osm_id", group_keys=False, sort=False)
        .apply(dedup_group, include_groups=False)
        .reset_index(drop=True)
    )

elif "osm_id" in df_building.columns:
    # Fallback when archetype does not exist
    df_building = df_building.drop_duplicates(subset=["osm_id"], keep="first")


# -----------------------------
# 2. GeoDataFrame of buildings (WGS84 -> metric CRS)
# -----------------------------
gdf_buildings = gpd.GeoDataFrame(
    df_building,
    geometry=[Point(xy) for xy in zip(df_building[LON_COL], df_building[LAT_COL])],
    crs="EPSG:4326"
)

gdf_buildings_proj = gdf_buildings.to_crs(target_crs)

# -----------------------------
# 3. Aveiro (R1433619) y Kanaleneiland
# -----------------------------
gdf_Aveiro = ox.geocode_to_gdf("R1433619", by_osmid=True)
if gdf_Aveiro.crs is None:
    gdf_Aveiro.set_crs(epsg=4326, inplace=True)
else:
    gdf_Aveiro = gdf_Aveiro.to_crs(epsg=4326)

gdf = ox.geocode_to_gdf("Kanaleneiland, Utrecht, Netherlands")


# Example: keep the first valid polygon (if there are several)
gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].iloc[[0]]
gdf_Kanaleneiland_proj = gdf.to_crs(target_crs)

gdf_Aveiro_proj = gdf_Aveiro.to_crs(target_crs)

# -----------------------------
# 4. Plot (grey, no axes)
# -----------------------------
fig, ax = plt.subplots(figsize=(8, 8))

# Aveiro boundary
gdf_Aveiro_proj.boundary.plot(
    ax=ax,
    linewidth=1,
    edgecolor="#0c343d"
)

# Kanaleneiland boundary
# Continuous white base (halo)
gdf_Kanaleneiland_proj.boundary.plot(
    ax=ax,
    linewidth=3.0,
    linestyle="-",
    edgecolor="white",
    zorder=3
)

# Dashed grey line on top
gdf_Kanaleneiland_proj.boundary.plot(
    ax=ax,
    linewidth=2.0,
    linestyle="--",
    edgecolor="#0c343d",
    zorder=4
)

# -----------------------------
# Buildings as points: grey for everything except archetype in {Salariat, Intermediate, Working}
# -----------------------------
# Make sure that the column exists
if "archetype" not in gdf_buildings_proj.columns:
    raise KeyError("Column 'archetype' does not exist in pop_building.parquet")

# Normalise to string (there may be NaN or categories)
arch = gdf_buildings_proj["archetype"].astype("string")

# Categories of interest
cats = ["Salariat", "Intermediate", "Working"]

# Colours: change these 3 if needed
color_map = {
    "Salariat": "#0c343d",
    "Intermediate": "#0c343d",
    "Working": "#0c343d",
}

# Assign the colour: grey by default
colors = arch.map(color_map).fillna("#a2c4c9")  # colour of the rest

ax.scatter(
    gdf_buildings_proj.geometry.x,
    gdf_buildings_proj.geometry.y,
    s=10,
    c=colors,
    alpha=0.75,
    linewidths=0,
    zorder=2
)

# Fit the limits to the Aveiro boundary
minx, miny, maxx, maxy = gdf_Aveiro_proj.total_bounds
dx = (maxx - minx) * 0.05
dy = (maxy - miny) * 0.05
ax.set_xlim(minx - dx, maxx + dx)
ax.set_ylim(miny - dy, maxy + dy)

ax.set_axis_off()
ax.set_aspect("equal", adjustable="box")

# -----------------------------
# Simple count of archetype in the ORIGINAL dataset
# -----------------------------
if "archetype" not in df_building.columns:
    raise KeyError("Column 'archetype' does not exist in pop_building.parquet")

arch = df_building["archetype"].astype("string").str.strip()

counts = arch.value_counts()

print("\nArchetype counts (dataset original):")
print(f"  Working:       {int(counts.get('Working', 0))}")
print(f"  Intermediate:  {int(counts.get('Intermediate', 0))}")
print(f"  Salariat:      {int(counts.get('Salariat', 0))}")
print(f"  Total rows:    {len(df_building)}\n")

plt.tight_layout()
plt.show()
