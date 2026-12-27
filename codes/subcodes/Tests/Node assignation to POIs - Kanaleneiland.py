from comun import boundary_latlon as boundary_latlon_of, population_dir
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt

from shapely.geometry import Point, Polygon, MultiPoint
from shapely.ops import voronoi_diagram

# --------------------------------------------------------
# 1. Read the data
# --------------------------------------------------------
path = str(population_dir("Kanaleneiland"))

nodes = pd.read_csv(f"{path}/node_data_Kanaleneiland.csv")     # columns: lat, lon, i
edges = pd.read_csv(f"{path}/Kanaleneiland_line_data.csv")          # columns: i, j

# --------------------------------------------------------
# 2. Define the district polygon (lat, lon -> lon, lat)
# --------------------------------------------------------
boundary_latlon = boundary_latlon_of("Kanaleneiland")

# Convert to (lon, lat)
boundary_lonlat = [(lon, lat) for (lat, lon) in boundary_latlon]
boundary_poly = Polygon(boundary_lonlat)

# --------------------------------------------------------
# 3. Create the Voronoi cells (clipped to the polygon)
# --------------------------------------------------------
points_geom = [Point(row["lon"], row["lat"]) for _, row in nodes.iterrows()]
multi_points = MultiPoint(points_geom)

voronoi_multi = voronoi_diagram(multi_points, envelope=boundary_poly, edges=False)

buildings = pd.read_parquet(f"{path}/pop_building.parquet")     # columns: lat, lon, node, ...

# 3) KDTree with the nodes
node_coords = np.column_stack([nodes["lon"].values, nodes["lat"].values])
tree = cKDTree(node_coords)

# 4) Building coordinates
building_coords = np.column_stack([buildings["lon"].values, buildings["lat"].values])

# 5) Find the nearest node
dist, idx = tree.query(building_coords, k=1)

# 6) Create the column with the node assigned by distance
nearest_nodes = nodes.iloc[idx]["i"].values

# 7) Check whether each building is inside the boundary
inside = [
    boundary_poly.contains(Point(lon, lat))
    for lon, lat in building_coords
]

# 8) Assign the node if it is inside, 'unknown' if it is outside
buildings["node"] = [
    nearest_nodes[i] if inside[i] else "unknown"
    for i in range(len(buildings))
]

# 9) Save the result
output_path = f"{path}/pop_building_with_nodes.parquet"
buildings.to_parquet(output_path, index=False)

# Count the occurrences of each node
counts = buildings["node"].value_counts()

print("File saved to:", output_path)