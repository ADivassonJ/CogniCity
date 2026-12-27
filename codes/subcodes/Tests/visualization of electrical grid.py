import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt

from shapely.geometry import Point, Polygon, MultiPoint
from shapely.ops import voronoi_diagram
from comun import population_dir

# --------------------------------------------------------
# 1. Leer datos
# --------------------------------------------------------
path = str(population_dir("Kanaleneiland"))

nodes = pd.read_csv(f"{path}/node_data_Kanaleneiland.csv")     # columnas: lat, lon, i
edges = pd.read_csv(f"{path}/Kanaleneiland_line_data.csv")          # columnas: i, j

# --------------------------------------------------------
# 2. Definir polígono de Kanaleneiland (lat, lon -> lon, lat)
# --------------------------------------------------------
# Kanaleneiland
boundary_latlon = [
    (52.07904398, 5.081736117),
    (52.07624318, 5.08308264),
    (52.06046958, 5.09756737),
    (52.06021839, 5.097758556),
    (52.06008988, 5.11164107),
    (52.06328398, 5.113065093),
    (52.06860149, 5.111588679),
    (52.07642504, 5.109425399),
    (52.07861645, 5.108711591),
    (52.08034774, 5.107271173),
    (52.08592257, 5.097037869),
    (52.08498639, 5.096460351),
    (52.08309467, 5.094751129),
    (52.0803543,  5.087985518),
    (52.07904398, 5.081736117),
]

# Convertir a (lon, lat)
boundary_lonlat = [(lon, lat) for (lat, lon) in boundary_latlon]
boundary_poly = Polygon(boundary_lonlat)

# --------------------------------------------------------
# 3. Crear Voronoi (recortado al polígono)
# --------------------------------------------------------
points_geom = [Point(row["lon"], row["lat"]) for _, row in nodes.iterrows()]
multi_points = MultiPoint(points_geom)

voronoi_multi = voronoi_diagram(multi_points, envelope=boundary_poly, edges=False)

# --------------------------------------------------------
# 4. Dibujar
# --------------------------------------------------------
plt.figure(figsize=(8, 8))

# 4.1 Dibujar bordes del Voronoi (sin relleno, gris claro, discontinuo)
for poly in voronoi_multi.geoms:
    clipped = poly.intersection(boundary_poly)
    if not clipped.is_empty:
        x, y = clipped.exterior.xy
        plt.plot(x, y, linestyle="--", color="#B4B4B4", linewidth=1.2, dashes=(4, 7))

# 4.2 Dibujar el perímetro de Kanaleneiland
bx, by = boundary_poly.exterior.xy
plt.plot(bx, by, color="#000000", linewidth=1.2)

# 4.3 Dibujar líneas eléctricas en gris oscuro
node_dict = {row["i"]: (row["lon"], row["lat"]) for _, row in nodes.iterrows()}
for _, row in edges.iterrows():
    n1, n2 = row["i"], row["j"]
    if n1 in node_dict and n2 in node_dict:
        x1, y1 = node_dict[n1]
        x2, y2 = node_dict[n2]
        plt.plot([x1, x2], [y1, y2], color="#9e9e9e", linewidth=1.0)

# 4.4 Dibujar nodos en negro
plt.scatter(nodes["lon"], nodes["lat"], s=25, color="#000000")

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.grid(False)

plt.tight_layout()
plt.show()