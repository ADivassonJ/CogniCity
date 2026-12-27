"""
Optional: map of the nodes of an electrical grid and of the area that each one supplies.

    python electrical_grid_map.py --area "Oog in Al" --nodes data/s01/"Oog in Al"/maps/electric_system.xlsx

The model does not need the grid. If electric_system.xlsx is in the maps folder of the
area when its buildings are downloaded, each building gets the name of its nearest node.
The file has the name of the node in the first column, and the columns 'lat' and 'long'.
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from shapely.ops import unary_union, voronoi_diagram

from common import buildings, data_folder, options, palette, save, study_area
from subcodes.tools_spatial import local_crs


def supply_areas(nodes, district):
    """Voronoi cells of the nodes, clipped to the district: the points closest to each node."""
    cells = voronoi_diagram(unary_union(nodes.tolist()), envelope=district)
    return gpd.GeoSeries(list(cells.geoms), crs=nodes.crs).intersection(district)


def main():
    args = options(__doc__, nodes=dict(type=Path, help="Excel file with the nodes (default: that of the maps folder)"))
    for name in args.area:
        file = args.nodes or data_folder(args, name) / "maps" / "electric_system.xlsx"
        if not file.is_file():
            sys.exit(f"[ERROR] There is no grid file for {name} ({file}).")
        table = pd.read_excel(file)
        boundary, colours = study_area(args, name).boundary, palette(name, args.area)
        crs = local_crs(boundary.centroid.y, boundary.centroid.x)
        district = gpd.GeoSeries([boundary], crs="EPSG:4326").to_crs(crs).iloc[0]
        nodes = gpd.GeoSeries(gpd.points_from_xy(table["long"], table["lat"]), crs="EPSG:4326").to_crs(crs)
        if not nodes.within(district).any():
            sys.exit(f"[ERROR] No node of {file.name} is in {name}: the file seems to belong to another area.")

        places = buildings(args, name).dropna(subset=["lat", "lon"]).drop_duplicates("osm_id")
        homes = gpd.GeoSeries(gpd.points_from_xy(places["lon"], places["lat"]), crs="EPSG:4326").to_crs(crs)

        fig, ax = plt.subplots(figsize=(8, 8))
        supply_areas(nodes, district).plot(ax=ax, color=colours[3], edgecolor=colours[1], linewidth=0.8)
        homes[homes.within(district)].plot(ax=ax, color="0.5", markersize=2, label="Buildings")
        nodes.plot(ax=ax, color="black", markersize=25, label="Nodes")
        gpd.GeoSeries([district], crs=crs).boundary.plot(ax=ax, color="black", linewidth=1.5)
        x0, y0, x1, y1 = district.bounds
        ax.set(xlim=(x0 - 100, x1 + 100), ylim=(y0 - 100, y1 + 100))
        ax.set_axis_off()
        ax.legend()
        save(fig, args, "electrical_grid", name)


if __name__ == "__main__":
    main()
