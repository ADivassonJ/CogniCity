"""
Maps of the energy used by the electric cars, in cells of 100 x 100 m.

    python energy_map.py --area "Oog in Al" Kanaleneiland

The energy of each car goes to the building where it is parked at the end of the day.
Two figures per area: a flat map, and a 3D one whose height is the energy and whose
colour is the number of dwellings.
"""
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from common import buildings, cell_of_buildings, grid_cells, load, options, palette, population, save, study_area
from subcodes.tools_spatial import local_crs

SUBDIVISION = 3                   # of each cell in the 3D map, to smooth it
SMOOTHING = 1.3
BACKGROUND = "#f7f7f5"


def energy_by_building(args, area):
    """kWh per day of the electric cars, by the building where they spend the night."""
    slots = load(args, area, "schedule_vehicle_quantified_24")
    slots = slots[slots["archetype"] == "PC_electric"].sort_values("time_slot")
    last = slots.groupby(["agent", "day"]).tail(1)       # the energy accumulates through the day
    return last.groupby("osm_id")["mjkm"].sum() / 3.6 / slots["day"].nunique()


def cells_of(args, area, boundary):
    pop_building = buildings(args, area)
    grid = grid_cells(boundary)
    cell = cell_of_buildings(pop_building, grid)
    energy = energy_by_building(args, area)
    dwellings = population(args, area, "family")["Home"].value_counts()
    for column, values in (("kwh_per_day", energy), ("dwellings", dwellings)):
        grid[column] = grid["cell_id"].map(values.groupby(values.index.map(cell)).sum()).fillna(0)
    print(f"\n{area}: {energy.sum():.0f} kWh/day, of which {grid['kwh_per_day'].sum():.0f} are parked inside the district")
    file = args.out / f"energy_cells_{area.replace(' ', '_')}.csv"
    pd.DataFrame(grid.drop(columns="geometry")).to_csv(file, index=False)
    print(f"[OK] {file}")

    homes = pop_building[pop_building["osm_id"].isin(energy.index)].drop_duplicates("osm_id")
    return grid, gpd.GeoSeries(gpd.points_from_xy(homes["lon"], homes["lat"]), crs="EPSG:4326")


def flat_map(args, area, grid, points, boundary, colour):
    cmap = mpl.colors.LinearSegmentedColormap.from_list("energy", [BACKGROUND, colour])
    top = max(grid["kwh_per_day"].max(), 1e-9)
    fig, ax = plt.subplots(figsize=(8, 8))
    crs = local_crs(boundary.centroid.y, boundary.centroid.x)
    district = gpd.GeoSeries([boundary], crs="EPSG:4326").to_crs(crs)
    cells = grid.to_crs(crs)
    cells["geometry"] = cells.intersection(district.iloc[0])
    cells.plot(ax=ax, column="kwh_per_day", cmap=cmap, vmin=0, vmax=top, edgecolor="#bfbfbf", linewidth=0.4)
    points = points.to_crs(crs)
    points[points.within(district.iloc[0])].plot(ax=ax, color="#2b2b2b", markersize=8, alpha=0.35, zorder=3)
    district.boundary.plot(ax=ax, color="black", linewidth=1.4, zorder=4)
    bar = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(0, top), cmap), ax=ax, fraction=0.046, pad=0.04)
    bar.set_label("Charging energy per cell (kWh/day)")
    ax.set_axis_off()
    save(fig, args, "energy_map", area)


def smooth(values, valid):
    weight = gaussian_filter(valid.astype(float), SMOOTHING)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(valid, gaussian_filter(np.where(valid, values, 0), SMOOTHING) / weight, np.nan)


def map_3d(args, area, grid, colour):
    shape = grid["iy"].max() + 1, grid["ix"].max() + 1
    block = np.ones((SUBDIVISION, SUBDIVISION))
    surfaces = []
    for column in ("kwh_per_day", "dwellings"):
        table = np.full(shape, np.nan)
        table[grid["iy"], grid["ix"]] = grid[column]
        fine = np.kron(table, block)
        surfaces.append(smooth(fine, np.isfinite(fine)))
    height, homes = surfaces
    x, y = (np.arange(n * SUBDIVISION) * 100 / SUBDIVISION for n in shape[::-1])
    cmap = mpl.colors.LinearSegmentedColormap.from_list("dwellings", [BACKGROUND, colour])
    norm = mpl.colors.Normalize(0, max(grid["dwellings"].max(), 1))
    faces = (homes[:-1, :-1] + homes[1:, :-1] + homes[:-1, 1:] + homes[1:, 1:]) / 4
    colours = cmap(norm(faces))
    colours[np.isnan(faces)] = 0

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(*np.meshgrid(x, y), np.ma.masked_invalid(height), facecolors=colours, rstride=1, cstride=1,
                    linewidth=0, shade=False)
    ax.set(xlabel="East (m)", ylabel="North (m)", zlabel="Charging energy (kWh/day)",
           zlim=(0, max(grid["kwh_per_day"].max(), 1e-9)))
    ax.set_box_aspect((shape[1], shape[0], 0.25 * max(shape)))
    ax.view_init(elev=35, azim=-60)
    fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), ax=ax, shrink=0.6, pad=0.12, label="Dwellings per cell")
    save(fig, args, "energy_map_3d", area)


def main():
    args = options(__doc__)
    for area in args.area:
        boundary, colour = study_area(args, area).boundary, palette(area, args.area)[0]
        grid, points = cells_of(args, area, boundary)
        flat_map(args, area, grid, points, boundary, colour)
        map_3d(args, area, grid, colour)


if __name__ == "__main__":
    main()
