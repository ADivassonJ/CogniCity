"""
Maps of the study area inside its city.

    python study_area_map.py --area Kanaleneiland

Two figures: the buildings used by the model (homes, work, errands...), and the places
where the inhabitants of the district work or study.
"""
import geopandas as gpd
import matplotlib.pyplot as plt

from common import buildings, options, palette, population, save, study_area
from subcodes.tools_spatial import local_crs

LAYERS = {"Workplaces": ["work"], "Errands": ["Dutties"], "Homes": ["Home"]}


def base_map(area):
    """Empty map with the district and, if they are known, its surroundings."""
    crs = local_crs(area.boundary.centroid.y, area.boundary.centroid.x)
    fig, ax = plt.subplots(figsize=(8, 8))
    if area.surroundings is not None:
        gpd.GeoSeries([area.surroundings], crs="EPSG:4326").to_crs(crs).boundary.plot(ax=ax, color="0.6", linewidth=1)
    district = gpd.GeoSeries([area.boundary], crs="EPSG:4326").to_crs(crs).boundary
    district.plot(ax=ax, color="white", linewidth=3.5, zorder=8)
    district.plot(ax=ax, color="black", linewidth=1.8, linestyle="--", zorder=9)
    ax.set_axis_off()
    return fig, ax, crs


def points(table, crs):
    return gpd.GeoSeries(gpd.points_from_xy(table["lon"], table["lat"]), crs="EPSG:4326").to_crs(crs)


def main():
    args = options(__doc__)
    for name in args.area:
        area, colours = study_area(args, name), palette(name, args.area)
        places = buildings(args, name).dropna(subset=["lat", "lon"])

        fig, ax, crs = base_map(area)
        for (label, kinds), colour in zip(LAYERS.items(), ("#cc4125", "#e69138", colours[2])):
            layer = places[places["archetype"].isin(kinds)].drop_duplicates("osm_id")
            points(layer, crs).plot(ax=ax, color=colour, markersize=2, linewidth=0, label=f"{label} ({len(layer):,})",
                                    zorder=3 if label != "Homes" else 2)
        ax.legend(loc="lower left", markerscale=5)
        ax.set_title(area.place)
        save(fig, args, "map_buildings", name)

        # Each person is one dot: the darker the dot, the more people go there
        people = population(args, name, "citizen")["WoS"]
        coords = places.drop_duplicates("osm_id").set_index("osm_id")[["lat", "lon"]]
        known = people[people.isin(coords.index)]
        fig, ax, crs = base_map(area)
        if len(known):
            points(coords.loc[known], crs).plot(ax=ax, color=colours[0], markersize=45, alpha=0.3, linewidth=0)
        ax.set_title(f"Where the inhabitants of {name} work or study\n"
                     f"({100 * (1 - len(known) / len(people)):.0f} % of them, outside the map)")
        save(fig, args, "map_workplaces", name)


if __name__ == "__main__":
    main()
