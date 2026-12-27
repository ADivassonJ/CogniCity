"""
Interactive map (HTML) that shows where the people are at each hour of one day.

    python hourly_map.py --area Kanaleneiland --day We

It needs the package folium (pip install folium).
"""
import folium
import pandas as pd
from folium.plugins import TimestampedGeoJson

from common import DAYS, buildings, load, options, palette, study_area

MAX_PEOPLE = 3000                 # with more, the browser gets slow


def main():
    args = options(__doc__, day=dict(choices=DAYS, default="We", help="day to show (default: We)"))
    for area in args.area:
        stays = load(args, area, "schedule_citizen")
        stays = stays[stays["day"] == args.day]
        people = stays["agent"].drop_duplicates()
        if len(people) > MAX_PEOPLE:
            print(f"[NOTE] {area}: showing {MAX_PEOPLE} of {len(people)} people.")
            stays = stays[stays["agent"].isin(people.sample(MAX_PEOPLE, random_state=0))]
        coords = buildings(args, area).dropna(subset=["lat", "lon"]).drop_duplicates("osm_id").set_index("osm_id")
        stays = stays.join(coords[["lat", "lon"]], on="osm_id").dropna(subset=["lat", "lon", "in", "out"])

        colour = palette(area, args.area)[0]
        style = {"color": colour, "fillColor": colour, "opacity": 0.5, "fillOpacity": 0.5, "radius": 3}
        midnight = pd.Timestamp("2025-01-01")
        features = []
        for hour in range(24):
            now = stays[(stays["in"] < hour * 60 + 60) & (stays["out"] > hour * 60)]
            time = (midnight + pd.Timedelta(hours=hour)).isoformat()
            features += [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                          "properties": {"time": time, "icon": "circle", "iconstyle": style}}
                         for lat, lon in zip(now["lat"], now["lon"])]

        district = study_area(args, area).boundary
        web_map = folium.Map([district.centroid.y, district.centroid.x], zoom_start=13, tiles="Esri.WorldGrayCanvas")
        folium.GeoJson(district.__geo_interface__, style_function=lambda _: {"color": "black", "fill": False}).add_to(web_map)
        TimestampedGeoJson({"type": "FeatureCollection", "features": features}, period="PT1H", duration="PT0H",
                           auto_play=False, loop=False, date_options="HH:mm").add_to(web_map)
        file = args.out / f"hourly_map_{area.replace(' ', '_')}_{args.day}.html"
        web_map.save(file)
        print(f"[OK] {file}")


if __name__ == "__main__":
    main()
