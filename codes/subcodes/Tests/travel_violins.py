"""
Distribution of the daily time, cost and emissions of each person, by type of citizen
or of family.

    python travel_violins.py --area Kanaleneiland "Oog in Al"
    python travel_violins.py --area Kanaleneiland --group families
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CITIZENS, FAMILIES, load, options, palette, save

METRICS = {"walk_time": "Walking time (min/day)", "travel_time": "Vehicle time (min/day)",
           "total_time": "Total travel time (min/day)", "cost": "Cost (EUR/day)", "emissions": "CO2 emissions (g/day)"}
WIDTH = 0.8                   # room for all the areas of one group


def violins(ax, values, position, width, colour):
    values = values[np.isfinite(values)]
    if len(values) and np.ptp(values) == 0:     # all the values are equal: there is no distribution
        ax.hlines(values[0], position - width / 3, position + width / 3, color=colour)
    elif len(values):
        parts = ax.violinplot(values, positions=[position], widths=width, showmedians=True)
        for body in parts["bodies"]:
            body.set(facecolor=colour, edgecolor=colour, alpha=0.65)
        for key in ("cmedians", "cbars", "cmins", "cmaxes"):
            parts[key].set(color=colour, linewidth=1)


def main():
    args = options(__doc__, group=dict(choices=["citizens", "families"], default="citizens", help="how to group people"))
    column, labels = ("archetype", CITIZENS) if args.group == "citizens" else ("family_archetype", FAMILIES)

    tables = {}
    for area in args.area:
        table = load(args, area, "daily_total_stats_inferred_24", sheet_name="citizen_daily_last")
        table["total_time"] = table["walk_time"] + table["travel_time"]
        tables[area] = table[table[column].isin(labels)]

    summary = pd.concat({a: t.groupby(column)[list(METRICS)].describe(percentiles=[.05, .25, .5, .75, .95])
                         for a, t in tables.items()}, names=["area"])
    file = args.out / f"travel_statistics_{args.group}.xlsx"
    summary.stack(level=0, future_stack=True).to_excel(file)
    print(f"[OK] {file}")

    step = WIDTH / len(args.area)
    for metric, title in METRICS.items():
        fig, ax = plt.subplots(figsize=(14.5, 4.7))
        for i, (area, table) in enumerate(tables.items()):
            colour = palette(area, args.area)[0]
            for j, kind in enumerate(labels):
                violins(ax, table.loc[table[column] == kind, metric].to_numpy(float),
                        j + (i - (len(tables) - 1) / 2) * step, step * 0.85, colour)
            ax.plot([], [], color=colour, linewidth=6, alpha=0.65, label=area)
        ax.set(ylabel=title, xticks=range(len(labels)), xticklabels=labels.values(), ylim=(0, None))
        ax.grid(axis="x", visible=False)
        ax.legend()
        save(fig, args, f"violin_{args.group}_{metric}")


if __name__ == "__main__":
    main()
