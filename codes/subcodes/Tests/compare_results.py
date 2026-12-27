"""
Change (%) between two simulations of the same area: another year, prices, vehicles...

    python compare_results.py --area Kanaleneiland --results results/before --other results/after
"""
from pathlib import Path

import pandas as pd

from common import CITIZENS, load, options, palette, save

METRICS = {"walk_time": "Walking time", "travel_time": "Vehicle time", "cost": "Cost", "mjkm": "Energy",
           "emissions": "CO2"}


def means(args, area):
    table = load(args, area, "daily_total_stats_inferred_24", sheet_name="citizen_daily_last")
    return table[table["archetype"].isin(CITIZENS)].groupby("archetype")[list(METRICS)].mean()


def main():
    args = options(__doc__, other=dict(type=Path, required=True, help="results to compare with those of --results"))
    for area in args.area:
        before = means(args, area)
        args.results, first = args.other, args.results
        after = means(args, area)
        args.results = first
        change = (after / before.where(before != 0) - 1) * 100
        table = pd.concat({"before": before, "after": after, "change_pct": change}, axis=1)
        file = args.out / f"comparison_{area.replace(' ', '_')}.xlsx"
        table.to_excel(file)
        print(f"\n{area}: change (%)\n{change.round(1)}\n[OK] {file}")

        ax = change.rename(index=CITIZENS, columns=METRICS).plot.bar(
            figsize=(9, 3.6), rot=0, width=0.8, color=[*palette(area, args.area), "black"])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set(xlabel="", ylabel="Change per person and day (%)", title=area)
        ax.grid(axis="x", visible=False)
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
        save(ax.figure, args, "comparison", area)


if __name__ == "__main__":
    main()
