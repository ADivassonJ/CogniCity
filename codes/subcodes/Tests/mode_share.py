"""
Transport mode of the first trip of the day, by type of citizen.

    python mode_share.py --area Kanaleneiland "Oog in Al"
"""
import matplotlib.pyplot as plt
import pandas as pd

from common import CITIZENS, MODES, load, mode_colours, options, save


def mode_table(args, area):
    """% of each mode by type of citizen, over all the people and days."""
    vehicles = load(args, area, "schedule_vehicle").dropna(subset=["user", "in"])
    first = vehicles.loc[vehicles.groupby(["user", "day"])["in"].idxmin()]
    citizens = load(args, area, "schedule_citizen", usecols=["agent", "archetype"]).drop_duplicates("agent")
    kind = first["user"].map(citizens.set_index("agent")["archetype"])
    return pd.crosstab(kind, first["archetype"], normalize="index") * 100


def main():
    args = options(__doc__)
    fig, axes = plt.subplots(1, len(args.area), figsize=(7 * len(args.area), 3.2), sharey=True, squeeze=False)
    for ax, area in zip(axes[0], args.area):
        table = mode_table(args, area)
        table.to_csv(args.out / f"mode_share_{area.replace(' ', '_')}.csv")
        print(f"\n{area} (%)\n{table.round(1)}")
        colours, bottom = mode_colours(area, args.area), 0
        for mode in [m for m in MODES if m in table] + [m for m in table if m not in MODES]:
            ax.bar([CITIZENS.get(k, k) for k in table.index], table[mode], bottom=bottom,
                   color=colours.get(mode, "grey"), label=MODES.get(mode, mode))
            bottom = bottom + table[mode]
        ax.set(title=area, ylim=(0, 100))
        ax.grid(axis="x", visible=False)
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    axes[0, 0].set_ylabel("Share of first trips (%)")
    fig.tight_layout()
    save(fig, args, "mode_share")


if __name__ == "__main__":
    main()
