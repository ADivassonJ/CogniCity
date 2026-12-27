"""
What people (or vehicles) are doing at each hour of an average day.

    python activity_by_hour.py --area Kanaleneiland
    python activity_by_hour.py --area Kanaleneiland --who vehicles
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CITIZENS, MODES, load, options, palette, save


def activity(todo, who):
    if pd.isna(todo) or str(todo).strip() == "":
        return "Home"                           # vehicle that is not used that day
    if who == "vehicles":
        return {"Home_out": "Home (before leaving)", "Home_in": "Home (after returning)"}.get(todo, "Away")
    return {"WoS": "Work or study", "Dutties": "Errands"}.get(todo, "Home")


def hourly_share(df):
    """% of the time of each hour spent in each activity. What is missing up to 100 is travel."""
    agent_days = df.groupby(["agent", "day"]).ngroups
    share = {}
    for name, rows in df.groupby("activity"):
        share[name] = [(np.minimum(rows["out"], h * 60 + 60) - np.maximum(rows["in"], h * 60)).clip(lower=0).sum()
                       / (agent_days * 60) * 100 for h in range(24)]
    return pd.DataFrame(share)


def main():
    args = options(__doc__, who=dict(choices=["citizens", "vehicles"], default="citizens", help="whose activity"))
    for area in args.area:
        df = load(args, area, "schedule_" + args.who[:-1])
        df = df[df["archetype"].isin(CITIZENS if args.who == "citizens" else set(MODES) - {"walk", "UB_diesel"})].copy()
        df["activity"] = [activity(t, args.who) for t in df["todo"]]
        df["in"], df["out"] = df["in"].fillna(0), df["out"].fillna(1440)
        kinds = sorted(df["archetype"].unique())
        colours = palette(area, args.area)

        fig, axes = plt.subplots(len(kinds), 1, figsize=(8, 2.4 * len(kinds)), sharex=True, squeeze=False)
        for ax, kind in zip(axes[:, 0], kinds):
            share = hourly_share(df[df["archetype"] == kind])
            order = sorted(share, key=lambda c: (not c.startswith("Home"), c))
            ax.stackplot(np.arange(24) + 0.5, *(share[c] for c in order), labels=order, colors=colours)
            ax.set(title={**CITIZENS, **MODES}.get(kind, kind), xlim=(0.5, 23.5), ylim=(0, 100), ylabel="% of the time")
            ax.legend(loc="lower left", bbox_to_anchor=(1.01, 0))
        axes[-1, 0].set(xlabel="Hour", xticks=range(1, 24, 2))
        fig.tight_layout()
        save(fig, args, f"activity_by_hour_{args.who}", area)


if __name__ == "__main__":
    main()
