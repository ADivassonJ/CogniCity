"""
Repeat the simulation with different seeds, to measure how much the results vary by chance.

    python replications.py --area Kanaleneiland --n 20

The population is the same in all of them. If it is interrupted, the next run continues
where it stopped.
"""
import pandas as pd

from common import DAYS, RESULTS, options, read_table


def travel_time(schedule):
    """Minutes travelled by each person and day: the gaps between their activities."""
    d = schedule.dropna(subset=["in", "out"]).sort_values(["agent", "day", "in", "out"])
    gap = (d.groupby(["agent", "day"])["in"].shift(-1) - d["out"]).clip(lower=0)
    return d.assign(minutes=gap).groupby(["agent", "day"]).agg(
        archetype=("archetype", "first"), minutes=("minutes", "sum")).reset_index()


def main():
    from CogniCity import CogniCity

    args = options(__doc__, scenario=dict(help="folder of the population inside data/"),
                   n=dict(type=int, default=20, help="number of replications (default: 20)"),
                   days=dict(nargs="+", choices=DAYS, default=DAYS, help="days to simulate (default: all)"))
    for area in args.area:
        rows = []
        for seed in range(1, args.n + 1):
            folder = RESULTS / "replications" / area / f"seed_{seed:03d}"
            CogniCity(0, area, scenario=args.scenario, days=args.days, seed=seed, results_folder=folder)
            schedule = read_table(folder / f"{area}_schedule_citizen.xlsx")
            per_person_day = schedule.groupby("archetype")[["cost", "emissions", "mjkm"]].sum().div(
                schedule.drop_duplicates(["agent", "day"]).groupby("archetype").size(), axis=0)
            per_person_day["travel_minutes"] = travel_time(schedule).groupby("archetype")["minutes"].mean()
            rows.append(per_person_day.assign(seed=seed))
        table = pd.concat(rows).reset_index()
        spread = table.drop(columns="seed").groupby("archetype").agg(["mean", "std", "min", "max"])
        print(f"\n{area}: means per person and day over {args.n} replications\n{spread['travel_minutes'].round(2)}")
        file = args.out / f"replications_{area.replace(' ', '_')}.xlsx"
        with pd.ExcelWriter(file) as book:
            spread.to_excel(book, sheet_name="summary")
            table.to_excel(book, sheet_name="replications", index=False)
        print(f"[OK] {file}")


if __name__ == "__main__":
    main()
