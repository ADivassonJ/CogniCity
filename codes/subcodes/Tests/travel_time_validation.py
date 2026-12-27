"""
Compare the daily travel time of each type of citizen with a travel survey.

    python travel_time_validation.py --area Kanaleneiland "Oog in Al"
    python travel_time_validation.py --area Kanaleneiland --survey my_survey.csv

The survey file has one row per type of citizen, with the columns archetype, mean, low
and high (minutes per person and day, and its 95 % confidence interval). The default one
is the Dutch survey OdiN: use one of your own for other countries.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import load, options

SURVEY = Path(__file__).with_name("survey_travel_time_netherlands.csv")
N_BOOT = 2000
SEED = 42


def travel_time(schedule):
    """Minutes travelled by each person and day: the gaps between their activities."""
    d = schedule.dropna(subset=["in", "out"]).sort_values(["agent", "day", "in", "out"])
    gap = (d.groupby(["agent", "day"])["in"].shift(-1) - d["out"]).clip(lower=0)
    return d.assign(minutes=gap).groupby(["agent", "day"]).agg(
        archetype=("archetype", "first"), minutes=("minutes", "sum")).reset_index()


def mean_with_ci(agents, minutes, rng):
    """Mean and 95 % interval. The days of a person are alike, so whole persons are resampled."""
    by_agent = pd.DataFrame({"a": agents, "m": minutes}).groupby("a")["m"].agg(["sum", "count"]).to_numpy()
    samples = by_agent[rng.integers(0, len(by_agent), (N_BOOT, len(by_agent)))].sum(axis=1)
    return minutes.mean(), *np.quantile(samples[:, 0] / samples[:, 1], [0.025, 0.975])


def compare(times, survey, rng):
    rows = {}
    for kind, observed in survey.iterrows():
        group = times[times["archetype"] == kind]
        if group.empty:
            continue
        mean, low, high = mean_with_ci(group["agent"], group["minutes"], rng)
        rows[kind] = {"model": mean, "model_low": low, "model_high": high, "survey": observed["mean"],
                      "survey_low": observed["low"], "survey_high": observed["high"],
                      "error_pct": (mean / observed["mean"] - 1) * 100,
                      "median": group["minutes"].median(), "sd": group["minutes"].std(),
                      "people": group["agent"].nunique(), "person_days": len(group)}
    return pd.DataFrame(rows).T


def main():
    args = options(__doc__, survey=dict(type=Path, default=SURVEY, help="CSV file with the survey"))
    survey = pd.read_csv(args.survey, comment="#").set_index("archetype")
    rng = np.random.default_rng(SEED)
    file = args.out / "travel_time_validation.xlsx"
    with pd.ExcelWriter(file) as book:
        for area in args.area:
            table = compare(travel_time(load(args, area, "schedule_citizen")), survey, rng)
            print(f"\n{area} (minutes per person and day)\n{table.round(1).to_string()}")
            print(f"Mean absolute error: {table['error_pct'].abs().mean():.1f} %")
            table.to_excel(book, sheet_name=area[:31])
    print(f"[OK] {file}")


if __name__ == "__main__":
    main()
