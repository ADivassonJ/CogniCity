"""
Repeat the simulation N times, each one with its own seed, to measure how much
the results vary by chance. "Validation with seeds.py" reads what is created here.

Each replication goes to its own folder and does not touch the other results:
    results/replicates/<district>/iter_XXXX/micro/   schedules
    results/replicates/<district>/iter_XXXX/agg/     travel time per archetype
    results/replicates/<district>/test_results.xlsx  summary of all

If it is interrupted, the next run continues where it stopped.
"""
import pandas as pd
from comun import PARTS, RESULTS

from CogniCity import CogniCity

N_REPETICIONES = 100
STUDY_AREA = "Kanaleneiland"
SCENARIO = PARTS[0]             # where the population is read from
DAYS = ('Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su')

ROOT = RESULTS / "replicates" / STUDY_AREA


def travel_time_summary(schedule):
    """Mean and standard deviation of the travel time per person and day: 1440 - minutes spent at places."""
    stay = (schedule["out"] - schedule["in"]).groupby([schedule["agent"], schedule["day"]]).sum()
    travel = (1440 - stay).rename("travel").reset_index()
    travel["archetype"] = travel["agent"].map(schedule.groupby("agent")["archetype"].first())

    by_archetype = travel.groupby("archetype")["travel"].agg(["mean", "std"])
    by_archetype.loc["GLOBAL"] = travel["travel"].agg(["mean", "std"])
    return (by_archetype.rename(columns={"mean": "mean_spended_tot", "std": "std_spended_tot"})
            .rename_axis("archetype").reset_index())


def run_iteration(i):
    folder = ROOT / f"iter_{i:04d}"
    summary_file = folder / "agg" / f"agg_archetype_iter_{i:04d}.csv"
    if summary_file.exists():
        print(f"Replication {i}: already exists.")
        return pd.read_csv(summary_file)

    print(f"\n=== REPLICATION {i} ===")
    # population is not used: the population of the scenario already exists
    CogniCity(0, STUDY_AREA, False, SCENARIO, DAYS, seed=i, results_folder=folder / "micro")
    schedule = pd.read_excel(folder / "micro" / f"{STUDY_AREA}_schedule_citizen.xlsx")
    summary = travel_time_summary(schedule).assign(iteration=i)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_file, index=False)
    return summary


def main(n_reps=N_REPETICIONES):
    summaries = [run_iteration(i) for i in range(1, n_reps + 1)]
    out = ROOT / "test_results.xlsx"
    pd.concat(summaries, ignore_index=True).to_excel(out, index=False)
    print(f"\nSummary of {n_reps} replications in {out}")


if __name__ == "__main__":
    main()
