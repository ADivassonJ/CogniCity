"""
Repite la simulación N veces, cada una con su semilla, para medir cuánto varían
los resultados por azar. "Validation with seeds.py" lee lo que se genera aquí.

Cada réplica va a su propia carpeta y no toca el resto de resultados:
    results/replicates/<barrio>/iter_XXXX/micro/   horarios
    results/replicates/<barrio>/iter_XXXX/agg/     tiempo de viaje por arquetipo
    results/replicates/<barrio>/test_results.xlsx  resumen de todas

Si se interrumpe, al relanzarlo continúa por donde iba.
"""
import pandas as pd
from comun import PARTS, RESULTS

from CogniCity import CogniCity

N_REPETICIONES = 100
STUDY_AREA = "Kanaleneiland"
SCENARIO = PARTS[0]             # de dónde se lee la población
DAYS = ('Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su')

ROOT = RESULTS / "replicates" / STUDY_AREA


def travel_time_summary(schedule):
    """Media y desviación del tiempo de viaje por persona y día: 1440 - minutos en algún sitio."""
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
        print(f"Réplica {i}: ya existe.")
        return pd.read_csv(summary_file)

    print(f"\n=== RÉPLICA {i} ===")
    # population no se usa: la población del escenario ya existe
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
    print(f"\nResumen de {n_reps} réplicas en {out}")


if __name__ == "__main__":
    main()
