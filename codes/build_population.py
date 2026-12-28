"""Create the synthetic population of the ten parts of both districts again: households, cars and places of work or study.

    python codes/build_population.py [--seed 20261228]
The ten parts are one population split for speed, so the limit of people per workplace is counted over all of them.
Buildings, networks and archetypes in data/ are not changed. Prints the comparison with the district targets.
"""
import argparse, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "codes"))
from subcodes import Documents_initialisation as D
from subcodes.tools_excel import read_excel
from subcodes.tools_stats import seed_everything

PARTS = [f"s0{i}" for i in range(1, 11)]; PEOPLE = {"Kanaleneiland": 1765, "Oog in Al": 408}
CARS = {"Kanaleneiland": 0.52, "Oog in Al": 0.85}       # cars per household (allecijfers.nl, 2025)


def main(seed):
    for area, people in PEOPLE.items():
        occupancy, F, V = {}, [], []
        for part in PARTS:
            P = ROOT / "data" / part / area; seed_everything(seed, part, area)
            arch = {k: D.load_filter_sort_reset(P / f"archetypes/pop_archetypes_{k}.xlsx") for k in ("citizen", "family", "transport")}
            stats = {k: read_excel(P / f"archetypes/stats_{k}.xlsx") for k in ("synpop", "trans", "class")}
            buildings = pd.read_parquet(P / "population/pop_building.parquet")
            inventory = D.Citizen_inventory_creation(arch["citizen"], people)
            left, citizens, families = D.Citizen_distribution_in_families(arch["family"], inventory, stats["synpop"], arch)
            assert len(citizens) == inventory["population"].sum() and left["population"].sum() == 0
            families = D.social_class_assingment(families, stats["class"])
            families, citizens, cars = D.Utilities_assignment(citizens, families, arch, buildings, stats["trans"], D.SPECIAL_AREAS_COORDS[area], occupancy)
            for k, d in (("distribution", left), ("family", families), ("citizen", citizens), ("transport", cars)):
                d.to_parquet(P / f"population/pop_{k}.parquet", index=False)
            F.append(families); V.append(cars[cars["archetype"].str.startswith("PC_")])
        F, V, target = pd.concat(F), pd.concat(V), arch["family"].set_index("name")["presence"]
        n = F["archetype"].value_counts().reindex(target.index); size = F["members"].map(len).groupby(F["archetype"]).mean()
        print(f"\n{area}: {F['members'].map(len).sum()} people, {len(F)} households (target {target.sum():.0f}), {len(V) / len(F):.3f} cars per household "
              f"(target {CARS[area]}), {(V['archetype'] == 'PC_electric').sum()} electric, most people in a workplace {max(occupancy.values(), default=0)}")
        print(pd.DataFrame({"households": n, "target": target.round(), "members": size.round(2)}).to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--seed", type=int, default=20261228); main(a.parse_args().seed)
