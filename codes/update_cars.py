"""Draw again the private cars of the existing synthetic population. Citizens, households and homes are not changed.

    python codes/update_cars.py [--seed 20261228]
"""
import argparse, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "codes"))
from subcodes import Documents_initialisation as D
from subcodes.tools_excel import read_excel
from subcodes.tools_stats import seed_everything

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--seed", type=int, default=20261228); seed = a.parse_args().seed
    for area in ("Kanaleneiland", "Oog in Al"):
        F, V = [], []
        for part in [f"s0{i}" for i in range(1, 11)]:
            P = ROOT / "data" / part / area; seed_everything(seed, part, area, "cars")
            families = pd.read_parquet(P / "population/pop_family.parquet"); buildings = pd.read_parquet(P / "population/pop_building.parquet")
            stats = read_excel(P / "archetypes/stats_trans.xlsx"); transport = D.load_filter_sort_reset(P / "archetypes/pop_archetypes_transport.xlsx")
            cars, _ = D.generate_private_vehicles(families.copy(), transport, stats, buildings, D.BuildingTypes(buildings), D.SPECIAL_AREAS_COORDS[area])
            cars["ubication"] = cars["family"].map(families.set_index("name")["Home"])      # the homes stay as they were
            cars.to_parquet(P / "population/pop_transport.parquet", index=False)
            F.append(families.assign(part=part)); V.append(cars[cars["archetype"].str.startswith("PC_")].assign(part=part))
        F, V = pd.concat(F), pd.concat(V); mu = stats.set_index(["item_1", "item_2"])["mu"].astype(float)
        t = V.merge(F[["part", "name", "archetype"]].rename(columns={"name": "family", "archetype": "household"}), on=["part", "family"])
        n = F["archetype"].value_counts().sort_index(); k = t["household"].value_counts(); e = t[t["archetype"] == "PC_electric"]["household"].value_counts()
        print(f"\n{area}: {len(F)} households, {len(V)} cars ({len(V) / len(F):.3f} per household), {len(t[t['archetype'] == 'PC_electric'])} electric")
        print(pd.DataFrame({"households": n, "with_car": (k / n).round(3), "target": [mu[i, "PC_petrol"] for i in n.index],
                            "electric_share": (e / k).round(3), "target_e": [mu[i, "PC_electric"] for i in n.index]}).to_string())
