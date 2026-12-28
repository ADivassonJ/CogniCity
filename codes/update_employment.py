"""Apply the employment data of system/employment.csv (CBS 86089NED, 2023) to the archetypes and to the existing population.

    python codes/update_employment.py [--seed 20261228]
'homestay' is the probability of having no workplace outside the home (1 - share employed). It is drawn once per person and does
not apply to those who study (WoS_fixed = 1), who attend their school or university. Only the people whose situation changes get
a new place; the rest of the population, the households, homes and cars are not changed.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from haversine import Unit, haversine

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "codes"))
from subcodes.Documents_initialisation import BuildingTypes
from subcodes.tools_excel import read_excel, write_excel
from subcodes.tools_spatial import ROUTE_FACTOR, PoiSet, pick_in_ring
from subcodes.tools_stats import seed_everything, to_log_scale


def place(c, pois, types, coords, arch):
    """Place of work or study of one citizen, as in assign_workplaces."""
    ring = to_log_scale(float(arch.at[c["archetype"], "dist_wos_mu"]) / ROUTE_FACTOR, float(arch.at[c["archetype"], "dist_wos_sigma"]) / ROUTE_FACTOR)
    wos = pick_in_ring(pois, *coords[c["Home"]], c["dist_wos"], *ring)
    if wos is None: return f"virtual_WoS_{c['name']}", "unknown", c["dist_wos"]
    return wos, types[wos], haversine(coords[c["Home"]], coords[wos], unit=Unit.METERS) * ROUTE_FACTOR


def main(seed):
    E = pd.read_csv(ROOT / "system/employment.csv").set_index(["district", "archetype"])["not_working_outside"]
    for area in ("Kanaleneiland", "Oog in Al"):
        target = E[area]
        for f in sorted((ROOT / "data").glob(f"*/{area}/archetypes/pop_archetypes_citizen.xlsx")):
            t = read_excel(f); t["homestay_mu"] = [target.get(n, m) for n, m in zip(t["name"], t["homestay_mu"])]; write_excel(t, f)
        out = []
        for part in [f"s0{i}" for i in range(1, 11)]:
            P = ROOT / "data" / part / area; seed_everything(seed, part, area, "employment"); rng = np.random.default_rng(np.random.randint(2**31))
            z = pd.read_parquet(P / "population/pop_citizen.parquet"); b = pd.read_parquet(P / "population/pop_building.parquet")
            arch = read_excel(P / "archetypes/pop_archetypes_citizen.xlsx").drop_duplicates("name").set_index("name")
            types, u = BuildingTypes(b), b.drop_duplicates("osm_id"); coords = dict(zip(u["osm_id"], zip(u["lat"].tolist(), u["lon"].tolist())))
            pois = {k: PoiSet(b[b["archetype"] == k]) for k in ("Salariat", "Intermediate", "Working", "study")}
            home, study = (z["WoS_subgroup"] == "Home").to_numpy(), (z["WoS_fixed"] == 1).to_numpy(); new = home.copy(); new[study] = False
            for a, p in target.items():
                g = np.flatnonzero((z["archetype"] == a) & ~study); n = int(p * len(g)) + int(rng.random() < p * len(g) % 1); now = home[g].sum()
                pick = rng.permutation(g[home[g]] if now > n else g[~home[g]])[:abs(now - n)]; new[pick] = now < n
            school = {(f, a): (w, t, d) for f, a, w, t, d, s, h in zip(z["family"], z["archetype"], z["WoS"], z["WoS_subgroup"], z["dist_wos_real"], study, home) if s and not h}
            for i in np.flatnonzero(new != home):
                c = z.loc[i]
                if new[i]: r = (c["Home"], "Home", 0.0)
                elif study[i]:
                    k = (c["family"], c["archetype"]); r = school.get(k) or place(c, pois["study"], types, coords, arch); school.setdefault(k, r)
                else: r = place(c, pois[c["s_class"]], types, coords, arch)
                z.loc[i, ["WoS", "WoS_subgroup", "dist_wos_real"]] = r
            z["homestay"] = new.astype(float); z.to_parquet(P / "population/pop_citizen.parquet", index=False)
            out.append(z.assign(changed=new != home))
        z = pd.concat(out); z["home"] = z["WoS_subgroup"] == "Home"; z["study"] = z["WoS_fixed"] == 1
        r = z.groupby(["archetype", "study"]).agg(people=("home", "size"), no_place=("home", "mean"), changed=("changed", "sum")).reset_index()
        r["target"] = [0 if s else target.get(a, 0) for a, s in zip(r["archetype"], r["study"])]; print(f"\n{area}"); print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--seed", type=int, default=20261228); main(a.parse_args().seed)
