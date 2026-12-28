"""Give the existing population the licence shares of pop_archetypes_citizen.xlsx (independent_type_mu), changing as few people as possible.

    python codes/update_licences.py [--seed 20261229]
'independent_type' is 1 for people who can drive. Nothing else in the population changes.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "codes"))
from subcodes.tools_excel import read_excel

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--seed", type=int, default=20261229); rng = np.random.default_rng(a.parse_args().seed)
    for area in ("Kanaleneiland", "Oog in Al"):
        out = []
        for part in [f"s0{i}" for i in range(1, 11)]:
            P = ROOT / "data" / part / area; f = P / "population/pop_citizen.parquet"; z = pd.read_parquet(f)
            share = read_excel(P / "archetypes/pop_archetypes_citizen.xlsx").set_index("name")["independent_type_mu"]; v = z["independent_type"].to_numpy().copy()
            for arch, p in share.items():
                g = np.flatnonzero(z["archetype"] == arch); n = int(p * len(g)) + int(rng.random() < p * len(g) % 1); now = int(v[g].sum())
                v[rng.permutation(g[v[g] == (now > n)])[:abs(now - n)]] = int(now < n)
            out.append(z.assign(changed=v != z["independent_type"], independent_type=v)); z["independent_type"] = v; z.to_parquet(f, index=False)
        r = pd.concat(out).groupby("archetype").agg(people=("changed", "size"), can_drive=("independent_type", "mean"), changed=("changed", "sum")); r["target"] = share
        print(f"\n{area}\n{r.round(3).to_string()}")
