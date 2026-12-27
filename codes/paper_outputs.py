"""Regenerate the figures and charging results of the paper with the analysis scripts of subcodes/Tests.

The scripts are executed as they are; only their hard-coded paths are redirected.
    python paper_outputs.py --results paper_v2 --out results/paper_v2_outputs [--only charging maps violins validation]
The JRC census raster is not in the repository: a raster with the same 100 m EPSG:3035 cells is written instead.
"""
import argparse, os, sys, tempfile
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "codes" / "subcodes" / "Tests"
USER = r"C:/Users/asier.divasson/Documents/GitHub/CogniCity"
ap = argparse.ArgumentParser()
ap.add_argument("--results", default="paper_v2"); ap.add_argument("--out", default="results/paper_v2_outputs")
ap.add_argument("--only", nargs="*", default=["charging", "maps", "violins", "validation"])
A = ap.parse_args()
OUT = (ROOT / A.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)
stage = Path(tempfile.mkdtemp()); (stage / "results").mkdir()
os.symlink(ROOT / "data", stage / "data")
for p in (ROOT / "results" / A.results).glob("s0*"): os.symlink(p, stage / "results" / p.name)
os.symlink(OUT, stage / "results" / "figures_academic")
os.symlink(OUT, stage / "results" / "validation_outputs")


def raster():
    import rasterio
    from rasterio.transform import from_origin
    f = stage / "grid.tif"; x0, y1, n = 3_990_000, 3_240_000, 400  # covers Utrecht
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, 3035, always_xy=True).transform(5.09, 52.08)
    x0, y1 = int(x // 100 - n // 2) * 100, int(y // 100 + n // 2) * 100
    with rasterio.open(f, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:3035",
                       transform=from_origin(x0, y1, 100, 100), nodata=-9999) as d: d.write(np.ones((1, n, n), "float32"))
    return f


def script(name, *rep, main=True):
    s = (TESTS / name).read_text(encoding="utf-8")
    for a, b in rep:
        assert a in s, (name, a); s = s.replace(a, b)
    matplotlib.rcdefaults(); matplotlib.use("Agg")  # each script sets its own style
    print("==", name, flush=True)
    exec(compile(s, name, "exec"), {"__name__": "__main__" if main else "module", "__file__": str(TESTS / name)})


plt.show = lambda *a, **k: None
S = str(stage)
if "charging" in A.only:
    tif = raster(); L = r'''r"C:\Users\asier.divasson\Documents\GitHub\SUMODO\planet_data\JRC-ESTAT_Census_Population_2021_100m.tif"'''
    script("no rules charging optimization_v3.py", (f'r"{USER}"', f'"{S}"'), (L, f'"{tif}"'),
           ('df = df[df["archetype"] == archetype_folder].copy()',  # cars that stay at home all day have no trip rows
            'df = df[(df["archetype"] == archetype_folder) & df["todo"].isin(["Home_out", "WoS", "Dutties", "Home_in", "Home"])].copy()'),
           ('/ "charging_optimization"', ''))
if "maps" in A.only:
    tif = raster(); L = r'''r"C:\Users\asier.divasson\Documents\GitHub\SUMODO\planet_data\JRC-ESTAT_Census_Population_2021_100m.tif"'''
    script("paper imagen mapa consumos grid.py", (f'r"{USER}"', f'"{S}"'), (L, f'"{tif}"'),
           ("fig.savefig(out_path)", "fig.savefig(out_path); fig.savefig(str(out_path)[:-3] + 'pdf')"))
if "violins" in A.only:
    for f in ("citizens_behaviour_graphs_micro.py", "families_behaviour_graphs_micro.py"):
        script(f, (r'r"C:\Users\asier.divasson\Documents\GitHub\CogniCity\results"', f'"{S}/results"'),
               ('"C:/Users/asier.divasson/Downloads/responses/"', f'"{OUT}/"'))
if "validation" in A.only:
    script("validation_v2.py", (f'r"{USER}"', f'"{S}"'))
