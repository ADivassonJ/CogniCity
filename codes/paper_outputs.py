"""Regenerate the figures and charging results of the paper with the scripts of subcodes/Tests, unmodified.

    python paper_outputs.py --results paper_v3_survey --out results/paper_v3_outputs [--only charging maps violins]
The JRC census raster is not in the repository: a raster with the same 100 m EPSG:3035 cells is used instead.
"""
import argparse, os, sys, tempfile
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "codes" / "subcodes" / "Tests"
ap = argparse.ArgumentParser()
ap.add_argument("--results", default="paper_v3_survey"); ap.add_argument("--out", default="results/paper_v3_outputs")
ap.add_argument("--only", nargs="*", default=["charging", "maps", "violins"])
A = ap.parse_args()
OUT = (ROOT / A.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)

# A folder with the layout of the repository, whose results are those of --results and whose figures go to --out
stage = Path(tempfile.mkdtemp()); (stage / "results" / "figures_academic").mkdir(parents=True); (stage / "Downloads").mkdir()
os.symlink(ROOT / "data", stage / "data"); os.symlink(OUT, stage / "Downloads" / "responses")
os.symlink(OUT, stage / "results" / "figures_academic" / "charging_optimization")
os.symlink(OUT, stage / "results" / "figures_academic" / "02_mapa3d"); os.symlink(OUT, stage / "results" / "maps")


def raster():
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import from_origin
    f, n = stage / "grid.tif", 400
    x, y = Transformer.from_crs(4326, 3035, always_xy=True).transform(5.09, 52.08)
    x0, y1 = int(x // 100 - n // 2) * 100, int(y // 100 + n // 2) * 100
    with rasterio.open(f, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:3035",
                       transform=from_origin(x0, y1, 100, 100), nodata=-9999) as d: d.write(np.ones((1, n, n), "float32"))
    return f


sys.path.insert(0, str(TESTS))
import comun
comun.REPO, comun.RESULTS, comun.SIM_RESULTS = stage, stage / "results", ROOT / "results" / A.results
comun.DOWNLOADS, comun.CENSUS_TIF = stage / "Downloads", raster()


def script(name, *rep):
    s = (TESTS / name).read_text(encoding="utf-8")
    for a, b in rep:
        assert a in s, (name, a); s = s.replace(a, b)
    matplotlib.rcdefaults(); matplotlib.use("Agg"); print("==", name, flush=True)
    exec(compile(s, name, "exec"), {"__name__": "__main__", "__file__": str(TESTS / name)})


plt.show = lambda *a, **k: None
if "charging" in A.only: script("no rules charging optimization_v3.py")
if "maps" in A.only:
    script("paper imagen mapa consumos grid.py", ("fig.savefig(out_path)", "fig.savefig(out_path); fig.savefig(str(out_path)[:-3] + 'pdf')"))
    for f in (stage / "results" / "figures_academic").glob("*.*"): f.replace(OUT / f.name) if f.parent.stat().st_dev == OUT.stat().st_dev else (OUT / f.name).write_bytes(f.read_bytes())
if "violins" in A.only:
    for f in ("citizens_behaviour_graphs_micro.py", "families_behaviour_graphs_micro.py"): script(f)
