"""Genera las figuras de la subseccion 5.4 (impacto agregado de la carga residencial) desde grid_results_summary.json.

Salidas (PDF para LaTeX y PNG): grid_load_profiles, grid_tradeoff.
Tambien imprime en consola todas las cifras citadas en el texto, para poder contrastarlas.

Uso:
    python plot_grid_figures.py                      # rutas por defecto (carpeta de resultados del proyecto)
    python plot_grid_figures.py <resumen.json> <carpeta_salida>

Requiere: numpy, matplotlib.
"""
from pathlib import Path
import json, sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_DIR = Path(r"C:/Users/asier.divasson/Documents/GitHub/CogniCity/results/figures_academic/charging_optimization")
J = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_DIR / "grid_results_summary.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else str(DEFAULT_DIR)
Path(OUT).mkdir(parents=True, exist_ok=True)
import os, time
print(f"[INFO] Leyendo: {J}  ({os.path.getsize(J)/1e6:.2f} MB, modificado {time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(J)))})")
d = json.load(open(J))["districts"]
for _n, _D in d.items():
    for _m, _M in _D["modes"].items():
        print(f"[INFO] {_n} / {_m}: claves = {sorted(_M.keys())}")
# --- validacion estricta del formato antes de dibujar ---
_REQ_D = ["diagnostics", "fleet", "arrivals_day_by_hour_sum_over_scenarios", "modes"]
_REQ_M = ["config", "n_ev_effective", "optimizer", "baseline", "optimized", "comparison", "stochastic_check", "sweep", "profiles"]
_REQ_SW = ["mu", "sigma", "peak_kw", "share_sessions_skipped"]
_problems = []
for _n, _D in d.items():
    _problems += [f"{_n}: falta '{k}'" for k in _REQ_D if k not in _D]
    _M = _D.get("modes", {}).get("corrected")
    if _M is None:
        _problems.append(f"{_n}: falta el modo 'corrected'"); continue
    _problems += [f"{_n}/corrected: falta '{k}'" for k in _REQ_M if k not in _M]
    if _M.get("sweep") and any(k not in _M["sweep"][0] for k in _REQ_SW):
        _problems.append(f"{_n}/corrected: las filas de 'sweep' no tienen " + ", ".join(k for k in _REQ_SW if k not in _M["sweep"][0]))
if _problems:
    print("\n[ERROR] Este JSON es de una version anterior del script de simulacion y no sirve para las figuras:")
    for _p in _problems:
        print("   -", _p)
    print("\nSoluciones:\n  1) Pasa como primer argumento el JSON completo que enviaste al chat (el de ~0.11 MB, con 'profiles').\n  2) O vuelve a ejecutar no_rules_charging_optimization_diagnostics.py (ultima version) y relanza este script.")
    sys.exit(1)
HAS_PROFILES = all("profiles" in D["modes"]["corrected"] for D in d.values())
HAS_SWEEP = all(D["modes"]["corrected"].get("sweep") for D in d.values())
C_UNC, C_DEL = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
})
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
names = ["Kanaleneiland", "Oog in Al"]

# ---------- Figure 1: hourly profiles ----------
if not HAS_PROFILES:
    print('[AVISO] El JSON no contiene "profiles": se omite la Figura 1. Vuelve a ejecutar el script de simulacion con diagnosticos (perfiles horarios incluidos) o pasa la ruta del JSON correcto como primer argumento.')
else:
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    for ax, n in zip(axes, names):
        M = d[n]["modes"]["corrected"]
        b, o = np.array(M["profiles"]["baseline_kw"]), np.array(M["profiles"]["optimized_kw"])
        h = np.arange(len(b))
        ax.axvspan(0, 48, color="#888888", alpha=0.12, lw=0)
        ax.plot(h, b, color=C_UNC, lw=1.6, label="Uncontrolled (immediate charging)")
        ax.plot(h, o, color=C_DEL, lw=1.6, ls="--", label="Distributed delay (optimised for each district)")
        ax.set_xlim(0, 168); ax.set_ylim(bottom=0)
        ax.set_ylabel("Charging power (kW)")
        ax.set_title(f"{n}: {M['n_ev_effective']:.1f} EVs per run; optimum $\\mu$ = {M['optimizer']['mu_h']:.1f} h, $\\sigma$ = {M['optimizer']['sigma_h']:.1f} h", fontsize=10, loc="left")
    hh, ll = axes[0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
    axes[1].set_xticks(np.arange(0, 169, 24)); axes[1].set_xticklabels(DAYS + [""])
    axes[1].set_xlabel("Simulated day (ticks at 00:00)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(f"{OUT}/grid_load_profiles.pdf"); fig.savefig(f"{OUT}/grid_load_profiles.png"); plt.close(fig)

# ---------- Figure 2: trade-off ----------
if not HAS_SWEEP:
    print('[AVISO] El JSON no contiene "sweep": se omite la Figura 2.')
else:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, n in zip(axes, names):
        M = d[n]["modes"]["corrected"]; base = M["baseline"]["peak_kw"]
        sw = M["sweep"]
        x = np.array([r["share_sessions_skipped"] * 100 for r in sw]); y = np.array([(1 - r["peak_kw"] / base) * 100 for r in sw])
        ax.scatter(x, y, s=16, color="#9a9992", zorder=2, label="(μ, σ) grid")
        # lower-envelope frontier: best reduction achievable at or below a given skipped share
        order = np.argsort(x); xs, ys = x[order], y[order]
        fx, fy, best = [], [], -1e9
        for xi, yi in zip(xs, ys):
            if yi > best:
                best = yi; fx.append(xi); fy.append(yi)
        ax.step(fx + [max(x.max(), 20)], fy + [fy[-1]], where="post", color=C_UNC, lw=1.6, zorder=3, label="Grid frontier")
        ox = M["optimized"]["share_sessions_skipped"] * 100; oy = M["comparison"]["peak_reduction_pct"]
        ax.scatter([ox], [oy], s=46, color=C_DEL, edgecolor="white", linewidth=1.2, zorder=4, label="Optimiser solution")
        ax.set_xlabel("Sessions skipped (%)"); ax.set_title(n, fontsize=10, loc="left"); ax.set_xlim(-0.5, 21); ax.set_ylim(-5, 70)
    axes[0].set_ylabel("Peak reduction vs. uncontrolled (%)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/grid_tradeoff.pdf"); fig.savefig(f"{OUT}/grid_tradeoff.png"); plt.close(fig)

# ---------- Figures used in the text: recompute every cited number ----------
print("\n=== NUMBERS FOR THE TEXT ===")
for n in names:
    D = d[n]; M = D["modes"]["corrected"]; b, o, st, c = M["baseline"], M["optimized"], M["stochastic_check"], M["comparison"]
    A = np.array(D["arrivals_day_by_hour_sum_over_scenarios"]); sun = A[6]
    wk = A[:5]
    print(f"--- {n}")
    print(f"  N_EV/run {M['n_ev_effective']:.1f} | cells with EV {b['cells']['n_cells_with_ev']} of {D['diagnostics']['n_grid_cells']} | total EV {D['fleet']['n_ev_assigned_to_cell']}")
    print(f"  Sunday arrivals 10-13h share: {sun[10:14].sum()/sun.sum()*100:.1f}% | at 12h: {sun[12]/sun.sum()*100:.1f}% | weekday 19h share (Mon-Thu mean): {np.mean([A[i][19]/A[i].sum() for i in range(4)])*100:.1f}%")
    print(f"  peak in-sample: {b['peak_kw']:.2f} -> {o['peak_kw']:.2f}  red {c['peak_reduction_pct']:.1f}%")
    print(f"  peak out-of-sample: {st['peak_kw']['mean']:.2f} ± {st['peak_kw']['std']:.2f} -> red {(1-st['peak_kw']['mean']/b['peak_kw'])*100:.1f}% (range {(1-st['peak_kw']['max']/b['peak_kw'])*100:.1f}-{(1-st['peak_kw']['min']/b['peak_kw'])*100:.1f}%)")
    print(f"  LF out-of-sample {st['load_factor_pct']['mean']:.1f} ± {st['load_factor_pct']['std']:.1f} | LF in-sample {b['load_factor_pct']:.1f} -> {o['load_factor_pct']:.1f}")
    print(f"  CF {b['coincidence_factor']:.3f} -> {o['coincidence_factor']:.3f} | kW/EV {b['peak_kw_per_ev']:.3f} -> {o['peak_kw_per_ev']:.3f}")
    print(f"  total delivered {b['energy_total_horizon_delivered_kwh']:.1f} -> {o['energy_total_horizon_delivered_kwh']:.1f} ({(o['energy_total_horizon_delivered_kwh']/b['energy_total_horizon_delivered_kwh']-1)*100:.2f}%) | per EV {(o['energy_total_horizon_delivered_kwh']-b['energy_total_horizon_delivered_kwh'])/M['n_ev_effective']:.2f} kWh | consumed {b['energy_total_horizon_consumed_kwh']:.1f}")
    print(f"  stored delta base {b['energy_total_horizon_delivered_kwh']-b['energy_total_horizon_consumed_kwh']:.1f} opt {o['energy_total_horizon_delivered_kwh']-o['energy_total_horizon_consumed_kwh']:.1f}; mean battery? -> per EV deficit as % of 60 kWh: {abs((o['energy_total_horizon_delivered_kwh']-b['energy_total_horizon_delivered_kwh'])/M['n_ev_effective'])/60*100:.1f}%")
    print(f"  unmet departure/horizon base {b['energy_unmet_due_to_departure_kwh']:.1f}/{b['energy_unmet_truncated_by_horizon_kwh']:.1f}  opt {o['energy_unmet_due_to_departure_kwh']:.1f}/{o['energy_unmet_truncated_by_horizon_kwh']:.1f} | share of consumed opt: {(o['energy_unmet_due_to_departure_kwh'])/o['energy_total_horizon_consumed_kwh']*100:.1f}%")
    print(f"  window energy first-48h delivered base {b['energy_total_horizon_delivered_kwh']-b['energy_window_kwh']:.1f} opt {o['energy_total_horizon_delivered_kwh']-o['energy_window_kwh']:.1f}")
    print(f"  cells max {b['cells']['cell_peak_max_kw']:.2f}->{o['cells']['cell_peak_max_kw']:.2f} ({c['cell_peak_max_reduction_pct']:.1f}%), p90 {b['cells']['cell_peak_p90_kw']:.2f}->{o['cells']['cell_peak_p90_kw']:.2f} ({c['cell_peak_p90_reduction_pct']:.1f}%), peak/sum-cells {b['cells']['district_peak_over_sum_cell_peaks']:.2f}->{o['cells']['district_peak_over_sum_cell_peaks']:.2f}")
    print(f"  skipped {o['share_sessions_skipped']*100:.1f}% | incomplete {o['share_sessions_incomplete']*100:.1f}% | below target base/opt {b['share_departures_soc_below_target']*100:.1f}/{o['share_departures_soc_below_target']*100:.1f}% | below 50% opt {o['share_departures_soc_below_min']*100:.2f}% | delayed {o['share_sessions_delayed']*100:.1f}% forced-immediate {o['share_sessions_forced_immediate_low_soc']*100:.1f}%")
    print(f"  daily peaks opt {[round(x,1) for x in o['daily_peak_window_kw']]}  base {[round(x,1) for x in b['daily_peak_window_kw']]}")
    sw = M["sweep"]
    for thr in (0.01, 0.03):
        ok = [r for r in sw if r["share_sessions_skipped"] <= thr]
        r = min(ok, key=lambda r: r["peak_kw"])
        print(f"  grid best skipped<={thr:.0%}: mu={r['mu']} sigma={r['sigma']} peak={r['peak_kw']:.1f} red={(1-r['peak_kw']/b['peak_kw'])*100:.1f}% skipped={r['share_sessions_skipped']*100:.2f}%")