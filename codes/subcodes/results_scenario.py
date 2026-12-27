"""Estadísticos de los totales diarios, a partir de los horarios cuantificados."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from subcodes.results_clean import normalize_numeric
    from subcodes.tools_excel import READ_ENGINE, write_sheets
except ImportError:
    from results_clean import normalize_numeric
    from tools_excel import READ_ENGINE, write_sheets


# ============================================================
# CONFIG
# ============================================================
METRICS = ["walk_time", "travel_time", "wait_time", "cost", "mjkm", "benefits", "emissions"]
GROUPS = ["archetype", "family_archetype", "s_class"]
TIME_COL = "time_slot"
AGENT_COL = "agent"
DAY_COL = "day"


# ============================================================
# Helpers
# ============================================================
def hhmm_to_minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def infer_resolution_from_time_slot(df: pd.DataFrame, time_col: str = TIME_COL) -> int:
    """Infere resolución (slots/día) a partir de time_slot."""
    if time_col not in df.columns:
        raise ValueError(f"No existe la columna '{time_col}' para inferir resolución.")

    times = df[time_col].dropna().astype(str).unique()
    if len(times) < 2:
        raise ValueError("No hay suficientes time_slot distintos para inferir resolución.")

    minutes = np.array(sorted(hhmm_to_minutes(t) for t in times))
    deltas = np.diff(minutes)
    deltas = deltas[deltas > 0]
    if len(deltas) == 0:
        raise ValueError("No se pudo inferir el paso temporal desde time_slot.")

    step = int(np.min(deltas))
    return int(round(1440 / step))


def read_quantified_excel(path: Path) -> pd.DataFrame:
    with pd.ExcelFile(path, engine=READ_ENGINE) as xls:      # se abre una sola vez
        sheet = "quantified" if "quantified" in xls.sheet_names else xls.sheet_names[0]
        return xls.parse(sheet)


def ensure_required_columns(df: pd.DataFrame, cols: list[str], context: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"[{context}] Faltan columnas requeridas: {missing}")


def reduce_to_daily_last_row(
    df: pd.DataFrame,
    agent_col: str = AGENT_COL,
    day_col: str = DAY_COL,
    time_col: str = TIME_COL,
) -> pd.DataFrame:
    """
    Devuelve 1 fila por (day, agent): la última disponible del día (máximo time_slot).
    """
    ensure_required_columns(df, [agent_col, day_col, time_col], context="reduce_to_daily_last_row")

    out = df.copy()
    minutes = {t: hhmm_to_minutes(str(t)) for t in out[time_col].unique()}
    out["_tmin"] = out[time_col].map(minutes)

    # ordenar para que la "última" quede al final
    out = out.sort_values([day_col, agent_col, "_tmin"], ascending=[True, True, True])

    # quedarse con la última fila por grupo
    out = out.groupby([day_col, agent_col], as_index=False).tail(1)

    out = out.drop(columns=["_tmin"]).reset_index(drop=True)
    return out


def compute_overall_stats(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    present = [m for m in metrics if m in df.columns]
    if not present:
        raise ValueError("No hay métricas presentes para estadística global.")

    for m in present:
        df[m] = normalize_numeric(df[m])

    rows = []
    for m in present:
        s = df[m].dropna()
        rows.append({
            "metric": m,
            "count": int(s.count()),
            "mean": float(s.mean()) if len(s) else np.nan,
            "std": float(s.std()) if len(s) else np.nan,
            "min": float(s.min()) if len(s) else np.nan,
            "p25": float(s.quantile(0.25)) if len(s) else np.nan,
            "median": float(s.median()) if len(s) else np.nan,
            "p75": float(s.quantile(0.75)) if len(s) else np.nan,
            "max": float(s.max()) if len(s) else np.nan,
            "sum": float(s.sum()) if len(s) else np.nan,
        })

    return pd.DataFrame(rows)


def compute_group_stats(df: pd.DataFrame, group_col: str, metrics: list[str]) -> pd.DataFrame:
    """
    Estadísticos por grupo sobre los TOTALES DIARIOS (ya reducidos a última fila por día/agente).
    Compatible con pandas >= 2.0
    """
    present = [m for m in metrics if m in df.columns]
    if not present:
        raise ValueError(f"No hay métricas disponibles entre: {metrics}")

    for m in present:
        df[m] = normalize_numeric(df[m])

    g = df.dropna(subset=[group_col]).groupby(group_col, dropna=True)

    stats = g[present].agg([
        "count",
        "mean",
        "std",
        "min",
        lambda s: s.quantile(0.25),
        "median",
        lambda s: s.quantile(0.75),
        "max",
        "sum",
    ])

    stats = stats.rename(columns={"<lambda_0>": "p25", "<lambda_1>": "p75"}, level=1)
    stats.columns = [f"{metric}__{stat}" for metric, stat in stats.columns.to_flat_index()]

    return stats.reset_index()


# ============================================================
# Main entry
# ============================================================
def build_daily_total_stats_from_constructed_outputs(
    paths: dict,
    study_area: str,
    metrics: list[str] = METRICS,
    groups: list[str] = GROUPS,
) -> Path:
    """
    Lee cuantificados existentes y calcula estadística SOBRE TOTALES DIARIOS:
    - Primero reduce a última fila por (day, agent)
    - Luego agrupa por archetype, family_archetype, s_class
    """

    results_dir = Path(paths["results"])

    # Tomar los cuantificados existentes (si hay varios, toma el más reciente por mtime)
    cit_candidates = list(results_dir.glob(f"{study_area}_schedule_citizen_quantified_*.xlsx"))
    veh_candidates = list(results_dir.glob(f"{study_area}_schedule_vehicle_quantified_*.xlsx"))

    if not cit_candidates:
        raise FileNotFoundError(f"No encuentro: {study_area}_schedule_citizen_quantified_*.xlsx en {results_dir}")
    if not veh_candidates:
        raise FileNotFoundError(f"No encuentro: {study_area}_schedule_vehicle_quantified_*.xlsx en {results_dir}")

    citizen_q = max(cit_candidates, key=lambda p: p.stat().st_mtime)
    vehicle_q = max(veh_candidates, key=lambda p: p.stat().st_mtime)

    df_cit = read_quantified_excel(citizen_q)
    df_veh = read_quantified_excel(vehicle_q)

    # NUEVO → excluir vehículos con "todo" nulo
    df_veh = df_veh[df_veh["todo"].notna()]

    # Inferir resolución (informativo)
    resolution = infer_resolution_from_time_slot(df_cit, TIME_COL)

    # Validar segmentación (debe existir en los cuantificados)
    ensure_required_columns(df_cit, groups + [AGENT_COL, DAY_COL, TIME_COL], context="citizen")
    ensure_required_columns(df_veh, groups + [AGENT_COL, DAY_COL, TIME_COL], context="vehicle")

    # Reducir a totales diarios (último slot por agente/día)
    cit_daily = reduce_to_daily_last_row(df_cit, AGENT_COL, DAY_COL, TIME_COL)
    veh_daily = reduce_to_daily_last_row(df_veh, AGENT_COL, DAY_COL, TIME_COL)

    out_path = results_dir / f"{study_area}_daily_total_stats_inferred_{resolution}.xlsx"

    sheets = {
        # Control: los diarios
        "citizen_daily_last": cit_daily,
        "vehicle_daily_last": veh_daily,
        # Global diario
        "cit_overall_daily": compute_overall_stats(cit_daily.copy(), metrics),
        "veh_overall_daily": compute_overall_stats(veh_daily.copy(), metrics),
    }
    # Por grupo (sobre diarios)
    for gcol in groups:
        sheets[f"cit_by_{gcol}"[:31]] = compute_group_stats(cit_daily.copy(), gcol, metrics)
        sheets[f"veh_by_{gcol}"[:31]] = compute_group_stats(veh_daily.copy(), gcol, metrics)
    write_sheets(out_path, sheets)

    return out_path
