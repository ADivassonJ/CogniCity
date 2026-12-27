"""Pasa los horarios (minutos de entrada y salida) a franjas horarias."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from subcodes.tools_excel import read_excel, write_sheets
except ImportError:
    from tools_excel import read_excel, write_sheets


# =============================================================================
# CONFIG
# =============================================================================
EXCLUDED_AGENTS = {"Public_transport", "walk"}

# Columnas que quieres eliminar del output final (después de cuantificar)
COLUMNS_TO_DROP = {
    "independent",
    "opening",
    "closing",
    "fixed",
    "time2spend",
    "trip",
    "dist",
    "in",
    "out",
    "dist_real",
}

# Columnas a acumular (cumsum) ANTES de cuantificar a horas
ACCUM_COLS = ["walk_time", "travel_time", "wait_time", "cost", "mjkm", "benefits", "emissions"]


# =============================================================================
# UTILIDADES NUMÉRICAS / TIEMPO
# =============================================================================
def normalize_numeric(series: pd.Series) -> pd.Series:
    """
    Convierte a float manejando coma decimal. Deja NaN si no puede.
    """
    if series.dtype == object:
        s = series.astype(str).str.replace(",", ".", regex=False)
        return pd.to_numeric(s, errors="coerce")
    return pd.to_numeric(series, errors="coerce")


def normalize_numeric_minutes(series: pd.Series) -> pd.Series:
    """
    Normaliza columnas 'in'/'out' (minutos del día) como Int64 (permite NA).
    Maneja coma decimal.
    """
    s = normalize_numeric(series)
    return s.round().astype("Int64")


def minutes_to_hhmm(mins: int) -> str:
    mins = int(mins)
    h = mins // 60
    m = mins % 60
    return f"{h:02d}:{m:02d}"


def build_slot_starts(resolution: int) -> np.ndarray:
    """
    Devuelve los minutos de inicio de cada slot.
    resolution=24 -> cada 60 min
    resolution=48 -> cada 30 min
    resolution=12 -> cada 120 min
    """
    if resolution <= 0:
        raise ValueError("resolution debe ser > 0")
    step = 1440 / resolution
    starts = np.array([int(round(i * step)) for i in range(resolution)], dtype=int)
    starts = np.clip(starts, 0, 1439)
    starts = np.unique(starts)
    return starts


# =============================================================================
# 1) ACUMULADOS ANTES DE CUANTIFICAR
# =============================================================================
def add_cumulative_metrics(
    df: pd.DataFrame,
    accum_cols: list[str] = ACCUM_COLS,
    group_cols: list[str] = ["agent", "day"],
    order_col: str = "in",
) -> pd.DataFrame:
    """
    Para cada (agent, day), ordena por 'in' y hace suma acumulada de accum_cols.
    Si 'day' no existe, se crea como 'NA'.

    Nota:
    - Asume que cada fila representa un evento/actividad en secuencia temporal.
    - Si alguna columna de accum_cols no existe, se ignora.
    """
    df = df.copy()

    if "day" not in df.columns:
        df["day"] = "NA"

    # normalizar in para ordenar
    if order_col in df.columns:
        df[order_col] = normalize_numeric(df[order_col])
    else:
        raise ValueError(f"Falta la columna '{order_col}' necesaria para ordenar y acumular.")

    # normalizar y rellenar con 0 las columnas acumulables
    cols_present = [c for c in accum_cols if c in df.columns]
    for c in cols_present:
        df[c] = normalize_numeric(df[c]).fillna(0.0)

    # ordenar + cumsum por grupo
    df = df.sort_values(group_cols + [order_col], ascending=True)
    if cols_present:
        df[cols_present] = df.groupby(group_cols, sort=False)[cols_present].cumsum()

    return df


# =============================================================================
# 2) CUANTIFICACIÓN A SLOTS (CONSERVA TODAS LAS COLUMNAS)
# =============================================================================
def quantify_schedule_keep_all_columns(
    df: pd.DataFrame,
    resolution: int = 24,
    slot_col: str = "time_slot",
    rule: str = "last_started",
) -> pd.DataFrame:
    """
    Expande un schedule con intervalos [in, out) a registros cuantificados por slots,
    conservando TODAS las columnas del input y añadiendo slot_col=HH:MM.

    - Excluye filas con agent en EXCLUDED_AGENTS
    - Usa regla [in <= T < out]
    - Si hay solapes, selecciona una fila según 'rule':
        - last_started: mayor 'in'
        - first_started: menor 'in'
        - longest_remaining: mayor (out - T)
    - No genera filas sin actividad activa
    - No genera hora_fin
    """
    required = {"agent", "in", "out"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")

    df = df.copy()

    # Excluir agentes no deseados
    df = df[~df["agent"].isin(EXCLUDED_AGENTS)]

    if "day" not in df.columns:
        df["day"] = "NA"

    # Normalizar in/out
    df["in"] = normalize_numeric_minutes(df["in"])
    df["out"] = normalize_numeric_minutes(df["out"])

    # Filtrar filas inválidas
    df = df.dropna(subset=["agent", "day", "in", "out"])
    df = df[df["out"] > df["in"]]
    df = df[(df["in"] >= 0) & (df["in"] < 1440)]
    df = df[(df["out"] > 0) & (df["out"] <= 1440)]

    if df.empty:
        out_cols = list(df.columns)
        if slot_col not in out_cols:
            out_cols.insert(0, slot_col)
        return pd.DataFrame(columns=out_cols)

    # Orden de preferencia cuando varias filas están activas a la vez.
    # Se ordena una vez, y en cada franja vale la primera fila de cada agente.
    df = df.sort_values(["in", "out"], kind="stable")
    if rule == "last_started":
        df = df.sort_values("in", ascending=False, kind="stable")
    elif rule == "longest_remaining":
        df = df.sort_values("out", ascending=False, kind="stable")
    elif rule != "first_started":
        raise ValueError("rule no válida. Usa: last_started, first_started, longest_remaining")

    start = df["in"].to_numpy(dtype=float)
    end = df["out"].to_numpy(dtype=float)

    slots = []
    for minute in build_slot_starts(resolution):
        active = df[(start <= minute) & (minute < end)].drop_duplicates(["agent", "day"])
        slots.append(active.assign(**{slot_col: minutes_to_hhmm(minute)}))

    out_df = pd.concat(slots, ignore_index=True)
    # HH:MM con ceros delante: el orden alfabético es el orden horario
    out_df = out_df.sort_values(["day", "agent", slot_col], ignore_index=True)
    return out_df[[slot_col] + [c for c in out_df.columns if c != slot_col]]


# =============================================================================
# 3) EXPORT POR ARCHIVO (NO MEZCLA citizen/vehicle)
# =============================================================================
def quantify_one_excel_to_xlsx(
    input_path: Path,
    output_path: Path,
    resolution: int = 24,
    rule: str = "last_started",
    slot_col: str = "time_slot",
    write_summary: bool = True,
) -> Path:
    """
    Pipeline por archivo:
    1) lee excel
    2) excluye agentes Public_transport / walk
    3) aplica acumulado por agent/day ordenado por in
    4) cuantifica por slots (manteniendo TODAS las columnas)
    5) elimina columnas irrelevantes (COLUMNS_TO_DROP)
    6) exporta a xlsx
    """
    df = read_excel(input_path)

    # Excluir agentes no deseados (a nivel fila de input)
    if "agent" in df.columns:
        df = df[~df["agent"].isin(EXCLUDED_AGENTS)]

    # Acumulado ANTES de cuantificar
    df = add_cumulative_metrics(
        df,
        accum_cols=ACCUM_COLS,
        group_cols=["agent", "day"],
        order_col="in",
    )

    # Cuantificar a slots (time_slot)
    quantified = quantify_schedule_keep_all_columns(
        df=df,
        resolution=resolution,
        slot_col=slot_col,
        rule=rule,
    )

    # Eliminar columnas irrelevantes ANTES de exportar
    cols_to_drop = [c for c in COLUMNS_TO_DROP if c in quantified.columns]
    if cols_to_drop:
        quantified = quantified.drop(columns=cols_to_drop)

    sheets = {"quantified": quantified}
    if write_summary and not quantified.empty:
        # Número de franjas ocupadas por agente y día
        sheets["summary"] = quantified.groupby(["day", "agent"], as_index=False).agg(slots=(slot_col, "count"))
    write_sheets(output_path, sheets)

    return output_path


def build_quantified_outputs_per_excel(
    paths: dict,
    study_area: str,
    resolution: int = 24,
    rule: str = "last_started",
) -> dict:
    """
    Genera un .xlsx de salida para citizen y otro para vehicle, en paths['results'].
    """

    print(f"Adding the results of {study_area} on an hourly basis:")

    results_dir = Path(paths["results"])

    citizen_in = results_dir / f"{study_area}_schedule_citizen.xlsx"
    vehicle_in = results_dir / f"{study_area}_schedule_vehicle.xlsx"

    if not citizen_in.exists():
        raise FileNotFoundError(f"No existe: {citizen_in}")
    if not vehicle_in.exists():
        raise FileNotFoundError(f"No existe: {vehicle_in}")

    citizen_out = results_dir / f"{study_area}_schedule_citizen_quantified_{resolution}.xlsx"
    vehicle_out = results_dir / f"{study_area}_schedule_vehicle_quantified_{resolution}.xlsx"

    quantify_one_excel_to_xlsx(
        input_path=citizen_in,
        output_path=citizen_out,
        resolution=resolution,
        rule=rule,
        slot_col="time_slot",
        write_summary=True,
    )

    quantify_one_excel_to_xlsx(
        input_path=vehicle_in,
        output_path=vehicle_out,
        resolution=resolution,
        rule=rule,
        slot_col="time_slot",
        write_summary=True,
    )

    print("[OK] Outputs generated:")
    print(f" - Citizen: {citizen_out}")
    print(f" - Vehicle: {vehicle_out}")

    return {"citizen": citizen_out, "vehicle": vehicle_out}
