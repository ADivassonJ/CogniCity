"""Convert the schedules (arrival and departure minutes) to hourly slots."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from subcodes.tools_excel import read_table, write_sheets
except ImportError:
    from tools_excel import read_table, write_sheets


# =============================================================================
# CONFIG
# =============================================================================
EXCLUDED_AGENTS = {"Public_transport", "walk"}

# Columns to remove from the final output (after quantifying)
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

# Columns to accumulate (cumsum) BEFORE quantifying to hours
ACCUM_COLS = ["walk_time", "travel_time", "wait_time", "cost", "mjkm", "benefits", "emissions"]


# =============================================================================
# NUMERICAL / TIME UTILITIES
# =============================================================================
def normalize_numeric(series: pd.Series) -> pd.Series:
    """
    Convert to float, accepting decimal commas. NaN if not possible.
    """
    if series.dtype == object:
        s = series.astype(str).str.replace(",", ".", regex=False)
        return pd.to_numeric(s, errors="coerce")
    return pd.to_numeric(series, errors="coerce")


def normalize_numeric_minutes(series: pd.Series) -> pd.Series:
    """
    Normalise the 'in'/'out' columns (minutes of the day) to Int64 (allows NA).
    Accepts decimal commas.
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
    Return the start minute of each slot.
    resolution=24 -> every 60 min
    resolution=48 -> every 30 min
    resolution=12 -> every 120 min
    """
    if resolution <= 0:
        raise ValueError("resolution must be > 0")
    step = 1440 / resolution
    starts = np.array([int(round(i * step)) for i in range(resolution)], dtype=int)
    starts = np.clip(starts, 0, 1439)
    starts = np.unique(starts)
    return starts


# =============================================================================
# 1) ACCUMULATED VALUES BEFORE QUANTIFYING
# =============================================================================
def add_cumulative_metrics(
    df: pd.DataFrame,
    accum_cols: list[str] = ACCUM_COLS,
    group_cols: list[str] = ["agent", "day"],
    order_col: str = "in",
) -> pd.DataFrame:
    """
    For each (agent, day), sort by 'in' and accumulate accum_cols.
    If 'day' does not exist, it is created as 'NA'.

    Notes:
    - Assumes that each row is an event/activity in chronological order.
    - Columns of accum_cols that do not exist are ignored.
    """
    df = df.copy()

    if "day" not in df.columns:
        df["day"] = "NA"

    # normalise 'in' for sorting
    if order_col in df.columns:
        df[order_col] = normalize_numeric(df[order_col])
    else:
        raise ValueError(f"Column '{order_col}' is missing; it is needed to sort and accumulate.")

    # normalise the columns to accumulate and fill with 0
    cols_present = [c for c in accum_cols if c in df.columns]
    for c in cols_present:
        df[c] = normalize_numeric(df[c]).fillna(0.0)

    # sort + cumsum per group
    df = df.sort_values(group_cols + [order_col], ascending=True)
    if cols_present:
        df[cols_present] = df.groupby(group_cols, sort=False)[cols_present].cumsum()

    return df


# =============================================================================
# 2) QUANTIFY TO SLOTS (KEEPS ALL COLUMNS)
# =============================================================================
def quantify_schedule_keep_all_columns(
    df: pd.DataFrame,
    resolution: int = 24,
    slot_col: str = "time_slot",
    rule: str = "last_started",
) -> pd.DataFrame:
    """
    Expand a schedule with [in, out) intervals to records quantified by slot,
    keeping ALL the input columns and adding slot_col=HH:MM.

    - Excludes rows whose agent is in EXCLUDED_AGENTS
    - Uses the rule [in <= T < out]
    - If rows overlap, one is selected according to 'rule':
        - last_started: highest 'in'
        - first_started: lowest 'in'
        - longest_remaining: highest (out - T)
    - Produces no rows without an active activity
    - Does not create an end-time column
    """
    required = {"agent", "in", "out"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()

    # Exclude unwanted agents
    df = df[~df["agent"].isin(EXCLUDED_AGENTS)]

    if "day" not in df.columns:
        df["day"] = "NA"

    # Normalise in/out
    df["in"] = normalize_numeric_minutes(df["in"])
    df["out"] = normalize_numeric_minutes(df["out"])

    # Remove invalid rows
    df = df.dropna(subset=["agent", "day", "in", "out"])
    df = df[df["out"] > df["in"]]
    df = df[(df["in"] >= 0) & (df["in"] < 1440)]
    df = df[(df["out"] > 0) & (df["out"] <= 1440)]

    if df.empty:
        out_cols = list(df.columns)
        if slot_col not in out_cols:
            out_cols.insert(0, slot_col)
        return pd.DataFrame(columns=out_cols)

    # Order of preference when several rows are active at the same time.
    # Sorted once; in each slot the first row of each agent is used.
    df = df.sort_values(["in", "out"], kind="stable")
    if rule == "last_started":
        df = df.sort_values("in", ascending=False, kind="stable")
    elif rule == "longest_remaining":
        df = df.sort_values("out", ascending=False, kind="stable")
    elif rule != "first_started":
        raise ValueError("Invalid rule. Use: last_started, first_started, longest_remaining")

    start = df["in"].to_numpy(dtype=float)
    end = df["out"].to_numpy(dtype=float)

    slots = []
    for minute in build_slot_starts(resolution):
        active = df[(start <= minute) & (minute < end)].drop_duplicates(["agent", "day"])
        slots.append(active.assign(**{slot_col: minutes_to_hhmm(minute)}))

    out_df = pd.concat(slots, ignore_index=True)
    # HH:MM with leading zeros: alphabetical order is chronological order
    out_df = out_df.sort_values(["day", "agent", slot_col], ignore_index=True)
    return out_df[[slot_col] + [c for c in out_df.columns if c != slot_col]]


# =============================================================================
# 3) EXPORT PER FILE (citizen and vehicle are NOT MIXED)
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
    Steps for each file:
    1) read the Excel file
    2) exclude the agents Public_transport / walk
    3) accumulate per agent/day, sorted by 'in'
    4) quantify by slot (keeping ALL the columns)
    5) remove irrelevant columns (COLUMNS_TO_DROP)
    6) export to xlsx
    """
    df = read_table(input_path)

    # Exclude unwanted agents (at input row level)
    if "agent" in df.columns:
        df = df[~df["agent"].isin(EXCLUDED_AGENTS)]

    # Accumulate BEFORE quantifying
    df = add_cumulative_metrics(
        df,
        accum_cols=ACCUM_COLS,
        group_cols=["agent", "day"],
        order_col="in",
    )

    # Quantify to slots (time_slot)
    quantified = quantify_schedule_keep_all_columns(
        df=df,
        resolution=resolution,
        slot_col=slot_col,
        rule=rule,
    )

    # Remove irrelevant columns BEFORE exporting
    cols_to_drop = [c for c in COLUMNS_TO_DROP if c in quantified.columns]
    if cols_to_drop:
        quantified = quantified.drop(columns=cols_to_drop)

    sheets = {"quantified": quantified}
    if write_summary and not quantified.empty:
        # Number of occupied slots per agent and day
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
    Write one output .xlsx for citizens and another for vehicles, in paths['results'].
    """

    print(f"Adding the results of {study_area} on an hourly basis:")

    results_dir = Path(paths["results"])

    citizen_in = results_dir / f"{study_area}_schedule_citizen.xlsx"
    vehicle_in = results_dir / f"{study_area}_schedule_vehicle.xlsx"

    if not citizen_in.exists():
        raise FileNotFoundError(f"File not found: {citizen_in}")
    if not vehicle_in.exists():
        raise FileNotFoundError(f"File not found: {vehicle_in}")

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
