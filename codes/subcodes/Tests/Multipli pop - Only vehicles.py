import re
import pandas as pd
from pathlib import Path
from comun import REPO, RESULTS

# ── SETTINGS ───────────────────────────────────────────────────────────────────
PATHS = [
    str(REPO / "results (1)"),
    str(REPO / "results (2)"),
]

SCENARIOS  = [f"s{i}" for i in range(5)]
FILES      = [
    "Annelinn_schedule_vehicle.xlsx",
    "Aradas_schedule_vehicle.xlsx",
    "Kanaleneiland_schedule_vehicle.xlsx",
]

N_COPIES   = 10
OUTPUT_ROOT = RESULTS

# ── Prefixes to renumber and the columns that contain them ────────────────────
# Adjust if schedule_citizen has different columns
ID_SPECS = [
    ("citizen_",      ["agent", "user"]),
    ("family_",       ["agent", "family"]),
    ("priv_vehicle_", ["agent"]),
]

# ── helpers ────────────────────────────────────────────────────────────────────

def get_num(value: str, prefix: str) -> int | None:
    """Extract the number of 'citizen_42' -> 42. Return None if it does not match."""
    m = re.fullmatch(rf"{re.escape(prefix)}(\d+)", str(value))
    return int(m.group(1)) if m else None


def max_id(df: pd.DataFrame, prefix: str, cols: list) -> int:
    """
    Highest number used with the given prefix in all the given columns.
    Uses max() over the whole set, not the last row.
    """
    nums = []
    for col in cols:
        if col not in df.columns:
            continue
        for v in df[col].dropna().unique():
            n = get_num(v, prefix)
            if n is not None:
                nums.append(n)
    return max(nums) if nums else -1


def shift_ids(df: pd.DataFrame, offsets: dict) -> pd.DataFrame:
    df = df.copy()

    # ── 1. Standard renumbering ──────────────────────────────────────────────
    for prefix, cols in ID_SPECS:
        offset = offsets[prefix]

        unique_vals = sorted(
            {v for col in cols if col in df.columns
               for v in df[col].dropna().unique()
               if get_num(v, prefix) is not None},
            key=lambda v: get_num(v, prefix)
        )

        mapping = {v: f"{prefix}{offset + i + 1}" for i, v in enumerate(unique_vals)}

        for col in cols:
            if col in df.columns:
                df[col] = df[col].map(lambda v, m=mapping: m.get(v, v))

    # ── 2. Special case: agent depends on user ───────────────────────────────
    # (this runs AFTER updating user)
    if "agent" in df.columns and "user" in df.columns:
        pattern = r"(virtual_vehicle_\([A-Z0-9]+\)_citizen_)(\d+)"

        def fix_agent(row):
            agent = str(row["agent"])
            user = str(row["user"])

            if re.search(pattern, agent):
                user_num = user.split("_")[-1]

                return re.sub(
                    pattern,
                    lambda m: f"{m.group(1)}{user_num}",
                    agent
                )

            return agent

        df["agent"] = df.apply(fix_agent, axis=1)

    return df


def current_offsets(df: pd.DataFrame) -> dict:
    """Return the current offsets (maxima) of each prefix in df."""
    return {prefix: max_id(df, prefix, cols) for prefix, cols in ID_SPECS}


# ── main logic ─────────────────────────────────────────────────────────────────

def merge_file(path1: Path, path2: Path, output: Path, n_copies: int) -> None:
    pop1 = pd.read_excel(path1)
    pop2 = pd.read_excel(path2)

    chunks = []
    accumulated = None

    for i in range(n_copies):
        source = pop1 if i % 2 == 0 else pop2
        label  = "pop1" if i % 2 == 0 else "pop2"

        if accumulated is None:
            # First copy: original IDs, unchanged
            chunk = source.copy()
        else:
            # Compute the offsets from the actual maximum accumulated so far
            offsets = current_offsets(accumulated)
            chunk = shift_ids(source, offsets)

        chunks.append(chunk)
        accumulated = pd.concat(chunks, ignore_index=True)
        print(f"    copy {i+1:>2} ({label}) -> accumulated rows: {len(accumulated):,}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output = output.with_suffix(".csv")
    accumulated.to_csv(output, index=False)
    counts = count_unique_ids(accumulated)
    print(
        f"  Saved: {output}\n"
        f"    Rows: {len(accumulated):,}\n"
        f"    Citizens: {counts['citizen_']:,}\n"
        f"    Families: {counts['family_']:,}\n"
        f"    Vehicles: {counts['priv_vehicle_']:,}\n"
    )

def count_unique_ids(df: pd.DataFrame) -> dict:
    counts = {}
    for prefix, cols in ID_SPECS:
        ids = {
            v for col in cols if col in df.columns
            for v in df[col].dropna().unique()
            if str(v).startswith(prefix)
        }
        counts[prefix] = len(ids)
    return counts

def main():
    for scenario in SCENARIOS:
        print(f"\n{'='*60}")
        print(f"  Scenario: {scenario}")
        print(f"{'='*60}")
        for fname in FILES:
            p1 = Path(PATHS[0]) / scenario / fname
            p2 = Path(PATHS[1]) / scenario / fname
            if not p1.exists():
                print(f"  [SKIP] Not found: {p1}")
                continue
            if not p2.exists():
                print(f"  [SKIP] Not found: {p2}")
                continue

            out = OUTPUT_ROOT/ f"{scenario}_{fname}"
            print(f"\n  File: {fname}")
            merge_file(p1, p2, out, n_copies=N_COPIES)


if __name__ == "__main__":
    main()